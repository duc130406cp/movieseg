import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import mf as mf_module
from src.mf import ClusterAwareMF, ClusterBiasMF, MatrixFactorization
from src.recsys import ClusterPopularityModel, MostPopModel
from src.train import load_cluster_configs


@pytest.fixture
def ratings():
    rng = np.random.default_rng(11)
    n = 900
    df = pd.DataFrame(
        {
            "user_id": rng.integers(1, 61, size=n),
            "movie_id": rng.integers(100, 180, size=n),
            "rating": rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n),
        }
    ).drop_duplicates(["user_id", "movie_id"])
    return df.reset_index(drop=True)


@pytest.fixture
def clusters(ratings):
    users = sorted(ratings["user_id"].unique())
    return pd.Series([u % 3 for u in users], index=users, name="cluster")


PARAMS = dict(n_factors=6, n_epochs=5, lr=0.01, reg=0.02, random_state=4)


@pytest.mark.parametrize("use_numba", [True, False])
def test_b1_with_frozen_cluster_bias_equals_global_mf(ratings, clusters, use_numba):
    if use_numba and not mf_module.NUMBA_AVAILABLE:
        pytest.skip("numba not installed")
    mf = MatrixFactorization(**PARAMS, use_numba=use_numba).fit(ratings)
    b1 = ClusterBiasMF(user_clusters=clusters, learn_cluster_bias=False, reg_cluster=0.1, **PARAMS,
                       use_numba=use_numba).fit(ratings)
    assert not b1.cluster_bias.any()
    for a, b in ((mf.P, b1.P), (mf.Q, b1.Q), (mf.user_bias, b1.user_bias), (mf.item_bias, b1.item_bias)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(mf.predict(ratings), b1.predict(ratings))
    assert mf.recommend(int(ratings["user_id"].iloc[0]), k=7) == b1.recommend(int(ratings["user_id"].iloc[0]), k=7)


@pytest.mark.skipif(not mf_module.NUMBA_AVAILABLE, reason="numba not installed")
def test_b1_numba_matches_python_and_learns_cluster_bias(ratings, clusters):
    nb = ClusterBiasMF(user_clusters=clusters, reg_cluster=0.05, **PARAMS).fit(ratings)
    py = ClusterBiasMF(user_clusters=clusters, reg_cluster=0.05, **PARAMS, use_numba=False).fit(ratings)
    assert np.abs(nb.cluster_bias).max() > 0
    np.testing.assert_allclose(nb.cluster_bias, py.cluster_bias, atol=1e-5)
    np.testing.assert_allclose(nb.P, py.P, atol=1e-5)


def test_b1_predict_recommend_and_unseen(ratings, clusters):
    model = ClusterBiasMF(user_clusters=clusters, reg_cluster=0.05, **PARAMS).fit(ratings)
    user = int(ratings["user_id"].iloc[0])
    u = model.user_to_idx[user]
    movie = int(ratings["movie_id"].iloc[0])
    i = model.item_to_idx[movie]
    c = model.user_cluster_idx[u]
    expected = model.mu + model.user_bias[u] + model.item_bias[i] + model.cluster_bias[c, i] + float(np.dot(model.P[u], model.Q[i]))
    assert model.predict_one(user, movie) == pytest.approx(float(np.clip(expected, 1, 5)), abs=1e-5)
    # unseen user / unseen item -> no b_{c,i}
    assert model.predict_one(99_999, movie) == pytest.approx(float(np.clip(model.mu + model.item_bias[i], 1, 5)))
    assert model.predict_one(user, 99_999) == pytest.approx(float(np.clip(model.mu + model.user_bias[u], 1, 5)))
    seen = set(ratings.loc[ratings["user_id"] == user, "movie_id"].astype(int))
    recs = model.recommend(user, k=10, exclude_items=seen)
    assert len(recs) == 10 and not (set(recs) & seen)
    scores = model._user_item_scores(u)
    ranked = [model.idx_to_item[j] for j in np.argsort(-scores, kind="stable") if model.idx_to_item[j] not in seen][:10]
    assert recs == ranked


def test_b1_early_stopping_restores_cluster_bias(ratings, clusters):
    train, val = ratings.iloc[:750], ratings.iloc[750:]
    es = ClusterBiasMF(user_clusters=clusters, reg_cluster=0.05, **dict(PARAMS, n_epochs=30)).fit(
        train, val_df=val, patience=2, max_epochs=30)
    retrained = ClusterBiasMF(user_clusters=clusters, reg_cluster=0.05, **dict(PARAMS, n_epochs=es.epochs_used)).fit(train)
    np.testing.assert_array_equal(es.cluster_bias, retrained.cluster_bias)
    np.testing.assert_array_equal(es.P, retrained.P)


def test_b2_w0_equals_mostpop_and_excludes_seen(ratings, clusters):
    mostpop = MostPopModel().fit(ratings)
    b2 = ClusterPopularityModel(w=0.0).fit(ratings, clusters)
    n_items = len(mostpop.all_items)
    for user in sorted(ratings["user_id"].unique())[:15]:
        assert b2.recommend(int(user), k=n_items) == mostpop.recommend(int(user), k=n_items)
        seen = set(ratings.loc[ratings["user_id"] == user, "movie_id"].astype(int))
        recs = b2.recommend(int(user), k=10, exclude_items=seen)
        assert recs == mostpop.recommend(int(user), k=10, exclude_items=seen)
        assert not (set(recs) & seen)
    assert b2.recommend(99_999, k=5) == mostpop.ranked_items[:5]
    assert b2.predict_one(1, 100) == mostpop.predict_one(1, 100)


def test_b2_scores_follow_formula():
    train = pd.DataFrame(
        {   # cluster 0 = users 1,2 like movie 10; cluster 1 = users 3,4,5 like movie 20; user 6 (c1) likes 10
            "user_id": [1, 2, 3, 4, 5, 6, 1, 3],
            "movie_id": [10, 10, 20, 20, 20, 10, 30, 30],
            "rating": [5, 4, 5, 4, 4, 5, 2, 2],
        }
    )
    clusters = {1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1}
    pure = ClusterPopularityModel(w=1.0).fit(train, clusters)
    assert pure.cluster_sizes == {0: 2, 1: 4}
    assert pure.recommend(1, k=3) == [10, 20, 30]           # c0: 10 -> 2/2, 20 -> 0, 30 -> 0 (tie by id)
    assert pure.recommend(3, k=3) == [20, 10, 30]           # c1: 20 -> 3/4, 10 -> 1/4
    assert pure.recommend(3, k=3, exclude_items={20}) == [10, 30]
    half = ClusterPopularityModel(w=0.5).fit(train, clusters)
    # c1: 10 -> .5*.25 + .5*3/6 = .375 ; 20 -> .5*.75 + .5*.5 = .625
    assert half.recommend(4, k=2) == [20, 10]


def test_cluster_aware_mf_with_global_and_early_stopping(ratings, clusters):
    train, val = ratings.iloc[:750], ratings.iloc[750:]
    gmf = MatrixFactorization(**PARAMS).fit(train)
    model = ClusterAwareMF.train_cluster_models(
        train, clusters, n_factors=4, n_epochs=30, lr=0.01, reg=0.02, random_state=0,
        global_mf=gmf, val_df=val, patience=2, max_epochs=30, min_ratings=50,
    )
    assert model.global_mf is gmf
    assert set(model.cluster_epochs_used) == set(model.cluster_mf_models)
    assert all(1 <= e <= 30 for e in model.cluster_epochs_used.values())
    legacy = ClusterAwareMF.train_cluster_models(train, clusters, n_factors=4, n_epochs=3, random_state=0)
    assert legacy.global_mf.n_factors == 4 and all(m.epochs_used == 3 for m in legacy.cluster_mf_models.values())


def test_load_cluster_configs(tmp_path):
    assert all(v is None for v in load_cluster_configs(None).values())
    path = tmp_path / "tuning.json"
    path.write_text(json.dumps({
        "global_mf": {"final": {"n_factors": 16, "reg": 0.005, "lr": 0.01, "epochs_used": 14}},
        "cluster_bias_mf": {"final": {"n_factors": 16, "reg": 0.005, "lr": 0.01, "lambda_c": 0.5, "epochs_used": 12}},
    }))
    cfg = load_cluster_configs(path)
    assert cfg["cluster_aware_mf"] is None and cfg["cluster_popularity"] is None
    assert (cfg["cluster_bias_mf"]["lambda_c"], cfg["cluster_bias_mf"]["n_epochs"]) == (0.5, 12)


def test_tune_cluster_never_references_test_split():
    source = (Path(__file__).resolve().parents[1] / "src" / "tune_cluster.py").read_text(encoding="utf-8")
    assert "test.parquet" not in source
