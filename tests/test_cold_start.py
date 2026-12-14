import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main
from src import cold_start as cs
from src.recsys import compute_precision_recall_ndcg_at_k

GENRES = ["Action", "Comedy", "Drama", "Horror"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    movies = pd.DataFrame({
        "movie_id": np.arange(1, 61),
        "title": [f"M{i}" for i in range(1, 61)],
        "genres": ["|".join(rng.choice(GENRES, size=rng.integers(1, 3), replace=False)) for _ in range(60)],
    })
    rows = []
    for user in range(1, 81):
        taste = GENRES[user % 4]
        for movie in rng.choice(movies["movie_id"], size=30, replace=False):
            likes = taste in movies.loc[movies.movie_id == movie, "genres"].iloc[0]
            rating = float(rng.choice([4, 5]) if likes or rng.random() < 0.3 else rng.choice([1, 2, 3]))
            rows.append((user, int(movie), rating))
    ratings = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])
    order = rng.permutation(len(ratings))
    train = ratings.iloc[order[: int(0.7 * len(order))]]
    val = ratings.iloc[order[int(0.7 * len(order)): int(0.8 * len(order))]]
    test = ratings.iloc[order[int(0.8 * len(order)):]]
    cold_tune, cold_report, n_candidates = cs.select_cold_users(train, test)
    cold = set(cold_tune) | set(cold_report)
    warm = cs.warm_train_of(train, cold)
    ctx = cs.WarmContext(warm, movies, seed=0, k=3)
    train_likes = cs.liked_sets(train[train.user_id.isin(cold)])
    all_likes = cs.liked_sets(pd.concat([train, val, test])[lambda d: d.user_id.isin(cold)])
    return dict(movies=movies, train=train, test=test, cold_tune=cold_tune, cold_report=cold_report,
                n_candidates=n_candidates, ctx=ctx, train_likes=train_likes, all_likes=all_likes)


def test_cold_split_sizes_and_criteria(data):
    tune, report = data["cold_tune"], data["cold_report"]
    assert not set(tune) & set(report)
    assert len(tune) + len(report) == round(cs.COLD_FRACTION * data["n_candidates"]) and abs(len(tune) - len(report)) <= 1
    train_likes = data["train"].query("rating >= 4").groupby("user_id").size()
    test_likers = set(data["test"].query("rating >= 4").user_id)
    assert all(train_likes.get(u, 0) >= 10 and u in test_likers for u in tune + report)


def test_cold_users_absent_from_fitted_data(data):
    ctx, cold = data["ctx"], set(data["cold_tune"]) | set(data["cold_report"])
    assert not ctx.warm_users & cold
    assert not set(ctx.user_clusters.index) & cold
    assert not set(ctx.clusterpop.user_clusters) & cold
    warm = data["train"][~data["train"].user_id.isin(cold)]
    expected = warm.query("rating >= 4").groupby("movie_id").user_id.nunique()
    for movie, count in ctx.mostpop.popularity.items():
        assert count == expected.get(movie, 0)


def test_seed_movies_not_recommended_and_not_in_truth(data):
    ctx = data["ctx"]
    for n in cs.N_SEEDS_GRID:
        inputs = cs.ColdInputs(ctx, data["cold_report"], n, 1, data["train_likes"], data["all_likes"])
        for seeds, truth, user in zip(inputs.seeds, inputs.truths, inputs.users):
            assert len(seeds) == n and set(seeds) <= data["train_likes"][user]
            assert not set(seeds) & truth
        for method in cs.METHODS:
            recs = cs.recommend(ctx, inputs, method, alpha=0.5, beta=0.5)
            assert recs.shape == (len(inputs.users), cs.K)
            for row, seeds in zip(recs, inputs.seeds):
                assert not set(row.tolist()) & set(seeds)


def test_cluster_assignment_matches_endpoint(data, monkeypatch):
    ctx = data["ctx"]

    class DummyMF:
        def recommend(self, user_id, k=10, exclude_items=None):
            return []

    dummy = DummyMF()
    dummy.cluster_mf_models, dummy.global_mf = {}, dummy
    for key, value in (("movies_dict", ctx.movies_dict), ("all_genres", ctx.all_genres),
                       ("cluster_model", ctx.cluster_model), ("cluster_mf", dummy)):
        monkeypatch.setitem(api.main.artifacts, key, value)
    client = TestClient(api.main.app)
    examples = [[1, 2, 3], [10, 20, 30, 40, 50], [5], [7, 7, 8], [4], list(range(1, 11))]
    examples += [cs.sample_seed_movies(data["train_likes"][u], 3, 0, u) for u in data["cold_tune"][:5]]
    for favourites in examples:
        response = client.post("/recommend/cold-start", json={"favorite_movie_ids": favourites, "k": 5})
        assert response.status_code == 200
        assert response.json()["predicted_cluster"] == cs.assign_cluster(
            ctx.cluster_model, favourites, ctx.movies_dict, ctx.all_genres)
    assert client.post("/recommend/cold-start", json={"favorite_movie_ids": [999_999, 4], "k": 5}).status_code == 422
    inputs = cs.ColdInputs(ctx, data["cold_tune"], 5, 0, data["train_likes"], data["all_likes"])
    assert inputs.clusters.tolist() == [ctx.assign(s) for s in inputs.seeds]


def test_alpha_zero_profile_equals_most_popular(data):
    ctx = data["ctx"]
    inputs = cs.ColdInputs(ctx, data["cold_tune"], 3, 2, data["train_likes"], data["all_likes"])
    mostpop = cs.recommend(ctx, inputs, "most_popular")
    for method in cs.PROFILE_METHODS:
        np.testing.assert_array_equal(cs.recommend(ctx, inputs, method, alpha=0.0, beta=0.5), mostpop)
    expected = [ctx.mostpop.recommend(-1, k=cs.K, exclude_items=set(s)) for s in inputs.seeds]
    assert mostpop.tolist() == expected


def test_per_user_metrics_match_recsys_definition(data):
    ctx = data["ctx"]
    inputs = cs.ColdInputs(ctx, data["cold_tune"], 3, 0, data["train_likes"], data["all_likes"])
    recs = cs.recommend(ctx, inputs, "personal_profile", alpha=0.5)
    ours = cs.per_user_metrics(recs, inputs.truths)
    ref = compute_precision_recall_ndcg_at_k(
        {u: r.tolist() for u, r in zip(inputs.users, recs)}, dict(zip(inputs.users, inputs.truths)), k=cs.K)
    assert ours["P@10"].mean() == pytest.approx(ref["precision@10"])
    assert ours["R@10"].mean() == pytest.approx(ref["recall@10"])
    assert ours["NDCG@10"].mean() == pytest.approx(ref["ndcg@10"])


def test_tuning_ignores_cold_report(data, monkeypatch):
    monkeypatch.setattr(cs, "N_SEEDS_GRID", (3,))
    contexts = {0: data["ctx"]}
    base = cs.tune(contexts, data["cold_tune"], data["train_likes"], data["all_likes"])
    report = set(data["cold_report"])
    # Corrupt / drop everything about cold_report users: tuning must not change.
    train_likes = {u: v for u, v in data["train_likes"].items() if u not in report}
    all_likes = {u: ({-1} if u in report else v) for u, v in data["all_likes"].items()}
    again = cs.tune(contexts, data["cold_tune"], train_likes, all_likes)
    pd.testing.assert_frame_equal(base, again)
    assert set(base["split"]) == {"cold_tune"} and set(base["n_users"]) == {len(data["cold_tune"])}
    chosen = cs.select_params(base)
    for (method, n), params in chosen.items():
        block = base[(base.method == method) & (base.n == n)]
        assert params["tune_NDCG@10"] == pytest.approx(block["NDCG@10_mean"].max())
