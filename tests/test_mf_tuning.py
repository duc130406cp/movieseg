from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import mf as mf_module
from src.mf import MatrixFactorization


@pytest.fixture
def small_ratings():
    rng = np.random.default_rng(7)
    n = 600
    return pd.DataFrame(
        {
            "user_id": rng.integers(1, 41, size=n),
            "movie_id": rng.integers(100, 160, size=n),
            "rating": rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n),
        }
    )


@pytest.fixture
def small_split(small_ratings):
    return small_ratings.iloc[:500].reset_index(drop=True), small_ratings.iloc[500:].reset_index(drop=True)


def _legacy_fit(train_df, n_factors, n_epochs, lr, reg, random_state):
    """Verbatim copy of the pre-numba MatrixFactorization.fit training loop (reference)."""
    rng = np.random.default_rng(random_state)
    users = sorted(train_df["user_id"].unique())
    items = sorted(train_df["movie_id"].unique())
    u2i = {u: k for k, u in enumerate(users)}
    m2i = {m: k for k, m in enumerate(items)}
    mu = float(train_df["rating"].mean())
    bu = np.zeros(len(users), dtype=np.float32)
    bi = np.zeros(len(items), dtype=np.float32)
    P = rng.normal(0, 0.1, (len(users), n_factors)).astype(np.float32)
    Q = rng.normal(0, 0.1, (len(items), n_factors)).astype(np.float32)
    uu = np.array([u2i[u] for u in train_df["user_id"]], dtype=np.int32)
    ii = np.array([m2i[i] for i in train_df["movie_id"]], dtype=np.int32)
    rr = np.array(train_df["rating"], dtype=np.float32)
    indices = np.arange(len(rr))
    for _ in range(n_epochs):
        rng.shuffle(indices)
        for idx in indices:
            u, i, r = uu[idx], ii[idx], rr[idx]
            err = r - (mu + bu[u] + bi[i] + float(np.dot(P[u], Q[i])))
            bu[u] += lr * (err - reg * bu[u])
            bi[i] += lr * (err - reg * bi[i])
            p_old = P[u].copy()
            P[u] += lr * (err * Q[i] - reg * P[u])
            Q[i] += lr * (err * p_old - reg * Q[i])
    return bu, bi, P, Q


PARAMS = dict(n_factors=6, n_epochs=4, lr=0.01, reg=0.05, random_state=3)


def test_python_fallback_matches_legacy_exactly(small_ratings):
    model = MatrixFactorization(**PARAMS, use_numba=False).fit(small_ratings)
    bu, bi, P, Q = _legacy_fit(small_ratings, **PARAMS)
    np.testing.assert_array_equal(model.user_bias, bu)
    np.testing.assert_array_equal(model.item_bias, bi)
    np.testing.assert_array_equal(model.P, P)
    np.testing.assert_array_equal(model.Q, Q)


@pytest.mark.skipif(not mf_module.NUMBA_AVAILABLE, reason="numba not installed")
def test_numba_kernel_matches_python(small_ratings):
    py = MatrixFactorization(**PARAMS, use_numba=False).fit(small_ratings)
    nb = MatrixFactorization(**PARAMS, use_numba=True).fit(small_ratings)
    for a, b in ((py.user_bias, nb.user_bias), (py.item_bias, nb.item_bias), (py.P, nb.P), (py.Q, nb.Q)):
        np.testing.assert_allclose(a, b, atol=1e-5)
    np.testing.assert_allclose(py.predict(small_ratings), nb.predict(small_ratings), atol=1e-4)


def test_val_df_none_keeps_old_behaviour(small_ratings):
    default = MatrixFactorization(**PARAMS).fit(small_ratings)
    explicit = MatrixFactorization(**PARAMS).fit(small_ratings, val_df=None, patience=1, max_epochs=99)
    assert default.epochs_used == explicit.epochs_used == PARAMS["n_epochs"]
    np.testing.assert_array_equal(default.P, explicit.P)
    np.testing.assert_array_equal(default.Q, explicit.Q)
    np.testing.assert_array_equal(default.user_bias, explicit.user_bias)


def test_early_stopping_restores_best_epoch(small_split):
    train, val = small_split
    params = dict(PARAMS, n_epochs=40)
    es = MatrixFactorization(**params).fit(train, val_df=val, patience=2, max_epochs=40)
    val_hist = [h["val_rmse"] for h in es.history]
    assert 1 <= es.epochs_used <= len(val_hist)
    assert val_hist[es.epochs_used - 1] == pytest.approx(min(val_hist))
    # Retraining for exactly epochs_used epochs without val reproduces the restored weights.
    retrained = MatrixFactorization(**dict(params, n_epochs=es.epochs_used)).fit(train)
    np.testing.assert_array_equal(es.P, retrained.P)
    np.testing.assert_array_equal(es.item_bias, retrained.item_bias)


def test_export_shapes_and_reload(small_ratings, tmp_path):
    model = MatrixFactorization(**PARAMS).fit(small_ratings)
    out = model.save_arrays(tmp_path / "global_mf", extra_config={"note": "test"})
    P, Q = np.load(out / "P.npy"), np.load(out / "Q.npy")
    user_ids, movie_ids = np.load(out / "user_ids.npy"), np.load(out / "movie_ids.npy")
    assert P.shape == (len(user_ids), PARAMS["n_factors"])
    assert Q.shape == (len(movie_ids), PARAMS["n_factors"])
    assert np.load(out / "bu.npy").shape == (len(user_ids),)
    assert np.load(out / "bi.npy").shape == (len(movie_ids),)
    for name in ("mu.json", "config.json"):
        assert (out / name).exists()

    loaded = MatrixFactorization.load_arrays(out)
    for u, m in zip(small_ratings["user_id"].head(50), small_ratings["movie_id"].head(50)):
        assert loaded.predict_one(int(u), int(m)) == model.predict_one(u, m)
    assert loaded.predict_one(10_000, 99_999) == model.predict_one(10_000, 99_999)
    assert loaded.recommend(int(small_ratings["user_id"].iloc[0]), k=5) == model.recommend(
        small_ratings["user_id"].iloc[0], k=5
    )


def test_pending_configs_skips_already_run():
    from src.tune_mf import pending_configs

    grid = {"n_factors": [8, 16], "reg": [0.01, 0.02], "lr": [0.01]}
    done = pd.DataFrame({"n_factors": [16], "reg": [0.02], "lr": [0.01]})
    pending = pending_configs(grid, done)
    assert (16, 0.02, 0.01) not in pending
    assert len(pending) == 3


def test_divergence_detection_and_edges():
    from src.tune_mf import combined_grid, edge_of_grid, first_nonfinite_epoch

    assert first_nonfinite_epoch([{"epoch": 1, "train_rmse": 1.0, "val_rmse": 1.1}]) is None
    assert first_nonfinite_epoch(
        [{"epoch": 1, "train_rmse": 1.0, "val_rmse": 1.1}, {"epoch": 2, "train_rmse": float("nan"), "val_rmse": 1.0}]
    ) == 2
    grid = combined_grid([{"n_factors": [16, 32], "reg": [0.02, 0.05]}, {"n_factors": [8, 16], "reg": [0.005, 0.02]}])
    assert grid == {"n_factors": [8, 16, 32], "reg": [0.005, 0.02, 0.05]}
    flags = edge_of_grid({"n_factors": 8, "reg": 0.02, "epochs_used": 5}, grid)
    assert flags == ["n_factors=8 (min of grid)"]


def test_tune_mf_never_references_test_split():
    source = (Path(__file__).resolve().parents[1] / "src" / "tune_mf.py").read_text(encoding="utf-8")
    assert "test.parquet" not in source
