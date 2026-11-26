"""Tests for the RQ1 / latent-space helpers added by TV3 (src/clustering.py, src/latent_clusters.py)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.clustering import (
    compute_demographic_association,
    compute_subsample_stability,
    cramers_v_effect_size,
    fit_best_clustering,
    hopkins_with_control,
    make_shuffled_control,
)
from src.latent_clusters import (
    MostPopFallback,
    holm_adjust,
    load_configs,
    paired_comparison,
    per_user_ranking_metrics,
)
from src.recsys import compute_precision_recall_ndcg_at_k


def _blobs(n_per: int = 60, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
    return np.vstack([c + rng.normal(0, 0.3, size=(n_per, 2)) for c in centers])


def test_cramers_v_perfect_and_independent():
    labels = pd.Series([0, 0, 1, 1] * 100)
    perfect = compute_demographic_association(labels, pd.Series(["a", "a", "b", "b"] * 100))
    # 2x2 table: V must use the uncorrected chi-square (no Yates correction) -> exactly 1
    assert perfect["cramers_v"] == pytest.approx(1.0, abs=1e-9)
    assert perfect["cramers_v_corrected"] == pytest.approx(1.0, abs=0.01)
    assert perfect["effect_size"] == "large"

    rng = np.random.default_rng(1)
    independent = compute_demographic_association(
        pd.Series(rng.integers(0, 3, 5000)), pd.Series(rng.integers(0, 4, 5000))
    )
    assert independent["cramers_v"] < 0.05
    assert independent["cramers_v_corrected"] <= independent["cramers_v"]


def test_permutation_pvalue_separates_dependent_from_independent():
    rng = np.random.default_rng(2)
    clusters = pd.Series(rng.integers(0, 3, 600))
    dependent = clusters.map({0: "x", 1: "y", 2: "z"})
    noisy = dependent.where(rng.random(600) > 0.3, "x")
    dep = compute_demographic_association(clusters, noisy, n_permutations=200, random_state=0)
    assert dep["p_value_permutation"] == pytest.approx(1 / 201)

    indep = compute_demographic_association(
        clusters, pd.Series(rng.integers(0, 3, 600)), n_permutations=200, random_state=0
    )
    assert indep["p_value_permutation"] > 0.05
    assert "p_value_permutation" not in compute_demographic_association(clusters, noisy)


def test_cramers_v_effect_size_thresholds_scale_with_df():
    assert [cramers_v_effect_size(v, 1) for v in (0.05, 0.1, 0.3, 0.5)] == ["negligible", "small", "medium", "large"]
    assert [cramers_v_effect_size(v, 4) for v in (0.04, 0.05, 0.15, 0.25)] == ["negligible", "small", "medium", "large"]
    assert cramers_v_effect_size(0.5, 0) == "undefined"


def test_shuffled_control_keeps_columns_and_simplex():
    X = np.random.default_rng(3).dirichlet(np.ones(6), size=200)
    raw = make_shuffled_control(X, random_state=1, renormalize=False)
    for j in range(X.shape[1]):
        np.testing.assert_allclose(np.sort(raw[:, j]), np.sort(X[:, j]))
    np.testing.assert_allclose(make_shuffled_control(X, random_state=1).sum(axis=1), 1.0)


def test_hopkins_with_control_shape_and_range():
    X = np.random.default_rng(4).dirichlet(np.ones(5), size=300)
    runs = hopkins_with_control(X, n_repeats=2, sample_ratio=0.1, base_seed=0)
    assert len(runs) == 2 * 2 * 2  # repeats x (real, control) x (box, simplex)
    assert set(runs["data"]) == {"real", "shuffled_control"}
    assert runs["hopkins"].between(0, 1).all()


def test_subsample_stability_high_on_clear_clusters():
    X = _blobs()
    for algorithm in ("kmeans", "gmm", "agglomerative"):
        stats = compute_subsample_stability(X, k=3, algorithm=algorithm, n_runs=4, base_seed=0)
        assert stats["mean_ari"] > 0.95


def test_fit_best_clustering_default_n_init_unchanged():
    X = _blobs()
    _, default_labels = fit_best_clustering(X, k=3, random_state=0)
    _, explicit_labels = fit_best_clustering(X, k=3, random_state=0, n_init=10)
    np.testing.assert_array_equal(default_labels, explicit_labels)


def _toy_train() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3, 3, 4],
            "movie_id": [10, 20, 10, 30, 10, 20, 40],
            "rating": [5, 4, 4, 2, 5, 5, 3],
        }
    )


def test_mostpop_fallback_ranking_and_exclusion():
    model = MostPopFallback().fit(_toy_train())
    # likes (>= 4): movie 10 by 3 users, 20 by 2, 30 and 40 by none -> ties broken by movie_id
    assert model.ranked_items == [10, 20, 30, 40]
    assert model.recommend(1, k=2, exclude_items={10}) == [20, 30]
    assert model.predict_one(1, 20) == pytest.approx(4.5)
    assert model.predict_one(1, 999) == pytest.approx(_toy_train()["rating"].mean())


def test_per_user_metrics_match_shared_formula():
    class FixedRecommender:
        def __init__(self, recs):
            self.recs = recs

        def recommend(self, user_id, k=10, exclude_items=None):
            return [m for m in self.recs[user_id] if m not in (exclude_items or set())][:k]

    recs = {1: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14], 2: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}
    truth = {1: {6, 99}, 2: {1, 2, 3}}
    per_user = per_user_ranking_metrics(FixedRecommender(recs), truth, exclusions={2: {2}}, k=10)
    shared_recs = {u: FixedRecommender(recs).recommend(u, 10, {2} if u == 2 else set()) for u in recs}
    expected = compute_precision_recall_ndcg_at_k(shared_recs, truth, k=10)
    assert per_user["P@10"].mean() == pytest.approx(expected["precision@10"])
    assert per_user["R@10"].mean() == pytest.approx(expected["recall@10"])
    assert per_user["NDCG@10"].mean() == pytest.approx(expected["ndcg@10"])


def test_paired_comparison_and_holm():
    users = pd.Index(range(50), name="user_id")
    same = paired_comparison(pd.Series(0.1, index=users), pd.Series(0.1, index=users))
    assert same["p_value"] == 1.0 and same["frac_tied"] == 1.0

    better = paired_comparison(pd.Series(np.linspace(0.2, 0.6, 50), index=users), pd.Series(0.1, index=users))
    assert better["mean_diff"] > 0 and better["frac_better"] == 1.0 and better["p_value"] < 0.001
    low, high = better["ci95_mean_diff"]
    assert low <= better["mean_diff"] <= high

    adjusted = holm_adjust([0.01, 0.04, 0.03, np.nan])
    np.testing.assert_allclose(adjusted[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adjusted[3])


def test_load_configs_falls_back_to_train_defaults(tmp_path: Path):
    cfg = load_configs(tmp_path / "missing.json")
    assert cfg["global_mf"] == {"n_factors": 20, "n_epochs": 12, "lr": 0.005, "reg": 0.02}
    assert cfg["cluster_early_stopping"] is False and cfg["w"] is None

    tuning = tmp_path / "tuning.json"
    tuning.write_text(
        '{"global_mf": {"final": {"n_factors": 16, "epochs_used": 14, "lr": 0.01, "reg": 0.005}},'
        ' "cluster_popularity": {"final": {"w": 0.75}}}',
        encoding="utf-8",
    )
    cfg = load_configs(tuning)
    assert cfg["global_mf"] == {"n_factors": 16, "n_epochs": 14, "lr": 0.01, "reg": 0.005}
    assert cfg["cluster_mf"]["n_epochs"] == 60 and cfg["cluster_early_stopping"] is True
    assert cfg["w"] == 0.75
