import numpy as np
import pandas as pd
import pytest
from src.clustering import (
    calculate_hopkins_statistic,
    compare_clustering_algorithms,
    compute_clustering_stability,
    compute_demographic_association,
    evaluate_cluster_range,
    fit_best_clustering,
    profile_clusters,
)


def test_hopkins_statistic():
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=[0, 0], scale=0.1, size=(50, 2))
    c2 = rng.normal(loc=[5, 5], scale=0.1, size=(50, 2))
    c3 = rng.normal(loc=[-5, 5], scale=0.1, size=(50, 2))
    X = np.vstack([c1, c2, c3])

    h_box = calculate_hopkins_statistic(X, sample_ratio=0.2, random_state=42, sample_space="box")
    assert 0.7 <= h_box <= 1.0


def test_evaluate_cluster_range_and_fit():
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=[0, 0], scale=0.2, size=(30, 2))
    c2 = rng.normal(loc=[5, 5], scale=0.2, size=(30, 2))
    X = np.vstack([c1, c2])

    df_eval = evaluate_cluster_range(X, k_range=range(2, 4), algorithm="kmeans", random_state=42)
    assert len(df_eval) == 2
    assert "silhouette" in df_eval.columns

    model, labels = fit_best_clustering(X, k=2, algorithm="kmeans", random_state=42)
    assert len(labels) == 60
    assert len(np.unique(labels)) == 2


def test_compare_algorithms_and_stability():
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=[0, 0], scale=0.2, size=(25, 2))
    c2 = rng.normal(loc=[5, 5], scale=0.2, size=(25, 2))
    X = np.vstack([c1, c2])

    df_comp = compare_clustering_algorithms(
        X, k_values=(2, 3), algorithms=("kmeans", "agglomerative"), random_state=42
    )
    assert len(df_comp) == 4
    assert set(df_comp["algorithm"].unique()) == {"kmeans", "agglomerative"}

    stability = compute_clustering_stability(X, k=2, n_runs=5, algorithm="kmeans", base_seed=42)
    assert "mean_ari" in stability
    assert 0.0 <= stability["mean_ari"] <= 1.0


def test_profile_clusters_and_demographics():
    df_genres = pd.DataFrame(
        {
            "Action": [0.8, 0.9, 0.1, 0.0],
            "Comedy": [0.2, 0.1, 0.9, 1.0],
        },
        index=[1, 2, 3, 4],
    )
    labels = np.array([0, 0, 1, 1])
    profiles = profile_clusters(df_genres, labels, top_n_genres=2)
    assert len(profiles) == 2
    assert profiles.loc[0, "user_count"] == 2

    gender_series = pd.Series(["M", "M", "F", "F"], index=[1, 2, 3, 4])
    assoc_gender = compute_demographic_association(pd.Series(labels, index=[1, 2, 3, 4]), gender_series)
    assert "chi2_stat" in assoc_gender
    assert "p_value" in assoc_gender

    occ_series = pd.Series(["programmer", "programmer", "writer", "writer"], index=[1, 2, 3, 4])
    assoc_occ = compute_demographic_association(pd.Series(labels, index=[1, 2, 3, 4]), occ_series)
    assert "chi2_stat" in assoc_occ
    assert "p_value" in assoc_occ
