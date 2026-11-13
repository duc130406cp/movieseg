import numpy as np
import pandas as pd
import pytest
from src.clustering import (
    calculate_hopkins_statistic,
    compute_demographic_association,
    evaluate_cluster_range,
    fit_best_clustering,
    profile_clusters,
)


def test_hopkins_statistic():
    rng = np.random.default_rng(42)
    # Generate 3 distinct clusters
    c1 = rng.normal(loc=[0, 0], scale=0.1, size=(50, 2))
    c2 = rng.normal(loc=[5, 5], scale=0.1, size=(50, 2))
    c3 = rng.normal(loc=[-5, 5], scale=0.1, size=(50, 2))
    X = np.vstack([c1, c2, c3])

    h = calculate_hopkins_statistic(X, sample_ratio=0.2, random_state=42)
    assert 0.7 <= h <= 1.0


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
    assoc = compute_demographic_association(pd.Series(labels, index=[1, 2, 3, 4]), gender_series)
    assert "chi2_stat" in assoc
    assert "p_value" in assoc
