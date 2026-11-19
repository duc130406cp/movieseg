from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors


def calculate_hopkins_statistic(
    X: np.ndarray,
    sample_ratio: float = 0.1,
    random_state: int = 42,
    sample_space: str = "box",
) -> float:
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X.shape
    m = max(10, int(sample_ratio * n_samples))

    if sample_space == "simplex":
        uniform_points = rng.dirichlet(np.ones(n_features), size=m)
    else:
        min_bounds = np.min(X, axis=0)
        max_bounds = np.max(X, axis=0)
        uniform_points = rng.uniform(min_bounds, max_bounds, size=(m, n_features))

    sample_indices = rng.choice(n_samples, size=m, replace=False)
    sample_points = X[sample_indices]

    nbrs = NearestNeighbors(n_neighbors=2, algorithm="auto").fit(X)

    u_distances, _ = nbrs.kneighbors(uniform_points, n_neighbors=1)
    u_sum = float(np.sum(u_distances))

    w_distances, _ = nbrs.kneighbors(sample_points, n_neighbors=2)
    w_sum = float(np.sum(w_distances[:, 1]))

    if u_sum + w_sum == 0.0:
        return 0.5
    return float(u_sum / (u_sum + w_sum))


def evaluate_cluster_range(
    X: np.ndarray,
    k_range: range = range(2, 9),
    algorithm: str = "kmeans",
    random_state: int = 42,
) -> pd.DataFrame:
    records = []

    for k in k_range:
        if algorithm == "kmeans":
            model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            labels = model.fit_predict(X)
            inertia = model.inertia_
        elif algorithm == "gmm":
            model = GaussianMixture(n_components=k, random_state=random_state)
            labels = model.fit_predict(X)
            inertia = np.nan
        elif algorithm == "agglomerative":
            model = AgglomerativeClustering(n_clusters=k)
            labels = model.fit_predict(X)
            inertia = np.nan
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

        sil = silhouette_score(X, labels)
        db = davies_bouldin_score(X, labels)
        ch = calinski_harabasz_score(X, labels)

        records.append(
            {
                "k": k,
                "algorithm": algorithm,
                "silhouette": float(sil),
                "davies_bouldin": float(db),
                "calinski_harabasz": float(ch),
                "inertia": float(inertia) if not np.isnan(inertia) else np.nan,
            }
        )

    return pd.DataFrame(records)


def compare_clustering_algorithms(
    X: np.ndarray,
    k_values: Iterable[int] = (2, 3, 4, 5, 6),
    algorithms: Iterable[str] = ("kmeans", "gmm", "agglomerative"),
    random_state: int = 42,
) -> pd.DataFrame:
    dfs = []
    for algo in algorithms:
        df_algo = evaluate_cluster_range(
            X,
            k_range=range(min(k_values), max(k_values) + 1),
            algorithm=algo,
            random_state=random_state,
        )
        df_filtered = df_algo[df_algo["k"].isin(k_values)]
        dfs.append(df_filtered)
    return pd.concat(dfs, ignore_index=True)


def compute_clustering_stability(
    X: np.ndarray,
    k: int = 5,
    n_runs: int = 10,
    algorithm: str = "kmeans",
    base_seed: int = 42,
) -> Dict[str, float]:
    labels_list = []
    for i in range(n_runs):
        seed = base_seed + i
        _, labels = fit_best_clustering(
            X, k=k, algorithm=algorithm, random_state=seed
        )
        labels_list.append(labels)

    pairwise_aris = []
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            score = adjusted_rand_score(labels_list[i], labels_list[j])
            pairwise_aris.append(float(score))

    return {
        "mean_ari": float(np.mean(pairwise_aris)) if pairwise_aris else 1.0,
        "std_ari": float(np.std(pairwise_aris)) if pairwise_aris else 0.0,
        "min_ari": float(np.min(pairwise_aris)) if pairwise_aris else 1.0,
        "max_ari": float(np.max(pairwise_aris)) if pairwise_aris else 1.0,
    }


def fit_best_clustering(
    X: np.ndarray,
    k: int = 5,
    algorithm: str = "kmeans",
    random_state: int = 42,
) -> Tuple[Any, np.ndarray]:
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    elif algorithm == "gmm":
        model = GaussianMixture(n_components=k, random_state=random_state)
    elif algorithm == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    labels = model.fit_predict(X)
    return model, labels


def profile_clusters(
    genre_matrix: pd.DataFrame,
    labels: np.ndarray,
    top_n_genres: int = 5,
) -> pd.DataFrame:
    df = genre_matrix.copy()
    df["cluster"] = labels

    cluster_means = df.groupby("cluster").mean()
    records = []

    for cluster_id, row in cluster_means.iterrows():
        top_genres = row.sort_values(ascending=False).head(top_n_genres)
        top_str = ", ".join([f"{g} ({val:.1%})" for g, val in top_genres.items()])
        records.append(
            {
                "cluster": int(cluster_id),
                "user_count": int((labels == cluster_id).sum()),
                "top_genres": top_str,
            }
        )

    summary_df = pd.DataFrame(records)
    return summary_df


def compute_demographic_association(
    labels_series: pd.Series,
    demographic_series: pd.Series,
) -> Dict[str, float]:
    valid_mask = labels_series.notna() & demographic_series.notna()
    contingency_table = pd.crosstab(
        labels_series[valid_mask], demographic_series[valid_mask]
    )
    chi2, p, dof, _ = chi2_contingency(contingency_table)
    return {
        "chi2_stat": float(chi2),
        "p_value": float(p),
        "dof": int(dof),
    }
