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


def make_shuffled_control(
    X: np.ndarray,
    random_state: int = 42,
    renormalize: bool = True,
) -> np.ndarray:
    # Shuffle each column independently: keeps every genre's distribution but breaks
    # the joint structure within a user. Re-normalising rows (L1) keeps the control on
    # the simplex like the real L1-normalised genre profiles, so the comparison is fair.
    rng = np.random.default_rng(random_state)
    control = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    if renormalize:
        row_sums = control.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        control = control / row_sums
    return control


def hopkins_with_control(
    X: np.ndarray,
    n_repeats: int = 5,
    sample_ratio: float = 0.1,
    base_seed: int = 0,
    sample_spaces: Sequence[str] = ("box", "simplex"),
) -> pd.DataFrame:
    records = []
    for i in range(n_repeats):
        seed = base_seed + i
        control = make_shuffled_control(X, random_state=1000 + seed)
        for data_name, data in (("real", X), ("shuffled_control", control)):
            for space in sample_spaces:
                records.append(
                    {
                        "data": data_name,
                        "sample_space": space,
                        "seed": seed,
                        "hopkins": calculate_hopkins_statistic(
                            data, sample_ratio=sample_ratio, random_state=seed, sample_space=space
                        ),
                    }
                )
    return pd.DataFrame(records)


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
    n_init: int = 10,
) -> Dict[str, float]:
    labels_list = []
    for i in range(n_runs):
        seed = base_seed + i
        _, labels = fit_best_clustering(
            X, k=k, algorithm=algorithm, random_state=seed, n_init=n_init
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


def compute_subsample_stability(
    X: np.ndarray,
    k: int = 5,
    algorithm: str = "kmeans",
    n_runs: int = 10,
    sample_frac: float = 0.8,
    base_seed: int = 42,
    n_init: int = 10,
) -> Dict[str, float]:
    # Fit on random subsamples and compare labels on the users two subsamples share.
    # Unlike seed-only stability this also works for deterministic algorithms (Ward).
    n = X.shape[0]
    size = int(round(sample_frac * n))
    runs = []
    for i in range(n_runs):
        rng = np.random.default_rng(base_seed + i)
        idx = np.sort(rng.choice(n, size=size, replace=False))
        _, labels = fit_best_clustering(X[idx], k=k, algorithm=algorithm, random_state=base_seed + i, n_init=n_init)
        full = np.full(n, -1)
        full[idx] = labels
        runs.append(full)

    pairwise_aris = []
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            shared = (runs[i] >= 0) & (runs[j] >= 0)
            pairwise_aris.append(float(adjusted_rand_score(runs[i][shared], runs[j][shared])))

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
    n_init: int = 10,  # K-means restarts; only used by "kmeans"
) -> Tuple[Any, np.ndarray]:
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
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
    n_permutations: int = 0,
    random_state: int = 42,
) -> Dict[str, Any]:
    valid_mask = labels_series.notna() & demographic_series.notna()
    contingency_table = pd.crosstab(
        labels_series[valid_mask], demographic_series[valid_mask]
    )
    chi2, p, dof, expected = chi2_contingency(contingency_table)
    # Cramér's V and the permutation test use the uncorrected statistic (Yates' continuity
    # correction, applied by default to 2x2 tables, is only for the asymptotic p-value).
    chi2_raw = float(chi2_contingency(contingency_table, correction=False)[0])
    n = int(contingency_table.values.sum())
    n_rows, n_cols = contingency_table.shape
    df_star = min(n_rows, n_cols) - 1
    cramers_v = float(np.sqrt(chi2_raw / (n * df_star))) if n > 0 and df_star > 0 else 0.0

    # Bias-corrected Cramér's V (Bergsma 2013): plain V is biased upwards for large tables
    # with small expected counts (e.g. 21 occupations x 5 clusters).
    cramers_v_corrected = 0.0
    if n > 1:
        phi2_corr = max(0.0, chi2_raw / n - (n_rows - 1) * (n_cols - 1) / (n - 1))
        rows_corr = n_rows - (n_rows - 1) ** 2 / (n - 1)
        cols_corr = n_cols - (n_cols - 1) ** 2 / (n - 1)
        denom = min(rows_corr - 1, cols_corr - 1)
        cramers_v_corrected = float(np.sqrt(phi2_corr / denom)) if denom > 0 else 0.0

    result: Dict[str, Any] = {
        "chi2_stat": float(chi2),
        "p_value": float(p),
        "dof": int(dof),
        "n": n,
        "cramers_v": cramers_v,
        "cramers_v_corrected": cramers_v_corrected,
        "cramers_v_df": int(df_star),
        "effect_size": cramers_v_effect_size(cramers_v_corrected, df_star),
        "min_expected": float(expected.min()),
        "share_expected_lt5": float((expected < 5).mean()),
    }
    if n_permutations > 0:
        # Monte Carlo permutation p-value: valid without the "expected counts >= 5" condition.
        row_codes = pd.factorize(labels_series[valid_mask])[0].astype(np.int64)
        col_codes = pd.factorize(demographic_series[valid_mask])[0].astype(np.int64)
        result["p_value_permutation"] = permutation_chi2_pvalue(
            row_codes, col_codes, chi2_raw, n_permutations, random_state
        )
        result["n_permutations"] = int(n_permutations)
    return result


def permutation_chi2_pvalue(
    row_codes: np.ndarray,
    col_codes: np.ndarray,
    observed_chi2: float,
    n_permutations: int = 2000,
    random_state: int = 42,
) -> float:
    # Shuffling one variable keeps both margins, so the expected table stays fixed.
    rng = np.random.default_rng(random_state)
    n_rows, n_cols = row_codes.max() + 1, col_codes.max() + 1
    n = len(row_codes)
    expected = np.outer(np.bincount(row_codes, minlength=n_rows), np.bincount(col_codes, minlength=n_cols)) / n
    expected = expected.ravel()
    exceed = 0
    for _ in range(n_permutations):
        observed = np.bincount(rng.permutation(row_codes) * n_cols + col_codes, minlength=n_rows * n_cols)
        if np.sum((observed - expected) ** 2 / expected) >= observed_chi2 - 1e-9:
            exceed += 1
    return float((exceed + 1) / (n_permutations + 1))


def cramers_v_effect_size(cramers_v: float, df_star: int) -> str:
    # Cohen (1988) thresholds for Cramér's V scale with df* = min(rows, cols) - 1:
    # small = 0.1 / sqrt(df*), medium = 0.3 / sqrt(df*), large = 0.5 / sqrt(df*).
    if df_star <= 0:
        return "undefined"
    scale = np.sqrt(df_star)
    if cramers_v >= 0.5 / scale:
        return "large"
    if cramers_v >= 0.3 / scale:
        return "medium"
    if cramers_v >= 0.1 / scale:
        return "small"
    return "negligible"
