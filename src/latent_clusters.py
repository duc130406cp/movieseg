"""Cluster users in the MF latent space (p_u) and compare recommendations built on latent vs genre clusters.

For every seed the script fits ONE global MF and then, with identical settings, builds
  * cluster_aware_mf_genre  : one MF per genre cluster (K-means on the genre profile, as in src/train.py)
  * cluster_aware_mf_latent : one MF per latent cluster (K-means on p_u of that same global MF)
  * cluster_popularity_genre / cluster_popularity_latent (B2), only when TV1's ClusterPopularityModel
    is available and tuning.json contains a tuned w
plus the most_popular reference (deterministic). All MF variants share the same global MF as fallback
and every model is scored with the shared evaluate(), so "genre" and "latent" differ only in labels.

Significance follows the team convention (same method as TV1's src/significance.py, which is used
directly once it is on main): per-user P@10 / R@10 / NDCG@10 averaged over seeds, paired two-sided
Wilcoxon signed-rank test (zero_method="pratt"), mean difference with 95% bootstrap CI, share of users
better / worse / tied, rank-biserial correlation, Holm-adjusted p-values per comparison group.

Hyper-parameters come from TV1's tuning.json (--mf-config, default models/v2/tuning.json, written by
``python -m src.tune_mf``): global MF = global_mf.final trained for a fixed epochs_used; cluster models
= cluster_aware_mf.final when present (else the global n_factors/lr/reg) with per-cluster early stopping
on VAL. Without tuning.json the old fixed defaults of src/train.py are used. The held-out test split is
only used for scoring. Output keeps the {meta, models} format of metrics.json.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.clustering import fit_best_clustering
from src.mf import ClusterAwareMF, MatrixFactorization
from src.preprocessing import build_user_genre_matrix, load_raw_movielens_metadata
from src.recsys import evaluate
from src.train import MODEL_SEEDS, _build_metrics

# TV1's models / tests (tv1/mostpop-wilcoxon, tv1/cluster-signals); local equivalents until they are on main.
try:
    from src.recsys import MostPopModel
except ImportError:  # pragma: no cover - depends on which branch is checked out
    MostPopModel = None
try:
    from src.recsys import ClusterPopularityModel
except ImportError:  # pragma: no cover
    ClusterPopularityModel = None
try:
    from src.significance import holm_adjust as tv1_holm_adjust
    from src.significance import paired_comparison as tv1_paired_comparison
except ImportError:  # pragma: no cover
    tv1_holm_adjust = tv1_paired_comparison = None

DEFAULT_MF: Dict[str, Any] = {"n_factors": 20, "n_epochs": 12, "lr": 0.005, "reg": 0.02}  # src/train.py
ES_MAX_EPOCHS = 60
ES_PATIENCE = 3
MIN_CLUSTER_RATINGS = 100  # same threshold as ClusterAwareMF.train_cluster_models
K = 10
LIKE_THRESHOLD = 4.0
RANKING_METRICS = (f"P@{K}", f"R@{K}", f"NDCG@{K}")
REFERENCES = ("most_popular", "global_mf")
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42


class MostPopFallback:
    """MostPop as defined in the plan: rank items by the number of distinct users who rated them >= 4
    in train (ties by movie_id). Only used until TV1's MostPopModel is on main."""

    def __init__(self, like_threshold: float = LIKE_THRESHOLD):
        self.like_threshold = like_threshold
        self.ranked_items: List[int] = []
        self.item_mean: Dict[int, float] = {}
        self.mu = 0.0

    def fit(self, train_df: pd.DataFrame) -> "MostPopFallback":
        self.mu = float(train_df["rating"].mean())
        self.item_mean = train_df.groupby("movie_id")["rating"].mean().to_dict()
        items = sorted(int(m) for m in train_df["movie_id"].unique())
        likes = (
            train_df[train_df["rating"] >= self.like_threshold].groupby("movie_id")["user_id"].nunique()
            .reindex(items, fill_value=0)
        )
        self.ranked_items = sorted(items, key=lambda m: (-int(likes[m]), m))
        return self

    def predict_one(self, user_id: int, movie_id: int) -> float:  # item mean; RMSE for reference only
        return float(self.item_mean.get(movie_id, self.mu))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_one(u, m) for u, m in zip(df["user_id"], df["movie_id"])])

    def recommend(self, user_id: int, k: int = 10, exclude_items: Optional[Set[int]] = None) -> List[int]:
        exclude = exclude_items or set()
        recs: List[int] = []
        for movie_id in self.ranked_items:
            if movie_id not in exclude:
                recs.append(movie_id)
                if len(recs) == k:
                    break
        return recs


def load_configs(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not Path(path).exists():
        return {
            "global_mf": dict(DEFAULT_MF),
            "cluster_mf": dict(DEFAULT_MF),
            "cluster_early_stopping": False,
            "w": None,
            "source": "src/train.py defaults (tuning.json not found)",
        }
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    final = data["global_mf"]["final"]
    global_cfg = {
        "n_factors": int(final["n_factors"]),
        "n_epochs": int(final["epochs_used"]),
        "lr": float(final["lr"]),
        "reg": float(final["reg"]),
    }
    cluster_final = data.get("cluster_aware_mf", {}).get("final")
    source_cfg = cluster_final if cluster_final else global_cfg
    cluster_cfg = {
        "n_factors": int(source_cfg["n_factors"]),
        "lr": float(source_cfg["lr"]),
        "reg": float(source_cfg["reg"]),
        "n_epochs": ES_MAX_EPOCHS,
    }
    w = data.get("cluster_popularity", {}).get("final", {}).get("w")
    return {
        "global_mf": global_cfg,
        "cluster_mf": cluster_cfg,
        "cluster_early_stopping": True,
        "cluster_mf_from": "cluster_aware_mf.final" if cluster_final else "global_mf.final",
        "w": None if w is None else float(w),
        "source": Path(path).as_posix(),
    }


def fit_cluster_mf(
    train: pd.DataFrame,
    val: pd.DataFrame,
    user_clusters: pd.Series,
    global_mf: MatrixFactorization,
    cfg: Dict[str, Any],
    seed: int,
    early_stopping: bool,
) -> ClusterAwareMF:
    # Same procedure as ClusterAwareMF.train_cluster_models on tv1/cluster-signals: one shared
    # config, per-cluster early stopping on that cluster's VAL ratings, fitted global MF as fallback.
    models: Dict[int, MatrixFactorization] = {}
    for c_id in sorted(user_clusters.unique()):
        users = set(user_clusters[user_clusters == c_id].index)
        c_train = train[train["user_id"].isin(users)]
        if len(c_train) < MIN_CLUSTER_RATINGS:
            continue
        model = MatrixFactorization(random_state=seed, **cfg)
        c_val = val[val["user_id"].isin(users)] if early_stopping else None
        if c_val is not None and len(c_val):
            model.fit(c_train, val_df=c_val, patience=ES_PATIENCE, max_epochs=ES_MAX_EPOCHS)
        else:
            model.fit(c_train)
        models[c_id] = model
    return ClusterAwareMF(global_mf=global_mf, cluster_mf_models=models, user_to_cluster=user_clusters.to_dict())


def per_user_ranking_metrics(
    model: Any,
    truth: Mapping[int, Set[int]],
    exclusions: Mapping[int, Set[int]],
    k: int = K,
) -> pd.DataFrame:
    """Per-user P@k, R@k, NDCG@k with exactly the formulas of compute_precision_recall_ndcg_at_k."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    rows = []
    for user_id, liked in truth.items():
        recs = model.recommend(user_id, k=k, exclude_items=exclusions.get(user_id, set()))[:k]
        hits = np.array([1.0 if item in liked else 0.0 for item in recs])
        n_hits = float(hits.sum())
        dcg = float((hits * discounts[: len(hits)]).sum())
        idcg = float(discounts[: min(k, len(liked))].sum())
        rows.append((user_id, n_hits / k, n_hits / len(liked), dcg / idcg if idcg > 0 else 0.0))
    return pd.DataFrame(rows, columns=["user_id", *RANKING_METRICS]).set_index("user_id")


def _rank_biserial(diff: np.ndarray) -> float:
    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero))
    positive, negative = ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum()
    return float((positive - negative) / (positive + negative))


def paired_comparison(model_values: pd.Series, reference_values: pd.Series) -> Dict[str, Any]:
    if tv1_paired_comparison is not None:
        return tv1_paired_comparison(model_values, reference_values)
    paired = pd.concat({"model": model_values, "reference": reference_values}, axis=1, join="inner").dropna()
    diff = (paired["model"] - paired["reference"]).to_numpy(dtype=float)
    n = len(diff)
    if n == 0:
        return {"n_users": 0, "note": "no paired users"}
    if np.all(diff == 0):
        statistic, p_value = None, 1.0
    else:
        test = wilcoxon(diff, zero_method="pratt", alternative="two-sided")
        statistic, p_value = float(test.statistic), float(test.pvalue)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_means = np.array([diff[rng.integers(0, n, size=n)].mean() for _ in range(N_BOOTSTRAP)])
    return {
        "n_users": int(n),
        "model_mean": float(paired["model"].mean()),
        "reference_mean": float(paired["reference"].mean()),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "ci95_mean_diff": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
        "frac_better": float(np.mean(diff > 0)),
        "frac_worse": float(np.mean(diff < 0)),
        "frac_tied": float(np.mean(diff == 0)),
        "rank_biserial": _rank_biserial(diff),
        "wilcoxon_statistic": statistic,
        "p_value": p_value,
    }


def holm_adjust(p_values: List[float]) -> np.ndarray:
    if tv1_holm_adjust is not None:
        return tv1_holm_adjust(p_values)
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    running = 0.0
    for rank, idx in enumerate(valid[np.argsort(p[valid], kind="mergesort")]):
        running = max(running, min(1.0, (len(valid) - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted


def significance_tests(per_user: pd.DataFrame, model_names: List[str]) -> List[Dict[str, Any]]:
    """Wilcoxon comparisons on per-user metrics averaged over seeds; Holm within each group."""
    averaged = per_user.groupby(["model", "user_id"])[list(RANKING_METRICS)].mean()
    groups: List[Tuple[str, List[Tuple[str, str]]]] = [
        (f"vs {ref}", [(m, ref) for m in model_names if m != ref]) for ref in REFERENCES if ref in model_names
    ]
    groups.append(("latent vs genre", [("cluster_aware_mf_latent", "cluster_aware_mf_genre")]))
    if "cluster_popularity_latent" in model_names:
        groups[-1][1].append(("cluster_popularity_latent", "cluster_popularity_genre"))

    records: List[Dict[str, Any]] = []
    for group, pairs in groups:
        group_records = []
        for model, reference in pairs:
            for metric in RANKING_METRICS:
                stats = paired_comparison(
                    averaged.xs(model, level="model")[metric], averaged.xs(reference, level="model")[metric]
                )
                group_records.append({"group": group, "model": model, "reference": reference, "metric": metric, **stats})
        adjusted = holm_adjust([r.get("p_value", np.nan) for r in group_records])
        for record, p_holm in zip(group_records, adjusted):
            record["p_value_holm"] = None if np.isnan(p_holm) else float(p_holm)
        records.extend(group_records)
    return records


def run_latent_cluster_pipeline(
    data_dir: Path,
    processed_dir: Path,
    model_dir: Path,
    mf_config: Optional[Path],
    k: int,
    algorithm: str,
) -> Dict[str, Any]:
    train, val, test = (
        pd.read_parquet(Path(processed_dir) / f"{name}.parquet") for name in ("train", "val", "test")
    )
    _, movies = load_raw_movielens_metadata(Path(data_dir))
    movie_genres = {
        int(row.movie_id): set(row.genres.split("|")) - {""}
        for row in movies[["movie_id", "genres"]].itertuples(index=False)
    }
    genre_profiles = build_user_genre_matrix(train, movies, normalize="l1")
    exclusions_df = pd.concat([train, val], ignore_index=True)
    n_eval_users = int(test.loc[test["rating"] >= LIKE_THRESHOLD, "user_id"].nunique())
    # Same truth / exclusion sets as evaluate() builds internally.
    truth = {
        int(u): set(g["movie_id"].astype(int))
        for u, g in test[test["rating"] >= LIKE_THRESHOLD].groupby("user_id")
    }
    exclusions = {int(u): set(g["movie_id"].astype(int)) for u, g in exclusions_df.groupby("user_id")}

    cfg = load_configs(mf_config)
    use_b2 = ClusterPopularityModel is not None and cfg["w"] is not None
    most_pop = (MostPopModel() if MostPopModel is not None else MostPopFallback()).fit(train)
    print(
        f"Config: {cfg['source']} | global MF {cfg['global_mf']} | cluster MF {cfg['cluster_mf']} | "
        f"B2: {use_b2} | MostPop: {type(most_pop).__name__} | "
        f"significance: {'src.significance' if tv1_paired_comparison else 'local'}",
        flush=True,
    )

    names = ["most_popular", "global_mf", "cluster_aware_mf_genre", "cluster_aware_mf_latent"]
    if use_b2:
        names += ["cluster_popularity_genre", "cluster_popularity_latent"]
    metric_runs: Dict[str, List[Dict[str, float]]] = {name: [] for name in names}
    per_user_frames: List[pd.DataFrame] = []
    per_seed: List[Dict[str, Any]] = []

    def score(name: str, model: Any, seed: int) -> Dict[str, float]:
        result = evaluate(model, exclusions_df, test, k=K, popularity_train=train, movie_genres=movie_genres)
        per_user = per_user_ranking_metrics(model, truth, exclusions)
        for metric in RANKING_METRICS:  # guard: per-user values must reproduce the shared evaluate()
            if not np.isclose(per_user[metric].mean(), result[metric], rtol=0, atol=1e-12):
                raise RuntimeError(f"{name} seed {seed}: per-user {metric} does not match evaluate()")
        per_user_frames.append(per_user.reset_index().assign(model=name, seed=seed))
        return result

    most_pop_result = score("most_popular", most_pop, MODEL_SEEDS[0])
    for seed in MODEL_SEEDS:
        start = perf_counter()
        print(f"Seed {seed}: global MF, clustering, cluster models...", flush=True)
        global_mf = MatrixFactorization(random_state=seed, **cfg["global_mf"]).fit(train)
        embeddings = global_mf.get_user_embeddings_df()
        _, latent_labels = fit_best_clustering(embeddings.values, k=k, algorithm=algorithm, random_state=seed)
        latent_clusters = pd.Series(latent_labels, index=embeddings.index, name="cluster")
        _, genre_labels = fit_best_clustering(genre_profiles.values, k=k, algorithm="kmeans", random_state=seed)
        genre_clusters = pd.Series(genre_labels, index=genre_profiles.index, name="cluster")

        cluster_args = (global_mf, cfg["cluster_mf"], seed, cfg["cluster_early_stopping"])
        models = {
            "global_mf": global_mf,
            "cluster_aware_mf_genre": fit_cluster_mf(train, val, genre_clusters, *cluster_args),
            "cluster_aware_mf_latent": fit_cluster_mf(train, val, latent_clusters, *cluster_args),
        }
        if use_b2:
            models["cluster_popularity_genre"] = ClusterPopularityModel(w=cfg["w"]).fit(train, genre_clusters)
            models["cluster_popularity_latent"] = ClusterPopularityModel(w=cfg["w"]).fit(train, latent_clusters)

        metric_runs["most_popular"].append(most_pop_result)  # deterministic: same result for every seed
        for name, model in models.items():
            print(f"Seed {seed}: evaluating {name}...", flush=True)
            metric_runs[name].append(score(name, model, seed))

        common = latent_clusters.index.intersection(genre_clusters.index)
        per_seed.append(
            {
                "seed": seed,
                "silhouette_latent": float(silhouette_score(embeddings.values, latent_labels)),
                "ari_latent_vs_genre": float(
                    adjusted_rand_score(genre_clusters.loc[common], latent_clusters.loc[common])
                ),
                "latent_cluster_sizes": {int(c): int(n) for c, n in latent_clusters.value_counts().sort_index().items()},
                "genre_cluster_sizes": {int(c): int(n) for c, n in genre_clusters.value_counts().sort_index().items()},
                "seconds": perf_counter() - start,
            }
        )
        if seed == MODEL_SEEDS[0]:
            latent_clusters.reset_index().to_parquet(Path(model_dir) / "latent_user_clusters.parquet", index=False)

    per_user_all = pd.concat(per_user_frames, ignore_index=True)
    per_user_all.to_parquet(Path(model_dir) / "latent_per_user_metrics.parquet", index=False)

    payload = _build_metrics(metric_runs, n_eval_users)
    payload["meta"].update(
        {
            "config_source": cfg["source"],
            "global_mf_params": cfg["global_mf"],
            "cluster_mf_params": cfg["cluster_mf"],
            "cluster_mf_params_from": cfg.get("cluster_mf_from", "src/train.py defaults"),
            "cluster_early_stopping": (
                {"on": "val (per cluster)", "max_epochs": ES_MAX_EPOCHS, "patience": ES_PATIENCE}
                if cfg["cluster_early_stopping"]
                else None
            ),
            "b2_w": cfg["w"] if use_b2 else None,
            "most_popular_impl": type(most_pop).__name__,
            "latent_k": k,
            "latent_algorithm": algorithm,
            "note": "Per seed: one global MF; genre clusters = K-means on genre profile; latent clusters = "
                    f"{algorithm} on p_u of that MF; all MF variants share the global MF fallback. "
                    "most_popular is deterministic (same result for every seed).",
        }
    )
    payload["latent_clusters"] = per_seed
    payload["significance"] = {
        "meta": {
            "implementation": "src.significance (TV1)" if tv1_paired_comparison else "local, same method as TV1",
            "metrics": list(RANKING_METRICS),
            "per_user": "metric averaged over seeds per (model, user); users with a liked test item",
            "test": "Wilcoxon signed-rank, zero_method='pratt', two-sided; Holm within each group",
            "bootstrap": {"n": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED},
        },
        "comparisons": significance_tests(per_user_all, names),
    }
    out_path = Path(model_dir) / "latent_cluster_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print(f"Latent cluster metrics written to {out_path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cluster users on MF latent factors and compare with genre clusters (Cluster-Aware MF, B2)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/v1"))
    parser.add_argument("--mf-config", type=Path, default=Path("models/v2/tuning.json"),
                        help="TV1's tuning.json; falls back to src/train.py defaults if the file is missing.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--algorithm", choices=["kmeans", "gmm"], default="kmeans")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_latent_cluster_pipeline(
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        mf_config=args.mf_config,
        k=args.k,
        algorithm=args.algorithm,
    )
