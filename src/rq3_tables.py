"""RQ3 tables: model quality per user cluster and per user activity level.

Run:  python -m src.rq3_tables --model-dir models/v2 --out results

Inputs (nothing is trained, nothing is selected):
  * <model-dir>/per_user_metrics.parquet and metrics.json from the latest src.train run (test split,
    exclusion = train + val);
  * data/processed/train.parquet (cluster profiles and activity levels; the test split is never read);
  * data/raw/ml-1m/movies.dat (genres).

Clusters: the clustering of src.train is re-run for every model seed (K-means k=5 on the l1 genre
profiles from train, random_state = seed). Only the clustering is re-run; the recommenders are not.
Labels of seeds 1, 2 are aligned to seed 0 by matching cluster centroids (Hungarian algorithm).

Outputs in <out>:
  by_cluster.csv       (cluster, model): users, P/R/NDCG@10 and RMSE, mean and std over seeds
  by_cluster_diff.csv  H1 cluster_aware_mf - global_mf and H3 cluster_popularity - most_popular per cluster
  by_activity.csv      (activity tertile, model): same columns as by_cluster.csv, every model in metrics.json
  by_activity_diff.csv itemcf - global_mf, global_mf - most_popular, cluster_popularity - most_popular
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from src.clustering import fit_best_clustering
from src.preprocessing import build_user_genre_matrix, load_raw_movielens_metadata
from src.significance import ALPHA, BOOTSTRAP_SEED, N_BOOTSTRAP, average_over_seeds, holm_adjust, paired_comparison

RANKING_METRICS = ("P@10", "R@10", "NDCG@10")
DIFF_METRICS = ("P@10", "NDCG@10")
# Models whose rating predictions are meaningful; popularity models predict item means (RMSE left empty).
RATING_MODELS = ("baseline", "global_mf", "cluster_aware_mf", "cluster_bias_mf", "itemcf")
CLUSTER_MODELS = ("global_mf", "cluster_aware_mf", "cluster_bias_mf", "most_popular", "cluster_popularity", "baseline")
CLUSTER_COMPARISONS = (
    ("H1", "cluster_aware_mf", "global_mf"),
    ("H3", "cluster_popularity", "most_popular"),
)
ACTIVITY_COMPARISONS = (
    ("TV4", "itemcf", "global_mf"),
    ("-", "global_mf", "most_popular"),
    ("H3", "cluster_popularity", "most_popular"),
)
ACTIVITY_LABELS = ("low", "mid", "high")
K_CLUSTERS = 5


# ----------------------------------------------------------------------------- clusters
def align_to_reference(reference_centers: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """mapping[j] = reference cluster matched to cluster j (min total centroid distance, Hungarian)."""
    cost = np.linalg.norm(np.asarray(centers)[:, None, :] - np.asarray(reference_centers)[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    mapping = np.empty(len(centers), dtype=int)
    mapping[rows] = cols
    return mapping


def cluster_labels_by_seed(
    genre_profiles: pd.DataFrame, seeds: Sequence[int], k: int = K_CLUSTERS
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Raw and seed-0-aligned K-means labels, both as DataFrames (index user_id, one column per seed)."""
    raw, aligned, reference_centers = {}, {}, None
    for seed in seeds:
        model, labels = fit_best_clustering(genre_profiles.values, k=k, algorithm="kmeans", random_state=seed)
        raw[seed] = labels
        if reference_centers is None:
            reference_centers = model.cluster_centers_
        aligned[seed] = align_to_reference(reference_centers, model.cluster_centers_)[labels]
    index = genre_profiles.index.rename("user_id")
    return pd.DataFrame(raw, index=index), pd.DataFrame(aligned, index=index)


def pairwise_ari(labels: pd.DataFrame) -> Dict[str, float]:
    seeds = list(labels.columns)
    return {
        f"{a}-{b}": float(adjusted_rand_score(labels[a], labels[b]))
        for i, a in enumerate(seeds) for b in seeds[i + 1:]
    }


def consensus_labels(aligned: pd.DataFrame) -> pd.Series:
    """Most frequent aligned label per user over seeds (ties -> label of the first seed)."""
    first = aligned.iloc[:, 0]
    mode = aligned.mode(axis=1)
    single = mode.notna().sum(axis=1) == 1
    return mode.iloc[:, 0].where(single, first).astype(int).rename("cluster")


def describe_clusters(genre_profiles: pd.DataFrame, labels: pd.Series, top_n: int = 3) -> pd.DataFrame:
    means = genre_profiles.groupby(labels.reindex(genre_profiles.index)).mean()
    rows = []
    for cluster, row in means.iterrows():
        top = row.sort_values(ascending=False, kind="mergesort").head(top_n)
        rows.append({
            "cluster": int(cluster),
            "n_users_train": int((labels == cluster).sum()),
            "top3_genres": ", ".join(f"{g} ({v:.1%})" for g, v in top.items()),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- activity
def activity_tertiles(train: pd.DataFrame) -> Tuple[pd.Series, Dict[str, float]]:
    """Users split by number of TRAIN ratings: low <= q1 < mid <= q2 < high (q = 1/3, 2/3 quantiles)."""
    counts = train.groupby("user_id").size()
    q1, q2 = (float(q) for q in np.quantile(counts.to_numpy(), [1 / 3, 2 / 3]))
    group = pd.Series(
        np.where(counts <= q1, ACTIVITY_LABELS[0], np.where(counts <= q2, ACTIVITY_LABELS[1], ACTIVITY_LABELS[2])),
        index=counts.index.rename("user_id"), name="activity",
    )
    return group, {"q1": q1, "q2": q2}


# ----------------------------------------------------------------------------- tables
def group_table(
    per_user: pd.DataFrame,
    groups_by_seed: pd.DataFrame,
    models: Sequence[str],
    group_name: str,
) -> pd.DataFrame:
    """Per (group, model): ranking metrics = mean over the group's users within a seed, then mean/std
    over seeds; RMSE = sqrt(sum sq_err / sum n_test_ratings) over the group's users within a seed.

    ``groups_by_seed``: index user_id, one column per seed with the user's group in that seed.
    """
    long_groups = groups_by_seed.stack().rename("group").reset_index()
    long_groups.columns = ["user_id", "seed", "group"]
    data = per_user[per_user["model"].isin(models)].merge(long_groups, on=["user_id", "seed"], how="inner")
    per_seed = data.groupby(["group", "model", "seed"]).agg(
        n_users=("NDCG@10", "count"),
        **{m: (m, "mean") for m in RANKING_METRICS},
        sq_err_sum=("sq_err_sum", "sum"),
        n_test_ratings=("n_test_ratings", "sum"),
    )
    per_seed["RMSE"] = np.sqrt(per_seed["sq_err_sum"] / per_seed["n_test_ratings"])
    columns = ["n_users", *RANKING_METRICS, "RMSE"]
    summary = per_seed.groupby(["group", "model"])[columns].agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary = summary.rename(columns={"n_users_mean": "n_users"})
    not_rating = ~summary.index.get_level_values("model").isin(RATING_MODELS)
    summary.loc[not_rating, ["RMSE_mean", "RMSE_std"]] = np.nan
    order = {m: i for i, m in enumerate(models)}
    summary = summary.reset_index().rename(columns={"group": group_name})
    summary = summary.sort_values([group_name, "model"], key=lambda s: s.map(order) if s.name == "model" else s)
    return summary.reset_index(drop=True)


def group_diff_table(
    per_user: pd.DataFrame,
    user_group: pd.Series,
    comparisons: Sequence[Tuple[str, str, str]],
    group_name: str,
    metrics: Sequence[str] = DIFF_METRICS,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Paired model - reference per group (per-user metric averaged over seeds, as in significance.json).
    Holm family = all groups x metrics of one comparison."""
    averaged = average_over_seeds(per_user, metrics)
    groups = sorted(user_group.unique(), key=lambda g: ACTIVITY_LABELS.index(g) if g in ACTIVITY_LABELS else g)
    rows: List[Dict] = []
    for label, model, reference in comparisons:
        block = []
        for group in groups:
            users = user_group.index[user_group == group]
            for metric in metrics:
                m = averaged.loc[model, metric]
                r = averaged.loc[reference, metric]
                stats = paired_comparison(m[m.index.isin(users)], r[r.index.isin(users)], n_bootstrap, seed)
                ci = stats.pop("ci95_mean_diff", [np.nan, np.nan])
                block.append({"comparison": f"{model} - {reference}", "hypothesis": label, group_name: group,
                              "metric": metric, **stats, "ci95_low": ci[0], "ci95_high": ci[1]})
        for row, p in zip(block, holm_adjust([row.get("p_value", np.nan) for row in block])):
            row["p_holm"] = float(p)
            row["significant_holm"] = bool(p < ALPHA)
        ndcg = {row[group_name]: row["mean_diff"] for row in block if row["metric"] == "NDCG@10"}
        best = max(ndcg, key=ndcg.get)
        for row in block:
            row["most_benefit_ndcg"] = row[group_name] == best
        rows.extend(block)
    columns = ["comparison", "hypothesis", group_name, "metric", "n_users", "model_mean", "reference_mean",
               "mean_diff", "ci95_low", "ci95_high", "median_diff", "frac_better", "frac_worse", "frac_tied",
               "rank_biserial", "wilcoxon_statistic", "p_value", "p_holm", "significant_holm", "most_benefit_ndcg"]
    return pd.DataFrame(rows).reindex(columns=columns)


# ----------------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RQ3 tables by user cluster and activity level.")
    parser.add_argument("--model-dir", type=Path, default=Path("models/v2"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    return parser.parse_args()


def main() -> None:
    start = perf_counter()
    args = parse_args()
    metrics_json = json.loads((args.model_dir / "metrics.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in metrics_json["meta"]["model_seeds"]]
    all_models = list(metrics_json["models"])
    per_user = pd.read_parquet(args.model_dir / "per_user_metrics.parquet")
    train = pd.read_parquet(args.processed_dir / "train.parquet")
    _, movies = load_raw_movielens_metadata(args.data_dir)

    # clusters ---------------------------------------------------------------
    genre_profiles = build_user_genre_matrix(train, movies, normalize="l1")
    raw, aligned = cluster_labels_by_seed(genre_profiles, seeds)
    saved_path = args.model_dir / "user_clusters.parquet"
    if saved_path.exists():
        saved = pd.read_parquet(saved_path).set_index("user_id")["cluster"]
        same = bool((raw[seeds[0]].reindex(saved.index) == saved).all())
        print(f"seed {seeds[0]} labels identical to {saved_path}: {same}")
    print("ARI between seeds:", {k: round(v, 4) for k, v in pairwise_ari(raw).items()})
    agree = {s: float((aligned[s] == aligned[seeds[0]]).mean()) for s in seeds[1:]}
    print("share of users with the same aligned label as seed 0:", {s: round(v, 4) for s, v in agree.items()})
    consensus = consensus_labels(aligned)
    unstable = int((aligned.nunique(axis=1) > 1).sum())
    print(f"users whose cluster changes across seeds: {unstable}")
    profiles = describe_clusters(genre_profiles, consensus)
    print(profiles.to_string(index=False))

    args.out.mkdir(parents=True, exist_ok=True)
    by_cluster = group_table(per_user, aligned, CLUSTER_MODELS, "cluster")
    by_cluster = profiles[["cluster", "top3_genres"]].merge(by_cluster, on="cluster")
    by_cluster.to_csv(args.out / "by_cluster.csv", index=False)
    by_cluster_diff = group_diff_table(per_user, consensus, CLUSTER_COMPARISONS, "cluster")
    by_cluster_diff.to_csv(args.out / "by_cluster_diff.csv", index=False)

    # activity ---------------------------------------------------------------
    activity, cuts = activity_tertiles(train)
    counts = train.groupby("user_id").size()
    print(f"activity tertile cuts (train ratings per user): q1={cuts['q1']:g}, q2={cuts['q2']:g}")
    ranges = pd.DataFrame({
        "train_ratings_min": counts.groupby(activity).min(),
        "train_ratings_max": counts.groupby(activity).max(),
        "n_users_train": counts.groupby(activity).size(),
    }).reindex(ACTIVITY_LABELS)
    print(ranges.to_string())
    activity_by_seed = pd.DataFrame({s: activity for s in seeds})
    by_activity = group_table(per_user, activity_by_seed, all_models, "activity")
    by_activity["activity"] = pd.Categorical(by_activity["activity"], ACTIVITY_LABELS, ordered=True)
    by_activity = by_activity.sort_values("activity", kind="mergesort")
    by_activity = ranges.reset_index(names="activity").merge(by_activity, on="activity")
    by_activity.to_csv(args.out / "by_activity.csv", index=False)
    by_activity_diff = group_diff_table(per_user, activity, ACTIVITY_COMPARISONS, "activity")
    by_activity_diff.to_csv(args.out / "by_activity_diff.csv", index=False)

    print(f"wrote {', '.join(f'{n}.csv' for n in ('by_cluster', 'by_cluster_diff', 'by_activity', 'by_activity_diff'))} to {args.out}")
    print(f"total time: {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
