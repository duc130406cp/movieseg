"""Cold-start experiment for new users and hypothesis H5.

H5: for a new user who has liked only a few movies, the genre profile of the user's CLUSTER ranks
movies better than the user's own (PERSONAL) genre profile.

Run:  python -m src.cold_start --out results

Design (no leakage):
  * Candidates: users with >= 10 liked (rating >= 4) movies in train and >= 1 liked movie in test.
    30 % of them (seed 42) become "cold" users, split in half: cold_tune (parameter choice) and
    cold_report (reported numbers). Parameters and the per-n best method are chosen on cold_tune only.
  * Everything is re-fitted on the TRAIN ratings of the remaining (warm) users only: genre profiles
    and K-means k=5 exactly as src.train (build_user_genre_matrix(normalize="l1") +
    fit_best_clustering, random_state = seed), the mean genre profile of each cluster, and the
    global and per-cluster popularity (MostPopModel / ClusterPopularityModel(w=1), number of users
    rating >= 4). No MF model is trained.
  * For every cold user, n in {3, 5, 10} and seed in {0, 1, 2}: n random liked TRAIN movies are the
    "seed movies" (the only thing the system knows). The seed also sets the K-means random_state.
    Ground truth = all movies the user liked in train + val + test minus the seed movies;
    only the seed movies are excluded from the recommendations; k = 10.
  * A cold user is assigned to a cluster exactly like POST /recommend/cold-start in api/main.py:
    per-genre counts over the seed movies, divided by their total (l1), genre order
    get_unique_genres(movies), then cluster_model.predict (nearest K-means centroid).

Methods:  most_popular | personal_profile | cluster_profile | cluster_popularity | blend_profile
  profile methods: score(i) = alpha * cos(profile, genres(i)) + (1 - alpha) * minmax(global popularity)(i)
  blend profile = beta * personal + (1 - beta) * cluster (l1 re-normalised).
  Ties are broken by movie_id ascending everywhere (same as MostPopModel).

Outputs in --out: cold_start_tuning.csv, cold_start.csv, cold_start_diff.csv,
cold_start_recommendation.json.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.clustering import fit_best_clustering
from src.preprocessing import build_user_genre_matrix, get_unique_genres, load_raw_movielens_metadata
from src.recsys import ClusterPopularityModel, MostPopModel
from src.significance import ALPHA as SIG_ALPHA
from src.significance import BOOTSTRAP_SEED, N_BOOTSTRAP, holm_adjust, paired_comparison

LIKE_THRESHOLD = 4.0
MIN_TRAIN_LIKES = 10
COLD_FRACTION = 0.3
SPLIT_SEED = 42
K = 10
K_CLUSTERS = 5
N_SEEDS_GRID = (3, 5, 10)
SEEDS = (0, 1, 2)
ALPHAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
BETAS = (0.25, 0.5, 0.75)
METRICS = ("P@10", "R@10", "NDCG@10")
DIFF_METRICS = ("P@10", "NDCG@10")
PROFILE_METHODS = ("personal_profile", "cluster_profile", "blend_profile")
LIST_METHODS = ("most_popular", "cluster_popularity")
METHODS = ("most_popular", "personal_profile", "cluster_profile", "cluster_popularity", "blend_profile")
COMPARISONS = (
    ("H5", "cluster_profile", "personal_profile"),
    ("-", "cluster_popularity", "most_popular"),
    ("-", "blend_profile", "personal_profile"),
)


# ----------------------------------------------------------------------------- users
def liked_sets(df: pd.DataFrame, threshold: float = LIKE_THRESHOLD) -> Dict[int, Set[int]]:
    liked = df[df["rating"] >= threshold]
    return {int(u): set(int(m) for m in g) for u, g in liked.groupby("user_id")["movie_id"]}


def select_cold_users(
    train: pd.DataFrame, test: pd.DataFrame, fraction: float = COLD_FRACTION, seed: int = SPLIT_SEED,
    min_train_likes: int = MIN_TRAIN_LIKES,
) -> Tuple[List[int], List[int], int]:
    """(cold_tune, cold_report, n_candidates). Candidates: >= min_train_likes liked in train and
    >= 1 liked in test; a random ``fraction`` of them (rng seed ``seed``) is split in half."""
    train_likes = train[train["rating"] >= LIKE_THRESHOLD].groupby("user_id").size()
    test_likers = set(test.loc[test["rating"] >= LIKE_THRESHOLD, "user_id"].astype(int))
    candidates = sorted(int(u) for u in train_likes[train_likes >= min_train_likes].index if int(u) in test_likers)
    rng = np.random.default_rng(seed)
    n_cold = int(round(fraction * len(candidates)))
    cold = [int(u) for u in rng.permutation(candidates)[:n_cold]]
    half = n_cold // 2
    return sorted(cold[:half]), sorted(cold[half:]), len(candidates)


def warm_train_of(train: pd.DataFrame, cold_users: Iterable[int]) -> pd.DataFrame:
    """Train ratings of the warm users only: cold users are removed entirely."""
    return train[~train["user_id"].isin(set(int(u) for u in cold_users))]


def sample_seed_movies(liked_train: Set[int], n: int, seed: int, user_id: int) -> List[int]:
    """n liked train movies, chosen by an rng keyed on (seed, n, user_id): independent of user order."""
    rng = np.random.default_rng([int(seed), int(n), int(user_id)])
    pool = np.array(sorted(liked_train), dtype=np.int64)
    return sorted(int(m) for m in rng.choice(pool, size=n, replace=False))


# ----------------------------------------------------------------------------- endpoint logic
def endpoint_genre_vector(movie_ids: Iterable[int], movies_dict: Mapping[int, Mapping[str, Any]],
                          all_genres: Sequence[str]) -> np.ndarray:
    """Same computation as POST /recommend/cold-start (api/main.py): genre counts over the given
    movies, divided by the total count; shape (1, n_genres); all zeros if no known genre."""
    genre_counts = {g: 0 for g in all_genres}
    for mid in movie_ids:
        mid = int(mid)
        if mid in movies_dict:
            genres_str = movies_dict[mid].get("genres", "")
            for g in genres_str.split("|"):
                if g in genre_counts:
                    genre_counts[g] += 1
    total_genres = sum(genre_counts.values())
    if total_genres > 0:
        return np.array([[genre_counts[g] / total_genres for g in all_genres]])
    return np.zeros((1, len(all_genres)))


def assign_cluster(cluster_model: Any, movie_ids: Iterable[int], movies_dict: Mapping[int, Mapping[str, Any]],
                   all_genres: Sequence[str]) -> int:
    """predicted_cluster of POST /recommend/cold-start for these favourite movies."""
    return int(cluster_model.predict(endpoint_genre_vector(movie_ids, movies_dict, all_genres))[0])


# ----------------------------------------------------------------------------- warm-side fit
class WarmContext:
    """Everything the system knows, fitted on the TRAIN ratings of warm users only."""

    def __init__(self, warm_train: pd.DataFrame, movies: pd.DataFrame, seed: int, k: int = K_CLUSTERS):
        self.seed = int(seed)
        self.all_genres = get_unique_genres(movies)
        self.movies_dict = movies.set_index("movie_id")[["title", "genres"]].to_dict(orient="index")
        profiles = build_user_genre_matrix(warm_train, movies, normalize="l1")
        assert list(profiles.columns) == list(self.all_genres)
        self.cluster_model, labels = fit_best_clustering(profiles.values, k=k, algorithm="kmeans", random_state=seed)
        self.user_clusters = pd.Series(labels, index=profiles.index, name="cluster")
        means = profiles.groupby(labels).mean()
        self.cluster_profiles = means.reindex(range(k)).fillna(0.0).to_numpy()
        self.mostpop = MostPopModel(like_threshold=LIKE_THRESHOLD).fit(warm_train)
        self.clusterpop = ClusterPopularityModel(w=1.0, like_threshold=LIKE_THRESHOLD).fit(warm_train, self.user_clusters)
        self.items = np.asarray(self.mostpop.all_items, dtype=np.int64)          # ascending movie_id
        self.item_index = {int(m): j for j, m in enumerate(self.items)}
        pop = np.array([self.mostpop.popularity[int(m)] for m in self.items], dtype=float)
        span = pop.max() - pop.min()
        self.pop_norm = (pop - pop.min()) / span if span > 0 else np.zeros_like(pop)
        genre_pos = {g: j for j, g in enumerate(self.all_genres)}
        item_genres = np.zeros((len(self.items), len(self.all_genres)))
        for j, m in enumerate(self.items):
            for g in str(self.movies_dict.get(int(m), {}).get("genres", "")).split("|"):
                if g in genre_pos:
                    item_genres[j, genre_pos[g]] = 1.0
        norms = np.linalg.norm(item_genres, axis=1, keepdims=True)
        self.item_genres_unit = np.divide(item_genres, norms, out=np.zeros_like(item_genres), where=norms > 0)
        self.warm_users = set(int(u) for u in warm_train["user_id"].unique())

    def assign(self, seed_movies: Iterable[int]) -> int:
        return assign_cluster(self.cluster_model, seed_movies, self.movies_dict, self.all_genres)


# ----------------------------------------------------------------------------- ranking
def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def rank_by_profile(ctx: WarmContext, profiles: np.ndarray, alpha: float, exclude: Sequence[Sequence[int]],
                    k: int = K) -> np.ndarray:
    """Top-k movie ids per row; score = alpha * cos + (1 - alpha) * minmax popularity; ties -> movie_id asc."""
    scores = alpha * (_unit_rows(np.asarray(profiles, dtype=float)) @ ctx.item_genres_unit.T)
    scores += (1.0 - alpha) * ctx.pop_norm[None, :]
    for row, movies in enumerate(exclude):
        idx = [ctx.item_index[m] for m in movies if m in ctx.item_index]
        scores[row, idx] = -np.inf
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]   # items are sorted by movie_id
    return ctx.items[order]


def rank_by_list(ranked: Sequence[Sequence[int]], exclude: Sequence[Sequence[int]], k: int = K) -> np.ndarray:
    out = []
    for items, movies in zip(ranked, exclude):
        skip = set(movies)
        top: List[int] = []
        for m in items:
            if m not in skip:
                top.append(int(m))
                if len(top) == k:
                    break
        out.append(top)
    return np.asarray(out, dtype=np.int64)


def blend(personal: np.ndarray, cluster: np.ndarray, beta: float) -> np.ndarray:
    mixed = beta * personal + (1.0 - beta) * cluster
    sums = mixed.sum(axis=1, keepdims=True)
    return np.divide(mixed, sums, out=np.zeros_like(mixed), where=sums > 0)


def per_user_metrics(recs: np.ndarray, truths: Sequence[Set[int]], k: int = K) -> Dict[str, np.ndarray]:
    """Same definitions as recsys.compute_precision_recall_ndcg_at_k: P = hits/k, R = hits/|truth|,
    binary NDCG with IDCG over min(k, |truth|)."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    p, r, ndcg = [], [], []
    for row, truth in zip(recs, truths):
        hits = np.array([1.0 if int(m) in truth else 0.0 for m in row[:k]])
        hits = np.pad(hits, (0, k - len(hits)))
        p.append(hits.sum() / k)
        r.append(hits.sum() / len(truth))
        ndcg.append(float(hits @ discounts) / discounts[: min(k, len(truth))].sum())
    return {"P@10": np.array(p), "R@10": np.array(r), "NDCG@10": np.array(ndcg)}


# ----------------------------------------------------------------------------- experiment
class ColdInputs:
    """Seed movies, endpoint vectors, assigned clusters and ground truth for one (users, n, seed)."""

    def __init__(self, ctx: WarmContext, users: Sequence[int], n: int, seed: int,
                 train_likes: Mapping[int, Set[int]], all_likes: Mapping[int, Set[int]]):
        self.users = list(users)
        self.seeds = [sample_seed_movies(train_likes[u], n, seed, u) for u in self.users]
        self.personal = np.vstack([endpoint_genre_vector(s, ctx.movies_dict, ctx.all_genres) for s in self.seeds])
        self.clusters = ctx.cluster_model.predict(self.personal).astype(int)
        self.cluster = ctx.cluster_profiles[self.clusters]
        self.truths = [all_likes[u] - set(s) for u, s in zip(self.users, self.seeds)]


def recommend(ctx: WarmContext, inputs: ColdInputs, method: str, alpha: Optional[float] = None,
              beta: Optional[float] = None) -> np.ndarray:
    if method == "most_popular":
        return rank_by_list([ctx.mostpop.ranked_items] * len(inputs.users), inputs.seeds)
    if method == "cluster_popularity":
        return rank_by_list([ctx.clusterpop.cluster_ranked_items.get(int(c), ctx.mostpop.ranked_items)
                             for c in inputs.clusters], inputs.seeds)
    if method == "personal_profile":
        profiles = inputs.personal
    elif method == "cluster_profile":
        profiles = inputs.cluster
    elif method == "blend_profile":
        profiles = blend(inputs.personal, inputs.cluster, beta)
    else:
        raise ValueError(method)
    return rank_by_profile(ctx, profiles, alpha, inputs.seeds)


def method_grid(method: str) -> List[Tuple[Optional[float], Optional[float]]]:
    if method in LIST_METHODS:
        return [(None, None)]
    if method == "blend_profile":
        return [(a, b) for a in ALPHAS for b in BETAS]
    return [(a, None) for a in ALPHAS]


def run_configs(ctx: WarmContext, inputs: ColdInputs, configs: Iterable[Tuple[str, Optional[float], Optional[float]]]):
    """Yield (method, alpha, beta, per-user metrics, coverage)."""
    for method, alpha, beta in configs:
        recs = recommend(ctx, inputs, method, alpha, beta)
        metrics = per_user_metrics(recs, inputs.truths)
        coverage = len(np.unique(recs)) / len(ctx.items)
        yield method, alpha, beta, metrics, coverage


def tune(contexts: Mapping[int, WarmContext], tune_users: Sequence[int], train_likes, all_likes) -> pd.DataFrame:
    """Grid on cold_tune only; mean/std over seeds of the per-seed user means."""
    rows = []
    configs = [(m, a, b) for m in METHODS for a, b in method_grid(m)]
    for n in N_SEEDS_GRID:
        for seed, ctx in contexts.items():
            inputs = ColdInputs(ctx, tune_users, n, seed, train_likes, all_likes)
            for method, alpha, beta, metrics, coverage in run_configs(ctx, inputs, configs):
                rows.append({"method": method, "n": n, "alpha": alpha, "beta": beta, "seed": seed,
                             **{m: float(v.mean()) for m, v in metrics.items()}, "coverage": coverage})
    per_seed = pd.DataFrame(rows)
    keys = ["method", "n", "alpha", "beta"]
    summary = per_seed.groupby(keys, dropna=False)[[*METRICS, "coverage"]].agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary = summary.reset_index()
    summary["n_users"] = len(tune_users)
    summary["split"] = "cold_tune"
    return summary


def select_params(tuning: pd.DataFrame) -> Dict[Tuple[str, int], Dict[str, Optional[float]]]:
    """Best (alpha, beta) per (method, n) by mean NDCG@10; ties -> first in grid order."""
    chosen = {}
    for (method, n), block in tuning.groupby(["method", "n"], sort=False):
        best = block.loc[block["NDCG@10_mean"].idxmax()]
        chosen[(method, int(n))] = {
            "alpha": None if pd.isna(best["alpha"]) else float(best["alpha"]),
            "beta": None if pd.isna(best["beta"]) else float(best["beta"]),
            "tune_NDCG@10": float(best["NDCG@10_mean"]),
        }
    return chosen


def report(contexts: Mapping[int, WarmContext], report_users: Sequence[int], chosen, train_likes, all_likes):
    """Selected configs on cold_report: summary table and per-user (seed-averaged) metrics."""
    rows, per_user = [], []
    for n in N_SEEDS_GRID:
        configs = [(m, chosen[(m, n)]["alpha"], chosen[(m, n)]["beta"]) for m in METHODS]
        for seed, ctx in contexts.items():
            inputs = ColdInputs(ctx, report_users, n, seed, train_likes, all_likes)
            for method, alpha, beta, metrics, coverage in run_configs(ctx, inputs, configs):
                rows.append({"method": method, "n": n, "seed": seed, "coverage": coverage,
                             **{m: float(v.mean()) for m, v in metrics.items()}})
                per_user.append(pd.DataFrame({"method": method, "n": n, "seed": seed, "user_id": inputs.users,
                                              **metrics}))
    per_seed = pd.DataFrame(rows)
    summary = per_seed.groupby(["method", "n"], sort=False)[[*METRICS, "coverage"]].agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary = summary.reset_index()
    summary["alpha"] = [chosen[(m, n)]["alpha"] for m, n in zip(summary["method"], summary["n"])]
    summary["beta"] = [chosen[(m, n)]["beta"] for m, n in zip(summary["method"], summary["n"])]
    summary["n_users"] = len(report_users)
    summary = summary.sort_values(["n", "method"], key=lambda s: s.map(METHODS.index) if s.name == "method" else s,
                                  kind="mergesort").reset_index(drop=True)
    return summary, pd.concat(per_user, ignore_index=True)


def diff_table(per_user: pd.DataFrame, n_bootstrap: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """Paired model - reference per n on cold_report (per-user metric averaged over seeds).
    Holm family = all n x metrics of one comparison."""
    averaged = per_user.groupby(["method", "n", "user_id"])[list(DIFF_METRICS)].mean()
    rows = []
    for label, model, reference in COMPARISONS:
        block = []
        for n in N_SEEDS_GRID:
            for metric in DIFF_METRICS:
                stats = paired_comparison(averaged.loc[(model, n), metric], averaged.loc[(reference, n), metric],
                                          n_bootstrap, seed)
                ci = stats.pop("ci95_mean_diff")
                block.append({"comparison": f"{model} - {reference}", "hypothesis": label, "n": n, "metric": metric,
                              **stats, "ci95_low": ci[0], "ci95_high": ci[1]})
        for row, p in zip(block, holm_adjust([r["p_value"] for r in block])):
            row["p_holm"] = float(p)
            row["significant_holm"] = bool(p < SIG_ALPHA)
        rows.extend(block)
    columns = ["comparison", "hypothesis", "n", "metric", "n_users", "model_mean", "reference_mean", "mean_diff",
               "ci95_low", "ci95_high", "median_diff", "frac_better", "frac_worse", "frac_tied", "rank_biserial",
               "wilcoxon_statistic", "p_value", "p_holm", "significant_holm"]
    return pd.DataFrame(rows).reindex(columns=columns)


def h5_sentence(diff: pd.DataFrame) -> str:
    h5 = diff[(diff["hypothesis"] == "H5") & (diff["metric"] == "NDCG@10")]
    parts, verdicts = [], []
    for row in h5.itertuples():
        if row.significant_holm and row.mean_diff > 0:
            verdict = "cụm tốt hơn"
        elif row.significant_holm and row.mean_diff < 0:
            verdict = "cá nhân tốt hơn"
        else:
            verdict = "không khác biệt có ý nghĩa"
        verdicts.append(verdict)
        parts.append(f"n={row.n}: {row.mean_diff:+.4f} ({verdict}, p_holm={row.p_holm:.2g})")
    if all(v == "cụm tốt hơn" for v in verdicts):
        head = "H5 được ủng hộ ở mọi n"
    elif all(v == "cá nhân tốt hơn" for v in verdicts):
        head = "H5 bị bác bỏ ở mọi n (hồ sơ cá nhân tốt hơn)"
    else:
        head = "H5 chỉ được ủng hộ một phần"
    return f"{head}: NDCG@10 cluster_profile - personal_profile trên cold_report, " + "; ".join(parts) + "."


def recommendation_json(tuning: pd.DataFrame, chosen, summary: pd.DataFrame, diff: pd.DataFrame,
                        counts: Dict[str, int]) -> Dict[str, Any]:
    by_n = {}
    for n in N_SEEDS_GRID:
        best_method = max(METHODS, key=lambda m: chosen[(m, n)]["tune_NDCG@10"])   # chosen on cold_tune
        rep = summary[(summary["n"] == n)].set_index("method")
        by_n[str(n)] = {
            "best_method": best_method,
            "alpha": chosen[(best_method, n)]["alpha"],
            "beta": chosen[(best_method, n)]["beta"],
            "selected_on": "cold_tune (mean NDCG@10 over seeds)",
            "tune_NDCG@10": chosen[(best_method, n)]["tune_NDCG@10"],
            "report_NDCG@10": float(rep.loc[best_method, "NDCG@10_mean"]),
            "report_P@10": float(rep.loc[best_method, "P@10_mean"]),
            "report_best_method": str(rep["NDCG@10_mean"].idxmax()),
            "params_all_methods": {m: {"alpha": chosen[(m, n)]["alpha"], "beta": chosen[(m, n)]["beta"]}
                                   for m in METHODS},
        }
    return {
        "meta": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "k": K, "like_threshold": LIKE_THRESHOLD, "seeds": list(SEEDS), "n_grid": list(N_SEEDS_GRID),
            **counts,
            "score": "alpha * cos(profile, item genre one-hot) + (1 - alpha) * minmax(global popularity); "
                     "popularity = #warm users rating >= 4 in train; ties -> movie_id asc",
            "profiles": "personal = l1 genre counts of the seed movies (as POST /recommend/cold-start); "
                        "cluster = mean l1 genre profile (ratings >= 3, train) of the assigned K-means cluster; "
                        "blend = beta * personal + (1 - beta) * cluster, l1 re-normalised",
            "cluster_assignment": "api/main.py POST /recommend/cold-start: KMeans.predict on the l1 genre vector",
            "cluster_popularity": "ClusterPopularityModel(w=1): share of the assigned cluster's warm users rating >= 4",
        },
        "by_n": by_n,
        "h5_conclusion": h5_sentence(diff),
    }


# ----------------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cold-start experiment for new users (H5).")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    return parser.parse_args()


def main() -> None:
    start = perf_counter()
    args = parse_args()
    split = {s: pd.read_parquet(args.processed_dir / f"{s}.parquet") for s in ("train", "val", "test")}
    train = split["train"]
    _, movies = load_raw_movielens_metadata(args.data_dir)

    cold_tune, cold_report, n_candidates = select_cold_users(train, split["test"])
    cold = set(cold_tune) | set(cold_report)
    warm_train = warm_train_of(train, cold)
    counts = {"n_candidates": n_candidates, "n_cold": len(cold), "n_cold_tune": len(cold_tune),
              "n_cold_report": len(cold_report), "n_warm_users": int(warm_train["user_id"].nunique()),
              "n_warm_train_ratings": int(len(warm_train))}
    print(counts, flush=True)

    train_likes = liked_sets(train[train["user_id"].isin(cold)])
    all_likes = liked_sets(pd.concat([s[s["user_id"].isin(cold)] for s in split.values()], ignore_index=True))
    contexts = {seed: WarmContext(warm_train, movies, seed) for seed in SEEDS}
    print(f"warm contexts fitted ({perf_counter() - start:.1f}s)", flush=True)

    tuning = tune(contexts, cold_tune, train_likes, all_likes)
    args.out.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(args.out / "cold_start_tuning.csv", index=False)
    chosen = select_params(tuning)
    print(f"tuning done ({perf_counter() - start:.1f}s)", flush=True)

    summary, per_user = report(contexts, cold_report, chosen, train_likes, all_likes)
    columns = ["method", "n", "alpha", "beta", "n_users"] + [f"{m}_{s}" for m in (*METRICS, "coverage")
                                                             for s in ("mean", "std")]
    summary[columns].to_csv(args.out / "cold_start.csv", index=False)
    diff = diff_table(per_user)
    diff.to_csv(args.out / "cold_start_diff.csv", index=False)
    rec = recommendation_json(tuning, chosen, summary, diff, counts)
    (args.out / "cold_start_recommendation.json").write_text(
        json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(rec["h5_conclusion"])
    print(f"total time: {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
