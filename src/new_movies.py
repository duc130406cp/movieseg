"""New-movie experiment for hypothesis H4 (bridge to the Vietnamese "now showing" tab).

H4: for new movies without any rating, the genre profile of the user's CLUSTER ranks them better
than the GLOBAL genre profile.

Run:  python -m src.new_movies --out results

Design (side experiment; split, parquet files, evaluate() and existing models are untouched):
  * New movies = movies whose MovieLens title year is 2000, e.g. "X-Men (2000)".
  * Reduced train = train.parquet without ANY rating of a new movie; everything is fitted on it:
    user genre profiles = build_user_genre_matrix(reduced_train, movies, normalize="l1") (same
    threshold and normalisation as the clustering in src.train) and K-means k=5 via
    fit_best_clustering(random_state = seed).
  * Candidates: new movies only. Excluded: new movies the user rated in train or val (test run) /
    in train (val run). Ground truth: new movies the user rated >= 4 in test (val). Only users with
    >= 1 liked new movie in the evaluated split are scored; k = 10.
  * Methods (genre only): random, global_profile (mean profile of all users), cluster_profile (mean
    profile of the user's cluster), personal_profile (the user's own profile); score = cosine with
    the movie's genre one-hot. Ties are broken by a random movie order keyed on (seed, user_id),
    identical for every method; "random" is that order. Seeds 0, 1, 2 change the K-means
    random_state and the tie-break order.
  * Nothing is tuned; the val run is only a cross-check with the pilot numbers of the plan.

Outputs in --out: new_movies.csv, new_movies_diff.csv (test).
"""
import argparse
import re
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.clustering import fit_best_clustering
from src.preprocessing import build_user_genre_matrix, get_unique_genres, load_raw_movielens_metadata
from src.significance import ALPHA, BOOTSTRAP_SEED, N_BOOTSTRAP, holm_adjust, paired_comparison

NEW_YEAR = 2000
LIKE_THRESHOLD = 4.0
K = 10
K_CLUSTERS = 5
SEEDS = (0, 1, 2)
METRICS = ("P@10", "R@10", "NDCG@10")
DIFF_METRICS = ("P@10", "NDCG@10")
METHODS = ("random", "global_profile", "cluster_profile", "personal_profile")
COMPARISONS = (
    ("H4", "cluster_profile", "global_profile"),
    ("-", "personal_profile", "cluster_profile"),
    ("-", "personal_profile", "global_profile"),
    ("-", "global_profile", "random"),
)
_YEAR = re.compile(r"\((\d{4})\)\s*$")


# ----------------------------------------------------------------------------- data
def new_movie_ids(movies: pd.DataFrame, year: int = NEW_YEAR) -> List[int]:
    """Movies whose title ends with "(<year>)" (so "Fantasia 2000 (1999)" is not new)."""
    years = movies["title"].str.extract(_YEAR, expand=False)
    return sorted(int(m) for m in movies.loc[years == str(year), "movie_id"])


def reduced_train(train: pd.DataFrame, new_ids: Sequence[int]) -> pd.DataFrame:
    """Train without any rating of a new movie."""
    return train[~train["movie_id"].isin(set(new_ids))]


def rated_sets(df: pd.DataFrame, items: Set[int], min_rating: Optional[float] = None) -> Dict[int, Set[int]]:
    sub = df[df["movie_id"].isin(items)]
    if min_rating is not None:
        sub = sub[sub["rating"] >= min_rating]
    return {int(u): set(int(m) for m in g) for u, g in sub.groupby("user_id")["movie_id"]}


def genre_onehot(movies: pd.DataFrame, movie_ids: Sequence[int], genres: Sequence[str]) -> np.ndarray:
    lookup = movies.set_index("movie_id")["genres"]
    pos = {g: j for j, g in enumerate(genres)}
    out = np.zeros((len(movie_ids), len(genres)))
    for i, m in enumerate(movie_ids):
        for g in str(lookup.get(int(m), "")).split("|"):
            if g in pos:
                out[i, pos[g]] = 1.0
    return out


def unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=float))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


# ----------------------------------------------------------------------------- profiles
class Profiles:
    """User, cluster and global genre profiles fitted on the reduced train for one seed."""

    def __init__(self, train_reduced: pd.DataFrame, movies: pd.DataFrame, seed: int, k: int = K_CLUSTERS):
        self.genres = get_unique_genres(movies)
        self.user = build_user_genre_matrix(train_reduced, movies, normalize="l1")
        assert list(self.user.columns) == list(self.genres)
        _, labels = fit_best_clustering(self.user.values, k=k, algorithm="kmeans", random_state=seed)
        self.labels = pd.Series(labels, index=self.user.index, name="cluster")
        self.cluster = self.user.groupby(labels).mean()          # index = cluster id
        self.global_ = self.user.mean(axis=0).to_numpy()

    def for_users(self, users: Sequence[int], method: str) -> np.ndarray:
        """Profile rows for ``users``; users without a profile get the global profile (cluster)
        or an all-zero profile (personal)."""
        n = len(self.genres)
        if method == "global_profile":
            return np.tile(self.global_, (len(users), 1))
        if method == "random":
            return np.zeros((len(users), n))
        rows = []
        for u in users:
            if u not in self.labels.index:
                rows.append(self.global_ if method == "cluster_profile" else np.zeros(n))
            elif method == "cluster_profile":
                rows.append(self.cluster.loc[self.labels[u]].to_numpy())
            else:
                rows.append(self.user.loc[u].to_numpy())
        return np.vstack(rows)


# ----------------------------------------------------------------------------- ranking
def tiebreak_order(seed: int, user_id: int, n_items: int) -> np.ndarray:
    """Random priority per candidate (lower = earlier), keyed on (seed, user): same for every method."""
    return np.random.default_rng([int(seed), int(user_id)]).permutation(n_items)


def rank_new_movies(scores: np.ndarray, items: np.ndarray, exclude: Set[int], tiebreak: np.ndarray,
                    k: int = K) -> List[int]:
    """Top-k of ``items`` by score desc, ties by ``tiebreak`` asc, skipping ``exclude``."""
    keep = np.array([int(m) not in exclude for m in items])
    order = np.lexsort((tiebreak[keep], -scores[keep]))
    return [int(m) for m in items[keep][order][:k]]


def per_user_metrics(recs: List[int], truth: Set[int], k: int = K) -> Dict[str, float]:
    """Definitions of recsys.compute_precision_recall_ndcg_at_k (binary NDCG, IDCG over min(k, |truth|))."""
    hits = np.array([1.0 if m in truth else 0.0 for m in recs[:k]])
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
    idcg = (1.0 / np.log2(np.arange(2, min(k, len(truth)) + 2))).sum()
    return {"P@10": hits.sum() / k, "R@10": hits.sum() / len(truth), "NDCG@10": float(hits @ discounts) / idcg}


def exclusions(train: pd.DataFrame, val: pd.DataFrame, new_ids: Sequence[int], split: str) -> Dict[int, Set[int]]:
    """New movies to exclude per user: rated in train + val for the test run, in train for the val run."""
    new_set = set(new_ids)
    parts = [train, val] if split == "test" else [train]
    return rated_sets(pd.concat(parts, ignore_index=True), new_set)


def iter_recommendations(profiles_by_seed: Mapping[int, Profiles], movies: pd.DataFrame, new_ids: Sequence[int],
                         users: Sequence[int], exclude: Mapping[int, Set[int]]):
    """Yield (seed, method, user_id, top-k new movies) for every seed, method and user."""
    items = np.asarray(new_ids, dtype=np.int64)
    for seed, prof in profiles_by_seed.items():
        item_unit = unit_rows(genre_onehot(movies, items, prof.genres))
        for method in METHODS:
            scores_all = unit_rows(prof.for_users(users, method)) @ item_unit.T
            for u, scores in zip(users, scores_all):
                yield seed, method, u, rank_new_movies(scores, items, exclude.get(u, set()),
                                                       tiebreak_order(seed, u, len(items)))


def run_split(profiles_by_seed: Mapping[int, Profiles], movies: pd.DataFrame, new_ids: Sequence[int],
              truth: Mapping[int, Set[int]], exclude: Mapping[int, Set[int]], split: str
              ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-user metrics (long) and per-seed coverage for every method on one split."""
    users = sorted(u for u, t in truth.items() if t)
    rows, recommended = [], {}
    for seed, method, u, recs in iter_recommendations(profiles_by_seed, movies, new_ids, users, exclude):
        recommended.setdefault((seed, method), set()).update(recs)
        rows.append({"split": split, "method": method, "seed": seed, "user_id": u, **per_user_metrics(recs, truth[u])})
    coverage = [{"split": split, "method": method, "seed": seed, "coverage": len(items) / len(new_ids)}
                for (seed, method), items in recommended.items()]
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def summarize(per_user: pd.DataFrame, coverage: pd.DataFrame, n_new: int) -> pd.DataFrame:
    per_seed = per_user.groupby(["split", "method", "seed"])[list(METRICS)].mean().join(
        coverage.set_index(["split", "method", "seed"]))
    out = per_seed.groupby(["split", "method"])[[*METRICS, "coverage"]].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out = out.reset_index()
    out["n_users"] = out.apply(lambda r: per_user.loc[(per_user.split == r.split) & (per_user.method == r.method),
                                                      "user_id"].nunique(), axis=1)
    out["n_new_movies"] = n_new
    split_order = {"val": 0, "test": 1}
    out = out.sort_values(["split", "method"], key=lambda s: s.map(split_order) if s.name == "split"
                          else s.map(METHODS.index), kind="mergesort")
    return out.reset_index(drop=True)


def diff_table(per_user: pd.DataFrame, n_bootstrap: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """Paired comparisons on one split (per-user metric averaged over seeds); Holm over the whole table."""
    averaged = per_user.groupby(["method", "user_id"])[list(DIFF_METRICS)].mean()
    rows = []
    for label, model, reference in COMPARISONS:
        for metric in DIFF_METRICS:
            stats = paired_comparison(averaged.loc[model, metric], averaged.loc[reference, metric], n_bootstrap, seed)
            ci = stats.pop("ci95_mean_diff")
            rows.append({"comparison": f"{model} - {reference}", "hypothesis": label, "metric": metric,
                         **stats, "ci95_low": ci[0], "ci95_high": ci[1]})
    for row, p in zip(rows, holm_adjust([r["p_value"] for r in rows])):
        row["p_holm"] = float(p)
        row["significant_holm"] = bool(p < ALPHA)
    columns = ["comparison", "hypothesis", "metric", "n_users", "model_mean", "reference_mean", "mean_diff",
               "ci95_low", "ci95_high", "median_diff", "frac_better", "frac_worse", "frac_tied", "rank_biserial",
               "wilcoxon_statistic", "p_value", "p_holm", "significant_holm"]
    return pd.DataFrame(rows).reindex(columns=columns)


# ----------------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="New-movie (genre-only) ranking experiment for H4.")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    return parser.parse_args()


def main() -> None:
    start = perf_counter()
    args = parse_args()
    split = {s: pd.read_parquet(args.processed_dir / f"{s}.parquet") for s in ("train", "val", "test")}
    _, movies = load_raw_movielens_metadata(args.data_dir)
    new_ids = new_movie_ids(movies)
    new_set = set(new_ids)
    train_r = reduced_train(split["train"], new_ids)
    print(f"new movies (year {NEW_YEAR}): {len(new_ids)}; train ratings removed: "
          f"{len(split['train']) - len(train_r)} of {len(split['train'])}; "
          f"users in reduced train: {train_r['user_id'].nunique()}", flush=True)

    profiles = {seed: Profiles(train_r, movies, seed) for seed in SEEDS}
    truth_val = rated_sets(split["val"], new_set, LIKE_THRESHOLD)
    truth_test = rated_sets(split["test"], new_set, LIKE_THRESHOLD)
    exclude_val = exclusions(split["train"], split["val"], new_ids, "val")
    exclude_test = exclusions(split["train"], split["val"], new_ids, "test")

    pu_val, cov_val = run_split(profiles, movies, new_ids, truth_val, exclude_val, "val")
    pu_test, cov_test = run_split(profiles, movies, new_ids, truth_test, exclude_test, "test")
    summary = summarize(pd.concat([pu_val, pu_test]), pd.concat([cov_val, cov_test]), len(new_ids))
    args.out.mkdir(parents=True, exist_ok=True)
    columns = ["split", "method", "n_users", "n_new_movies"] + [f"{m}_{s}" for m in (*METRICS, "coverage")
                                                                for s in ("mean", "std")]
    summary[columns].to_csv(args.out / "new_movies.csv", index=False)
    diff = diff_table(pu_test)
    diff.to_csv(args.out / "new_movies_diff.csv", index=False)
    print(summary[["split", "method", "n_users", "P@10_mean", "NDCG@10_mean"]].round(4).to_string(index=False))
    print(f"total time: {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
