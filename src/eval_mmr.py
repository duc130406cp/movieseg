"""Offline MMR trade-off evaluation on the canonical MovieLens 1M test split.

Evaluates ``cluster_popularity`` and ``global_mf`` (seed 0 artifacts in ``models/artifacts``)
across ``mmr_lambda`` values {1.0, 0.9, 0.8, 0.7, 0.5} using the shared ``src.recsys.evaluate``
protocol (6,017 test users, train+val exclusion, ``k=10``) and writes ``results/mmr_tradeoff.csv``
without touching frozen ``metrics.json`` or existing ``results/*.csv`` files.

Usage:
    python -m src.eval_mmr
"""
import argparse
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import joblib
import numpy as np
import pandas as pd

from src.recsys import evaluate
from src.rerank import (
    DEFAULT_MAX_PER_SERIES,
    ML_WEIGHTS,
    SERIES_CAP_MAX_LAMBDA,
    blend_similarity,
    candidate_pool_size,
    count_same_series,
    mmr_rerank,
    series_connector_prefixes,
    series_key,
    series_matrix,
    unit_rows,
)

DEFAULT_LAMBDAS = (1.0, 0.9, 0.85, 0.8, 0.75, 0.7, 0.55, 0.5)


def _build_movielens_similarity(model_dir: Path, global_mf_model: Any = None) -> Dict[str, Any]:
    """Build full item similarity and series matrices aligned to ``movies_meta.parquet``."""
    movies_df = pd.read_parquet(model_dir / "movies_meta.parquet")
    mids = [int(mid) for mid in movies_df["movie_id"].tolist()]
    titles = {int(row.movie_id): str(row.title) for row in movies_df[["movie_id", "title"]].itertuples(index=False)}
    movie_genres = {
        int(row.movie_id): set(str(row.genres).split("|")) - {""}
        for row in movies_df[["movie_id", "genres"]].itertuples(index=False)
    }
    all_genres = sorted({g for gs in movie_genres.values() for g in gs})
    genre_pos = {g: idx for idx, g in enumerate(all_genres)}

    n_items = len(mids)
    genre_mat = np.zeros((n_items, len(all_genres)), dtype=float)
    for row_idx, mid in enumerate(mids):
        for g in movie_genres[mid]:
            genre_mat[row_idx, genre_pos[g]] = 1.0

    known_prefixes = series_connector_prefixes([titles[mid] for mid in mids])
    keys = [series_key(titles[mid], known_prefixes=known_prefixes) for mid in mids]
    same_series_mat = series_matrix(keys)

    q_mat: Optional[np.ndarray] = None
    has_q: Optional[np.ndarray] = None
    raw_q_source = getattr(global_mf_model, "Q", None)
    item_to_idx = getattr(global_mf_model, "item_to_idx", None)
    if raw_q_source is not None and isinstance(item_to_idx, dict):
        raw_q = unit_rows(np.asarray(raw_q_source, dtype=float))
        q_row = {int(mid): int(idx) for mid, idx in item_to_idx.items()}
    else:
        q_path = model_dir / "global_mf" / "Q.npy"
        q_ids_path = model_dir / "global_mf" / "movie_ids.npy"
        if q_path.exists() and q_ids_path.exists():
            raw_q = unit_rows(np.load(q_path, allow_pickle=False))
            raw_q_ids = np.load(q_ids_path, allow_pickle=False)
            q_row = {int(mid): idx for idx, mid in enumerate(raw_q_ids)}
        else:
            raw_q = None
            q_row = {}

    if raw_q is not None:
        q_mat = np.zeros((n_items, raw_q.shape[1]), dtype=float)
        has_q = np.zeros(n_items, dtype=bool)
        for row_idx, mid in enumerate(mids):
            pos = q_row.get(mid)
            if pos is not None:
                q_mat[row_idx] = raw_q[pos]
                has_q[row_idx] = True

    sim_matrix = blend_similarity(q_mat, has_q, genre_mat, ML_WEIGHTS, keys)
    return {
        "mids": mids,
        "id_to_pos": {mid: idx for idx, mid in enumerate(mids)},
        "titles": titles,
        "movie_genres": movie_genres,
        "sim_matrix": sim_matrix,
        "same_series_mat": same_series_mat,
    }


def _pool_relevance(base_model: Any, user_id: int, pool_ids: List[int]) -> Optional[List[float]]:
    scorer = getattr(base_model, "_user_item_scores", None)
    user_map = getattr(base_model, "user_to_idx", None)
    item_map = getattr(base_model, "item_to_idx", None)
    if scorer is None or not isinstance(user_map, dict) or not isinstance(item_map, dict) or user_id not in user_map:
        return None
    if any(mid not in item_map for mid in pool_ids):
        return None
    scores = np.asarray(scorer(user_map[user_id]), dtype=float)
    return [float(scores[item_map[mid]]) for mid in pool_ids]


class MMRRerankedModel:
    """Recommender wrapper applying MMR re-ranking over precomputed top-M candidate pools."""

    def __init__(
        self,
        base_model: Any,
        lam: float,
        sim_matrix: np.ndarray,
        same_series_mat: np.ndarray,
        id_to_pos: Mapping[int, int],
        cached_pools: Optional[Dict[int, tuple]] = None,
    ):
        self.base_model = base_model
        self.lam = float(lam)
        self.sim_matrix = sim_matrix
        self.same_series_mat = same_series_mat
        self.id_to_pos = id_to_pos
        self.cached_pools = cached_pools if cached_pools is not None else {}
        self.last_recommendations: Dict[int, List[int]] = {}

    def predict_one(self, user_id: int, movie_id: int) -> float:
        return float(self.base_model.predict_one(user_id, movie_id))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.base_model.predict(df)

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[Set[int]] = None,
    ) -> List[int]:
        uid = int(user_id)
        pool_k = candidate_pool_size(k)
        cache_key = (uid, int(k), len(exclude_items or ()))
        entry = self.cached_pools.get(cache_key)
        if entry is None:
            pool_ids = [int(x) for x in self.base_model.recommend(uid, k=pool_k, exclude_items=exclude_items)]
            rel = _pool_relevance(self.base_model, uid, pool_ids)
            entry = (pool_ids, rel)
            self.cached_pools[cache_key] = entry
        else:
            pool_ids, rel = entry

        if self.lam >= 1.0:
            chosen = list(pool_ids[:k])
            self.last_recommendations[uid] = chosen
            return chosen

        pos_idx = [self.id_to_pos[mid] for mid in pool_ids if mid in self.id_to_pos]
        if len(pos_idx) != len(pool_ids):
            chosen = list(pool_ids[:k])
            self.last_recommendations[uid] = chosen
            return chosen

        sub_sim = self.sim_matrix[np.ix_(pos_idx, pos_idx)]
        same_series = None
        max_per_series = None
        if self.lam <= SERIES_CAP_MAX_LAMBDA:
            same_series = self.same_series_mat[np.ix_(pos_idx, pos_idx)]
            max_per_series = DEFAULT_MAX_PER_SERIES

        chosen = mmr_rerank(
            pool_ids,
            rel,
            sub_sim,
            k=k,
            lam=self.lam,
            pool_size=len(pool_ids),
            same_series=same_series,
            max_per_series=max_per_series,
        )
        self.last_recommendations[uid] = chosen
        return chosen


def evaluate_mmr_tradeoff(
    model_dir: Path = Path("models/artifacts"),
    processed_dir: Path = Path("data/processed"),
    out_path: Path = Path("results/mmr_tradeoff.csv"),
    lambdas: Sequence[float] = DEFAULT_LAMBDAS,
    k: int = 10,
) -> pd.DataFrame:
    t_start = perf_counter()
    train = pd.read_parquet(processed_dir / "train.parquet")
    val = pd.read_parquet(processed_dir / "val.parquet")
    test = pd.read_parquet(processed_dir / "test.parquet")
    train_plus_val = pd.concat([train, val], ignore_index=True)

    cluster_pop_model = joblib.load(model_dir / "cluster_popularity.joblib")
    global_mf_model = joblib.load(model_dir / "global_mf.joblib")

    sim_data = _build_movielens_similarity(model_dir, global_mf_model=global_mf_model)
    titles = sim_data["titles"]
    movie_genres = sim_data["movie_genres"]
    sim_matrix = sim_data["sim_matrix"]
    same_series_mat = sim_data["same_series_mat"]
    id_to_pos = sim_data["id_to_pos"]

    models_to_eval = [
        ("cluster_popularity", cluster_pop_model),
        ("global_mf", global_mf_model),
    ]

    n_eval_users = int(test.loc[test["rating"] >= 4.0, "user_id"].nunique())
    rows: List[Dict[str, Any]] = []

    for model_name, base_model in models_to_eval:
        cached_pools: Dict[tuple, tuple] = {}
        for lam in lambdas:
            t0 = perf_counter()
            wrapped = MMRRerankedModel(
                base_model=base_model,
                lam=float(lam),
                sim_matrix=sim_matrix,
                same_series_mat=same_series_mat,
                id_to_pos=id_to_pos,
                cached_pools=cached_pools,
            )
            metrics = evaluate(
                wrapped,
                train_plus_val,
                test,
                k=k,
                popularity_train=train,
                movie_genres=movie_genres,
            )
            mean_same_series = float(
                np.mean([count_same_series(recs, titles) for recs in wrapped.last_recommendations.values()])
            )
            elapsed = perf_counter() - t0
            ndcg_key = f"NDCG@{k}"
            row = {
                "model": model_name,
                "seed": 0,
                "mmr_lambda": float(lam),
                "series_cap_active": bool(lam < 1.0 and lam <= SERIES_CAP_MAX_LAMBDA),
                f"P@{k}": round(float(metrics[f"P@{k}"]), 4),
                f"R@{k}": round(float(metrics[f"R@{k}"]), 4),
                ndcg_key: round(float(metrics[ndcg_key]), 4),
                "coverage": round(float(metrics["coverage"]), 4),
                "diversity": round(float(metrics["diversity"]), 4),
                "novelty": round(float(metrics["novelty"]), 4),
                "mean_same_series": round(mean_same_series, 4),
                "n_eval_users": n_eval_users,
            }
            rows.append(row)
            print(
                f"  {model_name:18s} lam={lam:.2f} | {ndcg_key}={row[ndcg_key]:.4f} "
                f"Cov={row['coverage']*100:.2f}% Div={row['diversity']:.4f} "
                f"SameSeries={row['mean_same_series']:.4f} ({elapsed:.1f}s)",
                flush=True,
            )

    df = pd.DataFrame(rows)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved MMR trade-off results to {out_path} in {perf_counter() - t_start:.1f}s", flush=True)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MMR lambda trade-off on MovieLens 1M test split.")
    parser.add_argument("--model-dir", type=Path, default=Path("models/artifacts"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("results/mmr_tradeoff.csv"))
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(DEFAULT_LAMBDAS))
    parser.add_argument("--k", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_mmr_tradeoff(
        model_dir=args.model_dir,
        processed_dir=args.processed_dir,
        out_path=args.out,
        lambdas=args.lambdas,
        k=args.k,
    )
