from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np
import pandas as pd
from scipy import sparse


class ItemBasedCF:
    def __init__(
        self,
        k_neighbors: int = 20,
        min_common_users: int = 2,
    ):
        self.k_neighbors = k_neighbors
        self.min_common_users = min_common_users
        self.global_mean: float = 3.0
        self.user_means: Dict[int, float] = {}
        self.item_means: Dict[int, float] = {}
        self.user_ratings: Dict[int, Dict[int, float]] = {}
        self.item_similarities: Dict[int, Dict[int, float]] = {}
        self.all_items: List[int] = []
        self._popular_items_sorted: List[int] = []

    def fit(self, train_df: pd.DataFrame) -> "ItemBasedCF":
        self.global_mean = float(train_df["rating"].mean())
        self.all_items = sorted(train_df["movie_id"].unique().tolist())

        user_group = train_df.groupby("user_id")["rating"]
        self.user_means = user_group.mean().to_dict()

        item_group = train_df.groupby("movie_id")["rating"]
        self.item_means = item_group.mean().to_dict()

        self._popular_items_sorted = (
            train_df.groupby("movie_id")["rating"]
            .agg(["count", "mean"])
            .sort_values(by=["count", "mean"], ascending=False)
            .index.tolist()
        )

        for u, m, r in zip(train_df["user_id"], train_df["movie_id"], train_df["rating"]):
            if u not in self.user_ratings:
                self.user_ratings[u] = {}
            self.user_ratings[u][m] = float(r)

        unique_users = sorted(train_df["user_id"].unique())
        user_to_idx = {u: idx for idx, u in enumerate(unique_users)}
        item_to_idx = {m: idx for idx, m in enumerate(self.all_items)}

        n_users = len(unique_users)
        n_items = len(self.all_items)

        row_indices = [user_to_idx[u] for u in train_df["user_id"]]
        col_indices = [item_to_idx[m] for m in train_df["movie_id"]]
        centered_ratings = [
            float(r) - self.user_means[u]
            for u, r in zip(train_df["user_id"], train_df["rating"])
        ]

        norm_matrix = sparse.csr_matrix(
            (centered_ratings, (row_indices, col_indices)),
            shape=(n_users, n_items),
            dtype=np.float32,
        )

        squared_col_sums = np.asarray(norm_matrix.power(2).sum(axis=0)).flatten()
        col_norms = np.sqrt(squared_col_sums)
        inv_norms = np.zeros_like(col_norms, dtype=np.float32)
        valid_mask = col_norms > 1e-9
        inv_norms[valid_mask] = 1.0 / col_norms[valid_mask]

        norm_cols_matrix = norm_matrix.dot(sparse.diags(inv_norms))
        sim_matrix = norm_cols_matrix.T.dot(norm_cols_matrix).tocsr()

        support_matrix = sparse.csr_matrix(
            (np.ones(len(row_indices), dtype=np.int32), (row_indices, col_indices)),
            shape=(n_users, n_items),
        )
        co_occurrence = support_matrix.T.dot(support_matrix).tocsr()

        self.item_similarities = {}
        for m, i in item_to_idx.items():
            row_start = sim_matrix.indptr[i]
            row_end = sim_matrix.indptr[i + 1]
            cols = sim_matrix.indices[row_start:row_end]
            sims = sim_matrix.data[row_start:row_end]

            co_row_start = co_occurrence.indptr[i]
            co_row_end = co_occurrence.indptr[i + 1]
            co_dict = dict(
                zip(
                    co_occurrence.indices[co_row_start:co_row_end],
                    co_occurrence.data[co_row_start:co_row_end],
                )
            )

            valid_neighbors: List[Tuple[int, float]] = []
            for col_idx, sim_val in zip(cols, sims):
                if col_idx == i or sim_val <= 0.0:
                    continue
                if co_dict.get(col_idx, 0) < self.min_common_users:
                    continue
                neighbor_movie_id = self.all_items[col_idx]
                valid_neighbors.append((neighbor_movie_id, float(sim_val)))

            valid_neighbors.sort(key=lambda x: x[1], reverse=True)
            top_neighbors = dict(valid_neighbors[: self.k_neighbors])
            if top_neighbors:
                self.item_similarities[m] = top_neighbors

        return self

    def predict_one(self, user_id: int, movie_id: int) -> float:
        fallback = self.item_means.get(
            movie_id, self.user_means.get(user_id, self.global_mean)
        )
        user_history = self.user_ratings.get(user_id)
        if not user_history:
            return float(np.clip(fallback, 1.0, 5.0))

        neighbors = self.item_similarities.get(movie_id)
        if not neighbors:
            return float(np.clip(fallback, 1.0, 5.0))

        num = 0.0
        den = 0.0
        for rated_item, rating in user_history.items():
            if rated_item in neighbors:
                weight = neighbors[rated_item]
                num += weight * rating
                den += weight

        if den <= 1e-9:
            score = fallback
        else:
            score = num / den

        return float(np.clip(score, 1.0, 5.0))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array(
            [self.predict_one(u, m) for u, m in zip(df["user_id"], df["movie_id"])],
            dtype=np.float64,
        )

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[Set[int]] = None,
    ) -> List[int]:
        excluded = exclude_items or set()
        user_history = self.user_ratings.get(user_id, {})

        if not user_history:
            candidates = [m for m in self._popular_items_sorted if m not in excluded]
            return candidates[:k]

        item_scores: Dict[int, float] = {}
        for rated_item, rating in user_history.items():
            neighbors = self.item_similarities.get(rated_item, {})
            for cand_item, weight in neighbors.items():
                if cand_item in excluded:
                    continue
                if cand_item not in item_scores:
                    item_scores[cand_item] = self.predict_one(user_id, cand_item)

        sorted_scored = sorted(
            item_scores.items(), key=lambda x: x[1], reverse=True
        )
        recommended = [m for m, _ in sorted_scored[:k]]

        if len(recommended) < k:
            seen = set(recommended) | excluded
            for fallback_item in self._popular_items_sorted:
                if fallback_item not in seen:
                    recommended.append(fallback_item)
                    if len(recommended) == k:
                        break

        return recommended
