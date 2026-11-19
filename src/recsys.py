"""Evaluation conventions: liked means rating >= 4; test recommendations exclude
train plus validation items, while novelty popularity is calculated from train only.
The canonical split is 70/10/20 with seed 42.
"""

from typing import Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Set, Tuple
import numpy as np
import pandas as pd


class Recommender(Protocol):
    all_items: Sequence[int]

    def predict_one(self, user_id: int, movie_id: int) -> float: ...

    def predict(self, df: pd.DataFrame) -> np.ndarray: ...

    def recommend(
        self, user_id: int, k: int = 10, exclude_items: Optional[Set[int]] = None
    ) -> List[int]: ...


def compute_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def compute_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def compute_precision_recall_ndcg_at_k(
    recommendations_per_user: Dict[int, List[int]],
    ground_truth_per_user: Dict[int, Set[int]],
    k: int = 10,
) -> Dict[str, float]:
    precisions = []
    recalls = []
    ndcgs = []

    for user_id, rec_items in recommendations_per_user.items():
        truth = ground_truth_per_user.get(user_id, set())
        if not truth:
            continue

        top_k_recs = rec_items[:k]
        hits = [1 if item in truth else 0 for item in top_k_recs]
        num_hits = sum(hits)

        precision = num_hits / k
        recall = num_hits / len(truth)

        # DCG@K
        dcg = sum([hit / np.log2(idx + 2) for idx, hit in enumerate(hits)])
        # IDCG@K
        ideal_hits = [1] * min(k, len(truth))
        idcg = sum([1.0 / np.log2(idx + 2) for idx in range(len(ideal_hits))])
        ndcg = (dcg / idcg) if idcg > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        ndcgs.append(ndcg)

    return {
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def compute_catalog_coverage(
    recommendations_per_user: Dict[int, List[int]],
    all_movie_ids: Set[int],
    k: int = 10,
) -> float:
    if not all_movie_ids:
        return 0.0
    recommended_unique = set()
    for rec_items in recommendations_per_user.values():
        for item in rec_items[:k]:
            recommended_unique.add(item)
    return float(len(recommended_unique) / len(all_movie_ids))


def evaluate(
    model: Recommender,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = 10,
    users: Optional[Iterable[int]] = None,
    *,
    popularity_train: Optional[pd.DataFrame] = None,
    movie_genres: Optional[Mapping[int, Set[str]]] = None,
) -> Dict[str, float]:
    eligible_users = None if users is None else set(users)
    rating_rows = test if eligible_users is None else test[test["user_id"].isin(eligible_users)]
    predictions = model.predict(rating_rows)
    actual = rating_rows["rating"].to_numpy(dtype=float)
    rmse = compute_rmse(actual, predictions) if len(actual) else 0.0
    mae = compute_mae(actual, predictions) if len(actual) else 0.0

    positives = test[test["rating"] >= 4.0]
    if eligible_users is not None:
        positives = positives[positives["user_id"].isin(eligible_users)]
    truth = {
        int(user_id): set(group["movie_id"].astype(int))
        for user_id, group in positives.groupby("user_id")
    }
    exclusions = {
        int(user_id): set(group["movie_id"].astype(int))
        for user_id, group in train.groupby("user_id")
    }
    recommendations = {
        user_id: model.recommend(
            user_id, k=k, exclude_items=exclusions.get(user_id, set())
        )
        for user_id in truth
    }
    ranking = compute_precision_recall_ndcg_at_k(recommendations, truth, k=k)
    catalog = set(train["movie_id"].astype(int)) | set(test["movie_id"].astype(int))
    coverage = compute_catalog_coverage(recommendations, catalog, k=k)

    distances: List[float] = []
    for items in recommendations.values():
        genre_sets = [movie_genres.get(int(item), set()) for item in items[:k]] if movie_genres else []
        for left in range(len(genre_sets)):
            for right in range(left + 1, len(genre_sets)):
                union = genre_sets[left] | genre_sets[right]
                distance = 1.0 - len(genre_sets[left] & genre_sets[right]) / len(union) if union else 0.0
                distances.append(distance)
    diversity = float(np.mean(distances)) if distances else 0.0

    popularity_data = train if popularity_train is None else popularity_train
    n_users = popularity_data["user_id"].nunique()
    item_counts = popularity_data.groupby("movie_id")["user_id"].nunique()
    novelty_scores = [
        -np.log2(item_counts.get(item, 0) / n_users)
        for items in recommendations.values()
        for item in items[:k]
        if n_users and item_counts.get(item, 0) > 0
    ]
    novelty = float(np.mean(novelty_scores)) if novelty_scores else 0.0

    return {
        "RMSE": rmse,
        "MAE": mae,
        f"P@{k}": ranking[f"precision@{k}"],
        f"R@{k}": ranking[f"recall@{k}"],
        f"NDCG@{k}": ranking[f"ndcg@{k}"],
        "coverage": coverage,
        "diversity": diversity,
        "novelty": novelty,
    }


class BaselineModel:
    def __init__(self, damping: float = 10.0):
        self.damping = damping
        self.global_mean: float = 3.0
        self.user_bias: Dict[int, float] = {}
        self.item_bias: Dict[int, float] = {}
        self.all_items: List[int] = []

    def fit(self, train_df: pd.DataFrame) -> "BaselineModel":
        self.global_mean = float(train_df["rating"].mean())
        self.all_items = list(train_df["movie_id"].unique())

        # Regularized item bias: b_i = sum(r_ui - mu) / (N_i + damping)
        train_df = train_df.copy()
        train_df["diff"] = train_df["rating"] - self.global_mean

        item_group = train_df.groupby("movie_id")["diff"]
        item_sum = item_group.sum()
        item_cnt = item_group.count()
        self.item_bias = ((item_sum) / (item_cnt + self.damping)).to_dict()

        # Regularized user bias: b_u = sum(r_ui - mu - b_i) / (N_u + damping)
        train_df["item_b"] = train_df["movie_id"].map(self.item_bias).fillna(0.0)
        train_df["diff_user"] = train_df["diff"] - train_df["item_b"]
        user_group = train_df.groupby("user_id")["diff_user"]
        user_sum = user_group.sum()
        user_cnt = user_group.count()
        self.user_bias = ((user_sum) / (user_cnt + self.damping)).to_dict()

        return self

    def predict_one(self, user_id: int, movie_id: int) -> float:
        bu = self.user_bias.get(user_id, 0.0)
        bi = self.item_bias.get(movie_id, 0.0)
        score = self.global_mean + bu + bi
        return float(np.clip(score, 1.0, 5.0))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        preds = [self.predict_one(u, m) for u, m in zip(df["user_id"], df["movie_id"])]
        return np.array(preds)

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[Set[int]] = None,
    ) -> List[int]:
        exclude = exclude_items or set()
        candidate_items = [m for m in self.all_items if m not in exclude]
        scores = [(m, self.predict_one(user_id, m)) for m in candidate_items]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [m for m, _ in scores[:k]]

