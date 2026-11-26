"""Evaluation conventions: liked means rating >= 4; test recommendations exclude
train plus validation items, while novelty popularity is calculated from train only.
The canonical split is 70/10/20 with seed 42.
"""

from typing import Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Set, Tuple, Union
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

        dcg = sum([hit / np.log2(idx + 2) for idx, hit in enumerate(hits)])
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


def _per_user_frame(
    rating_rows: pd.DataFrame,
    predictions: np.ndarray,
    actual: np.ndarray,
    recommendations: Mapping[int, List[int]],
    truth: Mapping[int, Set[int]],
    k: int,
    movie_genres: Optional[Mapping[int, Set[str]]],
    item_counts: pd.Series,
    n_users: int,
) -> pd.DataFrame:
    """Per-user metrics with the same formulas as the aggregate in evaluate().

    One row per user that has test ratings or a liked test item. Ranking columns are NaN for
    users without liked items (they are not in the ranking evaluation), so the column mean of
    P@k / R@k / NDCG@k equals the aggregate. RMSE = sqrt(sum(sq_err_sum) / sum(n_test_ratings)).
    """
    err = actual - np.asarray(predictions, dtype=float)
    errors = pd.DataFrame(
        {"user_id": rating_rows["user_id"].astype(int).to_numpy(), "sq": err**2, "abs": np.abs(err)}
    )
    grouped = errors.groupby("user_id")
    rating_stats = pd.DataFrame(
        {
            "n_test_ratings": grouped.size(),
            "sq_err_sum": grouped["sq"].sum(),
            "abs_err_sum": grouped["abs"].sum(),
        }
    )

    rows = []
    for user_id, rec_items in recommendations.items():
        user_truth = truth.get(user_id, set())
        top_k = rec_items[:k]
        hits = [1 if item in user_truth else 0 for item in top_k]
        num_hits = sum(hits)
        dcg = sum([hit / np.log2(idx + 2) for idx, hit in enumerate(hits)])
        idcg = sum([1.0 / np.log2(idx + 2) for idx in range(min(k, len(user_truth)))])

        genre_sets = [movie_genres.get(int(item), set()) for item in top_k] if movie_genres else []
        distances = []
        for left in range(len(genre_sets)):
            for right in range(left + 1, len(genre_sets)):
                union = genre_sets[left] | genre_sets[right]
                distances.append(1.0 - len(genre_sets[left] & genre_sets[right]) / len(union) if union else 0.0)
        novelty_scores = [
            -np.log2(item_counts.get(item, 0) / n_users)
            for item in top_k
            if n_users and item_counts.get(item, 0) > 0
        ]
        rows.append(
            {
                "user_id": int(user_id),
                f"P@{k}": num_hits / k,
                f"R@{k}": num_hits / len(user_truth),
                f"NDCG@{k}": (dcg / idcg) if idcg > 0 else 0.0,
                "diversity": float(np.mean(distances)) if distances else np.nan,
                "novelty": float(np.mean(novelty_scores)) if novelty_scores else np.nan,
                "n_relevant": len(user_truth),
            }
        )
    ranking = pd.DataFrame(
        rows, columns=["user_id", f"P@{k}", f"R@{k}", f"NDCG@{k}", "diversity", "novelty", "n_relevant"]
    ).set_index("user_id")
    per_user = ranking.join(rating_stats, how="outer")
    per_user["n_test_ratings"] = per_user["n_test_ratings"].fillna(0).astype(int)
    per_user[["sq_err_sum", "abs_err_sum"]] = per_user[["sq_err_sum", "abs_err_sum"]].fillna(0.0)
    per_user["n_relevant"] = per_user["n_relevant"].fillna(0).astype(int)
    per_user = per_user.reset_index().rename(columns={"index": "user_id"}).sort_values("user_id")
    columns = ["user_id", f"P@{k}", f"R@{k}", f"NDCG@{k}", "diversity", "novelty",
               "n_test_ratings", "sq_err_sum", "abs_err_sum", "n_relevant"]
    return per_user[columns].reset_index(drop=True)


def evaluate(
    model: Recommender,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = 10,
    users: Optional[Iterable[int]] = None,
    *,
    popularity_train: Optional[pd.DataFrame] = None,
    movie_genres: Optional[Mapping[int, Set[str]]] = None,
    return_per_user: bool = False,
) -> Union[Dict[str, float], Tuple[Dict[str, float], pd.DataFrame]]:
    """Shared evaluation. ``train`` is the exclusion set (items never recommended to a user).

    With ``return_per_user=True`` returns ``(metrics, per_user_df)``; the metrics dict is
    unchanged. per_user_df columns: user_id, P@k, R@k, NDCG@k, diversity, novelty,
    n_test_ratings, sq_err_sum, abs_err_sum, n_relevant (see _per_user_frame).
    """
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

    metrics = {
        "RMSE": rmse,
        "MAE": mae,
        f"P@{k}": ranking[f"precision@{k}"],
        f"R@{k}": ranking[f"recall@{k}"],
        f"NDCG@{k}": ranking[f"ndcg@{k}"],
        "coverage": coverage,
        "diversity": diversity,
        "novelty": novelty,
    }
    if not return_per_user:
        return metrics
    per_user = _per_user_frame(
        rating_rows, predictions, actual, recommendations, truth, k, movie_genres, item_counts, n_users
    )
    return metrics, per_user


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

        train_df = train_df.copy()
        train_df["diff"] = train_df["rating"] - self.global_mean

        item_group = train_df.groupby("movie_id")["diff"]
        item_sum = item_group.sum()
        item_cnt = item_group.count()
        self.item_bias = ((item_sum) / (item_cnt + self.damping)).to_dict()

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



class MostPopModel:
    """Most-popular recommender: a non-personalised RANKING baseline.

    Item score = number of distinct users who rated the item >= ``like_threshold`` (default 4)
    in the training data passed to fit(); ties are broken by movie_id ascending. Every user gets
    the same list, minus ``exclude_items``.

    predict_one() returns the item's mean training rating (global training mean for unseen
    items). It exists only so that the shared evaluate() can run; MostPop is a ranking model
    and its RMSE/MAE are for reference only.
    """

    def __init__(self, like_threshold: float = 4.0):
        self.like_threshold = like_threshold
        self.global_mean: float = 3.0
        self.item_mean: Dict[int, float] = {}
        self.popularity: Dict[int, int] = {}
        self.ranked_items: List[int] = []
        self.all_items: List[int] = []

    def fit(self, train_df: pd.DataFrame) -> "MostPopModel":
        self.global_mean = float(train_df["rating"].mean())
        self.all_items = sorted(int(m) for m in train_df["movie_id"].unique())
        self.item_mean = {int(m): float(v) for m, v in train_df.groupby("movie_id")["rating"].mean().items()}
        likes = (
            train_df[train_df["rating"] >= self.like_threshold]
            .groupby("movie_id")["user_id"]
            .nunique()
            .reindex(self.all_items, fill_value=0)
        )
        self.popularity = {int(m): int(c) for m, c in likes.items()}
        ranking = pd.DataFrame({"movie_id": self.all_items, "score": likes.to_numpy()})
        ranking = ranking.sort_values(["score", "movie_id"], ascending=[False, True], kind="mergesort")
        self.ranked_items = [int(m) for m in ranking["movie_id"]]
        return self

    def predict_one(self, user_id: int, movie_id: int) -> float:
        return float(self.item_mean.get(int(movie_id), self.global_mean))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_one(u, m) for u, m in zip(df["user_id"], df["movie_id"])], dtype=float)

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[Set[int]] = None,
    ) -> List[int]:
        exclude = exclude_items or set()
        recs: List[int] = []
        for movie_id in self.ranked_items:
            if movie_id not in exclude:
                recs.append(movie_id)
                if len(recs) == k:
                    break
        return recs


class ClusterPopularityModel(MostPopModel):
    """B2: popularity blended between the user's cluster and the whole training set.

    score(u, i) = w * likes_c(i) / n_users(c) + (1 - w) * likes(i) / n_users
    where likes = number of distinct users who rated i >= ``like_threshold`` in train,
    c = c(u) is the user's cluster (fitted on train), n_users(c) the number of training users in
    that cluster and n_users the number of training users. Ties -> movie_id ascending.
    w = 0 gives exactly the MostPop ranking; users without a cluster get the MostPop ranking.
    predict_one() is inherited from MostPopModel (item mean rating; RMSE for reference only).
    """

    def __init__(self, w: float = 0.75, like_threshold: float = 4.0):
        super().__init__(like_threshold=like_threshold)
        self.w = float(w)
        self.user_clusters: Dict[int, int] = {}
        self.cluster_sizes: Dict[int, int] = {}
        self.cluster_ranked_items: Dict[int, List[int]] = {}

    def fit(self, train_df: pd.DataFrame, user_clusters: Optional[Mapping[int, int]] = None) -> "ClusterPopularityModel":
        super().fit(train_df)
        clusters = {} if user_clusters is None else {int(u): int(c) for u, c in user_clusters.items()}
        train_users = pd.Index(train_df["user_id"].unique()).astype(int)
        self.user_clusters = {u: clusters[u] for u in train_users if u in clusters}
        n_users = len(train_users)

        items = np.asarray(self.all_items, dtype=np.int64)
        global_share = np.array([self.popularity[m] for m in self.all_items], dtype=float) / n_users
        self.cluster_sizes = pd.Series(self.user_clusters).value_counts().sort_index().astype(int).to_dict()

        likes = train_df[train_df["rating"] >= self.like_threshold][["user_id", "movie_id"]].copy()
        likes["cluster"] = likes["user_id"].astype(int).map(self.user_clusters)
        likes = likes.dropna(subset=["cluster"])
        cluster_likes = likes.groupby(["cluster", "movie_id"])["user_id"].nunique()

        self.cluster_ranked_items = {}
        for cluster, size in self.cluster_sizes.items():
            counts = (
                cluster_likes.xs(cluster, level="cluster").reindex(items, fill_value=0).to_numpy(dtype=float)
                if cluster in cluster_likes.index.get_level_values("cluster")
                else np.zeros(len(items))
            )
            score = self.w * (counts / size) + (1.0 - self.w) * global_share
            order = np.lexsort((items, -score))  # primary: score desc, secondary: movie_id asc
            self.cluster_ranked_items[int(cluster)] = [int(m) for m in items[order]]
        return self

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_items: Optional[Set[int]] = None,
    ) -> List[int]:
        exclude = exclude_items or set()
        cluster = self.user_clusters.get(int(user_id))
        ranked = self.cluster_ranked_items.get(cluster, self.ranked_items)
        recs: List[int] = []
        for movie_id in ranked:
            if movie_id not in exclude:
                recs.append(movie_id)
                if len(recs) == k:
                    break
        return recs
