import json

import numpy as np
import pandas as pd

from src.recsys import evaluate
from src.split import split_ratings
from src.train import _aggregate_metrics, _build_metrics


class ToyRecommender:
    def __init__(self, items):
        self.all_items = list(items)
        self.exclusions = {}
        self.recommendations = {}

    def predict(self, df):
        return np.full(len(df), 4.0)

    def recommend(self, user_id, k=10, exclude_items=None):
        excluded = set(exclude_items or set())
        self.exclusions[user_id] = excluded
        recommendations = [item for item in self.all_items if item not in excluded][:k]
        self.recommendations[user_id] = recommendations
        return recommendations


def test_split_is_disjoint_and_keeps_each_user_in_train():
    ratings = pd.DataFrame(
        [
            (user_id, movie_id, float((user_id + movie_id) % 5 + 1))
            for user_id in range(1, 5)
            for movie_id in range(1, 21)
        ],
        columns=["user_id", "movie_id", "rating"],
    )

    train, val, test = split_ratings(ratings, seed=42)
    train_pairs = set(map(tuple, train[["user_id", "movie_id"]].to_numpy()))
    val_pairs = set(map(tuple, val[["user_id", "movie_id"]].to_numpy()))
    test_pairs = set(map(tuple, test[["user_id", "movie_id"]].to_numpy()))

    assert train_pairs.isdisjoint(val_pairs)
    assert train_pairs.isdisjoint(test_pairs)
    assert val_pairs.isdisjoint(test_pairs)
    assert set(ratings["user_id"]) <= set(train["user_id"])


def test_evaluate_excludes_train_and_validation_movies():
    train = pd.DataFrame(
        [(1, 1, 5.0), (1, 2, 4.0), (2, 3, 5.0)],
        columns=["user_id", "movie_id", "rating"],
    )
    val = pd.DataFrame(
        [(1, 4, 4.0), (2, 5, 3.0)],
        columns=["user_id", "movie_id", "rating"],
    )
    test = pd.DataFrame(
        [(1, 6, 5.0), (2, 7, 4.0)],
        columns=["user_id", "movie_id", "rating"],
    )
    model = ToyRecommender(range(1, 9))

    metrics = evaluate(
        model,
        pd.concat([train, val], ignore_index=True),
        test,
        k=3,
        popularity_train=train,
        movie_genres={item: {"A" if item % 2 else "B"} for item in range(1, 9)},
    )

    assert model.exclusions[1] == {1, 2, 4}
    assert model.exclusions[2] == {3, 5}
    assert set(model.recommendations[1]).isdisjoint(model.exclusions[1])
    assert set(model.recommendations[2]).isdisjoint(model.exclusions[2])
    assert len(metrics) == 8
    for name in ("P@3", "R@3", "NDCG@3", "coverage", "diversity"):
        assert 0.0 <= metrics[name] <= 1.0


def test_metrics_json_schema(tmp_path):
    names = ("RMSE", "MAE", "P@10", "R@10", "NDCG@10", "coverage", "diversity", "novelty")
    metric_runs = {
        model: [{name: 0.5 for name in names} for _ in range(3)]
        for model in ("baseline", "global_mf", "cluster_aware_mf")
    }
    metrics = _build_metrics(metric_runs, n_eval_users=2)
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(metrics), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))

    assert set(loaded) == {"meta", "models"}
    assert loaded["meta"] == {
        "split_seed": 42,
        "model_seeds": [0, 1, 2],
        "k": 10,
        "n_eval_users": 2,
    }
    assert set(loaded["models"]) == {"baseline", "global_mf", "cluster_aware_mf"}
    for model_metrics in loaded["models"].values():
        assert set(model_metrics) == set(names)
        assert all(set(value) == {"mean", "std"} for value in model_metrics.values())


def test_aggregation_preserves_seed_variation_and_exact_zero_for_deterministic_model():
    metrics = _aggregate_metrics([
        {"deterministic": 0.734042413365518, "stochastic": value}
        for value in (1.0, 2.0, 3.0)
    ])
    assert metrics["deterministic"] == {"mean": 0.734042413365518, "std": 0.0}
    assert metrics["stochastic"] == {"mean": 2.0, "std": 1.0}
