import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main
from api.main import app

client = TestClient(app)


class DummyModel:
    def __init__(self, items):
        self.all_items = list(items)

    def predict_one(self, user_id, movie_id):
        return 4.2

    def recommend(self, user_id, k=10, exclude_items=None):
        excluded = set(exclude_items or set())
        return [item for item in self.all_items if item not in excluded][:k]


class DummyClusterModel:
    def predict(self, X):
        return np.zeros(len(X), dtype=int)


class DummyClusterMF:
    def __init__(self, items):
        self.dummy = DummyModel(items)
        self.cluster_mf_models = {0: self.dummy}
        self.global_mf = self.dummy

    def predict_one(self, user_id, movie_id):
        return self.dummy.predict_one(user_id, movie_id)

    def recommend(self, user_id, k=10, exclude_items=None):
        return self.dummy.recommend(user_id, k=k, exclude_items=exclude_items)


@pytest.fixture(autouse=True)
def setup_mock_artifacts():
    if "metrics" not in api.main.artifacts or "models" not in api.main.artifacts["metrics"]:
        api.main.artifacts["metrics"] = {
            "meta": {"split_seed": 42, "model_seeds": [0, 1, 2], "k": 10, "n_eval_users": 100},
            "models": {
                "baseline": {"RMSE": {"mean": 0.91, "std": 0.01}},
                "global_mf": {"RMSE": {"mean": 0.89, "std": 0.01}},
                "cluster_aware_mf": {"RMSE": {"mean": 0.88, "std": 0.01}},
            },
        }
    if "movies_df" not in api.main.artifacts:
        movies_data = [
            {"movie_id": 1, "title": "Toy Story (1995)", "genres": "Animation|Children's"},
            {"movie_id": 2, "title": "Jumanji (1995)", "genres": "Adventure"},
            {"movie_id": 3, "title": "Toy Soldiers (1991)", "genres": "Action"},
            {"movie_id": 4, "title": "Heat (1995)", "genres": "Action|Crime"},
            {"movie_id": 5, "title": "Sabrina (1995)", "genres": "Comedy|Romance"},
        ]
        df_movies = pd.DataFrame(movies_data)
        api.main.artifacts["movies_df"] = df_movies
        api.main.artifacts["movies_dict"] = df_movies.set_index("movie_id").to_dict(orient="index")
        api.main.artifacts["all_genres"] = [
            "Action",
            "Adventure",
            "Animation",
            "Children's",
            "Comedy",
            "Crime",
            "Romance",
        ]

    if "users_dict" not in api.main.artifacts:
        api.main.artifacts["users_dict"] = {
            1: {
                "gender": "F",
                "age": 1,
                "age_desc": "Under 18",
                "occupation": 10,
                "occupation_desc": "K-12 student",
            }
        }
    if "user_clusters" not in api.main.artifacts:
        api.main.artifacts["user_clusters"] = {1: 0}
    if "cluster_profiles" not in api.main.artifacts:
        api.main.artifacts["cluster_profiles"] = pd.DataFrame(
            [{"cluster": 0, "user_count": 100, "top_genres": "Animation (40%), Comedy (30%)"}]
        )
    if "rules_df" not in api.main.artifacts:
        api.main.artifacts["rules_df"] = pd.DataFrame(
            [
                {
                    "antecedents": [1],
                    "consequents": [2],
                    "support": 0.05,
                    "confidence": 0.75,
                    "lift": 2.1,
                }
            ]
        )
    if "cluster_model" not in api.main.artifacts:
        api.main.artifacts["cluster_model"] = DummyClusterModel()
    if "baseline_model" not in api.main.artifacts:
        api.main.artifacts["baseline_model"] = DummyModel([1, 2, 3, 4, 5])
    if "global_mf" not in api.main.artifacts:
        api.main.artifacts["global_mf"] = DummyModel([1, 2, 3, 4, 5])
    if "cluster_mf" not in api.main.artifacts:
        api.main.artifacts["cluster_mf"] = DummyClusterMF([1, 2, 3, 4, 5])
    if "itemcf_model" not in api.main.artifacts:
        api.main.artifacts["itemcf_model"] = DummyModel([1, 2, 3, 4, 5])
    if "eda_stats" not in api.main.artifacts:
        api.main.artifacts["eda_stats"] = {
            "summary": {"total_ratings_train": 100, "total_users": 10, "total_movies": 20, "sparsity_pct": 50.0},
            "rating_distribution": [{"stars": 5, "count": 50, "percentage": 50.0}],
            "long_tail_top": [{"movie_id": 1, "title": "Toy Story", "rating_count": 50}],
            "top_genres": [{"genre": "Animation", "count": 50}],
            "demographics": {"gender_pct": {"M": 70.0, "F": 30.0}},
        }
    if "pca_sample_df" not in api.main.artifacts:
        api.main.artifacts["pca_sample_df"] = pd.DataFrame(
            [{"user_id": 1, "cluster": 0, "pca_x": 0.1, "pca_y": -0.2, "gender": "F", "age_desc": "Under 18", "occupation_desc": "Student"}]
        )
    if "cluster_rules_df" not in api.main.artifacts:
        api.main.artifacts["cluster_rules_df"] = pd.DataFrame(
            [
                {
                    "cluster_id": 0,
                    "antecedents": [1],
                    "consequents": [2],
                    "support": 0.08,
                    "confidence": 0.8,
                    "lift": 2.5,
                }
            ]
        )


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["artifacts_version"] == api.main.ARTIFACTS_VERSION


def test_metrics_endpoint():
    response = client.get("/models/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "baseline" in data["models"]
    assert "RMSE" in data["models"]["baseline"]
    assert "global_mf" in data["models"]
    assert "cluster_aware_mf" in data["models"]


def test_user_cluster_endpoint():
    response = client.get("/users/1/cluster")
    assert response.status_code == 200
    data = response.json()
    assert "cluster" in data
    assert "demographics" in data


def test_recommendations_endpoint():
    response = client.get("/users/1/recommendations?k=5&model=cluster")
    assert response.status_code == 200
    data = response.json()
    assert data["k"] == 5
    assert len(data["recommendations"]) == 5
    assert "title" in data["recommendations"][0]
    assert "reason" in data["recommendations"][0]
    assert data["recommendations"][0]["reason"]


def test_recommendations_itemcf_and_ncf():
    res_itemcf = client.get("/users/1/recommendations?k=3&model=itemcf")
    assert res_itemcf.status_code == 200
    assert res_itemcf.json()["model"] == "itemcf"

    had_ncf = "ncf_model" in api.main.artifacts
    prev_ncf = api.main.artifacts.get("ncf_model")
    try:
        api.main.artifacts["ncf_model"] = DummyModel([1, 2, 3, 4, 5])
        res_ncf = client.get("/users/1/recommendations?k=3&model=ncf")
        assert res_ncf.status_code == 200
        assert res_ncf.json()["model"] == "ncf"
        assert len(res_ncf.json()["recommendations"]) == 3
    finally:
        if had_ncf:
            api.main.artifacts["ncf_model"] = prev_ncf
        else:
            api.main.artifacts.pop("ncf_model", None)


def test_movies_endpoint():
    response = client.get("/movies?q=Toy&limit=5")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] > 0
    assert any("Toy Story" in m["title"] for m in data["movies"])


def test_cold_start_endpoint():
    payload = {"favorite_movie_ids": [1, 2], "k": 3}
    response = client.post("/recommend/cold-start", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_cluster" in data
    assert len(data["recommendations"]) == 3
    assert "reason" in data["recommendations"][0]
    assert data["recommendations"][0]["reason"]


def test_rules_endpoint():
    response = client.get("/rules?limit=5")
    assert response.status_code == 200
    data = response.json()
    assert "rules" in data


def test_latency_header():
    response = client.get("/health")
    assert response.status_code == 200
    assert "x-process-time-ms" in response.headers
    assert float(response.headers["x-process-time-ms"]) >= 0.0


def test_stats_eda_endpoint():
    response = client.get("/stats/eda")
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "rating_distribution" in data
    assert "top_genres" in data


def test_clusters_endpoint():
    response = client.get("/clusters")
    assert response.status_code == 200
    data = response.json()
    assert "total_clusters" in data
    assert "clusters" in data
    assert "pca_sample_points" in data


def test_rules_by_cluster_endpoint():
    response = client.get("/rules?cluster_id=0&limit=5")
    assert response.status_code == 200
    data = response.json()
    assert "rules" in data
    assert data["cluster_id"] == 0
