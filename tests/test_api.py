from fastapi.testclient import TestClient
import pytest
from api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["artifacts_version"] == "v1"


def test_metrics_endpoint():
    response = client.get("/models/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "baseline" in data["models"]
    assert "RMSE" in data["models"]["baseline"]
    assert "global_mf" in data["models"]
    assert "cluster_aware_mf" in data["models"]


def test_user_cluster_endpoint():
    # User 1 is present in ML-1M sample
    response = client.get("/users/1/cluster")
    if response.status_code == 200:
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


def test_rules_endpoint():
    response = client.get("/rules?limit=5")
    assert response.status_code == 200
    data = response.json()
    assert "rules" in data

