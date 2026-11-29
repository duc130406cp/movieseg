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


def test_movies_search_includes_tmdb_and_source_filter():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    sample_vn = [
        {
            "movie_id": 1000101,
            "tmdb_id": 101,
            "title": "Mai (2024)",
            "original_title": "Mai",
            "genres": ["Drama", "Romance"],
            "tmdb_genres": ["Drama", "Romance"],
            "release_date": "2024-02-10",
            "release_status": "catalog",
            "is_vietnamese": True,
            "vote_average": 7.4,
            "vote_count": 120,
            "popularity": 45.0,
            "poster_url": "https://image.tmdb.org/t/p/w342/mai.jpg",
            "source": "tmdb",
            "fetched_at": "2026-11-30T00:00:00Z",
        },
        {
            "movie_id": 1000102,
            "tmdb_id": 102,
            "title": "Toy Story 4 (2019)",
            "original_title": "Toy Story 4",
            "genres": ["Animation", "Children's", "Comedy"],
            "tmdb_genres": ["Animation", "Comedy", "Family"],
            "release_date": "2019-06-21",
            "release_status": "now_showing",
            "is_vietnamese": False,
            "vote_average": 7.5,
            "vote_count": 9000,
            "popularity": 80.0,
            "poster_url": "https://image.tmdb.org/t/p/w342/ts4.jpg",
            "source": "tmdb",
            "fetched_at": "2026-11-30T00:00:00Z",
        },
    ]
    try:
        api.main.artifacts["vn_movies"] = sample_vn
        api.main.artifacts["vn_movies_dict"] = {m["movie_id"]: m for m in sample_vn}

        res_vn = client.get("/movies?q=Mai&limit=5")
        assert res_vn.status_code == 200
        vn_data = res_vn.json()
        assert vn_data["total"] >= 1
        assert any(m["movie_id"] == 1000101 and m["source"] == "tmdb" for m in vn_data["movies"])

        res_tmdb = client.get("/movies?q=Toy&source=tmdb&limit=5")
        assert res_tmdb.status_code == 200
        assert all(m["source"] == "tmdb" for m in res_tmdb.json()["movies"])
        assert any(m["movie_id"] == 1000102 and m["release_tag"] == "Đang chiếu" for m in res_tmdb.json()["movies"])

        res_ml = client.get("/movies?q=Toy&source=movielens&limit=5")
        assert res_ml.status_code == 200
        assert all(m["source"] == "movielens" for m in res_ml.json()["movies"])
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict


def test_cold_start_accepts_tmdb_movie_ids():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    prev_cm = api.main.artifacts.get("cluster_model")
    captured_vectors = []

    class RecordingClusterModel:
        def predict(self, X):
            captured_vectors.append(np.asarray(X, dtype=float))
            return np.zeros(len(X), dtype=int)

    sample_vn = [
        {
            "movie_id": 1000999,
            "tmdb_id": 999,
            "title": "Địa Đạo (2025)",
            "original_title": "Địa Đạo",
            "genres": ["Action", "Drama"],
            "tmdb_genres": ["Action", "Drama"],
            "release_status": "now_showing",
            "is_vietnamese": True,
            "source": "tmdb",
            "fetched_at": "2026-11-30T00:00:00Z",
        }
    ]
    try:
        api.main.artifacts["vn_movies"] = sample_vn
        api.main.artifacts["vn_movies_dict"] = {1000999: sample_vn[0]}
        api.main.artifacts["cluster_model"] = RecordingClusterModel()

        response = client.post(
            "/recommend/cold-start",
            json={"favorite_movie_ids": [1000999], "k": 3, "model": "cluster"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["predicted_cluster"] == 0
        assert len(data["recommendations"]) == 3
        assert len(captured_vectors) == 1
        vec = captured_vectors[0][0]
        assert np.isclose(vec.sum(), 1.0)
        all_genres = api.main.artifacts["all_genres"]
        if "Action" in all_genres:
            assert vec[all_genres.index("Action")] > 0
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict
        api.main.artifacts["cluster_model"] = prev_cm


def test_new_releases_priority_filtering_and_cluster_ranking():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    prev_cm = api.main.artifacts.get("cluster_model")
    prev_meta = api.main.artifacts.get("vn_movies_meta")
    all_genres = api.main.artifacts["all_genres"]

    class CentroidClusterModel:
        def __init__(self):
            c0 = np.zeros(len(all_genres), dtype=float)
            c1 = np.zeros(len(all_genres), dtype=float)
            if "Action" in all_genres:
                c0[all_genres.index("Action")] = 1.0
            if "Comedy" in all_genres:
                c1[all_genres.index("Comedy")] = 1.0
            self.cluster_centers_ = np.vstack([c0, c1])

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    sample_vn = [
        {
            "movie_id": 1000201,
            "tmdb_id": 201,
            "title": "Catalog Action Hit (2023)",
            "original_title": "Catalog Action Hit",
            "genres": ["Action"],
            "tmdb_genres": ["Action"],
            "release_date": "2023-05-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 8.8,
            "vote_count": 5000,
            "popularity": 200.0,
            "poster_url": "https://image.tmdb.org/t/p/w342/c1.jpg",
            "source": "tmdb",
            "fetched_at": "2026-11-30T00:00:00Z",
        },
        {
            "movie_id": 1000202,
            "tmdb_id": 202,
            "title": "Phim Việt Sắp Chiếu (2026)",
            "original_title": "Phim Việt Sắp Chiếu",
            "genres": ["Comedy"],
            "tmdb_genres": ["Comedy"],
            "release_date": "2026-12-20",
            "release_status": "coming_soon",
            "is_vietnamese": True,
            "vote_average": 0.0,
            "vote_count": 0,
            "popularity": 10.0,
            "poster_url": "https://image.tmdb.org/t/p/w342/c2.jpg",
            "source": "tmdb",
            "fetched_at": "2026-11-30T00:00:00Z",
        },
        {
            "movie_id": 1000203,
            "tmdb_id": 203,
            "title": "Đang Chiếu Hài (2026)",
            "original_title": "Đang Chiếu Hài",
            "genres": ["Comedy"],
            "tmdb_genres": ["Comedy"],
            "release_date": "2026-11-20",
            "release_status": "now_showing",
            "is_vietnamese": True,
            "vote_average": 7.0,
            "vote_count": 50,
            "popularity": 30.0,
            "poster_url": "https://image.tmdb.org/t/p/w342/c3.jpg",
            "source": "tmdb",
            "fetched_at": "2026-11-30T00:00:00Z",
        },
        {
            "movie_id": 1000204,
            "tmdb_id": 204,
            "title": "Đang Chiếu Hành Động (2026)",
            "original_title": "Đang Chiếu Hành Động",
            "genres": ["Action"],
            "tmdb_genres": ["Action"],
            "release_date": "2026-11-25",
            "release_status": "now_showing",
            "is_vietnamese": False,
            "vote_average": 7.0,
            "vote_count": 50,
            "popularity": 25.0,
            "poster_url": "https://image.tmdb.org/t/p/w342/c4.jpg",
            "source": "tmdb",
            "fetched_at": "2026-11-30T00:00:00Z",
        },
    ]

    try:
        api.main.artifacts["vn_movies"] = sample_vn
        api.main.artifacts["vn_movies_dict"] = {m["movie_id"]: m for m in sample_vn}
        api.main.artifacts["vn_movies_meta"] = {"fetched_at": "2026-11-30T00:00:00Z"}
        api.main.artifacts["cluster_model"] = CentroidClusterModel()

        # category=all for cluster 0 (Action): now_showing first (Action before Comedy), then coming_soon, then catalog
        res_all = client.get("/recommend/new-releases?cluster_id=0&category=all&k=4")
        assert res_all.status_code == 200
        body = res_all.json()
        recs = body["recommendations"]
        assert len(recs) == 4
        assert [r["tmdb_id"] for r in recs] == [204, 203, 202, 201]
        assert recs[0]["release_tag"] == "Đang chiếu"
        assert recs[2]["release_tag"] == "Sắp chiếu"
        assert recs[3]["release_tag"] is None
        assert body["tmdb_attribution"]

        # category=now_showing for cluster 1 (Comedy): Comedy now_showing comes first
        res_now = client.get("/recommend/new-releases?cluster_id=1&category=now_showing&k=5")
        assert res_now.status_code == 200
        now_recs = res_now.json()["recommendations"]
        assert [r["tmdb_id"] for r in now_recs] == [203, 204]

        # category=coming_soon
        res_soon = client.get("/recommend/new-releases?cluster_id=0&category=coming_soon&k=5")
        assert res_soon.status_code == 200
        assert [r["tmdb_id"] for r in res_soon.json()["recommendations"]] == [202]

        # category=vn
        res_vn = client.get("/recommend/new-releases?cluster_id=0&category=vn&k=5")
        assert res_vn.status_code == 200
        vn_recs = res_vn.json()["recommendations"]
        assert all(r["is_vietnamese"] for r in vn_recs)
        assert [r["tmdb_id"] for r in vn_recs] == [203, 202]

        # out-of-range cluster_id -> 404
        res_404 = client.get("/recommend/new-releases?cluster_id=99&category=all&k=5")
        assert res_404.status_code == 404

        # invalid category -> 422
        res_422 = client.get("/recommend/new-releases?category=invalid")
        assert res_422.status_code == 422
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict
        api.main.artifacts["cluster_model"] = prev_cm
        api.main.artifacts["vn_movies_meta"] = prev_meta
