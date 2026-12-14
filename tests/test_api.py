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


def test_existing_user_recommendations_exclude_watched_and_truthful_rules():
    prev_itemcf = api.main.artifacts.get("itemcf_model")
    prev_rules = api.main.artifacts.get("rules_df")
    prev_crules = api.main.artifacts.get("cluster_rules_df")

    class HistoryDummyModel(DummyModel):
        def __init__(self, items, user_ratings):
            super().__init__(items)
            self.user_ratings = user_ratings

    try:
        # Rule: liking movie 1 -> recommends movie 2
        rule_df = pd.DataFrame(
            [{"antecedents": [1], "consequents": [2], "support": 0.08, "confidence": 0.8, "lift": 2.5}]
        )
        crule_df = pd.DataFrame(
            [{"cluster_id": 0, "antecedents": [1], "consequents": [2], "support": 0.08, "confidence": 0.8, "lift": 2.5}]
        )
        api.main.artifacts["rules_df"] = rule_df
        api.main.artifacts["cluster_rules_df"] = crule_df

        # Case A: user 1 watched movie 1 (liked: 5.0) and movie 3 (disliked: 2.0)
        api.main.artifacts["itemcf_model"] = HistoryDummyModel([1, 2, 3, 4, 5], {1: {1: 5.0, 3: 2.0}})
        res = client.get("/users/1/recommendations?k=5&model=itemcf")
        assert res.status_code == 200
        body = res.json()
        rec_ids = [r["movie_id"] for r in body["recommendations"]]
        assert 1 not in rec_ids and 3 not in rec_ids
        assert body["excluded_watched_count"] == 2
        rec_by_id = {r["movie_id"]: r for r in body["recommendations"]}
        assert 2 in rec_by_id
        assert rec_by_id[2].get("matched_rule") is not None
        assert rec_by_id[2]["matched_rule"]["antecedent_ids"] == [1]

        # Case B: user 1 did NOT like movie 1 (rated only movie 3 with 5.0) -> MUST NOT hallucinate rule [1] -> [2]
        api.main.artifacts["itemcf_model"] = HistoryDummyModel([1, 2, 3, 4, 5], {1: {3: 5.0}})
        res_no_rule = client.get("/users/1/recommendations?k=5&model=itemcf")
        assert res_no_rule.status_code == 200
        rec_by_id_b = {r["movie_id"]: r for r in res_no_rule.json()["recommendations"]}
        assert 2 in rec_by_id_b
        assert "matched_rule" not in rec_by_id_b[2]
        assert "Luật kết hợp" not in rec_by_id_b[2]["reason"]
    finally:
        api.main.artifacts["itemcf_model"] = prev_itemcf
        api.main.artifacts["rules_df"] = prev_rules
        api.main.artifacts["cluster_rules_df"] = prev_crules


def test_user_history_endpoint():
    prev_itemcf = api.main.artifacts.get("itemcf_model")

    class HistoryDummyModel(DummyModel):
        def __init__(self, items, user_ratings):
            super().__init__(items)
            self.user_ratings = user_ratings

    try:
        api.main.artifacts["itemcf_model"] = HistoryDummyModel(
            [1, 2, 3, 4, 5], {1: {1: 5.0, 2: 4.0, 3: 2.0}}
        )
        res = client.get("/users/1/history?limit=5")
        assert res.status_code == 200
        body = res.json()
        assert body["user_id"] == 1
        assert body["total_rated"] == 3
        assert body["liked_count"] == 2
        assert len(body["top_movies"]) == 3
        assert body["top_movies"][0]["movie_id"] == 1
        assert body["top_movies"][0]["rating"] == 5.0

        res_404 = client.get("/users/999999/history")
        assert res_404.status_code == 404
    finally:
        api.main.artifacts["itemcf_model"] = prev_itemcf


def test_movies_unified_search_ranking_and_no_fuzzy_pollution():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    sample_vn = [
        {
            "movie_id": 1000501,
            "tmdb_id": 501,
            "title": "Mai (2024)",
            "original_title": "Mai",
            "english_title": "Mai",
            "genres": ["Drama", "Romance"],
            "release_status": "catalog",
            "is_vietnamese": True,
            "vote_average": 7.2,
            "vote_count": 20,
            "popularity": 25.0,
        },
        {
            "movie_id": 1000502,
            "tmdb_id": 502,
            "title": "Doraemon: Nobita và Đảo Kho Báu (2026)",
            "original_title": "Doraemon",
            "english_title": "Doraemon: Nobita",
            "genres": ["Animation", "Children's"],
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 7.5,
            "vote_count": 100,
            "popularity": 40.0,
        },
    ]
    try:
        api.main.artifacts["vn_movies"] = sample_vn
        api.main.artifacts["vn_movies_dict"] = {m["movie_id"]: m for m in sample_vn}

        res_mai = client.get("/movies?q=Mai&limit=5")
        assert res_mai.status_code == 200
        assert res_mai.json()["movies"][0]["movie_id"] == 1000501

        res_dora = client.get("/movies?q=Doraemon&limit=5")
        assert res_dora.status_code == 200
        movies = res_dora.json()["movies"]
        assert len(movies) == 1
        assert movies[0]["movie_id"] == 1000502
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict


def test_new_releases_personalized_full_catalog_and_genre_rules():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    prev_gr = api.main.artifacts.get("genre_rules_df")
    sample_vn = [
        {
            "movie_id": 1000601,
            "tmdb_id": 601,
            "title": "Selected Anime (2022)",
            "original_title": "Selected Anime",
            "english_title": "Selected Anime",
            "original_language": "ja",
            "genres": ["Animation", "Fantasy"],
            "tmdb_genres": ["Animation", "Fantasy"],
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 8.4,
            "vote_count": 5000,
            "popularity": 90.0,
            "overview": "A magical spirit adventure in Tokyo.",
        },
        {
            "movie_id": 1000602,
            "tmdb_id": 602,
            "title": "Unrelated Now Showing Action (2026)",
            "original_title": "Unrelated Now Showing Action",
            "english_title": "Unrelated Now Showing Action",
            "original_language": "en",
            "genres": ["Action", "Crime"],
            "tmdb_genres": ["Action", "Crime"],
            "release_status": "now_showing",
            "is_vietnamese": False,
            "vote_average": 6.1,
            "vote_count": 40,
            "popularity": 15.0,
            "overview": "A bank heist shootout in Miami.",
        },
        {
            "movie_id": 1000603,
            "tmdb_id": 603,
            "title": "Acclaimed Ghibli Anime (2025)",
            "original_title": "Acclaimed Ghibli Anime",
            "english_title": "Acclaimed Ghibli Anime",
            "original_language": "ja",
            "genres": ["Animation", "Children's", "Fantasy"],
            "tmdb_genres": ["Animation", "Family", "Fantasy"],
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 8.6,
            "vote_count": 12000,
            "popularity": 120.0,
            "overview": "A magical spirit adventure with mythical creatures.",
        },
        {
            "movie_id": 1000604,
            "tmdb_id": 604,
            "title": "Zero Vote Obscure Anime (2024)",
            "original_title": "Zero Vote Obscure Anime",
            "english_title": "Zero Vote Obscure Anime",
            "original_language": "ja",
            "genres": ["Animation", "Fantasy"],
            "tmdb_genres": ["Animation", "Fantasy"],
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 0.0,
            "vote_count": 0,
            "popularity": 1.0,
            "overview": "",
        },
    ]
    sample_genre_rules = pd.DataFrame(
        [
            {
                "antecedents": ["Animation"],
                "consequents": ["Children's"],
                "support": 0.095,
                "confidence": 0.76,
                "lift": 4.36,
            }
        ]
    )
    try:
        api.main.artifacts["vn_movies"] = sample_vn
        api.main.artifacts["vn_movies_dict"] = {m["movie_id"]: m for m in sample_vn}
        api.main.artifacts["genre_rules_df"] = sample_genre_rules

        res = client.get("/recommend/new-releases?category=all&k=5&favorite_movie_ids=1000601")
        assert res.status_code == 200
        body = res.json()
        assert body["personalized"] is True
        assert body["algorithm"] == "personal_blend_tmdb"
        recs = body["recommendations"]
        rec_ids = [r["movie_id"] for r in recs]
        # Selected favorite must be excluded
        assert 1000601 not in rec_ids
        # Catalog acclaimed anime must rank #1 ahead of unrelated now_showing and zero-vote title
        assert rec_ids[0] == 1000603
        assert rec_ids.index(1000603) < rec_ids.index(1000602)
        assert rec_ids.index(1000603) < rec_ids.index(1000604)
        # Genre rule Animation -> Children's must be attached truthfully
        assert recs[0].get("genre_rule") is not None
        assert recs[0]["genre_rule"]["antecedents"] == ["Animation"]
        assert recs[0]["genre_rule"]["consequents"] == ["Children's"]
        assert "Luật thể loại" in recs[0]["reason"]
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict
        api.main.artifacts["genre_rules_df"] = prev_gr


def test_cold_start_cluster_popularity_respects_cluster_and_damps_ratings():
    prev_cp = api.main.artifacts.get("cluster_popularity")
    prev_mp = api.main.artifacts.get("most_popular_model")
    prev_cm = api.main.artifacts.get("cluster_model")
    prev_bm = api.main.artifacts.get("baseline_model")

    class FakeClusterPop:
        def __init__(self):
            self.global_mean = 3.5
            self.popularity = {1: 500, 2: 400, 3: 1, 4: 350, 5: 200}
            self.item_mean = {1: 4.3, 2: 4.0, 3: 5.0, 4: 4.2, 5: 3.9}
            self.ranked_items = [1, 2, 4, 5, 3]
            self.cluster_ranked_items = {0: [4, 2, 1, 5, 3]}

        def predict_one(self, user_id, movie_id):
            return self.item_mean.get(movie_id, self.global_mean)

        def recommend(self, user_id, k=10, exclude_items=None):
            ex = set(exclude_items or set())
            return [m for m in self.ranked_items if m not in ex][:k]

    try:
        fake_cp = FakeClusterPop()
        api.main.artifacts["cluster_popularity"] = fake_cp
        api.main.artifacts["most_popular_model"] = fake_cp
        api.main.artifacts["cluster_model"] = DummyClusterModel()
        api.main.artifacts["baseline_model"] = None

        # Movie 3 has raw item_mean=5.0 with only 1 like -> must be Bayesian-damped below 4.5, and
        # Movie 4 (Action, top of cluster 0) must beat obscure Movie 3 when selecting Action/Adventure favorites
        res = client.post(
            "/recommend/cold-start",
            json={"favorite_movie_ids": [2], "k": 4, "model": "cluster_popularity"},
        )
        assert res.status_code == 200
        recs = res.json()["recommendations"]
        rec_by_id = {r["movie_id"]: r for r in recs}
        assert 2 not in rec_by_id
        if 3 in rec_by_id:
            assert rec_by_id[3]["predicted_rating"] < 4.5

        # Empty, unknown, or partially invalid favorite_movie_ids must return 422 cleanly
        res_empty = client.post(
            "/recommend/cold-start",
            json={"favorite_movie_ids": [], "k": 3, "model": "cluster_popularity"},
        )
        assert res_empty.status_code == 422
        res_unknown = client.post(
            "/recommend/cold-start",
            json={"favorite_movie_ids": [999999], "k": 3, "model": "cluster_popularity"},
        )
        assert res_unknown.status_code == 422
        res_partial = client.post(
            "/recommend/cold-start",
            json={"favorite_movie_ids": [2, 999999], "k": 3, "model": "cluster_popularity"},
        )
        assert res_partial.status_code == 422
    finally:
        api.main.artifacts["cluster_popularity"] = prev_cp
        api.main.artifacts["most_popular_model"] = prev_mp
        api.main.artifacts["cluster_model"] = prev_cm
        api.main.artifacts["baseline_model"] = prev_bm


def test_movies_search_punctuation_and_fast_typo_matching():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    sample_vn = [
        {
            "movie_id": 1000701,
            "tmdb_id": 701,
            "title": "Người Nhện (2002)",
            "original_title": "Spider-Man",
            "english_title": "Spider-Man",
            "genres": ["Action", "Sci-Fi"],
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 7.3,
            "vote_count": 18000,
            "popularity": 80.0,
        },
        {
            "movie_id": 1000702,
            "tmdb_id": 702,
            "title": "Robot Biết Yêu (2008)",
            "original_title": "WALL·E",
            "english_title": "WALL·E",
            "genres": ["Animation", "Sci-Fi"],
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 8.1,
            "vote_count": 19000,
            "popularity": 70.0,
        },
        {
            "movie_id": 1000703,
            "tmdb_id": 703,
            "title": "Hố Đen Tử Thần (2014)",
            "original_title": "Interstellar",
            "english_title": "Interstellar",
            "genres": ["Adventure", "Drama", "Sci-Fi"],
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 8.4,
            "vote_count": 35000,
            "popularity": 120.0,
        },
    ]
    try:
        api.main.artifacts["vn_movies"] = sample_vn
        api.main.artifacts["vn_movies_dict"] = {m["movie_id"]: m for m in sample_vn}

        # Space vs hyphen in Spider-Man
        res_sm = client.get("/movies?q=spider man&source=tmdb&limit=5")
        assert res_sm.status_code == 200
        assert [m["movie_id"] for m in res_sm.json()["movies"]] == [1000701]

        # Space or hyphen vs middle-dot in WALL·E
        for q in ("wall e", "wall-e"):
            res_we = client.get("/movies", params={"q": q, "source": "tmdb", "limit": 5})
            assert res_we.status_code == 200
            assert [m["movie_id"] for m in res_we.json()["movies"]] == [1000702]

        # Typo fallback matches Interstellar
        res_typo = client.get("/movies?q=Interstelar&source=tmdb&limit=5")
        assert res_typo.status_code == 200
        assert [m["movie_id"] for m in res_typo.json()["movies"]] == [1000703]

        # Punctuation-only query does not fall back to browse list
        res_punct = client.get("/movies?q=!!!&source=tmdb&limit=5")
        assert res_punct.status_code == 200
        assert res_punct.json()["movies"] == []
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict


def test_duplicate_favorite_ids_invariance_cold_start_and_new_releases():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    sample_vn = [
        {
            "movie_id": 1000801,
            "tmdb_id": 801,
            "title": "Mai (2024)",
            "original_title": "Mai",
            "english_title": "Mai",
            "original_language": "vi",
            "genres": ["Drama", "Romance"],
            "tmdb_genres": ["Drama", "Romance"],
            "release_status": "catalog",
            "is_vietnamese": True,
            "vote_average": 7.2,
            "vote_count": 20,
            "popularity": 2.5,
        },
        {
            "movie_id": 1000802,
            "tmdb_id": 802,
            "title": "Good VN Romance (2023)",
            "original_title": "Good VN Romance",
            "english_title": "Good VN Romance",
            "original_language": "vi",
            "genres": ["Drama", "Romance"],
            "tmdb_genres": ["Drama", "Romance"],
            "release_status": "catalog",
            "is_vietnamese": True,
            "vote_average": 6.8,
            "vote_count": 16,
            "popularity": 1.5,
        },
        {
            "movie_id": 1000803,
            "tmdb_id": 803,
            "title": "Bad Low-Vote VN Romance (2014)",
            "original_title": "Bad Low-Vote VN Romance",
            "english_title": "Bad Low-Vote VN Romance",
            "original_language": "vi",
            "genres": ["Drama", "Romance"],
            "tmdb_genres": ["Drama", "Romance"],
            "release_status": "catalog",
            "is_vietnamese": True,
            "vote_average": 3.6,
            "vote_count": 4,
            "popularity": 1.5,
        },
    ]
    try:
        api.main.artifacts["vn_movies"] = sample_vn
        api.main.artifacts["vn_movies_dict"] = {m["movie_id"]: m for m in sample_vn}

        # Cold-start deduplication invariance
        cs_single = client.post(
            "/recommend/cold-start",
            json={"favorite_movie_ids": [1, 4], "k": 3, "model": "cluster"},
        ).json()
        cs_dup = client.post(
            "/recommend/cold-start",
            json={"favorite_movie_ids": [1, 1, 1, 4], "k": 3, "model": "cluster"},
        ).json()
        assert cs_single["predicted_cluster"] == cs_dup["predicted_cluster"]
        assert [r["movie_id"] for r in cs_single["recommendations"]] == [
            r["movie_id"] for r in cs_dup["recommendations"]
        ]

        # New-releases deduplication invariance + low-vote bad rating does not beat good rating
        nr_single = client.get(
            "/recommend/new-releases?category=all&k=5&favorite_movie_ids=1000801"
        ).json()
        nr_dup = client.get(
            "/recommend/new-releases?category=all&k=5&favorite_movie_ids=1000801,1000801,1000801"
        ).json()
        assert nr_single["n_favorites_used"] == 1
        assert nr_dup["n_favorites_used"] == 1
        assert [r["movie_id"] for r in nr_single["recommendations"]] == [1000802, 1000803]
        assert [r["movie_id"] for r in nr_dup["recommendations"]] == [1000802, 1000803]
        assert api.main._tmdb_bayesian_quality(3.6, 4, "catalog") < 0.50
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict


def test_unknown_user_recommendations_returns_404():
    res = client.get("/users/999999/recommendations?k=5&model=cluster")
    assert res.status_code == 404


# ---------------------------------------------------------------- MMR re-ranking (mmr_lambda)
def _conan_catalog():
    sample = []
    for i in range(12):
        is_conan = i < 4
        sample.append({
            "movie_id": 1_000_900 + i,
            "tmdb_id": 900 + i,
            "title": f"Thám Tử Lừng Danh Conan: Vụ Án Số {i} (2025)" if is_conan else f"Phim Khác Số {i} (2025)",
            "original_title": f"Conan {i}" if is_conan else f"Other {i}",
            "genres": ["Animation", "Crime"] if is_conan else (["Comedy"] if i % 2 else ["Action", "Adventure"]),
            "tmdb_genres": ["Animation", "Mystery"] if is_conan else ["Comedy"],
            "release_date": "2025-04-01",
            "release_status": "now_showing",
            "is_vietnamese": False,
            "original_language": "ja" if is_conan else "en",
            "overview": "Conan detective mystery case" if is_conan else f"different story number {i}",
            "vote_average": 8.0 - 0.1 * i,
            "vote_count": 1000 - 10 * i,
            "popularity": 100.0 - i,
            "source": "tmdb",
        })
    return sample


@pytest.mark.parametrize("bad", ["-0.1", "1.5", "abc"])
def test_mmr_lambda_out_of_range_returns_422(bad):
    assert client.get(f"/users/1/recommendations?k=5&model=cluster&mmr_lambda={bad}").status_code == 422
    assert client.get(f"/recommend/new-releases?k=5&mmr_lambda={bad}").status_code == 422
    payload = {"favorite_movie_ids": [1, 2], "k": 3, "mmr_lambda": bad}
    assert client.post("/recommend/cold-start", json=payload).status_code == 422


def test_mmr_lambda_one_equals_default_on_all_endpoints():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    try:
        sample = _conan_catalog()
        api.main.artifacts["vn_movies"] = sample
        api.main.artifacts["vn_movies_dict"] = {m["movie_id"]: m for m in sample}
        pairs = [
            (client.get("/users/1/recommendations?k=5&model=cluster"),
             client.get("/users/1/recommendations?k=5&model=cluster&mmr_lambda=1.0")),
            (client.post("/recommend/cold-start", json={"favorite_movie_ids": [1, 2], "k": 3}),
             client.post("/recommend/cold-start", json={"favorite_movie_ids": [1, 2], "k": 3, "mmr_lambda": 1.0})),
            (client.get("/recommend/new-releases?k=5"),
             client.get("/recommend/new-releases?k=5&mmr_lambda=1")),
            (client.get("/recommend/new-releases?k=5&favorite_movie_ids=1000900"),
             client.get("/recommend/new-releases?k=5&favorite_movie_ids=1000900&mmr_lambda=1.0")),
        ]
        for default, explicit in pairs:
            assert default.status_code == explicit.status_code == 200
            assert default.json() == explicit.json()
            assert default.json()["mmr_lambda"] == 1.0
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict


def test_mmr_lambda_055_keeps_k_and_excludes_watched():
    prev_itemcf = api.main.artifacts.get("itemcf_model")

    class HistoryDummyModel(DummyModel):
        def __init__(self, items, user_ratings):
            super().__init__(items)
            self.user_ratings = user_ratings

    try:
        items = sorted(api.main.artifacts["movies_dict"])[:60]
        watched = items[:2]
        k = min(5, len(items) - len(watched))
        api.main.artifacts["itemcf_model"] = HistoryDummyModel(items, {1: {watched[0]: 5.0, watched[1]: 2.0}})
        res = client.get(f"/users/1/recommendations?k={k}&model=itemcf&mmr_lambda=0.55")
        assert res.status_code == 200
        body = res.json()
        rec_ids = [r["movie_id"] for r in body["recommendations"]]
        assert len(rec_ids) == k == len(set(rec_ids))
        assert not set(rec_ids) & set(watched)
        assert body["mmr_lambda"] == pytest.approx(0.55)
    finally:
        api.main.artifacts["itemcf_model"] = prev_itemcf

    res_cs = client.post("/recommend/cold-start", json={"favorite_movie_ids": [1, 2], "k": 3, "mmr_lambda": 0.55})
    assert res_cs.status_code == 200
    cs_ids = [r["movie_id"] for r in res_cs.json()["recommendations"]]
    assert len(cs_ids) == 3 == len(set(cs_ids)) and not {1, 2} & set(cs_ids)


def test_mmr_new_releases_diversifies_series_per_block():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    try:
        sample = _conan_catalog()
        api.main.artifacts["vn_movies"] = sample
        api.main.artifacts["vn_movies_dict"] = {m["movie_id"]: m for m in sample}
        url = "/recommend/new-releases?k=3&category=all&favorite_movie_ids=1000900"
        base = client.get(url).json()["recommendations"]
        diverse = client.get(url + "&mmr_lambda=0.3").json()["recommendations"]
        n_conan = lambda recs: sum("Conan" in r["title"] for r in recs)
        assert n_conan(base) == 3                       # the 3 other Conan films fill the top-3
        assert n_conan(diverse) < 3 and len(diverse) == 3
        assert 1000900 not in {r["movie_id"] for r in diverse}
        assert all(r["source"] == "tmdb" for r in diverse)
        assert api.main._tmdb_sim_branch() in {"embedding", "tfidf_overview", "genre_only"}
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict


def test_mmr_new_releases_caps_harry_potter_conan_and_localized_series_at_075():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    sample = []
    hp_titles = [
        ("Harry Potter và Hòn Đá Phù Thủy (2001)", "Harry Potter and the Philosopher's Stone"),
        ("Harry Potter và Căn Phòng Bí Mật (2002)", "Harry Potter and the Chamber of Secrets"),
        ("Harry Potter và Tù Nhân Azkaban (2004)", "Harry Potter and the Prisoner of Azkaban"),
        ("Harry Potter và Chiếc Cốc Lửa (2005)", "Harry Potter and the Goblet of Fire"),
        ("Harry Potter và Mệnh Lệnh Phượng Hoàng (2007)", "Harry Potter and the Order of the Phoenix"),
    ]
    kfp_titles = [
        ("Kung Fu Gấu Trúc (2008)", "Kung Fu Panda"),
        ("Kung Fu Gấu Trúc 2 (2011)", "Kung Fu Panda 2"),
        ("Kung Fu Panda 3 (2016)", "Kung Fu Panda 3"),
        ("Kung Fu Panda 4 (2024)", "Kung Fu Panda 4"),
    ]
    for i, (t, ot) in enumerate(hp_titles):
        sample.append({
            "movie_id": 1_001_000 + i,
            "tmdb_id": 1000 + i,
            "title": t,
            "original_title": ot,
            "genres": ["Adventure", "Fantasy"],
            "release_date": "2010-01-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "original_language": "en",
            "overview": "Harry Potter Hogwarts wizard magic school adventure",
            "vote_average": 8.5 - 0.05 * i,
            "vote_count": 5000,
            "popularity": 100.0 - i,
            "source": "tmdb",
        })
    for i, (t, ot) in enumerate(kfp_titles):
        sample.append({
            "movie_id": 1_001_100 + i,
            "tmdb_id": 1100 + i,
            "title": t,
            "original_title": ot,
            "genres": ["Animation", "Comedy", "Action"],
            "release_date": "2015-01-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "original_language": "en",
            "overview": "Po dragon warrior kung fu master panda valley",
            "vote_average": 8.2 - 0.05 * i,
            "vote_count": 4000,
            "popularity": 90.0 - i,
            "source": "tmdb",
        })
    for i in range(12):
        tag = chr(ord("A") + i)
        sample.append({
            "movie_id": 1_001_200 + i,
            "tmdb_id": 1200 + i,
            "title": f"Standalone {tag} Film (2024)",
            "original_title": f"Standalone {tag} Film",
            "genres": ["Drama"] if i % 2 else ["Sci-Fi", "Thriller"],
            "release_date": "2024-01-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "original_language": "en",
            "overview": f"unique plot number {i} unrelated story",
            "vote_average": 7.0,
            "vote_count": 800,
            "popularity": 40.0 - i,
            "source": "tmdb",
        })
    try:
        api.main.artifacts["vn_movies"] = sample
        api.main.artifacts["vn_movies_dict"] = {m["movie_id"]: m for m in sample}

        # Harry Potter: 4 remaining parts in catalog -> capped to <= 2 at lambda = 0.75 & 0.55
        for lam in (0.75, 0.55):
            recs_hp = client.get(
                f"/recommend/new-releases?k=10&category=all&favorite_movie_ids=1001000&mmr_lambda={lam}"
            ).json()["recommendations"]
            assert len(recs_hp) == 10
            assert sum("Harry Potter" in r["title"] for r in recs_hp) <= 2

        # Kung Fu Panda: localized "Kung Fu Gấu Trúc" + "Kung Fu Panda" linked via original_title -> <= 2 at 0.75
        recs_kfp = client.get(
            "/recommend/new-releases?k=10&category=all&favorite_movie_ids=1001100&mmr_lambda=0.75"
        ).json()["recommendations"]
        assert len(recs_kfp) == 10
        assert sum("Kung Fu" in r["title"] for r in recs_kfp) <= 2
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict


def test_mmr_boundary_zero_nan_inf_empty_and_duplicate_favorites():
    assert client.get("/users/1/recommendations?k=5&mmr_lambda=nan").status_code == 422
    assert client.get("/users/1/recommendations?k=5&mmr_lambda=inf").status_code == 422
    assert client.get("/recommend/new-releases?k=5&mmr_lambda=nan").status_code == 422

    base = client.get("/users/1/recommendations?k=5&model=cluster&mmr_lambda=1.0").json()["recommendations"]
    zero = client.get("/users/1/recommendations?k=5&model=cluster&mmr_lambda=0.0").json()["recommendations"]
    assert len(zero) == 5 and zero[0]["movie_id"] == base[0]["movie_id"]

    empty_cs = client.post("/recommend/cold-start", json={"favorite_movie_ids": [], "k": 5, "mmr_lambda": 0.55})
    assert empty_cs.status_code == 422

    dup_a = client.post("/recommend/cold-start", json={"favorite_movie_ids": [1, 2], "k": 5, "mmr_lambda": 0.55}).json()
    dup_b = client.post("/recommend/cold-start", json={"favorite_movie_ids": [1, 1, 2, 2], "k": 5, "mmr_lambda": 0.55}).json()
    assert [r["movie_id"] for r in dup_a["recommendations"]] == [r["movie_id"] for r in dup_b["recommendations"]]


def test_mmr_browse_preserves_release_status_priority_across_tiers():
    prev_vn = api.main.artifacts.get("vn_movies")
    prev_vn_dict = api.main.artifacts.get("vn_movies_dict")
    sample = []
    for i in range(4):
        sample.append({
            "movie_id": 1_002_000 + i,
            "tmdb_id": 2000 + i,
            "title": f"Thám Tử Lừng Danh Conan: Tập {i + 1} (2026)",
            "original_title": f"Conan {i + 1}",
            "genres": ["Action"],
            "tmdb_genres": ["Action"],
            "release_date": "2026-11-20",
            "release_status": "now_showing",
            "is_vietnamese": False,
            "original_language": "ja",
            "overview": "Conan detective action mystery case",
            "vote_average": 7.5 - 0.2 * i,
            "vote_count": 500,
            "popularity": 80.0 - i,
            "source": "tmdb",
        })
    for i, genre in enumerate(["Comedy", "Drama"]):
        sample.append({
            "movie_id": 1_002_100 + i,
            "tmdb_id": 2100 + i,
            "title": f"Sắp Chiếu Khác {i + 1} (2026)",
            "original_title": f"Upcoming Distinct {i + 1}",
            "genres": [genre],
            "tmdb_genres": [genre],
            "release_date": "2026-12-25",
            "release_status": "coming_soon",
            "is_vietnamese": False,
            "original_language": "en",
            "overview": f"distinct upcoming story {i + 1}",
            "vote_average": 8.0,
            "vote_count": 600,
            "popularity": 70.0 - i,
            "source": "tmdb",
        })
    for i, genre in enumerate(["Sci-Fi", "Horror", "Romance", "Documentary"]):
        sample.append({
            "movie_id": 1_002_200 + i,
            "tmdb_id": 2200 + i,
            "title": f"Catalog Khác {i + 1} (2024)",
            "original_title": f"Catalog Distinct {i + 1}",
            "genres": [genre],
            "tmdb_genres": [genre],
            "release_date": "2024-05-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "original_language": "en",
            "overview": f"distinct catalog story {i + 1}",
            "vote_average": 8.5,
            "vote_count": 2000,
            "popularity": 60.0 - i,
            "source": "tmdb",
        })
    try:
        api.main.artifacts["vn_movies"] = sample
        api.main.artifacts["vn_movies_dict"] = {m["movie_id"]: m for m in sample}

        base_res = client.get("/recommend/new-releases?category=all&k=8")
        assert base_res.status_code == 200
        explicit_res = client.get("/recommend/new-releases?category=all&k=8&mmr_lambda=1.0")
        assert explicit_res.status_code == 200
        assert base_res.json() == explicit_res.json()

        for lam in (1.0, 0.75, 0.55, 0.0):
            res = client.get(f"/recommend/new-releases?category=all&k=8&mmr_lambda={lam}")
            assert res.status_code == 200
            recs = res.json()["recommendations"]
            assert len(recs) == 8
            assert len({r["tmdb_id"] for r in recs}) == 8
            priorities = [api.main.RELEASE_STATUS_PRIORITY[r["release_status"]] for r in recs]
            assert priorities == [0, 0, 0, 0, 1, 1, 2, 2]
    finally:
        api.main.artifacts["vn_movies"] = prev_vn
        api.main.artifacts["vn_movies_dict"] = prev_vn_dict
