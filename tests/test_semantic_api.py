"""Semantic TMDB embeddings in the API: loading / fallback and the personalised Tier-1 score.

No model is downloaded: embeddings are small fake matrices aligned with a fake catalogue.
"""
import json
import logging
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main
from api.main import app

client = TestClient(app)

THEMES = {  # theme -> (ML genres, TMDB genres, language)
    "anime": (["Animation", "Mystery"], ["Animation", "Mystery"], "ja"),
    "horror": (["Horror", "Thriller"], ["Horror", "Thriller"], "en"),
    "family": (["Drama"], ["Drama", "Family"], "vi"),
}


def _catalog(n_per_theme=12):
    movies, theme_of = [], {}
    for t_idx, (theme, (genres, tmdb_genres, lang)) in enumerate(THEMES.items()):
        for i in range(n_per_theme):
            mid = 3_000_000 + 100 * t_idx + i
            movies.append({
                "movie_id": mid, "tmdb_id": mid - 1_000_000, "title": f"{theme.title()} Story {chr(65 + i)} (2024)",
                "original_title": f"{theme} story {chr(65 + i)}", "english_title": f"{theme} story {chr(65 + i)}",
                "genres": genres, "tmdb_genres": tmdb_genres, "original_language": lang,
                "release_date": "2024-01-01", "release_status": ["catalog", "now_showing", "coming_soon"][i % 3],
                "is_vietnamese": lang == "vi", "overview": f"{theme} plot {i}",
                "vote_average": 6.0 + 0.1 * i, "vote_count": 50 * (i + 1), "popularity": 5.0 + i, "source": "tmdb",
            })
            theme_of[mid] = theme
    return movies, theme_of


def _fake_embeddings(movies, theme_of, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    centers = {theme: rng.normal(size=dim) for theme in THEMES}
    emb = np.stack([centers[theme_of[m["movie_id"]]] + 0.15 * rng.normal(size=dim) for m in movies])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb.astype(np.float32)


@pytest.fixture
def swap_artifacts():
    """Temporarily replace catalogue / embeddings and clear the runtime caches keyed on them."""
    keys = ("vn_movies", "vn_movies_dict", "tmdb_embeddings", "tmdb_embeddings_status")
    saved = {k: api.main.artifacts.get(k) for k in keys}
    caches = ("tmdb_content_index", "tmdb_embedding_matrix")

    def apply(**values):
        for c in caches:
            api.main._runtime_caches.pop(c, None)
        api.main.artifacts.update(values)

    yield apply
    for c in caches:
        api.main._runtime_caches.pop(c, None)
    api.main.artifacts.update(saved)


def _use_fake(swap_artifacts, with_embeddings=True):
    movies, theme_of = _catalog()
    emb = _fake_embeddings(movies, theme_of)
    loaded = {"unit": emb, "row": {m["movie_id"]: i for i, m in enumerate(movies)}, "model": "fake", "dim": emb.shape[1]}
    swap_artifacts(
        vn_movies=movies,
        vn_movies_dict={m["movie_id"]: m for m in movies},
        tmdb_embeddings=loaded if with_embeddings else None,
    )
    return movies, theme_of


def _write(tmp_path, emb, ids, dim=None):
    np.save(tmp_path / "vn_embeddings.npy", emb, allow_pickle=False)
    meta = {"model": "fake", "dim": dim if dim is not None else emb.shape[1], "movie_ids": ids}
    (tmp_path / "vn_embeddings_meta.json").write_text(json.dumps(meta), "utf-8")


# loading / fallback
def test_load_embeddings_missing_or_mismatched_falls_back_with_warning(tmp_path, caplog):
    movies, theme_of = _catalog(2)
    ids = [m["movie_id"] for m in movies]
    emb = _fake_embeddings(movies, theme_of, dim=4)
    with caplog.at_level(logging.WARNING, logger="api"):
        assert api.main._load_tmdb_embeddings(tmp_path, movies) == (None, "missing")
        _write(tmp_path, emb, ids[::-1])                                   # wrong row order
        loaded, status = api.main._load_tmdb_embeddings(tmp_path, movies)
        assert loaded is None and status.startswith("mismatch")
        _write(tmp_path, emb[:-1], ids)                                    # one row short
        assert api.main._load_tmdb_embeddings(tmp_path, movies)[0] is None
        _write(tmp_path, emb, ids, dim=8)                                  # dim differs from meta
        assert api.main._load_tmdb_embeddings(tmp_path, movies)[0] is None
        (tmp_path / "vn_embeddings_meta.json").write_text("{not json", "utf-8")
        loaded, status = api.main._load_tmdb_embeddings(tmp_path, movies)
        assert loaded is None and status.startswith("unreadable")
    assert sum("falling back to TF-IDF" in r.getMessage() for r in caplog.records) == 5

    _write(tmp_path, emb * 3.0, ids)                                       # valid, not unit length
    loaded, status = api.main._load_tmdb_embeddings(tmp_path, movies)
    assert status == "loaded" and loaded["row"] == {mid: i for i, mid in enumerate(ids)}
    np.testing.assert_allclose(np.linalg.norm(loaded["unit"], axis=1), 1.0, atol=1e-6)
    # mean-centred at load: e' = normalize(e - mu); the .npy on disk is untouched
    assert loaded["centered"] is True
    unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    expected = unit - unit.mean(axis=0)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(loaded["unit"], expected, atol=1e-5)
    np.testing.assert_array_equal(np.load(tmp_path / "vn_embeddings.npy"), emb * 3.0)


def test_health_reports_centered_embeddings():
    info = client.get("/health").json()["tmdb_embeddings"]
    assert set(info) == {"status", "model", "centered"}
    if info["status"] == "loaded":
        assert info["centered"] is True and info["model"]


def test_new_releases_without_embeddings_uses_tfidf(swap_artifacts):
    movies, _ = _use_fake(swap_artifacts, with_embeddings=False)
    fav = movies[0]["movie_id"]
    for lam in (1.0, 0.75):
        r = client.get(f"/recommend/new-releases?k=8&favorite_movie_ids={fav}&mmr_lambda={lam}")
        assert r.status_code == 200
        body = r.json()
        assert body["content_similarity"] == "tfidf_overview" and body["algorithm"] == "personal_blend_tmdb"
        assert len(body["recommendations"]) == 8
        assert all("semantic_score" not in rec for rec in body["recommendations"])


def test_embeddings_not_covering_catalogue_fall_back(swap_artifacts):
    movies, theme_of = _catalog()
    emb = _fake_embeddings(movies, theme_of)
    partial = {"unit": emb[:-1], "row": {m["movie_id"]: i for i, m in enumerate(movies[:-1])}, "model": "f", "dim": 16}
    swap_artifacts(vn_movies=movies, vn_movies_dict={m["movie_id"]: m for m in movies}, tmdb_embeddings=partial)
    body = client.get(f"/recommend/new-releases?k=5&favorite_movie_ids={movies[0]['movie_id']}").json()
    assert body["content_similarity"] == "tfidf_overview"
    assert all("semantic_score" not in rec for rec in body["recommendations"])


# semantic Tier 1
@pytest.mark.parametrize("lam", [1.0, 0.75, 0.3])
def test_semantic_score_with_tmdb_favourites(swap_artifacts, lam):
    movies, theme_of = _use_fake(swap_artifacts)
    favs = [movies[0]["movie_id"], movies[1]["movie_id"]]                  # two anime films
    r = client.get(
        "/recommend/new-releases",
        params={"k": 10, "favorite_movie_ids": ",".join(map(str, favs)), "mmr_lambda": lam},
    )
    assert r.status_code == 200
    body = r.json()
    recs = body["recommendations"]
    assert body["content_similarity"] == "embedding" and body["personalized"] is True
    assert len(recs) == 10 and len({x["movie_id"] for x in recs}) == 10
    assert not set(favs) & {x["movie_id"] for x in recs}
    assert all(0.0 <= x["semantic_score"] <= 1.0 for x in recs)
    for field in ("cosine_score", "match_score", "reason", "release_status", "vote_average"):
        assert all(field in x for x in recs)
    if lam == 1.0:
        assert [theme_of[x["movie_id"]] for x in recs[:5]] == ["anime"] * 5
        scores = [x["match_score"] for x in recs]
        assert scores == sorted(scores, reverse=True)


def test_semantic_score_is_minmax_over_candidates(swap_artifacts):
    movies, _ = _use_fake(swap_artifacts)
    fav = movies[0]["movie_id"]
    recs = client.get(f"/recommend/new-releases?k=100&favorite_movie_ids={fav}").json()["recommendations"]
    scores = [x["semantic_score"] for x in recs]
    assert len(recs) == len(movies) - 1                                   # every candidate returned
    assert min(scores) == 0.0 and max(scores) == 1.0


def test_constant_semantic_similarity_gives_half_without_error(swap_artifacts):
    movies, _ = _use_fake(swap_artifacts)
    same = np.tile(np.eye(1, 16, dtype=np.float32), (len(movies), 1))     # identical embeddings
    api.main.artifacts["tmdb_embeddings"] = dict(api.main.artifacts["tmdb_embeddings"], unit=same)
    api.main._runtime_caches.pop("tmdb_embedding_matrix", None)
    favs = [movies[0]["movie_id"], movies[15]["movie_id"]]
    for lam in (1.0, 0.75):
        r = client.get("/recommend/new-releases", params={
            "k": 10, "favorite_movie_ids": ",".join(map(str, favs)), "mmr_lambda": lam})
        assert r.status_code == 200
        recs = r.json()["recommendations"]
        assert len(recs) == 10 and not set(favs) & {x["movie_id"] for x in recs}
        assert {x["semantic_score"] for x in recs} == {0.5}
        assert all("tương đồng chủ đề nội dung" not in x["reason"] for x in recs)


def test_semantic_profile_from_movielens_only_favourites(swap_artifacts):
    _use_fake(swap_artifacts)
    for params in ({"favorite_movie_ids": "1,2,3"}, {"user_id": 1}, {"favorite_movie_ids": "1,2", "cluster_id": 1}):
        r = client.get("/recommend/new-releases", params={"k": 6, "mmr_lambda": 0.75, **params})
        assert r.status_code == 200, params
        recs = r.json()["recommendations"]
        assert len(recs) == 6 and all("semantic_score" in x for x in recs)


def test_semantic_matrix_follows_catalogue_order(swap_artifacts):
    movies, theme_of = _use_fake(swap_artifacts)
    matrix = api.main._tmdb_embedding_matrix(api.main.artifacts["vn_movies"])
    loaded = api.main.artifacts["tmdb_embeddings"]
    assert matrix.shape == (len(movies), 16)
    np.testing.assert_array_equal(matrix[5], loaded["unit"][loaded["row"][movies[5]["movie_id"]]])
    sim = api.main._tmdb_mmr_similarity([0, 1, 20], movies, api.main._get_tmdb_content_index(movies, api.main.artifacts["all_genres"]))
    assert sim[0, 1] > sim[0, 2]                                           # same theme > other theme


def test_browse_mode_unchanged_by_embeddings(swap_artifacts):
    _use_fake(swap_artifacts, with_embeddings=False)
    base = [x["movie_id"] for x in client.get("/recommend/new-releases?k=10&cluster_id=1").json()["recommendations"]]
    _use_fake(swap_artifacts, with_embeddings=True)
    body = client.get("/recommend/new-releases?k=10&cluster_id=1").json()
    assert [x["movie_id"] for x in body["recommendations"]] == base
    assert all("semantic_score" not in x for x in body["recommendations"])


def test_mixed_multi_taste_profile_preserves_both_themes(swap_artifacts):
    movies, theme_of = _catalog(12)
    # Build two strongly distinct semantic clusters (anime vs family) so pure mean centroid washes out into 3rd direction
    emb = np.zeros((len(movies), 16), dtype=np.float32)
    for idx, m in enumerate(movies):
        th = theme_of[m["movie_id"]]
        if th == "anime":
            emb[idx, 0] = 1.0
            emb[idx, 3 + (idx % 4)] = 0.05
        elif th == "family":
            emb[idx, 1] = 1.0
            emb[idx, 8 + (idx % 4)] = 0.05
        else:  # horror sits somewhat between neutral directions on dims 0 & 1
            emb[idx, 0] = 0.55
            emb[idx, 1] = 0.55
            emb[idx, 2] = 0.45
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    loaded = {"unit": emb, "row": {m["movie_id"]: i for i, m in enumerate(movies)}, "model": "fake", "dim": 16}
    swap_artifacts(vn_movies=movies, vn_movies_dict={m["movie_id"]: m for m in movies}, tmdb_embeddings=loaded)

    anime_fav = next(m["movie_id"] for m in movies if theme_of[m["movie_id"]] == "anime")
    family_fav = next(m["movie_id"] for m in movies if theme_of[m["movie_id"]] == "family")
    res = client.get(
        "/recommend/new-releases",
        params={"k": 6, "favorite_movie_ids": f"{anime_fav},{family_fav}", "mmr_lambda": 0.75},
    )
    assert res.status_code == 200
    themes_returned = {theme_of[x["movie_id"]] for x in res.json()["recommendations"]}
    assert "anime" in themes_returned and "family" in themes_returned


def test_zero_vote_no_overview_catalog_ranked_below_complete_entry(swap_artifacts):
    movies, _ = _catalog(8)
    for m in movies:
        m["release_status"] = "catalog"
    # True ablation: identical votes, popularity, release_date, genres, and embeddings; ONLY overview differs
    movies[1]["genres"] = list(movies[0]["genres"])
    movies[1]["tmdb_genres"] = list(movies[0]["tmdb_genres"])
    movies[1]["popularity"] = movies[0]["popularity"]
    movies[1]["vote_count"] = 0
    movies[1]["vote_average"] = 0.0
    movies[1]["release_date"] = "2024-05-01"
    movies[1]["overview"] = ""

    movies[0]["vote_count"] = 0
    movies[0]["vote_average"] = 0.0
    movies[0]["release_date"] = "2024-05-01"
    movies[0]["overview"] = "Phim tâm lý hiện đại có mô tả đầy đủ."

    emb = np.tile(np.eye(1, 16, dtype=np.float32), (len(movies), 1))
    loaded = {"unit": emb, "row": {m["movie_id"]: i for i, m in enumerate(movies)}, "model": "fake", "dim": 16}
    swap_artifacts(vn_movies=movies, vn_movies_dict={m["movie_id"]: m for m in movies}, tmdb_embeddings=loaded)

    fav_id = movies[2]["movie_id"]
    recs = client.get(
        "/recommend/new-releases",
        params={"k": len(movies) - 1, "favorite_movie_ids": str(fav_id), "mmr_lambda": 1.0},
    ).json()["recommendations"]
    rank_pos = {x["movie_id"]: i for i, x in enumerate(recs)}
    assert rank_pos[movies[0]["movie_id"]] < rank_pos[movies[1]["movie_id"]]


def test_semantic_score_stable_across_category_filters(swap_artifacts):
    movies, _ = _use_fake(swap_artifacts)
    fav = movies[0]["movie_id"]
    coming_id = next(m["movie_id"] for m in movies if m["movie_id"] != fav and m["release_status"] == "coming_soon")
    all_recs = client.get(f"/recommend/new-releases?k=100&category=all&favorite_movie_ids={fav}").json()["recommendations"]
    soon_recs = client.get(f"/recommend/new-releases?k=100&category=coming_soon&favorite_movie_ids={fav}").json()["recommendations"]
    score_all = next(x["semantic_score"] for x in all_recs if x["movie_id"] == coming_id)
    score_soon = next(x["semantic_score"] for x in soon_recs if x["movie_id"] == coming_id)
    assert score_all == pytest.approx(score_soon)


def test_invalid_favorite_movie_ids_and_unknown_user_validation():
    bad = client.get("/recommend/new-releases?favorite_movie_ids=--1")
    assert bad.status_code == 422
    neg = client.get("/recommend/new-releases?favorite_movie_ids=-1")
    assert neg.status_code == 422
    bad_tok = client.get("/recommend/new-releases?favorite_movie_ids=1,abc")
    assert bad_tok.status_code == 422
    unknown_id = client.get("/recommend/new-releases?favorite_movie_ids=99999999")
    assert unknown_id.status_code == 422
    missing_user = client.get("/recommend/new-releases?user_id=999999")
    assert missing_user.status_code == 404


def test_family_drama_downweights_childrens_genre_weight():
    assert api.main._tmdb_genre_weight("Children's", ["Drama", "Family"]) == pytest.approx(0.25)
    assert api.main._tmdb_genre_weight("Drama", ["Drama", "Family"]) == pytest.approx(1.0)
    assert api.main._tmdb_genre_weight("Children's", ["Animation", "Family", "Comedy"]) == pytest.approx(1.0)


def test_kids_guard_blocks_adult_animation_on_tmdb(swap_artifacts):
    movies = [
        {
            "movie_id": 1009001,
            "tmdb_id": 9001,
            "title": "Doraemon Test (2025)",
            "original_title": "Doraemon",
            "english_title": "Doraemon",
            "genres": ["Animation", "Children's", "Fantasy"],
            "tmdb_genres": ["Animation", "Family", "Fantasy"],
            "original_language": "ja",
            "release_date": "2025-01-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 7.5,
            "vote_count": 200,
            "popularity": 30.0,
            "overview": "Family kids anime adventure.",
        },
        {
            "movie_id": 1009002,
            "tmdb_id": 9002,
            "title": "Chainsaw Man Adult Test (2025)",
            "original_title": "Chainsaw Man",
            "english_title": "Chainsaw Man",
            "genres": ["Action", "Animation", "Fantasy"],
            "tmdb_genres": ["Action", "Animation", "Fantasy"],
            "original_language": "ja",
            "release_date": "2025-02-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 8.7,
            "vote_count": 1500,
            "popularity": 95.0,
            "overview": "Violent devil hunter action.",
        },
        {
            "movie_id": 1009003,
            "tmdb_id": 9003,
            "title": "Totoro Kids Safe (2025)",
            "original_title": "My Neighbor Totoro",
            "english_title": "My Neighbor Totoro",
            "genres": ["Animation", "Children's", "Fantasy"],
            "tmdb_genres": ["Animation", "Family", "Fantasy"],
            "original_language": "ja",
            "release_date": "2025-03-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 8.0,
            "vote_count": 2000,
            "popularity": 40.0,
            "overview": "Gentle kids forest adventure.",
        },
        {
            "movie_id": 1009004,
            "tmdb_id": 9004,
            "title": "Ponyo Kids Safe (2025)",
            "original_title": "Ponyo",
            "english_title": "Ponyo",
            "genres": ["Animation", "Children's", "Fantasy"],
            "tmdb_genres": ["Animation", "Family", "Fantasy"],
            "original_language": "ja",
            "release_date": "2025-04-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 7.8,
            "vote_count": 1800,
            "popularity": 35.0,
            "overview": "Kids ocean fantasy.",
        },
    ]
    emb = np.tile(np.eye(1, 16, dtype=np.float32), (len(movies), 1))
    loaded = {"unit": emb, "row": {m["movie_id"]: i for i, m in enumerate(movies)}, "model": "fake", "dim": 16}
    swap_artifacts(vn_movies=movies, vn_movies_dict={m["movie_id"]: m for m in movies}, tmdb_embeddings=loaded)

    res = client.get("/recommend/new-releases?k=2&favorite_movie_ids=1009001&mmr_lambda=0.75")
    assert res.status_code == 200
    rec_ids = [r["movie_id"] for r in res.json()["recommendations"]]
    assert 1009002 not in rec_ids
    assert set(rec_ids) == {1009003, 1009004}


def test_short_franchise_root_and_cross_catalog_dedup(swap_artifacts):
    movies = [
        {
            "movie_id": 1438631,
            "tmdb_id": 438631,
            "title": "Hành Tinh Cát (2021)",
            "original_title": "Dune",
            "english_title": "Dune",
            "genres": ["Adventure", "Sci-Fi"],
            "tmdb_genres": ["Adventure", "Science Fiction"],
            "original_language": "en",
            "release_date": "2021-10-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 7.8,
            "vote_count": 16000,
            "popularity": 90.0,
            "overview": "Desert planet sci-fi epic.",
        },
        {
            "movie_id": 1693134,
            "tmdb_id": 693134,
            "title": "Hành Tinh Cát: Phần Hai (2024)",
            "original_title": "Dune: Part Two",
            "english_title": "Dune: Part Two",
            "genres": ["Adventure", "Sci-Fi"],
            "tmdb_genres": ["Adventure", "Science Fiction"],
            "original_language": "en",
            "release_date": "2024-03-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 8.2,
            "vote_count": 9000,
            "popularity": 85.0,
            "overview": "Sequel to Dune.",
        },
        {
            "movie_id": 2170608,
            "tmdb_id": 1170608,
            "title": "Dune: Hành Tinh Cát - Phần Ba (2026)",
            "original_title": "Dune: Part Three",
            "english_title": "Dune: Part Three",
            "genres": ["Adventure", "Sci-Fi"],
            "tmdb_genres": ["Adventure", "Science Fiction"],
            "original_language": "en",
            "release_date": "2026-12-01",
            "release_status": "coming_soon",
            "is_vietnamese": False,
            "vote_average": 7.0,
            "vote_count": 50,
            "popularity": 70.0,
            "overview": "Third Dune movie.",
        },
        {
            "movie_id": 2170609,
            "tmdb_id": 1170609,
            "title": "Dune: Hành Tinh Cát - Phần Bốn (2027)",
            "original_title": "Dune: Part Four",
            "english_title": "Dune: Part Four",
            "genres": ["Adventure", "Sci-Fi"],
            "tmdb_genres": ["Adventure", "Science Fiction"],
            "original_language": "en",
            "release_date": "2027-12-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 7.2,
            "vote_count": 100,
            "popularity": 68.0,
            "overview": "Fourth Dune movie.",
        },
        {
            "movie_id": 1000011,
            "tmdb_id": 11,
            "title": "Chiến Tranh Giữa Các Vì Sao: Phần IV - Niềm Hy Vọng Mới (2027)",
            "original_title": "Star Wars",
            "english_title": "Star Wars",
            "genres": ["Action", "Adventure", "Sci-Fi"],
            "tmdb_genres": ["Action", "Adventure", "Science Fiction"],
            "original_language": "en",
            "release_date": "2027-01-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 8.2,
            "vote_count": 20000,
            "popularity": 80.0,
            "overview": "Classic space opera.",
        },
        {
            "movie_id": 1157336,
            "tmdb_id": 157336,
            "title": "Hố Đen Tử Thần (2014)",
            "original_title": "Interstellar",
            "english_title": "Interstellar",
            "genres": ["Adventure", "Drama", "Sci-Fi"],
            "tmdb_genres": ["Adventure", "Drama", "Science Fiction"],
            "original_language": "en",
            "release_date": "2014-11-01",
            "release_status": "catalog",
            "is_vietnamese": False,
            "vote_average": 8.4,
            "vote_count": 30000,
            "popularity": 82.0,
            "overview": "Space exploration sci-fi.",
        },
    ]
    roots = api.main._extract_short_franchise_roots(movies)
    assert "dune" in roots
    assert "dune" in api.main._tmdb_series_key_pair(movies[0], short_roots=roots)
    assert "dune" in api.main._tmdb_series_key_pair(movies[1], short_roots=roots)
    assert "dune" in api.main._tmdb_series_key_pair(movies[2], short_roots=roots)
    assert "dune" in api.main._tmdb_series_key_pair(movies[3], short_roots=roots)

    assert api.main._ml_work_matches_tmdb("star wars episode iv a new hope", 1977, movies[4])
    assert not api.main._ml_work_matches_tmdb("star wars episode v the empire strikes back", 1980, movies[4])

    emb = np.tile(np.eye(1, 16, dtype=np.float32), (len(movies), 1))
    loaded = {"unit": emb, "row": {m["movie_id"]: i for i, m in enumerate(movies)}, "model": "fake", "dim": 16}
    swap_artifacts(vn_movies=movies, vn_movies_dict={m["movie_id"]: m for m in movies}, tmdb_embeddings=loaded)

    # Relaxed cap: favorite's series can return up to 2 sequels (not pre-penalized down to 1), still blocking the 3rd
    res = client.get("/recommend/new-releases?k=3&favorite_movie_ids=1438631&mmr_lambda=0.75")
    assert res.status_code == 200
    rec_ids = [r["movie_id"] for r in res.json()["recommendations"]]
    dune_count = sum(1 for rid in rec_ids if rid in {1693134, 2170608, 2170609})
    assert dune_count == 2


def test_strict_kids_guard_and_total_candidates():
    cs_pop = client.post(
        "/recommend/cold-start",
        json={"favorite_movie_ids": [1], "model": "cluster_popularity", "k": 10, "mmr_lambda": 0.75},
    )
    assert cs_pop.status_code == 200
    cs_pop_recs = cs_pop.json()["recommendations"]
    cs_pop_ids = {r["movie_id"] for r in cs_pop_recs}
    assert 2858 not in cs_pop_ids and 2396 not in cs_pop_ids
    for item in cs_pop_recs:
        ml_g = set(str(item.get("genres") or "").split("|"))
        assert "Children's" in ml_g
        assert not (ml_g & {"Horror", "Thriller", "War", "Film-Noir"})

    cs_cl50 = client.post(
        "/recommend/cold-start",
        json={"favorite_movie_ids": [1], "model": "cluster", "k": 50, "mmr_lambda": 0.75},
    )
    assert cs_cl50.status_code == 200
    cs_cl50_recs = cs_cl50.json()["recommendations"]
    assert 2858 not in {r["movie_id"] for r in cs_cl50_recs}
    assert all("Children's" in set(str(r.get("genres") or "").split("|")) for r in cs_cl50_recs)

    res = client.get(
        "/recommend/new-releases",
        params={"favorite_movie_ids": "1", "category": "coming_soon", "k": 10, "mmr_lambda": 0.75},
    )
    assert res.status_code == 200
    body = res.json()
    recs = body["recommendations"]
    assert body["total_candidates"] == 2 and len(recs) == 2
    for item in recs:
        ml_g = set(str(item.get("genres") or "").split("|"))
        tmdb_g = set(item.get("tmdb_genres") or [])
        assert "Horror" not in ml_g and "Horror" not in tmdb_g

    vn50 = client.get(
        "/recommend/new-releases",
        params={"favorite_movie_ids": "1", "category": "vn", "k": 50, "mmr_lambda": 0.75},
    )
    assert vn50.status_code == 200
    assert 1623897 not in {r["movie_id"] for r in vn50.json()["recommendations"]}

    for kids_seed in ("1020352", "1321612"):
        rk = client.get(
            "/recommend/new-releases",
            params={"favorite_movie_ids": kids_seed, "category": "coming_soon", "k": 10, "mmr_lambda": 0.75},
        )
        assert rk.status_code == 200
        kb = rk.json()
        assert kb["total_candidates"] == 2
        assert all("Horror" not in str(r.get("genres") or "") for r in kb["recommendations"])

    adult_family = client.get(
        "/recommend/new-releases",
        params={"favorite_movie_ids": "1623897", "category": "coming_soon", "k": 10, "mmr_lambda": 0.75},
    )
    assert adult_family.status_code == 200
    assert adult_family.json()["total_candidates"] == 6


def test_mmr_pagination_prefix_stability():
    # TMDB personalized k=10 vs k=50 (Toy Story @ 0.75 and Dune @ 0.55)
    for params in (
        {"favorite_movie_ids": "1", "mmr_lambda": 0.75},
        {"favorite_movie_ids": "1438631", "mmr_lambda": 0.55},
        {"favorite_movie_ids": "1438631,2210973", "mmr_lambda": 0.75},
    ):
        r10 = client.get("/recommend/new-releases", params={**params, "k": 10})
        r50 = client.get("/recommend/new-releases", params={**params, "k": 50})
        assert r10.status_code == 200 and r50.status_code == 200
        ids10 = [r["movie_id"] for r in r10.json()["recommendations"]]
        ids50 = [r["movie_id"] for r in r50.json()["recommendations"]]
        assert ids50[: len(ids10)] == ids10

    # Cold-start & existing-user k=10 vs k=50
    cs10 = client.post("/recommend/cold-start", json={"favorite_movie_ids": [1], "model": "cluster", "k": 10, "mmr_lambda": 0.75})
    cs50 = client.post("/recommend/cold-start", json={"favorite_movie_ids": [1], "model": "cluster", "k": 50, "mmr_lambda": 0.75})
    assert cs10.status_code == 200 and cs50.status_code == 200
    cs10_ids = [r["movie_id"] for r in cs10.json()["recommendations"]]
    cs50_ids = [r["movie_id"] for r in cs50.json()["recommendations"]]
    assert cs50_ids[: len(cs10_ids)] == cs10_ids

    u10 = client.get("/users/1/recommendations", params={"model": "cluster", "k": 10, "mmr_lambda": 0.75})
    u50 = client.get("/users/1/recommendations", params={"model": "cluster", "k": 50, "mmr_lambda": 0.75})
    assert u10.status_code == 200 and u50.status_code == 200
    u10_ids = [r["movie_id"] for r in u10.json()["recommendations"]]
    u50_ids = [r["movie_id"] for r in u50.json()["recommendations"]]
    assert u50_ids[: len(u10_ids)] == u10_ids


def test_remake_year_guard_and_reverse_tmdb_to_ml_dedup():
    ml_norm, ml_yr = api.main._normalize_work_info("Beauty and the Beast (1991)")
    assert ml_yr == 1991
    assert not api.main._ml_work_matches_tmdb(
        ml_norm,
        ml_yr,
        {
            "title": "Beauty and the Beast",
            "original_title": "Beauty and the Beast",
            "english_title": "Beauty and the Beast",
            "release_date": "2017-03-16",
        },
    )
    assert api.main._ml_work_matches_tmdb(
        ml_norm,
        ml_yr,
        {
            "title": "Beauty and the Beast",
            "original_title": "Beauty and the Beast",
            "english_title": "Beauty and the Beast",
            "release_date": "1991-11-22",
        },
    )

    res = client.post(
        "/recommend/cold-start",
        json={"favorite_movie_ids": [1000011], "model": "cluster", "k": 10, "mmr_lambda": 0.75},
    )
    assert res.status_code == 200
    rec_ids = [r["movie_id"] for r in res.json()["recommendations"]]
    assert 260 not in rec_ids


def test_user_id_new_releases_dedup_fast_and_rereleases():
    t0 = time.perf_counter()
    u42 = client.get("/recommend/new-releases", params={"user_id": 42, "k": 10, "mmr_lambda": 0.75})
    elapsed = time.perf_counter() - t0
    assert u42.status_code == 200
    assert elapsed < 0.5

    r_rosetta = client.get(
        "/recommend/new-releases",
        params={"favorite_movie_ids": "3010", "category": "now_showing", "k": 10, "mmr_lambda": 0.75},
    )
    assert r_rosetta.status_code == 200
    assert 1011489 not in {r["movie_id"] for r in r_rosetta.json()["recommendations"]}

    r_jaws_tmdb = client.get(
        "/recommend/new-releases",
        params={"favorite_movie_ids": "1387", "k": 100, "mmr_lambda": 1.0},
    )
    assert r_jaws_tmdb.status_code == 200
    assert 1000578 not in {r["movie_id"] for r in r_jaws_tmdb.json()["recommendations"]}

    r_jaws_ml = client.post(
        "/recommend/cold-start",
        json={"favorite_movie_ids": [1000578], "model": "cluster", "k": 50, "mmr_lambda": 0.75},
    )
    assert r_jaws_ml.status_code == 200
    assert 1387 not in {r["movie_id"] for r in r_jaws_ml.json()["recommendations"]}


def test_generic_subtitle_does_not_collide_franchise_keys():
    k_silent = {
        k
        for k in api.main._tmdb_series_key_pair(
            {
                "title": "Dáng Hình Thanh Âm (2017)",
                "original_title": "A Silent Voice: The Movie",
                "english_title": "A Silent Voice: The Movie",
            }
        )
        if k
    }
    k_gabby = {
        k
        for k in api.main._tmdb_series_key_pair(
            {
                "title": "Nhà Búp Bê Của Gabby: Phim Điện Ảnh (2025)",
                "original_title": "Gabby's Dollhouse: The Movie",
                "english_title": "Gabby's Dollhouse: The Movie",
            }
        )
        if k
    }
    assert not (k_silent & k_gabby)


def test_mixed_ml_and_tmdb_preserves_both_tastes():
    res = client.get(
        "/recommend/new-releases",
        params={"favorite_movie_ids": "1,2210973", "k": 10, "mmr_lambda": 0.75},
    )
    assert res.status_code == 200
    recs = res.json()["recommendations"]
    assert len(recs) == 10
    vn_count = sum(1 for r in recs if r.get("is_vietnamese"))
    anim_count = sum(1 for r in recs if "Animation" in str(r.get("genres") or ""))
    assert vn_count >= 2 and anim_count >= 2


def test_existing_user_excludes_val_and_truthful_model_reasons():
    val_42 = set(api.main.artifacts.get("val_user_ratings", {}).get(42, {}).keys())
    train_42 = set(api.main._get_user_history(42).keys())
    r_cp = client.get("/users/42/recommendations", params={"k": 10, "model": "cluster_popularity", "mmr_lambda": 0.75})
    assert r_cp.status_code == 200
    rec_ids = {r["movie_id"] for r in r_cp.json()["recommendations"]}
    assert not (rec_ids & train_42)
    assert not (rec_ids & val_42)

    for non_cluster_model in ("itemcf", "ncf"):
        ru = client.get("/users/1/recommendations", params={"k": 5, "model": non_cluster_model})
        assert ru.status_code == 200
        for item in ru.json()["recommendations"]:
            if "matched_rule" not in item:
                assert "Cụm #" not in item["reason"]


def test_multi_taste_preservation_and_prefix_stability():
    # 4-taste TMDB: Your Name (1372058) + Get Out (1419430) + Mai (2210973) + Mad Max (1076341)
    q4 = {"favorite_movie_ids": "1372058,1419430,2210973,1076341", "mmr_lambda": 0.75}
    r10 = client.get("/recommend/new-releases", params={**q4, "k": 10})
    r50 = client.get("/recommend/new-releases", params={**q4, "k": 50})
    assert r10.status_code == 200 and r50.status_code == 200
    recs4 = r10.json()["recommendations"]
    assert any(r.get("is_vietnamese") for r in recs4)
    assert any("Horror" in str(r.get("genres") or "") for r in recs4)
    assert any("Animation" in str(r.get("genres") or "") for r in recs4)
    assert [r["movie_id"] for r in r50.json()["recommendations"]][:10] == [r["movie_id"] for r in recs4]

    # Dual MovieLens: Toy Story (1) + Matrix (2571)
    q2 = {"favorite_movie_ids": "1,2571", "mmr_lambda": 0.75}
    m10 = client.get("/recommend/new-releases", params={**q2, "k": 10})
    m50 = client.get("/recommend/new-releases", params={**q2, "k": 50})
    assert m10.status_code == 200 and m50.status_code == 200
    recs2 = m10.json()["recommendations"]
    assert any("Animation" in str(r.get("genres") or "") for r in recs2)
    assert sum(1 for r in recs2 if "Animation" not in str(r.get("genres") or "") and ("Sci-Fi" in str(r.get("genres") or "") or "Action" in str(r.get("genres") or ""))) >= 2
    assert [r["movie_id"] for r in m50.json()["recommendations"]][:10] == [r["movie_id"] for r in recs2]


def test_low_vote_guardrail_on_vn_romance():
    res = client.get(
        "/recommend/new-releases",
        params={"favorite_movie_ids": "2210973,1618010", "k": 10, "mmr_lambda": 0.75},
    )
    assert res.status_code == 200
    recs = res.json()["recommendations"]
    assert len(recs) == 10
    assert recs[0]["vote_count"] >= 10
    assert all(not r["title"].startswith("Kiều (") for r in recs)


def test_mixed_kids_adult_cold_start_bool_validation_and_lang_label():
    cs = client.post(
        "/recommend/cold-start",
        json={"favorite_movie_ids": [1, 2210973], "model": "cluster", "k": 10, "mmr_lambda": 0.75},
    )
    assert cs.status_code == 200
    assert 2700 not in {r["movie_id"] for r in cs.json()["recommendations"]}

    bool_res = client.post("/recommend/cold-start", json={"favorite_movie_ids": [True], "k": 5})
    assert bool_res.status_code == 422

    dune = client.get(
        "/recommend/new-releases",
        params={"favorite_movie_ids": "1438631", "k": 5, "mmr_lambda": 0.75},
    )
    assert dune.status_code == 200
    reasons_text = " | ".join(r["reason"] for r in dune.json()["recommendations"])
    assert "cùng phim Anh" not in reasons_text
    assert "nói tiếng Anh" in reasons_text


