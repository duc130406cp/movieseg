"""Semantic TMDB embeddings in the API: loading / fallback and the personalised Tier-1 score.

No model is downloaded: embeddings are small fake matrices aligned with a fake catalogue.
"""
import json
import logging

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


# ----------------------------------------------------------------------------- loading / fallback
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


# ----------------------------------------------------------------------------- semantic Tier 1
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
