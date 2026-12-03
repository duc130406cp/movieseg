import os
from pathlib import Path

from src.check_genre_mapping import check_movies
from src.fetch_tmdb import (
    TMDB_MOVIE_ID_OFFSET,
    extract_vn_theatrical_release_date,
    format_title_with_year,
    load_dotenv,
    map_tmdb_genres,
    merge_movie_records,
    normalize_tmdb_movie,
)


def test_load_dotenv_parses_pairs_without_overwriting_existing(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "TMDB_TEST_NEW=abc123\n"
        'TMDB_TEST_QUOTED="hello world"\n'
        "TMDB_TEST_EXISTING=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TMDB_TEST_NEW", raising=False)
    monkeypatch.delenv("TMDB_TEST_QUOTED", raising=False)
    monkeypatch.setenv("TMDB_TEST_EXISTING", "from_env")

    load_dotenv(env_file)

    assert os.environ["TMDB_TEST_NEW"] == "abc123"
    assert os.environ["TMDB_TEST_QUOTED"] == "hello world"
    assert os.environ["TMDB_TEST_EXISTING"] == "from_env"


def test_map_tmdb_genres_follows_reference_mapping():
    # Science Fiction (878), Family (10751), Music (10402), History (36), TV Movie (10770)
    ml, tmdb = map_tmdb_genres([878, 10751, 10402, 36, 10770])
    assert ml == ["Children's", "Musical", "Sci-Fi"]
    assert tmdb == ["Family", "History", "Music", "Science Fiction", "TV Movie"]


def test_normalize_tmdb_movie_filters_invalid_and_formats_valid():
    fetched_at = "2026-11-30T00:00:00Z"

    # Missing poster -> dropped
    assert normalize_tmdb_movie({"id": 1, "title": "No Poster", "genre_ids": [28]}, "catalog", fetched_at) is None

    # Only dropped genres (History, TV Movie) -> dropped
    assert (
        normalize_tmdb_movie(
            {"id": 2, "title": "DocuTV", "genre_ids": [36, 10770], "poster_path": "/p.jpg"},
            "catalog",
            fetched_at,
        )
        is None
    )

    movie = normalize_tmdb_movie(
        {
            "id": 55,
            "title": "Mai",
            "original_title": "Mai",
            "original_language": "vi",
            "genre_ids": [18, 10749],
            "release_date": "2024-02-10",
            "vote_average": 7.55,
            "vote_count": 120,
            "popularity": 42.1234,
            "poster_path": "/mai.jpg",
            "overview": "Một câu chuyện tình cảm.",
        },
        release_status="now_showing",
        fetched_at=fetched_at,
    )
    assert movie is not None
    assert movie["movie_id"] == TMDB_MOVIE_ID_OFFSET + 55
    assert movie["title"] == "Mai (2024)"
    assert movie["english_title"] == "Mai"
    assert movie["genres"] == ["Drama", "Romance"]
    assert movie["is_vietnamese"] is True
    assert movie["source"] == "tmdb"
    assert movie["fetched_at"] == fetched_at

    # Explicit english_title is preserved
    movie_en = normalize_tmdb_movie(
        {
            "id": 56,
            "title": "Tên Cậu Là Gì?",
            "original_title": "君の名は。",
            "english_title": "Your Name.",
            "original_language": "ja",
            "genre_ids": [16, 18, 10749],
            "release_date": "2016-08-26",
            "poster_path": "/yn.jpg",
        },
        release_status="catalog",
        fetched_at=fetched_at,
    )
    assert movie_en is not None
    assert movie_en["english_title"] == "Your Name."


def test_merge_movie_records_dedupes_and_preserves_status_priority():
    fetched_at = "2026-11-30T00:00:00Z"
    raw_common = {
        "id": 777,
        "title": "Lật Mặt 8",
        "original_title": "Lật Mặt 8",
        "original_language": "vi",
        "genre_ids": [28, 10751],
        "release_date": "2025-04-30",
        "vote_average": 7.1,
        "vote_count": 30,
        "popularity": 55.0,
        "poster_path": "/lm8.jpg",
        "overview": "Phim gia đình.",
    }
    raw_upcoming = {
        "id": 888,
        "title": "Upcoming Sci-Fi",
        "original_title": "Upcoming Sci-Fi",
        "original_language": "en",
        "genre_ids": [878, 36],
        "release_date": "2026-12-15",
        "vote_average": 0.0,
        "vote_count": 0,
        "popularity": 90.0,
        "poster_path": "/scifi.jpg",
        "overview": "",
    }
    merged = merge_movie_records(
        [
            ("now_showing", [raw_common]),
            ("coming_soon", [raw_common, raw_upcoming]),
            ("catalog", [raw_common]),
        ],
        fetched_at=fetched_at,
    )
    assert len(merged) == 2
    assert merged[0]["tmdb_id"] == 777
    assert merged[0]["release_status"] == "now_showing"
    assert merged[1]["tmdb_id"] == 888
    assert merged[1]["release_status"] == "coming_soon"

    report = check_movies(merged)
    assert report["issues"] == []


def test_format_title_with_year_no_duplicate_year():
    assert format_title_with_year("Mai", "2024-02-10") == "Mai (2024)"
    assert format_title_with_year("Mai (2024)", "2024-02-10") == "Mai (2024)"
    assert format_title_with_year("Untitled", "") == "Untitled"


def test_extract_vn_theatrical_release_date():
    # VN theatrical (type 3) and limited (type 2) -> returns earliest VN date
    payload_ok = {
        "results": [
            {"iso_3166_1": "US", "release_dates": [{"type": 3, "release_date": "2026-11-01T00:00:00.000Z"}]},
            {
                "iso_3166_1": "VN",
                "release_dates": [
                    {"type": 3, "release_date": "2026-11-20T00:00:00.000Z"},
                    {"type": 2, "release_date": "2026-11-15T00:00:00.000Z"},
                    {"type": 4, "release_date": "2026-12-01T00:00:00.000Z"},
                ],
            },
        ]
    }
    assert extract_vn_theatrical_release_date(payload_ok) == "2026-11-15"

    # VN digital/streaming only (type 4) -> rejected
    payload_digital = {
        "results": [
            {"iso_3166_1": "VN", "release_dates": [{"type": 4, "release_date": "2026-11-20T00:00:00.000Z"}]}
        ]
    }
    assert extract_vn_theatrical_release_date(payload_digital) is None

    # US theatrical only (no VN entry) -> rejected
    payload_us_only = {
        "results": [
            {"iso_3166_1": "US", "release_dates": [{"type": 3, "release_date": "2026-11-20T00:00:00.000Z"}]}
        ]
    }
    assert extract_vn_theatrical_release_date(payload_us_only) is None


def test_enrich_english_titles_updates_non_english_and_keeps_english(monkeypatch):
    import src.fetch_tmdb as fetch_tmdb

    def fake_request_json(session, endpoint, headers, api_key, params, **kwargs):
        assert params == {"language": "en-US"}
        if endpoint == "/movie/372058":
            return {"title": "Your Name."}
        raise RuntimeError("mock network failure")

    monkeypatch.setattr(fetch_tmdb, "_request_json", fake_request_json)
    movies = [
        {"tmdb_id": 100, "title": "Ma Trận (1999)", "original_title": "The Matrix", "original_language": "en", "english_title": ""},
        {"tmdb_id": 372058, "title": "Tên Cậu Là Gì? (2017)", "original_title": "君の名は。", "original_language": "ja", "english_title": "君の名は。"},
        {"tmdb_id": 999, "title": "Mai (2024)", "original_title": "Mai", "original_language": "vi", "english_title": "Mai"},
    ]
    fetch_tmdb._enrich_english_titles(None, movies, headers={}, api_key=None)
    assert movies[0]["english_title"] == "The Matrix"
    assert movies[1]["english_title"] == "Your Name."
    assert movies[2]["english_title"] == "Mai"
