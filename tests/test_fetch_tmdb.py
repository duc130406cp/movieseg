import os
from pathlib import Path

from src.check_genre_mapping import check_movies
from src.fetch_tmdb import (
    TMDB_MOVIE_ID_OFFSET,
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
    assert movie["genres"] == ["Drama", "Romance"]
    assert movie["is_vietnamese"] is True
    assert movie["source"] == "tmdb"
    assert movie["fetched_at"] == fetched_at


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
