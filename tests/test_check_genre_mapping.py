from src.check_genre_mapping import (
    MOVIELENS_GENRES,
    REFERENCE_MAPPING,
    TMDB_GENRES,
    check_mapping,
    check_movies,
)


def test_reference_mapping_is_complete_and_valid():
    assert len(TMDB_GENRES) == 19 and len(MOVIELENS_GENRES) == 18
    assert set(REFERENCE_MAPPING) == set(TMDB_GENRES.values())
    assert {v for v in REFERENCE_MAPPING.values() if v} <= set(MOVIELENS_GENRES)
    assert REFERENCE_MAPPING["Science Fiction"] == "Sci-Fi"
    assert REFERENCE_MAPPING["Family"] == "Children's"
    assert REFERENCE_MAPPING["Music"] == "Musical"
    assert REFERENCE_MAPPING["History"] is None and REFERENCE_MAPPING["TV Movie"] is None
    assert check_mapping(REFERENCE_MAPPING) == []


def test_check_mapping_flags_missing_misspelled_and_deviating():
    mapping = dict(REFERENCE_MAPPING)
    del mapping["Western"]
    mapping["Family"] = "Childrens"      # misspelled MovieLens name
    mapping["History"] = "War"           # deviates from the plan
    levels = {msg.split("'")[1]: level for level, msg in check_mapping(mapping)}
    assert levels["Western"] == "error"
    assert levels["Family"] == "error"
    assert levels["History"] == "warning"


def test_check_movies_recomputes_from_tmdb_genres():
    movies = [
        {"title": "A", "genres": ["Sci-Fi", "Action"], "tmdb_genres": [878, 28], "source": "tmdb", "fetched_at": "x"},
        {"title": "B", "genres": ["Drama"], "tmdb_genres": [{"id": 36, "name": "History"}, 18], "source": "tmdb", "fetched_at": "x"},
        {"title": "C", "genres": ["Musical"], "tmdb_genres": ["Family"], "source": "tmdb", "fetched_at": "x"},
        {"title": "D", "genres": [], "tmdb_genres": ["TV Movie"], "source": "tmdb_search"},
    ]
    result = check_movies(movies)
    messages = [msg for _, msg in result["issues"]]
    assert result["n_movies"] == 4
    assert any("'C'" in m and "Children's" in m for m in messages)   # Family must become Children's
    assert any("no MovieLens genre" in m for m in messages)          # D is empty after mapping
    assert any("fetched_at" in m for m in messages)                  # D lacks fetched_at
    assert not any("'A'" in m or "'B'" in m for m in messages)


def test_check_movies_handles_pipe_strings_genre_ids_and_top_level_meta():
    movies = [
        {
            "title": "Mai",
            "genres": "Drama|Romance",
            "genre_ids": [18, 10749],
            "release_status": "now_showing",
            "is_vietnamese": True,
        },
        {
            "title": "Dune 2",
            "genres": ["Action", "Adventure", "Sci-Fi"],
            "tmdb_genre_ids": [28, 12, 878],
            "release_status": "coming_soon",
            "is_vietnamese": False,
        },
    ]
    result = check_movies(movies, top_level_meta={"source": "tmdb", "fetched_at": "2026-11-29"})
    assert result["issues"] == []
    assert result["n_vietnamese"] == 1
    assert result["release_status_counts"] == {"now_showing": 1, "coming_soon": 1}
