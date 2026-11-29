"""TV3 cross-check of the TMDB -> MovieLens genre mapping and of models/artifacts/vn_movies.json.

The reference follows the plan (Ke_hoach_phan_cong_Moc3_va_Mo_rong.pdf): Science Fiction -> Sci-Fi,
Family -> Children's, Music -> Musical; History and TV Movie are dropped; every other TMDB genre
keeps its name. TMDB has a fixed list of 19 movie genres (GET /genre/movie/list); MovieLens 1M has
18 (Film-Noir has no TMDB counterpart).

Usage:
    python -m src.check_genre_mapping                                    # defaults to models/artifacts/vn_movies.json
    python -m src.check_genre_mapping --movies models/artifacts/vn_movies.json
    python -m src.check_genre_mapping --mapping path/to/mapping.json     # {"TMDB name": "ML name" | null}

Exit code 1 when an error is found (warnings only print).
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

# TMDB movie genre id -> name (official list, 19 genres)
TMDB_GENRES: Dict[int, str] = {
    28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime", 99: "Documentary",
    18: "Drama", 10751: "Family", 14: "Fantasy", 36: "History", 27: "Horror", 10402: "Music",
    9648: "Mystery", 10749: "Romance", 878: "Science Fiction", 10770: "TV Movie", 53: "Thriller",
    10752: "War", 37: "Western",
}
MOVIELENS_GENRES = (
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
)
# Reference mapping from the plan; None = dropped on purpose.
REFERENCE_MAPPING: Dict[str, Optional[str]] = {
    name: name for name in TMDB_GENRES.values() if name in MOVIELENS_GENRES
}
REFERENCE_MAPPING.update(
    {"Science Fiction": "Sci-Fi", "Family": "Children's", "Music": "Musical", "History": None, "TV Movie": None}
)
# Known semantic approximations worth stating in the report (not errors).
APPROXIMATIONS = {
    "Family": "TMDB 'Family' also covers family dramas for adults; MovieLens 'Children's' is narrower.",
    "Music": "TMDB 'Music' includes concert films and music biopics, not only musicals.",
    "History": "Dropped: historical films lose this signal (often also tagged Drama or War on TMDB).",
    "TV Movie": "Dropped: should not occur at all if only theatrical releases (type 2/3) are kept.",
}

DEFAULT_MOVIES_PATH = Path("models/artifacts/vn_movies.json")
Issue = Tuple[str, str]  # (level, message) with level in {"error", "warning"}


def check_mapping(mapping: Mapping[str, Optional[str]]) -> List[Issue]:
    issues: List[Issue] = []
    for tmdb_name in TMDB_GENRES.values():
        if tmdb_name not in mapping:
            issues.append(("error", f"TMDB genre '{tmdb_name}' is not handled (map it or set it to null)."))
    for tmdb_name, ml_name in mapping.items():
        if tmdb_name not in REFERENCE_MAPPING:
            issues.append(("warning", f"'{tmdb_name}' is not a TMDB movie genre name."))
            continue
        if ml_name is not None and ml_name not in MOVIELENS_GENRES:
            issues.append(("error", f"'{tmdb_name}' -> '{ml_name}': not a MovieLens genre (check spelling)."))
        elif ml_name != REFERENCE_MAPPING[tmdb_name]:
            issues.append(
                ("warning", f"'{tmdb_name}' -> {ml_name!r} differs from the plan ({REFERENCE_MAPPING[tmdb_name]!r}).")
            )
    return issues


def _movie_list(data: Any) -> List[Mapping[str, Any]]:
    if isinstance(data, list):
        return data
    if isinstance(data, Mapping):
        for key in ("movies", "items", "data", "results"):
            if isinstance(data.get(key), list):
                return data[key]
    raise ValueError("vn_movies.json: expected a list of movies or an object with a 'movies' list.")


def _as_names(values: Any) -> List[str]:
    if not values:
        return []
    if isinstance(values, str):
        values = [part.strip() for part in values.split("|") if part.strip()]
    names = []
    for value in values:
        if isinstance(value, Mapping):
            value = value.get("name", value.get("id"))
        names.append(TMDB_GENRES.get(value, value) if isinstance(value, int) else str(value))
    return names


def check_movies(
    movies: List[Mapping[str, Any]],
    genre_key: str = "genres",
    tmdb_key: str = "tmdb_genres",
    top_level_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Check mapped MovieLens genres of each movie; if TMDB genres are stored too, recompute and compare."""
    issues: List[Issue] = []
    counts: Counter = Counter()
    status_counts: Counter = Counter()
    vietnamese_count = 0
    empty, mismatched = [], []
    meta = top_level_meta or {}
    fallback_tmdb_keys = (tmdb_key, "tmdb_genre_ids", "genre_ids") if tmdb_key == "tmdb_genres" else (tmdb_key,)

    for index, movie in enumerate(movies):
        title = movie.get("title") or movie.get("name") or f"#{index}"
        ml = _as_names(movie.get(genre_key, []))
        bad = [g for g in ml if g not in MOVIELENS_GENRES]
        if bad:
            issues.append(("error", f"'{title}': genres {bad} are not MovieLens genres."))
        if not ml:
            empty.append(title)
        counts.update(g for g in ml if g in MOVIELENS_GENRES)
        matched_tmdb_key = next((k for k in fallback_tmdb_keys if k in movie), None)
        if matched_tmdb_key is not None:
            expected = sorted({REFERENCE_MAPPING.get(g) for g in _as_names(movie[matched_tmdb_key])} - {None})
            if sorted(set(ml)) != expected:
                mismatched.append((title, sorted(set(ml)), expected))
        if "release_status" in movie and movie["release_status"] is not None:
            status_counts[str(movie["release_status"])] += 1
        if movie.get("is_vietnamese") is True:
            vietnamese_count += 1
    if empty:
        issues.append(("warning", f"{len(empty)} movie(s) have no MovieLens genre after mapping, e.g. {empty[:5]}."))
    for title, got, expected in mismatched[:10]:
        issues.append(("error", f"'{title}': mapped {got}, expected {expected} from its TMDB genres."))
    if len(mismatched) > 10:
        issues.append(("error", f"... {len(mismatched) - 10} more movies with a mapping mismatch."))
    for movie_field in ("source", "fetched_at"):
        if meta.get(movie_field):
            continue
        missing = sum(1 for m in movies if not m.get(movie_field))
        if missing:
            issues.append(("error", f"{missing} movie(s) lack '{movie_field}' (required by the plan)."))
    return {
        "n_movies": len(movies),
        "genre_counts": dict(counts.most_common()),
        "never_used_movielens_genres": [g for g in MOVIELENS_GENRES if counts[g] == 0],
        "release_status_counts": dict(status_counts.most_common()),
        "n_vietnamese": vietnamese_count,
        "issues": issues,
    }


def _report(issues: List[Issue]) -> bool:
    for level, message in issues:
        print(f"[{level.upper()}] {message}")
    return any(level == "error" for level, _ in issues)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-check TMDB -> MovieLens genre mapping (TV3).")
    parser.add_argument("--mapping", type=Path, help='JSON object {"TMDB genre": "MovieLens genre" | null}')
    parser.add_argument(
        "--movies",
        type=Path,
        help=f"vn_movies.json written by src.fetch_tmdb (default: {DEFAULT_MOVIES_PATH.as_posix()} when no flag given)",
    )
    parser.add_argument("--genre-key", default="genres", help="field holding the mapped MovieLens genres")
    parser.add_argument("--tmdb-key", default="tmdb_genres", help="field holding the original TMDB genres, if any")
    args = parser.parse_args()
    if not args.mapping and not args.movies:
        if DEFAULT_MOVIES_PATH.exists():
            args.movies = DEFAULT_MOVIES_PATH
        else:
            parser.error(
                f"{DEFAULT_MOVIES_PATH.as_posix()} not found yet (run src.fetch_tmdb first) "
                "or pass --mapping and/or --movies."
            )

    has_error = False
    if args.mapping:
        print(f"== Mapping {args.mapping}")
        has_error |= _report(check_mapping(json.loads(args.mapping.read_text(encoding="utf-8"))))
    if args.movies:
        print(f"== Movies {args.movies}")
        raw_data = json.loads(args.movies.read_text(encoding="utf-8"))
        top_meta = raw_data if isinstance(raw_data, Mapping) else None
        result = check_movies(_movie_list(raw_data), args.genre_key, args.tmdb_key, top_level_meta=top_meta)
        print(f"{result['n_movies']} movies; genre counts: {result['genre_counts']}")
        if result["release_status_counts"] or result["n_vietnamese"]:
            print(f"Release status: {result['release_status_counts']} | Vietnamese movies: {result['n_vietnamese']}")
        print(f"MovieLens genres never used: {result['never_used_movielens_genres']}")
        has_error |= _report(result["issues"])
    print("== Known approximations to state in the report:")
    for name, note in APPROXIMATIONS.items():
        print(f"  - {name}: {note}")
    raise SystemExit(1 if has_error else 0)


if __name__ == "__main__":
    main()
