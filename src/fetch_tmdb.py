"""Fetch Vietnamese and theatrical movies from TMDB API for offline serving (TV4).

Usage:
    python -m src.fetch_tmdb --out models/artifacts/vn_movies.json

Reads TMDB_READ_TOKEN (preferred Bearer token) or TMDB_API_KEY from `.env` or
environment variables. Applies the official TMDB -> MovieLens genre mapping
verified by `src.check_genre_mapping` and exports ~1,500-2,000 movies to
`models/artifacts/vn_movies.json` for 100% offline demo serving.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import requests

from src.check_genre_mapping import REFERENCE_MAPPING, TMDB_GENRES

TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w342"
TMDB_MOVIE_ID_OFFSET = 1_000_000
TMDB_ATTRIBUTION = "This product uses the TMDB API but is not endorsed or certified by TMDB."

STATUS_PRIORITY = {
    "now_showing": 0,
    "coming_soon": 1,
    "catalog": 2,
}

VN_THEATRICAL_RELEASE_TYPES = {2, 3}


def extract_vn_theatrical_release_date(release_dates_payload: Mapping[str, Any]) -> Optional[str]:
    """Return earliest VN theatrical release date (YYYY-MM-DD) for release types 2 or 3, or None."""
    results = release_dates_payload.get("results") or []
    vn_dates: List[str] = []
    matched_theatrical = False
    for entry in results:
        if str(entry.get("iso_3166_1") or "").upper() != "VN":
            continue
        for rd in entry.get("release_dates") or []:
            try:
                rtype = int(rd.get("type") or 0)
            except (TypeError, ValueError):
                continue
            if rtype in VN_THEATRICAL_RELEASE_TYPES:
                matched_theatrical = True
                raw_date = str(rd.get("release_date") or "").strip()[:10]
                if len(raw_date) == 10 and raw_date[4] == "-" and raw_date[7] == "-":
                    vn_dates.append(raw_date)
    if not matched_theatrical:
        return None
    return min(vn_dates) if vn_dates else ""


def _verify_vn_theatrical_releases(
    session: requests.Session,
    raw_items: Sequence[Mapping[str, Any]],
    headers: Dict[str, str],
    api_key: Optional[str],
    label: str,
) -> Tuple[List[Dict[str, Any]], Set[int]]:
    """Verify each candidate via /movie/{id}/release_dates.

    Returns (verified_theatrical_items, verification_failed_tids) so callers can distinguish
    explicitly verified non-theatrical titles from transient verification errors.
    """
    verified: List[Dict[str, Any]] = []
    failed_tids: Set[int] = set()
    dropped = 0
    for item in raw_items:
        tid = item.get("id")
        if tid is None:
            continue
        poster_path = (item.get("poster_path") or "").strip()
        ml_genres, _ = map_tmdb_genres(item.get("genre_ids") or [])
        if not poster_path or not ml_genres:
            continue
        try:
            payload = _request_json(
                session,
                f"/movie/{int(tid)}/release_dates",
                headers=headers,
                api_key=api_key,
                params={},
            )
        except RuntimeError:
            dropped += 1
            failed_tids.add(int(tid))
            continue
        vn_date = extract_vn_theatrical_release_date(payload)
        if vn_date is None:
            dropped += 1
            continue
        updated = dict(item)
        if vn_date:
            updated["release_date"] = vn_date
        verified.append(updated)
    print(
        f"  {label} VN theatrical verified (type 2/3): {len(verified)} kept, {dropped} dropped "
        f"({len(failed_tids)} failed)",
        flush=True,
    )
    return verified, failed_tids


def _filter_vn_theatrical_releases(
    session: requests.Session,
    raw_items: Sequence[Mapping[str, Any]],
    headers: Dict[str, str],
    api_key: Optional[str],
    label: str,
) -> List[Dict[str, Any]]:
    """Verify each candidate via /movie/{id}/release_dates and keep only VN theatrical releases (type 2 or 3)."""
    verified, _ = _verify_vn_theatrical_releases(session, raw_items, headers, api_key, label)
    return verified


def load_dotenv(env_path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from a `.env` file without overriding existing env vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_tmdb_auth(env_path: Path = Path(".env")) -> Tuple[Dict[str, str], Optional[str]]:
    """Return (headers, api_key) for TMDB v3 requests."""
    load_dotenv(env_path)
    bearer = (os.getenv("TMDB_READ_TOKEN") or os.getenv("TMDB_BEARER_TOKEN") or "").strip()
    api_key = os.getenv("TMDB_API_KEY", "").strip() or None
    if not bearer and not api_key:
        raise RuntimeError(
            "Missing TMDB credentials. Set TMDB_READ_TOKEN or TMDB_API_KEY in .env or environment."
        )
    headers = {"accept": "application/json"}
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    return headers, api_key


def map_tmdb_genres(genre_ids: Iterable[Any]) -> Tuple[List[str], List[str]]:
    """Map TMDB genre IDs (or names) to (movielens_genres, tmdb_genres)."""
    tmdb_names: List[str] = []
    for raw in genre_ids or []:
        if isinstance(raw, int):
            name = TMDB_GENRES.get(raw)
        elif isinstance(raw, str) and raw.isdigit():
            name = TMDB_GENRES.get(int(raw))
        elif isinstance(raw, str) and raw in REFERENCE_MAPPING:
            name = raw
        else:
            name = None
        if name and name not in tmdb_names:
            tmdb_names.append(name)

    ml_names = sorted({REFERENCE_MAPPING[g] for g in tmdb_names if REFERENCE_MAPPING.get(g) is not None})
    return ml_names, sorted(tmdb_names)


def format_title_with_year(title: str, release_date: str) -> str:
    clean = " ".join((title or "").split()).strip()
    if not clean:
        return ""
    year = (release_date or "")[:4]
    if len(year) == 4 and year.isdigit() and not clean.endswith(f"({year})"):
        return f"{clean} ({year})"
    return clean


def normalize_tmdb_movie(
    raw: Mapping[str, Any],
    release_status: str,
    fetched_at: str,
) -> Optional[Dict[str, Any]]:
    """Normalize a raw TMDB movie payload; returns None if missing poster, title, or ML genres."""
    tmdb_id = raw.get("id")
    if tmdb_id is None:
        return None
    tmdb_id = int(tmdb_id)

    poster_path = (raw.get("poster_path") or "").strip()
    if not poster_path:
        return None

    ml_genres, tmdb_genres = map_tmdb_genres(raw.get("genre_ids") or [])
    if not ml_genres:
        return None

    release_date = str(raw.get("release_date") or "").strip()
    raw_title = str(raw.get("title") or raw.get("original_title") or "").strip()
    original_title = str(raw.get("original_title") or raw_title).strip()
    title = format_title_with_year(raw_title, release_date)
    if not title:
        return None

    original_language = str(raw.get("original_language") or "").strip().lower()
    english_title = str(raw.get("english_title") or original_title).strip()
    overview = " ".join(str(raw.get("overview") or "").split())
    if len(overview) > 220:
        overview = overview[:217].rstrip() + "..."

    return {
        "movie_id": TMDB_MOVIE_ID_OFFSET + tmdb_id,
        "tmdb_id": tmdb_id,
        "title": title,
        "original_title": original_title,
        "english_title": english_title,
        "original_language": original_language,
        "genres": ml_genres,
        "tmdb_genres": tmdb_genres,
        "release_date": release_date,
        "release_status": release_status,
        "is_vietnamese": original_language == "vi",
        "vote_average": round(float(raw.get("vote_average") or 0.0), 2),
        "vote_count": int(raw.get("vote_count") or 0),
        "popularity": round(float(raw.get("popularity") or 0.0), 3),
        "poster_url": f"{TMDB_IMG_BASE}{poster_path}",
        "overview": overview,
        "source": "tmdb",
        "fetched_at": fetched_at,
    }


def _request_json(
    session: requests.Session,
    endpoint: str,
    headers: Dict[str, str],
    api_key: Optional[str],
    params: Dict[str, Any],
    timeout: float = 12.0,
    max_retries: int = 3,
) -> Dict[str, Any]:
    url = f"{TMDB_API_BASE}{endpoint}"
    req_params = dict(params)
    if api_key and "Authorization" not in headers:
        req_params["api_key"] = api_key

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, headers=headers, params=req_params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = float(resp.headers.get("Retry-After", 1.0 + attempt))
                time.sleep(min(retry_after, 5.0))
                continue
            raise RuntimeError(f"TMDB API error {resp.status_code} on {endpoint}: {resp.text[:200]}")
        except requests.RequestException as exc:
            last_exc = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"TMDB request failed for {endpoint}: {last_exc}")


def _fetch_paginated(
    session: requests.Session,
    endpoint: str,
    headers: Dict[str, str],
    api_key: Optional[str],
    base_params: Dict[str, Any],
    max_pages: int,
    target_valid: Optional[int] = None,
    existing_ids: Optional[set] = None,
) -> List[Dict[str, Any]]:
    collected: List[Dict[str, Any]] = []
    seen_local = set()
    valid_count = 0
    page = 1
    total_pages = max_pages

    while page <= min(max_pages, total_pages):
        payload = _request_json(
            session,
            endpoint,
            headers=headers,
            api_key=api_key,
            params={**base_params, "page": page},
        )
        total_pages = int(payload.get("total_pages") or 1)
        results = payload.get("results") or []
        if not results:
            break

        for item in results:
            tid = item.get("id")
            if tid is None or tid in seen_local:
                continue
            seen_local.add(tid)
            collected.append(item)
            if target_valid is not None:
                if existing_ids is not None and int(tid) in existing_ids:
                    continue
                ml_genres, _ = map_tmdb_genres(item.get("genre_ids") or [])
                if ml_genres and (item.get("poster_path") or "").strip():
                    valid_count += 1
                    if valid_count >= target_valid:
                        return collected
        page += 1

    return collected


def merge_movie_records(
    buckets: Sequence[Tuple[str, Sequence[Mapping[str, Any]]]],
    fetched_at: str,
) -> List[Dict[str, Any]]:
    """Merge and deduplicate normalized movies, prioritizing now_showing > coming_soon > catalog."""
    by_id: Dict[int, Dict[str, Any]] = {}
    for status, raw_items in buckets:
        for raw in raw_items:
            normalized = normalize_tmdb_movie(raw, release_status=status, fetched_at=fetched_at)
            if normalized is None:
                continue
            tid = normalized["tmdb_id"]
            existing = by_id.get(tid)
            if existing is None:
                by_id[tid] = normalized
            else:
                if STATUS_PRIORITY[status] < STATUS_PRIORITY[existing["release_status"]]:
                    existing["release_status"] = status
                if not existing["overview"] and normalized["overview"]:
                    existing["overview"] = normalized["overview"]
                if (
                    normalized.get("english_title")
                    and (
                        not existing.get("english_title")
                        or (
                            existing["english_title"] == existing["original_title"]
                            and normalized["english_title"] != normalized["original_title"]
                        )
                    )
                ):
                    existing["english_title"] = normalized["english_title"]
                if normalized["is_vietnamese"]:
                    existing["is_vietnamese"] = True

    movies = list(by_id.values())
    movies.sort(
        key=lambda m: (
            STATUS_PRIORITY.get(m["release_status"], 9),
            -float(m["popularity"]),
            int(m["tmdb_id"]),
        )
    )
    return movies


def _enrich_english_titles(
    session: requests.Session,
    movies: List[Dict[str, Any]],
    headers: Dict[str, str],
    api_key: Optional[str],
) -> None:
    """Populate `english_title` via TMDB /movie/{id}?language=en-US for non-English titles."""
    enriched = 0
    for movie in movies:
        if str(movie.get("original_language") or "").lower() == "en":
            movie["english_title"] = movie.get("original_title") or movie.get("title") or ""
            continue
        tid = movie.get("tmdb_id")
        if tid is None:
            continue
        try:
            detail = _request_json(
                session,
                f"/movie/{int(tid)}",
                headers=headers,
                api_key=api_key,
                params={"language": "en-US"},
            )
            en_title = str(detail.get("title") or "").strip()
            if en_title:
                movie["english_title"] = en_title
                enriched += 1
        except RuntimeError:
            continue
    print(f"  Enriched english_title for {enriched} non-English movies", flush=True)


def fetch_vn_movies(
    out_path: Path = Path("models/artifacts/vn_movies.json"),
    env_path: Path = Path(".env"),
    vn_limit: int = 450,
    theatrical_limit: int = 1000,
    recent_theatrical_limit: int = 500,
    now_playing_max_pages: int = 10,
    upcoming_max_pages: int = 10,
) -> Dict[str, Any]:
    """Fetch VN now_playing, upcoming, Vietnamese movies, and 2001+ VN theatrical releases."""
    headers, api_key = get_tmdb_auth(env_path)
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with requests.Session() as session:
        print("Fetching TMDB movie/now_playing (region=VN)...", flush=True)
        now_playing_raw = _fetch_paginated(
            session,
            "/movie/now_playing",
            headers=headers,
            api_key=api_key,
            base_params={"region": "VN", "language": "vi-VN"},
            max_pages=now_playing_max_pages,
        )
        print(f"  now_playing raw: {len(now_playing_raw)}", flush=True)
        now_playing_verified = _filter_vn_theatrical_releases(
            session, now_playing_raw, headers=headers, api_key=api_key, label="now_playing"
        )

        print("Fetching TMDB movie/upcoming (region=VN)...", flush=True)
        upcoming_raw = _fetch_paginated(
            session,
            "/movie/upcoming",
            headers=headers,
            api_key=api_key,
            base_params={"region": "VN", "language": "vi-VN"},
            max_pages=upcoming_max_pages,
        )
        print(f"  upcoming raw: {len(upcoming_raw)}", flush=True)
        upcoming_verified = _filter_vn_theatrical_releases(
            session, upcoming_raw, headers=headers, api_key=api_key, label="upcoming"
        )

        existing_ids = {
            int(m["id"]) for m in now_playing_verified + upcoming_verified if m.get("id") is not None
        }

        print(f"Fetching top ~{vn_limit} Vietnamese movies (with_original_language=vi)...", flush=True)
        vn_raw = _fetch_paginated(
            session,
            "/discover/movie",
            headers=headers,
            api_key=api_key,
            base_params={
                "with_original_language": "vi",
                "language": "vi-VN",
                "include_adult": "false",
                "sort_by": "popularity.desc",
            },
            max_pages=50,
            target_valid=vn_limit,
            existing_ids=existing_ids,
        )
        print(f"  vietnamese raw: {len(vn_raw)}", flush=True)

        existing_ids.update(int(m["id"]) for m in vn_raw if m.get("id") is not None)

        print(f"Fetching top ~{theatrical_limit} VN theatrical releases (2001+)...", flush=True)
        theatrical_raw = _fetch_paginated(
            session,
            "/discover/movie",
            headers=headers,
            api_key=api_key,
            base_params={
                "region": "VN",
                "with_release_type": "3",
                "primary_release_date.gte": "2001-01-01",
                "language": "vi-VN",
                "include_adult": "false",
                "sort_by": "popularity.desc",
            },
            max_pages=80,
            target_valid=theatrical_limit,
            existing_ids=existing_ids,
        )
        print(f"  theatrical 2001+ raw: {len(theatrical_raw)}", flush=True)

        existing_ids.update(int(m["id"]) for m in theatrical_raw if m.get("id") is not None)

        print(f"Fetching top ~{recent_theatrical_limit} recent VN theatrical releases (2024-2026)...", flush=True)
        recent_theatrical_raw = _fetch_paginated(
            session,
            "/discover/movie",
            headers=headers,
            api_key=api_key,
            base_params={
                "region": "VN",
                "with_release_type": "2|3",
                "release_date.gte": "2024-01-01",
                "language": "vi-VN",
                "include_adult": "false",
                "sort_by": "popularity.desc",
            },
            max_pages=40,
            target_valid=recent_theatrical_limit,
            existing_ids=existing_ids,
        )
        print(f"  recent theatrical 2024-2026 raw: {len(recent_theatrical_raw)}", flush=True)

        movies = merge_movie_records(
            [
                ("now_showing", now_playing_verified),
                ("coming_soon", upcoming_verified),
                ("catalog", vn_raw),
                ("catalog", theatrical_raw),
                ("catalog", recent_theatrical_raw),
            ],
            fetched_at=fetched_at,
        )
        print("Enriching english_title for non-English movies...", flush=True)
        _enrich_english_titles(session, movies, headers=headers, api_key=api_key)

    counts_by_status = {
        status: sum(1 for m in movies if m["release_status"] == status)
        for status in ("now_showing", "coming_soon", "catalog")
    }
    n_vietnamese = sum(1 for m in movies if m["is_vietnamese"])

    payload = {
        "meta": {
            "source": "tmdb",
            "region": "VN",
            "vn_theatrical_verified": True,
            "fetched_at": fetched_at,
            "n_movies": len(movies),
            "counts_by_status": counts_by_status,
            "n_vietnamese": n_vietnamese,
            "tmdb_movie_id_offset": TMDB_MOVIE_ID_OFFSET,
            "tmdb_attribution": TMDB_ATTRIBUTION,
        },
        "movies": movies,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(
        f"Saved {len(movies)} movies ({size_kb:.1f} KB) to {out_path} | "
        f"statuses={counts_by_status}, vietnamese={n_vietnamese}",
        flush=True,
    )
    return payload


def refresh_vn_theatrical_status(
    out_path: Path = Path("models/artifacts/vn_movies.json"),
    env_path: Path = Path(".env"),
    now_playing_max_pages: int = 10,
    upcoming_max_pages: int = 10,
) -> Dict[str, Any]:
    """Refresh now_showing/coming_soon/catalog statuses in-place, preserving movie_id order."""
    out_path = Path(out_path)
    if not out_path.exists():
        raise FileNotFoundError(f"Catalog file not found: {out_path}")

    raw_payload = json.loads(out_path.read_text(encoding="utf-8"))
    if isinstance(raw_payload, dict):
        movies: List[Dict[str, Any]] = list(raw_payload.get("movies") or [])
        meta: Dict[str, Any] = dict(raw_payload.get("meta") or {})
    else:
        movies = list(raw_payload or [])
        meta = {}

    headers, api_key = get_tmdb_auth(env_path)
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with requests.Session() as session:
        print("Refreshing TMDB movie/now_playing (region=VN)...", flush=True)
        now_playing_raw = _fetch_paginated(
            session,
            "/movie/now_playing",
            headers=headers,
            api_key=api_key,
            base_params={"region": "VN", "language": "vi-VN"},
            max_pages=now_playing_max_pages,
        )
        now_playing_verified, now_failed = _verify_vn_theatrical_releases(
            session, now_playing_raw, headers=headers, api_key=api_key, label="now_playing"
        )

        print("Refreshing TMDB movie/upcoming (region=VN)...", flush=True)
        upcoming_raw = _fetch_paginated(
            session,
            "/movie/upcoming",
            headers=headers,
            api_key=api_key,
            base_params={"region": "VN", "language": "vi-VN"},
            max_pages=upcoming_max_pages,
        )
        upcoming_verified, up_failed = _verify_vn_theatrical_releases(
            session, upcoming_raw, headers=headers, api_key=api_key, label="upcoming"
        )

    if not now_playing_raw and not upcoming_raw:
        raise RuntimeError(
            "TMDB returned empty now_playing and upcoming lists; aborting refresh to protect existing statuses."
        )

    failed_tids = now_failed | up_failed
    now_by_tid = {
        int(m["id"]): m for m in now_playing_verified if m.get("id") is not None
    }
    up_by_tid = {
        int(m["id"]): m
        for m in upcoming_verified
        if m.get("id") is not None and int(m["id"]) not in now_by_tid
    }

    existing_tids: set[int] = set()
    transitions: List[Dict[str, Any]] = []
    preserved_on_error: List[Dict[str, Any]] = []
    for movie in movies:
        tid = int(movie.get("tmdb_id") if movie.get("tmdb_id") is not None else int(movie["movie_id"]) - TMDB_MOVIE_ID_OFFSET)
        existing_tids.add(tid)
        old_status = str(movie.get("release_status") or "catalog")

        if tid in now_by_tid:
            new_status = "now_showing"
            live: Optional[Mapping[str, Any]] = now_by_tid[tid]
        elif tid in up_by_tid:
            new_status = "coming_soon"
            live = up_by_tid[tid]
        elif tid in failed_tids:
            new_status = old_status
            live = None
            preserved_on_error.append(
                {
                    "tmdb_id": tid,
                    "title": str(movie.get("title") or ""),
                    "preserved_status": old_status,
                }
            )
        else:
            new_status = "catalog"
            live = None

        if new_status != old_status:
            transitions.append(
                {
                    "tmdb_id": tid,
                    "title": str(movie.get("title") or ""),
                    "old_status": old_status,
                    "new_status": new_status,
                    "release_date": str(
                        (live.get("release_date") if live and live.get("release_date") else movie.get("release_date"))
                        or ""
                    ),
                }
            )

        movie["release_status"] = new_status
        if live is not None:
            movie["vote_average"] = round(float(live.get("vote_average") or 0.0), 2)
            movie["vote_count"] = int(live.get("vote_count") or 0)
            movie["popularity"] = round(float(live.get("popularity") or 0.0), 3)
            live_date = str(live.get("release_date") or "").strip()
            if live_date:
                movie["release_date"] = live_date
            movie["fetched_at"] = fetched_at
        elif old_status in ("now_showing", "coming_soon"):
            movie["fetched_at"] = fetched_at

    untracked_now_showing = [
        {
            "tmdb_id": tid,
            "title": str(m.get("title") or ""),
            "release_date": str(m.get("release_date") or ""),
        }
        for tid, m in now_by_tid.items()
        if tid not in existing_tids
    ]
    untracked_coming_soon = [
        {
            "tmdb_id": tid,
            "title": str(m.get("title") or ""),
            "release_date": str(m.get("release_date") or ""),
        }
        for tid, m in up_by_tid.items()
        if tid not in existing_tids
    ]

    counts_by_status = {
        status: sum(1 for m in movies if m.get("release_status") == status)
        for status in ("now_showing", "coming_soon", "catalog")
    }
    n_vietnamese = sum(1 for m in movies if m.get("is_vietnamese"))

    meta["fetched_at"] = fetched_at
    meta["counts_by_status"] = counts_by_status
    meta["n_movies"] = len(movies)
    meta["n_vietnamese"] = n_vietnamese

    payload = {
        "meta": meta,
        "movies": movies,
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)

    print(
        f"Refreshed {len(movies)} movies in-place at {out_path} | "
        f"statuses={counts_by_status}, transitions={len(transitions)}, preserved_on_error={len(preserved_on_error)}",
        flush=True,
    )
    for t in transitions:
        print(
            f"  {t['old_status']} -> {t['new_status']}: {t['release_date']} | {t['title']} (tid={t['tmdb_id']})",
            flush=True,
        )
    if untracked_now_showing or untracked_coming_soon:
        print(
            f"  Untracked live movies not in catalog (kept out to preserve vn_embeddings.npy alignment; "
            f"re-run full fetch + `python -m src.build_embeddings` if adding rows): "
            f"now_showing={len(untracked_now_showing)}, coming_soon={len(untracked_coming_soon)}",
            flush=True,
        )

    return {
        "meta": meta,
        "transitions": transitions,
        "preserved_on_error": preserved_on_error,
        "untracked_now_showing": untracked_now_showing,
        "untracked_coming_soon": untracked_coming_soon,
        "movies": movies,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch VN theatrical & Vietnamese movies from TMDB API.")
    parser.add_argument("--out", type=Path, default=Path("models/artifacts/vn_movies.json"))
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--vn-limit", type=int, default=450)
    parser.add_argument("--theatrical-limit", type=int, default=1000)
    parser.add_argument(
        "--refresh-status",
        action="store_true",
        help="Only refresh now_showing/coming_soon/catalog statuses in-place on an existing JSON file, preserving movie_id order for vn_embeddings.npy.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.refresh_status:
        refresh_vn_theatrical_status(
            out_path=args.out,
            env_path=args.env,
        )
    else:
        fetch_vn_movies(
            out_path=args.out,
            env_path=args.env,
            vn_limit=args.vn_limit,
            theatrical_limit=args.theatrical_limit,
        )
