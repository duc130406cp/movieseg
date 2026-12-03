import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Dict, Optional, Tuple

import pandas as pd
import requests

TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w342"
QUICK_MOVIE_IDS = {1, 2571, 480, 858, 260, 296, 318, 593, 1270, 356}
_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        _THREAD_LOCAL.session = sess
    return sess


def parse_movielens_title(raw_title: str) -> Tuple[str, Optional[str]]:
    year_match = re.search(r"\((\d{4})\)\s*$", raw_title)
    year = year_match.group(1) if year_match else None
    base = raw_title[: year_match.start()].strip() if year_match else raw_title.strip()
    base = re.sub(r"\s*\([^)]*\)\s*$", "", base).strip()
    article = re.match(r"^(.*),\s*(The|A|An)$", base, flags=re.IGNORECASE)
    if article:
        base = f"{article.group(2)} {article.group(1)}"
    return base, year


def _fetch_one(
    movie_id: int,
    raw_title: str,
    headers: Dict[str, str],
    api_key: Optional[str],
) -> Tuple[int, Optional[str]]:
    query, year = parse_movielens_title(raw_title)
    params: Dict[str, str] = {"query": query, "include_adult": "false"}
    if year:
        params["year"] = year
    if api_key and "Authorization" not in headers:
        params["api_key"] = api_key

    sess = _get_session()
    for attempt in range(3):
        try:
            resp = sess.get(TMDB_SEARCH_URL, headers=headers, params=params, timeout=8)
            if resp.status_code == 429:
                time.sleep(min(float(resp.headers.get("Retry-After", 1.5)), 4.0))
                continue
            if resp.status_code != 200:
                return movie_id, None
            results = resp.json().get("results") or []
            if not results and year:
                params_no_year = {k: v for k, v in params.items() if k != "year"}
                resp = sess.get(TMDB_SEARCH_URL, headers=headers, params=params_no_year, timeout=8)
                if resp.status_code == 429:
                    time.sleep(min(float(resp.headers.get("Retry-After", 1.5)), 4.0))
                    continue
                if resp.status_code == 200:
                    results = resp.json().get("results") or []
            for item in results:
                poster_path = item.get("poster_path")
                if poster_path:
                    return movie_id, f"{TMDB_IMG_BASE}{poster_path}"
            return movie_id, None
        except requests.RequestException:
            time.sleep(0.5 * (attempt + 1))
    return movie_id, None


def _load_dotenv(env_path: Path = Path(".env")) -> None:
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


def fetch_posters(
    models_dir: Path = Path("models/artifacts"),
    processed_dir: Path = Path("data/processed"),
    limit: int = 300,
    max_workers: int = 8,
) -> Dict[str, str]:
    _load_dotenv()
    bearer = (os.getenv("TMDB_READ_TOKEN") or os.getenv("TMDB_BEARER_TOKEN") or "").strip()
    api_key = os.getenv("TMDB_API_KEY", "").strip() or None
    if not bearer and not api_key:
        raise RuntimeError("Set TMDB_READ_TOKEN (or TMDB_BEARER_TOKEN) or TMDB_API_KEY in .env or environment variables.")

    headers = {"accept": "application/json"}
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"

    movies_df = pd.read_parquet(models_dir / "movies_meta.parquet")
    train_df = pd.read_parquet(processed_dir / "train.parquet")

    if limit <= 0:
        target_ids = movies_df["movie_id"].astype(int).tolist()
    else:
        pop_ids = train_df["movie_id"].value_counts().head(limit).index.astype(int).tolist()
        high_rated = (
            train_df.groupby("movie_id")["rating"]
            .agg(["count", "mean"])
            .query("count >= 25")
            .sort_values("mean", ascending=False)
            .head(150)
            .index.astype(int)
            .tolist()
        )
        target_ids = list(dict.fromkeys(list(QUICK_MOVIE_IDS) + pop_ids + high_rated))
    title_map = movies_df.set_index("movie_id")["title"].to_dict()

    out_path = models_dir / "movie_posters.json"
    posters: Dict[str, str] = {}
    if out_path.exists():
        posters = json.loads(out_path.read_text(encoding="utf-8"))

    pending = [
        (mid, str(title_map[mid]))
        for mid in target_ids
        if mid in title_map and str(mid) not in posters
    ]
    print(f"Fetching posters for {len(pending)} pending movies (existing: {len(posters)})...", flush=True)

    done_cnt = 0
    found_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, mid, title, headers, api_key) for mid, title in pending]
        for fut in as_completed(futures):
            mid, url = fut.result()
            done_cnt += 1
            if url:
                posters[str(mid)] = url
                found_cnt += 1
            if done_cnt % 500 == 0 or done_cnt == len(pending):
                print(f"  progress: {done_cnt}/{len(pending)} (+{found_cnt} new posters)", flush=True)
                out_path.write_text(json.dumps(posters, indent=2, sort_keys=True), encoding="utf-8")

    out_path.write_text(json.dumps(posters, indent=2, sort_keys=True), encoding="utf-8")
    return posters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch TMDB poster URLs for MovieLens movies.")
    parser.add_argument("--out", type=Path, default=Path("models/artifacts"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--limit", type=int, default=300, help="0 = fetch all movies in movies_meta.parquet")
    parser.add_argument("--workers", type=int, default=12)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = fetch_posters(
        models_dir=args.out,
        processed_dir=args.processed_dir,
        limit=args.limit,
        max_workers=args.workers,
    )
    print(f"Saved {len(result)} poster URLs to {args.out / 'movie_posters.json'}")
