import difflib
import json
import logging
import math
from pathlib import Path
import re
import time
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import unicodedata
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sklearn.feature_extraction.text import TfidfVectorizer

from src.ncf import NCFRecommender
from src.preprocessing import get_unique_genres
from src.rerank import (
    DEFAULT_MAX_PER_SERIES,
    ML_WEIGHTS,
    SERIES_CAP_MAX_LAMBDA,
    TMDB_WEIGHTS,
    blend_similarity,
    candidate_pool_size,
    center_rows,
    minmax01,
    mmr_rerank,
    series_connector_prefixes,
    series_key,
    series_matrix,
    unit_rows,
)

TMDB_ATTRIBUTION = "This product uses the TMDB API but is not endorsed or certified by TMDB."
RELEASE_STATUS_PRIORITY = {"now_showing": 0, "coming_soon": 1, "catalog": 2}
RELEASE_STATUS_TAGS = {"now_showing": "Đang chiếu", "coming_soon": "Sắp chiếu"}
LANGUAGE_DISPLAY_NAMES = {
    "vi": "Việt",
    "ja": "Nhật",
    "ko": "Hàn",
    "en": "nói tiếng Anh",
    "zh": "Hoa",
    "cn": "Hoa",
    "th": "Thái",
    "fr": "Pháp",
    "es": "Tây Ban Nha",
    "id": "Indonesia",
}
_YEAR_SUFFIX_RE = re.compile(r"\s*\(\d{4}\)\s*$")
_SEARCH_PUNCT_RE = re.compile(r"[^\w\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _normalize_search_text(text: str) -> str:
    s = (text or "").strip().lower().replace("đ", "d").replace("'", "").replace("\u2019", "")
    decomposed = unicodedata.normalize("NFKD", s)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = _SEARCH_PUNCT_RE.sub(" ", stripped).replace("_", " ")
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _strip_year_and_article(title: str) -> Tuple[str, str]:
    """Return (base_without_year, article_front_variant) for MovieLens/TMDB titles."""
    base = _YEAR_SUFFIX_RE.sub("", (title or "").strip()).strip()
    alt = base
    for article in (", The", ", A", ", An"):
        if base.endswith(article):
            art_word = article[2:]
            alt = f"{art_word} {base[: -len(article)].strip()}"
            break
    return base, alt


def _fuzzy_pair_ratio(q_norm: str, cand: str, threshold: float = 0.72) -> float:
    len_q = len(q_norm)
    len_c = len(cand)
    if len_q == 0 or len_c == 0:
        return 0.0
    # Upper bound on SequenceMatcher.ratio(): 2 * min(a, b) / (a + b)
    if (2.0 * min(len_q, len_c)) / (len_q + len_c) < threshold:
        return 0.0
    sm = difflib.SequenceMatcher(None, q_norm, cand)
    if sm.quick_ratio() < threshold:
        return 0.0
    return sm.ratio()


def _fuzzy_title_score(q_norm: str, candidate_norm: str, threshold: float = 0.72) -> float:
    if not q_norm or not candidate_norm:
        return 0.0
    best = _fuzzy_pair_ratio(q_norm, candidate_norm, threshold)
    tokens = candidate_norm.split()
    q_words = q_norm.split()
    n_q_words = len(q_words)
    if n_q_words == 1:
        for token in tokens:
            if len(token) >= 3:
                r = _fuzzy_pair_ratio(q_norm, token, threshold)
                if r > best:
                    best = r
    elif len(tokens) >= n_q_words:
        for i in range(len(tokens) - n_q_words + 1):
            window = " ".join(tokens[i : i + n_q_words])
            r = _fuzzy_pair_ratio(q_norm, window, threshold)
            if r > best:
                best = r
    return best

logger = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

CONFIG_PATH = Path("api/config.json")


def load_config() -> Dict[str, str]:
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"model_dir": "models/artifacts", "artifacts_version": "artifacts"}


config = load_config()
MODELS_DIR = Path(config.get("model_dir", "models/artifacts"))
ARTIFACTS_VERSION = str(config.get("artifacts_version", "artifacts"))

app = FastAPI(
    title="Cluster-Aware Movie Recommendation API",
    version="1.0.0",
    description="API for MovieLens user segmentation, association rules and cluster-aware recommendation.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_request_latency(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    logger.info(
        f"{request.method} {request.url.path} - status={response.status_code} - latency={elapsed_ms:.2f}ms"
    )
    return response

artifacts: Dict[str, Any] = {}


def load_artifacts():
    if not (MODELS_DIR / "metrics.json").exists():
        return

    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        artifacts["metrics"] = json.load(f)

    if (MODELS_DIR / "movies_meta.parquet").exists():
        movies_df = pd.read_parquet(MODELS_DIR / "movies_meta.parquet")
        artifacts["movies_df"] = movies_df
        artifacts["movies_dict"] = movies_df.set_index("movie_id").to_dict(orient="index")
        artifacts["all_genres"] = get_unique_genres(movies_df)

    if (MODELS_DIR / "users_meta.parquet").exists():
        users_df = pd.read_parquet(MODELS_DIR / "users_meta.parquet")
        artifacts["users_dict"] = users_df.set_index("user_id").to_dict(orient="index")

    if (MODELS_DIR / "user_clusters.parquet").exists():
        uc_df = pd.read_parquet(MODELS_DIR / "user_clusters.parquet")
        artifacts["user_clusters"] = uc_df.set_index("user_id")["cluster"].to_dict()

    if (MODELS_DIR / "cluster_profiles.parquet").exists():
        artifacts["cluster_profiles"] = pd.read_parquet(MODELS_DIR / "cluster_profiles.parquet")

    if (MODELS_DIR / "global_rules.parquet").exists():
        artifacts["rules_df"] = pd.read_parquet(MODELS_DIR / "global_rules.parquet")
    else:
        artifacts["rules_df"] = pd.DataFrame()

    if (MODELS_DIR / "cluster_rules.parquet").exists():
        artifacts["cluster_rules_df"] = pd.read_parquet(MODELS_DIR / "cluster_rules.parquet")
    else:
        artifacts["cluster_rules_df"] = pd.DataFrame()

    if (MODELS_DIR / "genre_rules.parquet").exists():
        artifacts["genre_rules_df"] = pd.read_parquet(MODELS_DIR / "genre_rules.parquet")
    else:
        artifacts["genre_rules_df"] = pd.DataFrame()

    if (MODELS_DIR / "cluster_pca_sample.parquet").exists():
        artifacts["pca_sample_df"] = pd.read_parquet(MODELS_DIR / "cluster_pca_sample.parquet")

    if (MODELS_DIR / "eda_stats.json").exists():
        with open(MODELS_DIR / "eda_stats.json", "r", encoding="utf-8") as f:
            artifacts["eda_stats"] = json.load(f)

    if (MODELS_DIR / "movie_posters.json").exists():
        with open(MODELS_DIR / "movie_posters.json", "r", encoding="utf-8") as f:
            artifacts["movie_posters"] = json.load(f)
    else:
        artifacts["movie_posters"] = {}

    if (MODELS_DIR / "vn_movies.json").exists():
        with open(MODELS_DIR / "vn_movies.json", "r", encoding="utf-8") as f:
            vn_raw = json.load(f)
        if isinstance(vn_raw, dict):
            vn_list = list(vn_raw.get("movies") or [])
            artifacts["vn_movies_meta"] = dict(vn_raw.get("meta") or {})
        else:
            vn_list = list(vn_raw or [])
            artifacts["vn_movies_meta"] = {}
        artifacts["vn_movies"] = vn_list
        artifacts["vn_movies_dict"] = {
            int(m.get("movie_id", 1_000_000 + int(m["tmdb_id"]))): m
            for m in vn_list
            if m.get("movie_id") is not None or m.get("tmdb_id") is not None
        }
    else:
        artifacts["vn_movies"] = []
        artifacts["vn_movies_dict"] = {}
        artifacts["vn_movies_meta"] = {}

    for key, filename in (
        ("cluster_model", "cluster_model.joblib"),
        ("baseline_model", "baseline_model.joblib"),
        ("global_mf", "global_mf.joblib"),
        ("cluster_mf", "cluster_mf.joblib"),
        ("itemcf_model", "itemcf_model.joblib"),
        ("most_popular_model", "most_popular_model.joblib"),
        ("cluster_bias_mf", "cluster_bias_mf.joblib"),
        ("cluster_popularity", "cluster_popularity.joblib"),
    ):
        if (MODELS_DIR / filename).exists():
            artifacts[key] = joblib.load(MODELS_DIR / filename)

    if (MODELS_DIR / "ncf_model.joblib").exists():
        artifacts["ncf_model"] = NCFRecommender.load(MODELS_DIR / "ncf_model.joblib")

    artifacts["_loaded_itemcf_id"] = id(artifacts["itemcf_model"]) if artifacts.get("itemcf_model") is not None else None
    data_processed_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
    val_path = data_processed_dir / "val.parquet"
    if val_path.exists():
        try:
            val_df = pd.read_parquet(val_path, columns=["user_id", "movie_id", "rating"])
            val_map: Dict[int, Dict[int, float]] = {}
            for u, m, r in zip(val_df["user_id"], val_df["movie_id"], val_df["rating"]):
                val_map.setdefault(int(u), {})[int(m)] = float(r)
            artifacts["val_user_ratings"] = val_map
        except Exception:
            artifacts["val_user_ratings"] = {}
    else:
        artifacts["val_user_ratings"] = {}

    test_path = data_processed_dir / "test.parquet"
    if test_path.exists():
        try:
            test_df = pd.read_parquet(test_path, columns=["user_id", "movie_id", "rating"])
            test_liked_map: Dict[int, Set[int]] = {}
            liked_mask = test_df["rating"] >= 4.0
            for u, m in zip(test_df.loc[liked_mask, "user_id"], test_df.loc[liked_mask, "movie_id"]):
                test_liked_map.setdefault(int(u), set()).add(int(m))
            artifacts["test_liked_items"] = test_liked_map
        except Exception:
            artifacts["test_liked_items"] = {}
    else:
        artifacts["test_liked_items"] = {}

    # MMR re-ranking: MF item factors (MovieLens) and optional TMDB embeddings, L2-normalised once.
    q_path, q_ids_path = MODELS_DIR / "global_mf" / "Q.npy", MODELS_DIR / "global_mf" / "movie_ids.npy"
    if q_path.exists() and q_ids_path.exists():
        q_mat, q_ids = np.load(q_path, allow_pickle=False), np.load(q_ids_path, allow_pickle=False)
        if len(q_mat) == len(q_ids):
            artifacts["mmr_item_factors"] = {
                "unit": unit_rows(q_mat),
                "row": {int(mid): idx for idx, mid in enumerate(q_ids)},
            }
    artifacts["tmdb_embeddings"], artifacts["tmdb_embeddings_status"] = _load_tmdb_embeddings(
        MODELS_DIR, artifacts.get("vn_movies", [])
    )


def _tmdb_movie_id(movie: Mapping[str, Any]) -> int:
    return int(movie.get("movie_id", 1_000_000 + int(movie.get("tmdb_id", 0))))


def _load_tmdb_embeddings(
    model_dir: Path, vn_movies: List[Dict[str, Any]]
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Semantic TMDB embeddings (vn_embeddings.npy + vn_embeddings_meta.json, built offline by
    src.build_embeddings), read with NumPy only. Returns (None, reason) and logs a warning when a file
    is missing or the meta does not match vn_movies.json row by row; the API then keeps TF-IDF."""
    emb_path, meta_path = model_dir / "vn_embeddings.npy", model_dir / "vn_embeddings_meta.json"
    if not emb_path.exists() or not meta_path.exists():
        status = "missing"
    else:
        try:
            emb = np.load(emb_path, allow_pickle=False)
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta_ids = [int(mid) for mid in meta.get("movie_ids") or []]
            catalog_ids = [_tmdb_movie_id(m) for m in vn_movies]
            if emb.ndim != 2 or len(emb) != len(meta_ids) or emb.shape[1] != int(meta.get("dim", emb.shape[1])):
                status = f"mismatch: embeddings {emb.shape} vs {len(meta_ids)} ids / dim {meta.get('dim')}"
            elif meta_ids != catalog_ids:
                status = f"mismatch: meta movie_ids differ from vn_movies.json ({len(meta_ids)} vs {len(catalog_ids)})"
            elif not np.isfinite(emb).all():
                status = "mismatch: non-finite values"
            else:
                # Mean-centred: e' = normalize(e - mu), mu over the whole catalogue (.npy unchanged).
                loaded = {
                    "unit": center_rows(emb).astype(np.float32),
                    "row": {mid: idx for idx, mid in enumerate(meta_ids)},
                    "model": str(meta.get("model") or ""),
                    "dim": int(emb.shape[1]),
                    "centered": True,
                }
                logger.info(
                    "TMDB embeddings loaded: model=%s n=%d dim=%d centered: true",
                    loaded["model"], len(meta_ids), loaded["dim"],
                )
                return loaded, "loaded"
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            status = f"unreadable: {exc}"
    logger.warning("TMDB embeddings not used (%s); falling back to TF-IDF similarity", status)
    return None, status


load_artifacts()


def _genres_to_list(genres_val: Any) -> List[str]:
    if isinstance(genres_val, (list, tuple, set)):
        return [str(g).strip() for g in genres_val if str(g).strip()]
    return [g.strip() for g in str(genres_val or "").split("|") if g.strip()]


def _genres_to_pipe(genres_val: Any) -> str:
    return "|".join(_genres_to_list(genres_val))


def _release_tag(release_status: Optional[str]) -> Optional[str]:
    if not release_status:
        return None
    return RELEASE_STATUS_TAGS.get(str(release_status))


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def _get_cluster_genre_centroid(cluster_id: Optional[int], all_genres: List[str]) -> np.ndarray:
    """Return the 18-dim MovieLens genre centroid for a cluster (or global mean if None)."""
    cluster_model = artifacts.get("cluster_model")
    centers = getattr(cluster_model, "cluster_centers_", None)
    if centers is not None:
        centers_arr = np.asarray(centers, dtype=float)
        if centers_arr.ndim == 2 and centers_arr.shape[1] == len(all_genres):
            if cluster_id is None:
                return centers_arr.mean(axis=0)
            if cluster_id < 0 or cluster_id >= centers_arr.shape[0]:
                raise HTTPException(status_code=404, detail=f"Cluster {cluster_id} not found")
            return centers_arr[cluster_id]

    profiles_df: Optional[pd.DataFrame] = artifacts.get("cluster_profiles")
    if profiles_df is not None and not profiles_df.empty:
        if cluster_id is not None:
            match = profiles_df[profiles_df["cluster"] == cluster_id]
            if match.empty:
                raise HTTPException(status_code=404, detail=f"Cluster {cluster_id} not found")
            rows = match.to_dict(orient="records")
        else:
            rows = profiles_df.to_dict(orient="records")

        genre_pos = {g: idx for idx, g in enumerate(all_genres)}
        vec = np.zeros(len(all_genres), dtype=float)
        for row in rows:
            for token in str(row.get("top_genres", "")).split(","):
                token = token.strip()
                if not token:
                    continue
                if "(" in token and "%" in token:
                    name, rest = token.split("(", 1)
                    name = name.strip()
                    pct_str = rest.split("%", 1)[0].strip()
                    try:
                        weight = float(pct_str) / 100.0
                    except ValueError:
                        weight = 0.1
                else:
                    name = token
                    weight = 0.1
                if name in genre_pos:
                    vec[genre_pos[name]] += weight
        if vec.sum() > 0:
            return vec / vec.sum()

    return np.ones(len(all_genres), dtype=float) / max(len(all_genres), 1)


def _cluster_top_genres_short(cluster_id: Optional[int]) -> str:
    if cluster_id is None:
        return ""
    profiles_df: Optional[pd.DataFrame] = artifacts.get("cluster_profiles")
    if profiles_df is None or profiles_df.empty:
        return ""
    match = profiles_df[profiles_df["cluster"] == cluster_id]
    if match.empty:
        return ""
    raw = str(match.iloc[0].get("top_genres", ""))
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return ", ".join(parts[:3])


_runtime_caches: Dict[str, Any] = {}


def _get_user_history(user_id: int) -> Dict[int, float]:
    """Return {movie_id: rating} for a known MovieLens user from loaded artifacts."""
    itemcf = artifacts.get("itemcf_model")
    user_ratings = getattr(itemcf, "user_ratings", None)
    if isinstance(user_ratings, dict):
        raw = user_ratings.get(int(user_id))
        if isinstance(raw, dict):
            return {int(mid): float(r) for mid, r in raw.items()}
    return {}


def _safe_predict_one(
    model: Any,
    fallback_model: Any,
    user_id: int,
    movie_id: int,
    default: float = 3.5,
) -> float:
    for candidate in (model, fallback_model):
        if candidate is not None and hasattr(candidate, "predict_one"):
            try:
                val = float(candidate.predict_one(user_id, movie_id))
                if not math.isnan(val) and not math.isinf(val):
                    return val
            except Exception:
                continue
    return float(default)


def _smoothed_popularity_rating(
    movie_id: int,
    model: Any,
    fallback_model: Any,
    like_count: int = 0,
    prior_weight: float = 15.0,
) -> float:
    """Return a Bayesian-damped rating estimate so 1-rating movies do not score 5.0."""
    baseline = artifacts.get("baseline_model")
    if baseline is not None and hasattr(baseline, "item_bias") and hasattr(baseline, "predict_one"):
        item_bias = getattr(baseline, "item_bias", {})
        if isinstance(item_bias, dict) and movie_id in item_bias:
            return max(1.0, min(5.0, _safe_predict_one(baseline, fallback_model, -1, movie_id, default=3.5)))
    global_mean = float(getattr(model, "global_mean", 3.5) or 3.5)
    raw = _safe_predict_one(model, fallback_model, -1, movie_id, default=global_mean)
    if like_count > 0:
        damped = (raw * like_count + global_mean * prior_weight) / (like_count + prior_weight)
        return max(1.0, min(5.0, float(damped)))
    return max(1.0, min(5.0, float(global_mean)))


def _get_ml_search_index() -> List[Dict[str, Any]]:
    movies_df: Optional[pd.DataFrame] = artifacts.get("movies_df")
    if movies_df is None or movies_df.empty:
        return []
    mp = artifacts.get("most_popular_model")
    posters = artifacts.get("movie_posters", {})
    key = (id(movies_df), len(movies_df), id(mp), id(posters))
    cached = _runtime_caches.get("ml_search")
    if cached is not None and cached[0] == key:
        return cached[1]

    pop_map = getattr(mp, "popularity", None)
    if not isinstance(pop_map, dict):
        pop_map = {}

    entries: List[Dict[str, Any]] = []
    for mid_val, title_val, genres_val in zip(
        movies_df["movie_id"].tolist(),
        movies_df["title"].tolist(),
        movies_df["genres"].tolist(),
    ):
        mid = int(mid_val)
        title_str = str(title_val or "")
        genres_str = str(genres_val or "")
        base_title, alt_title = _strip_year_and_article(title_str)
        t_low = title_str.lower()
        t_norm = _normalize_search_text(title_str)
        base_norm = _normalize_search_text(base_title)
        alt_norm = _normalize_search_text(alt_title)
        like_cnt = int(pop_map.get(mid, 0))
        entry: Dict[str, Any] = {
            "movie_id": mid,
            "title": title_str,
            "genres": genres_str,
            "genres_low": genres_str.lower(),
            "t_low": t_low,
            "t_norm": t_norm,
            "base_norm": base_norm,
            "alt_norm": alt_norm,
            "pop_score": math.log1p(max(0, like_cnt)),
            "poster_url": posters.get(str(mid)),
        }
        entries.append(entry)

    _runtime_caches["ml_search"] = (key, entries)
    return entries


def _get_tmdb_search_index() -> List[Dict[str, Any]]:
    vn_movies: List[Dict[str, Any]] = artifacts.get("vn_movies", [])
    if not vn_movies:
        return []
    key = (id(vn_movies), len(vn_movies))
    cached = _runtime_caches.get("tmdb_search")
    if cached is not None and cached[0] == key:
        return cached[1]

    entries: List[Dict[str, Any]] = []
    for m in vn_movies:
        title = str(m.get("title") or "")
        orig_title = str(m.get("original_title") or "")
        en_title = str(m.get("english_title") or orig_title or "")
        base_title, alt_title = _strip_year_and_article(title)
        genres_list = _genres_to_list(m.get("genres"))
        genres_pipe = "|".join(genres_list)
        mid = int(m.get("movie_id", 1_000_000 + int(m.get("tmdb_id", 0))))
        tmdb_id = int(m.get("tmdb_id", mid))
        status = str(m.get("release_status") or "catalog")
        popularity = float(m.get("popularity") or 0.0)
        vote_cnt = max(0, int(m.get("vote_count") or 0))
        # Comparable log-scale prominence to MovieLens log1p(like_count) in [0, ~8]
        pop_score = 0.55 * math.log1p(max(0.0, popularity)) + 0.45 * math.log1p(vote_cnt)
        entries.append(
            {
                "movie_id": mid,
                "tmdb_id": tmdb_id,
                "title": title,
                "original_title": orig_title,
                "english_title": en_title,
                "genres": genres_pipe,
                "genres_low": genres_pipe.lower(),
                "t_low": title.lower(),
                "o_low": orig_title.lower(),
                "e_low": en_title.lower(),
                "t_norm": _normalize_search_text(title),
                "base_norm": _normalize_search_text(base_title),
                "alt_norm": _normalize_search_text(alt_title),
                "o_norm": _normalize_search_text(orig_title),
                "e_norm": _normalize_search_text(en_title),
                "release_status": status,
                "release_tag": _release_tag(status),
                "is_vietnamese": bool(m.get("is_vietnamese", False)),
                "vote_average": round(float(m.get("vote_average") or 0.0), 2),
                "popularity": popularity,
                "pop_score": pop_score,
                "poster_url": str(m["poster_url"]) if m.get("poster_url") else None,
            }
        )

    _runtime_caches["tmdb_search"] = (key, entries)
    return entries


def _get_rule_index() -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[Tuple[int, int], List[Dict[str, Any]]]]:
    global_df: pd.DataFrame = artifacts.get("rules_df", pd.DataFrame())
    cluster_df: pd.DataFrame = artifacts.get("cluster_rules_df", pd.DataFrame())
    key = (id(global_df), len(global_df), id(cluster_df), len(cluster_df))
    cached = _runtime_caches.get("rule_index")
    if cached is not None and cached[0] == key:
        return cached[1]

    global_by_con: Dict[int, List[Dict[str, Any]]] = {}
    cluster_by_con: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

    if not global_df.empty:
        for row in global_df.to_dict(orient="records"):
            ant_ids = [int(x) for x in row["antecedents"]]
            con_ids = [int(x) for x in row["consequents"]]
            rec = {
                "ant_ids": ant_ids,
                "ant_set": frozenset(ant_ids),
                "lift": float(row["lift"]),
                "confidence": float(row["confidence"]),
                "scope": "global",
            }
            for cid_mid in con_ids:
                global_by_con.setdefault(cid_mid, []).append(rec)
        for rules_list in global_by_con.values():
            rules_list.sort(key=lambda r: (-r["lift"], -r["confidence"]))

    if not cluster_df.empty and "cluster_id" in cluster_df.columns:
        for row in cluster_df.to_dict(orient="records"):
            if pd.isna(row.get("cluster_id")):
                continue
            c_id = int(row["cluster_id"])
            ant_ids = [int(x) for x in row["antecedents"]]
            con_ids = [int(x) for x in row["consequents"]]
            rec = {
                "ant_ids": ant_ids,
                "ant_set": frozenset(ant_ids),
                "lift": float(row["lift"]),
                "confidence": float(row["confidence"]),
                "scope": "cluster",
            }
            for cid_mid in con_ids:
                cluster_by_con.setdefault((c_id, cid_mid), []).append(rec)
        for rules_list in cluster_by_con.values():
            rules_list.sort(key=lambda r: (-r["lift"], -r["confidence"]))

    result = (global_by_con, cluster_by_con)
    _runtime_caches["rule_index"] = (key, result)
    return result


def _get_genre_rules_list() -> List[Dict[str, Any]]:
    df: pd.DataFrame = artifacts.get("genre_rules_df", pd.DataFrame())
    if df is None or df.empty:
        return []
    key = (id(df), len(df))
    cached = _runtime_caches.get("genre_rules")
    if cached is not None and cached[0] == key:
        return cached[1]

    records: List[Dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        ants = [str(g) for g in row["antecedents"]]
        cons = [str(g) for g in row["consequents"]]
        records.append(
            {
                "antecedents": ants,
                "ant_set": frozenset(ants),
                "consequents": cons,
                "con_set": frozenset(cons),
                "support": round(float(row["support"]), 4),
                "confidence": round(float(row["confidence"]), 4),
                "lift": round(float(row["lift"]), 2),
            }
        )
    records.sort(key=lambda r: (-r["lift"], -r["confidence"]))
    _runtime_caches["genre_rules"] = (key, records)
    return records


def _find_matching_genre_rule(
    item_genres: Iterable[str],
    favorite_genres: Set[str],
    rules: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Return highest-lift genre rule where antecedent is in user's selected genres and consequent is in item's genres."""
    if not favorite_genres or not item_genres:
        return None
    item_set = item_genres if isinstance(item_genres, (set, frozenset)) else set(item_genres)
    if not item_set:
        return None
    rule_list = _get_genre_rules_list() if rules is None else rules
    if not rule_list:
        return None
    best_novel: Optional[Dict[str, Any]] = None
    best_any: Optional[Dict[str, Any]] = None
    for r in rule_list:
        if r["ant_set"] <= favorite_genres and r["con_set"] <= item_set:
            if best_any is None:
                best_any = r
            if not (r["con_set"] <= favorite_genres):
                best_novel = r
                break
    chosen = best_novel or best_any
    if chosen is None:
        return None
    return {
        "antecedents": chosen["antecedents"],
        "consequents": chosen["consequents"],
        "lift": chosen["lift"],
        "confidence": chosen["confidence"],
        "support": chosen["support"],
    }


def _tmdb_genre_weight(genre_name: str, tmdb_genres: Iterable[Any]) -> float:
    """Downweight Children's when TMDB 'Family' tags adult/family dramas or romances rather than kids/animation."""
    if genre_name != "Children's" or not tmdb_genres:
        return 1.0
    tg_set = {str(g).strip() for g in tmdb_genres if str(g).strip()}
    if "Family" in tg_set and "Animation" not in tg_set and (tg_set & {"Drama", "Comedy", "Romance"}):
        return 0.25
    return 1.0


_KIDS_HARD_BLOCK = frozenset({"Horror", "Thriller", "Film-Noir", "War"})


def _is_ml_kids_movie(genres_list: Sequence[str]) -> bool:
    gset = set(genres_list)
    return "Children's" in gset and not (gset & _KIDS_HARD_BLOCK) and ("Crime" not in gset or "Animation" in gset)


def _is_tmdb_kids_movie(ml_genres: Sequence[str], tmdb_genres: Iterable[Any]) -> bool:
    ml_gset = set(ml_genres)
    tg_set = {str(g).strip() for g in tmdb_genres if str(g).strip()}
    if ml_gset & _KIDS_HARD_BLOCK:
        return False
    has_kids_tag = ("Children's" in ml_gset) or ("Family" in tg_set)
    if not has_kids_tag:
        return False
    if "Crime" in ml_gset and "Animation" not in ml_gset:
        return False
    # Exclude adult Family dramas/romances (e.g. "Thưa mẹ con đi": Drama|Family|Romance without Animation/Fantasy)
    is_anim_or_fantasy = ("Animation" in ml_gset) or ("Fantasy" in ml_gset) or ("Fantasy" in tg_set)
    if not is_anim_or_fantasy and bool(ml_gset & {"Drama", "Romance"}):
        return False
    return True


def _is_tmdb_kids_hard_unsafe(ml_genres: Sequence[str], tmdb_genres: Iterable[Any]) -> bool:
    ml_gset = set(ml_genres)
    tg_set = {str(g).strip() for g in tmdb_genres if str(g).strip()}
    if ml_gset & _KIDS_HARD_BLOCK:
        return True
    if "Crime" in ml_gset and "Animation" not in ml_gset:
        return True
    # Shonen / violent action anime (e.g. Chainsaw Man, Demon Slayer) lacks Children's/Family and carries Action
    if "Action" in ml_gset and "Children's" not in ml_gset and "Family" not in tg_set:
        return True
    if "Animation" in ml_gset and "Romance" in ml_gset and "Children's" not in ml_gset and "Family" not in tg_set:
        return True
    return False


_is_ml_kids_seed = _is_ml_kids_movie
_is_tmdb_kids_seed = _is_tmdb_kids_movie


_SHORT_SEQUEL_RE = re.compile(
    r"^\s*([A-Za-z0-9]{3,7})(?:\s*:\s*(?:part|phần|chapter|episode|vol)|(?:\s+(?:2|3|4|5|ii|iii|iv|v)\b))",
    re.IGNORECASE,
)


def _extract_short_franchise_roots(vn_movies: Sequence[Mapping[str, Any]]) -> Set[str]:
    """Identify short 1-word franchise roots (e.g. 'dune') appearing in >= 2 explicit sequel titles."""
    root_counts: Dict[str, int] = {}
    for m in vn_movies:
        matched_in_movie: Set[str] = set()
        for field in ("title", "original_title", "english_title"):
            raw = unicodedata.normalize("NFC", str(m.get(field) or "")).strip()
            raw_no_year = _YEAR_SUFFIX_RE.sub("", raw).strip()
            match = _SHORT_SEQUEL_RE.match(raw_no_year)
            if match:
                root = match.group(1).lower()
                if len(root) >= 3 and not root.isdigit():
                    matched_in_movie.add(root)
        for root in matched_in_movie:
            root_counts[root] = root_counts.get(root, 0) + 1
    return {root for root, cnt in root_counts.items() if cnt >= 2}


def _normalize_work_info(raw_title: str) -> Tuple[str, Optional[int]]:
    raw = str(raw_title or "").strip()
    ym = re.search(r"\((\d{4})\)\s*$", raw)
    year = int(ym.group(1)) if ym else None
    _, alt = _strip_year_and_article(raw)
    return _normalize_search_text(alt), year


def _work_years_compatible(ml_year: Optional[int], tmdb_year: Optional[int], tmdb_id: int) -> bool:
    if ml_year is None or tmdb_year is None or abs(ml_year - tmdb_year) <= 2:
        return True
    # Classic pre-2001 films with low TMDB IDs that got theatrical re-releases in VN in 2020+ (e.g. Rosetta 1999 -> 2026, Jaws 1975 -> 2026)
    return 0 < tmdb_id <= 30000 and tmdb_year >= 2020


def _tmdb_work_norms_and_year(tmdb_movie: Mapping[str, Any]) -> Tuple[Set[str], Optional[int], int]:
    tmdb_norms = {
        _normalize_search_text(_strip_year_and_article(str(tmdb_movie.get(k) or ""))[1])
        for k in ("english_title", "original_title", "title")
        if tmdb_movie.get(k)
    }
    tmdb_norms.discard("")
    tmdb_date = str(tmdb_movie.get("release_date") or "")
    tmdb_year = int(tmdb_date[:4]) if len(tmdb_date) >= 4 and tmdb_date[:4].isdigit() else None
    tmdb_id = int(tmdb_movie.get("tmdb_id") or 0)
    return tmdb_norms, tmdb_year, tmdb_id


def _ml_work_matches_tmdb(ml_norm: str, ml_year: Optional[int], tmdb_movie: Mapping[str, Any]) -> bool:
    if not ml_norm:
        return False
    tmdb_norms, tmdb_year, tmdb_id = _tmdb_work_norms_and_year(tmdb_movie)
    if not tmdb_norms:
        return False
    if ml_norm in tmdb_norms and _work_years_compatible(ml_year, tmdb_year, tmdb_id):
        return True
    # Match "Star Wars: Episode IV - A New Hope (1977)" -> TMDB english_title "Star Wars" (tmdb_id=11, incl. 2027 re-release)
    if " episode iv" in ml_norm:
        base = ml_norm.split(" episode iv", 1)[0].strip()
        if len(base) >= 4 and base in tmdb_norms:
            return True
    return False


def _get_ml_work_index(movies_dict: Mapping[int, Any]) -> Dict[str, Any]:
    key = (id(movies_dict), len(movies_dict))
    cached = _runtime_caches.get("ml_work_index")
    if cached is not None and cached[0] == key:
        return cached[1]
    mid_to_work: Dict[int, Tuple[str, Optional[int]]] = {}
    norm_to_mids: Dict[str, List[int]] = {}
    episode_iv_base_to_mids: Dict[str, List[int]] = {}
    for mid_key, meta in movies_dict.items():
        mid_int = int(mid_key)
        ml_norm, ml_yr = _normalize_work_info(str(meta.get("title", "")))
        mid_to_work[mid_int] = (ml_norm, ml_yr)
        if ml_norm:
            norm_to_mids.setdefault(ml_norm, []).append(mid_int)
            if " episode iv" in ml_norm:
                base = ml_norm.split(" episode iv", 1)[0].strip()
                if len(base) >= 4:
                    episode_iv_base_to_mids.setdefault(base, []).append(mid_int)
    idx_data = {
        "mid_to_work": mid_to_work,
        "norm_to_mids": norm_to_mids,
        "episode_iv_base_to_mids": episode_iv_base_to_mids,
    }
    _runtime_caches["ml_work_index"] = (key, idx_data)
    return idx_data


def _matching_tmdb_rows_for_ml_works(
    selected_ml_works: Sequence[Tuple[str, Optional[int]]],
    tmdb_idx: Dict[str, Any],
) -> Set[int]:
    if not selected_ml_works:
        return set()
    work_norm_to_rows: Dict[str, List[int]] = tmdb_idx.get("work_norm_to_rows", {})
    work_years: List[Optional[int]] = tmdb_idx.get("work_years", [])
    work_tmdb_ids: List[int] = tmdb_idx.get("work_tmdb_ids", [])
    matched: Set[int] = set()
    for ml_norm, ml_yr in selected_ml_works:
        if not ml_norm:
            continue
        for row_idx in work_norm_to_rows.get(ml_norm, ()):
            if _work_years_compatible(ml_yr, work_years[row_idx], work_tmdb_ids[row_idx]):
                matched.add(row_idx)
        if " episode iv" in ml_norm:
            base = ml_norm.split(" episode iv", 1)[0].strip()
            if len(base) >= 4:
                for row_idx in work_norm_to_rows.get(base, ()):
                    matched.add(row_idx)
    return matched


def _matching_ml_ids_for_tmdb_movies(
    selected_tmdb_favs: Sequence[Mapping[str, Any]],
    ml_work_idx: Dict[str, Any],
) -> Set[int]:
    if not selected_tmdb_favs:
        return set()
    mid_to_work: Dict[int, Tuple[str, Optional[int]]] = ml_work_idx["mid_to_work"]
    norm_to_mids: Dict[str, List[int]] = ml_work_idx["norm_to_mids"]
    episode_iv_base_to_mids: Dict[str, List[int]] = ml_work_idx["episode_iv_base_to_mids"]
    matched: Set[int] = set()
    for tmdb_movie in selected_tmdb_favs:
        tmdb_norms, tmdb_year, tmdb_id = _tmdb_work_norms_and_year(tmdb_movie)
        for tn in tmdb_norms:
            for mid_int in norm_to_mids.get(tn, ()):
                _, ml_yr = mid_to_work[mid_int]
                if _work_years_compatible(ml_yr, tmdb_year, tmdb_id):
                    matched.add(mid_int)
            for mid_int in episode_iv_base_to_mids.get(tn, ()):
                matched.add(mid_int)
    return matched


def _find_matching_rule(
    movie_id: int,
    cluster_id: Optional[int] = None,
    favorite_ids: Optional[Set[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Find a truthful association rule where ALL antecedents are in `favorite_ids`."""
    if not favorite_ids:
        return None
    fav_set = {int(x) for x in favorite_ids}
    global_by_con, cluster_by_con = _get_rule_index()
    movies_dict = artifacts.get("movies_dict", {})

    candidate_lists: List[List[Dict[str, Any]]] = []
    if cluster_id is not None:
        c_rules = cluster_by_con.get((int(cluster_id), int(movie_id)))
        if c_rules:
            candidate_lists.append(c_rules)
    g_rules = global_by_con.get(int(movie_id))
    if g_rules:
        candidate_lists.append(g_rules)

    for rules_list in candidate_lists:
        for rec in rules_list:
            if rec["ant_set"] <= fav_set:
                ant_ids = rec["ant_ids"]
                ant_titles = [movies_dict.get(mid, {}).get("title", str(mid)) for mid in ant_ids]
                return {
                    "antecedent_ids": ant_ids,
                    "antecedent_titles": ant_titles,
                    "lift": round(float(rec["lift"]), 2),
                    "confidence": round(float(rec["confidence"]), 2),
                    "scope": rec["scope"],
                }
    return None


_NON_CLUSTER_MODELS = frozenset({"itemcf", "ncf", "mf", "most_popular", "baseline"})
_NON_CLUSTER_REASON_MAP = {
    "itemcf": "Tương đồng đồng đánh giá Item-CF từ lịch sử của bạn",
    "ncf": "Dự đoán phi tuyến NCF (PyTorch) từ lịch sử đánh giá",
    "mf": "Dự đoán cá nhân hóa Global MF từ ma trận ẩn",
    "most_popular": "Phim phổ biến và được đánh giá cao toàn hệ thống",
    "baseline": "Dự đoán điểm cơ sở theo xu hướng đánh giá",
}


def _build_reason(
    movie_id: int,
    cluster_id: Optional[int] = None,
    favorite_ids: Optional[Set[int]] = None,
    model: Optional[str] = None,
) -> tuple[str, Optional[Dict[str, Any]]]:
    rule = _find_matching_rule(movie_id, cluster_id=cluster_id, favorite_ids=favorite_ids)
    use_cluster_label = model not in _NON_CLUSTER_MODELS
    if rule:
        ants = ", ".join(rule["antecedent_titles"][:2])
        if cluster_id is not None and use_cluster_label:
            return (
                f"Cụm #{cluster_id} · Luật kết hợp từ {ants} (lift {rule['lift']:.2f})",
                rule,
            )
        return (f"Luật kết hợp từ {ants} (lift {rule['lift']:.2f})", rule)
    if not use_cluster_label and model in _NON_CLUSTER_REASON_MAP:
        return (_NON_CLUSTER_REASON_MAP[model], None)
    genres_short = _cluster_top_genres_short(cluster_id)
    if cluster_id is not None:
        if genres_short:
            return (f"Phù hợp Cụm #{cluster_id} ({genres_short})", None)
        return (f"Phù hợp đặc trưng sở thích của Cụm #{cluster_id}", None)
    return ("Dự đoán điểm số cá nhân hóa từ lịch sử đánh giá", None)


def _get_ml_catalog_stats(movies_dict: Dict[int, Any], all_genres: List[str]) -> Dict[str, Any]:
    mp = artifacts.get("most_popular_model")
    bm = artifacts.get("baseline_model")
    gm = artifacts.get("global_mf")
    key = (id(movies_dict), len(movies_dict), tuple(all_genres), id(mp), id(bm), id(gm))
    cached = _runtime_caches.get("ml_catalog_stats")
    if cached is not None and cached[0] == key:
        return cached[1]

    n_catalog = max(1, len(movies_dict))
    genre_pos = {g: idx for idx, g in enumerate(all_genres)}
    df_counts = np.zeros(len(all_genres), dtype=float)
    item_genres_map: Dict[int, List[str]] = {}
    for mid_key, meta in movies_dict.items():
        mid_int = int(mid_key)
        g_list = _genres_to_list(meta.get("genres", ""))
        item_genres_map[mid_int] = g_list
        for g in g_list:
            if g in genre_pos:
                df_counts[genre_pos[g]] += 1.0
    idf_vec = np.log((n_catalog + 1.0) / (df_counts + 1.0)) + 1.0

    item_unit_vecs: Dict[int, np.ndarray] = {}
    for mid_int, g_list in item_genres_map.items():
        if not g_list:
            continue
        vec = np.zeros(len(all_genres), dtype=float)
        for g in g_list:
            if g in genre_pos:
                vec[genre_pos[g]] = idf_vec[genre_pos[g]]
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            item_unit_vecs[mid_int] = vec / norm

    pop_map = getattr(mp, "popularity", None)
    if not isinstance(pop_map, dict):
        pop_map = {}
    max_like = max(pop_map.values()) if pop_map else 0
    max_log_pop = math.log1p(max_like) if max_like > 0 else 1.0

    rated_items: Set[int] = set()
    if pop_map:
        rated_items.update(int(mid) for mid, cnt in pop_map.items() if int(cnt) > 0)
    bm_bias = getattr(bm, "item_bias", None)
    if isinstance(bm_bias, dict):
        rated_items.update(int(mid) for mid in bm_bias.keys())
    gm_map = getattr(gm, "item_to_idx", None)
    if isinstance(gm_map, dict):
        rated_items.update(int(mid) for mid in gm_map.keys())

    # Only apply rated-item filtering when the model catalog genuinely overlaps movies_dict
    ml_keys = {int(k) for k in movies_dict.keys()}
    active_rated_items = rated_items & ml_keys if (rated_items & ml_keys) else ml_keys

    stats = {
        "genre_pos": genre_pos,
        "idf_vec": idf_vec,
        "item_genres_map": item_genres_map,
        "item_unit_vecs": item_unit_vecs,
        "pop_map": pop_map,
        "max_log_pop": max_log_pop,
        "active_rated_items": active_rated_items,
    }
    _runtime_caches["ml_catalog_stats"] = (key, stats)
    return stats


def _get_tmdb_content_index(vn_movies: List[Dict[str, Any]], all_genres: List[str]) -> Dict[str, Any]:
    key = (id(vn_movies), len(vn_movies), tuple(all_genres))
    cached = _runtime_caches.get("tmdb_content_index")
    if cached is not None and cached[0] == key:
        return cached[1]

    n_items = len(vn_movies)
    n_genres = len(all_genres)
    genre_pos = {g: idx for idx, g in enumerate(all_genres)}
    df_counts = np.zeros(n_genres, dtype=float)
    ml_genres_rows: List[List[str]] = []
    tmdb_genre_sets: List[Set[str]] = []
    docs: List[str] = []
    mid_to_row: Dict[int, int] = {}
    work_norm_to_rows: Dict[str, List[int]] = {}
    work_years: List[Optional[int]] = []
    work_tmdb_ids: List[int] = []
    max_pop = 0.0
    max_votes = 0

    for idx, m in enumerate(vn_movies):
        tmdb_id_val = int(m.get("tmdb_id") or 0)
        mid = int(m.get("movie_id", 1_000_000 + int(m.get("tmdb_id", 0))))
        mid_to_row[mid] = idx
        t_norms, t_year, _ = _tmdb_work_norms_and_year(m)
        work_years.append(t_year)
        work_tmdb_ids.append(tmdb_id_val)
        for tn in t_norms:
            work_norm_to_rows.setdefault(tn, []).append(idx)
        g_list = _genres_to_list(m.get("genres"))
        ml_genres_rows.append(g_list)
        for g in g_list:
            if g in genre_pos:
                df_counts[genre_pos[g]] += 1.0
        tg_set = {str(g).strip() for g in (m.get("tmdb_genres") or []) if str(g).strip()}
        tmdb_genre_sets.append(tg_set)
        pop = max(0.0, float(m.get("popularity") or 0.0))
        vc = max(0, int(m.get("vote_count") or 0))
        if pop > max_pop:
            max_pop = pop
        if vc > max_votes:
            max_votes = vc

        # Build clean text representation for content-based TF-IDF similarity
        base_title, _ = _strip_year_and_article(str(m.get("title") or ""))
        en_title = str(m.get("english_title") or "")
        orig_title = str(m.get("original_title") or "")
        overview = str(m.get("overview") or "")
        tg_text = " ".join(sorted(tg_set))
        docs.append(f"{base_title} {en_title} {orig_title} {tg_text} {overview}".strip())

    idf_vec = np.log((max(1, n_items) + 1.0) / (df_counts + 1.0)) + 1.0
    raw_genre_mat = np.zeros((n_items, n_genres), dtype=float)
    idf_genre_mat = np.zeros((n_items, n_genres), dtype=float)
    for idx, (g_list, tg_set) in enumerate(zip(ml_genres_rows, tmdb_genre_sets)):
        for g in g_list:
            if g in genre_pos:
                pos = genre_pos[g]
                w = _tmdb_genre_weight(g, tg_set)
                raw_genre_mat[idx, pos] = w
                idf_genre_mat[idx, pos] = w * idf_vec[pos]
    raw_norms = np.linalg.norm(raw_genre_mat, axis=1, keepdims=True)
    raw_genre_unit = np.divide(raw_genre_mat, raw_norms, out=np.zeros_like(raw_genre_mat), where=raw_norms > 0)
    idf_norms = np.linalg.norm(idf_genre_mat, axis=1, keepdims=True)
    idf_genre_unit = np.divide(idf_genre_mat, idf_norms, out=np.zeros_like(idf_genre_mat), where=idf_norms > 0)

    tfidf_matrix = None
    if n_items >= 2 and any(docs):
        try:
            min_df = 2 if n_items >= 20 else 1
            vectorizer = TfidfVectorizer(
                max_features=3000,
                ngram_range=(1, 2),
                min_df=min_df,
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w{2,}\b",
            )
            tfidf_matrix = vectorizer.fit_transform(docs)
        except ValueError:
            tfidf_matrix = None

    short_franchise_roots = _extract_short_franchise_roots(vn_movies)
    connector_prefixes = series_connector_prefixes(
        [
            (
                str(m.get("title") or ""),
                str(m.get("original_title") or ""),
                str(m.get("english_title") or ""),
            )
            for m in vn_movies
        ]
    )

    index_data = {
        "genre_pos": genre_pos,
        "idf_vec": idf_vec,
        "ml_genres_rows": ml_genres_rows,
        "ml_genre_sets": [frozenset(g) for g in ml_genres_rows],
        "tmdb_genre_sets": tmdb_genre_sets,
        "raw_genre_unit": raw_genre_unit,
        "idf_genre_unit": idf_genre_unit,
        "tfidf_matrix": tfidf_matrix,
        "mid_to_row": mid_to_row,
        "max_log_pop": math.log1p(max_pop) if max_pop > 0 else 1.0,
        "max_log_votes": math.log1p(max_votes) if max_votes > 0 else 1.0,
        "short_franchise_roots": short_franchise_roots,
        "connector_prefixes": connector_prefixes,
        "work_norm_to_rows": work_norm_to_rows,
        "work_years": work_years,
        "work_tmdb_ids": work_tmdb_ids,
    }
    _runtime_caches["tmdb_content_index"] = (key, index_data)
    return index_data


def _compute_latent_similarities(
    mf_model: Any,
    favorite_ml_ids: Set[int],
    candidate_ids: List[int],
    fallback_mf: Any = None,
) -> Tuple[Dict[int, float], bool]:
    """Compute cosine similarity in MF latent item space Q between favorites and candidates."""
    if not favorite_ml_ids:
        return {}, False
    chosen = None
    for m in (mf_model, fallback_mf):
        Q = getattr(m, "Q", None)
        item_to_idx = getattr(m, "item_to_idx", None)
        if Q is not None and isinstance(item_to_idx, dict):
            fav_indices = [item_to_idx[mid] for mid in favorite_ml_ids if mid in item_to_idx]
            if fav_indices:
                chosen = (np.asarray(Q, dtype=float), item_to_idx, fav_indices)
                break
    if chosen is None:
        return {}, False

    Q_arr, item_to_idx, fav_indices = chosen
    fav_vecs = Q_arr[fav_indices]
    fav_norms = np.linalg.norm(fav_vecs, axis=1, keepdims=True)
    fav_unit = np.divide(fav_vecs, fav_norms, out=np.zeros_like(fav_vecs), where=fav_norms > 0)
    user_q = fav_unit.mean(axis=0)
    user_q_norm = float(np.linalg.norm(user_q))
    if user_q_norm <= 0.0:
        return {}, False
    user_q = user_q / user_q_norm

    sims: Dict[int, float] = {}
    valid_cands = [(mid, item_to_idx[mid]) for mid in candidate_ids if mid in item_to_idx]
    if valid_cands:
        cand_indices = [idx for _, idx in valid_cands]
        cand_vecs = Q_arr[cand_indices]
        cand_norms = np.linalg.norm(cand_vecs, axis=1)
        dots = cand_vecs @ user_q
        for (mid, _), dot_val, c_norm in zip(valid_cands, dots, cand_norms):
            if c_norm > 0.0:
                cos_val = float(dot_val / c_norm)
                sims[mid] = max(0.0, min(1.0, cos_val))
    return sims, True


def _tmdb_bayesian_quality(vote_avg: float, vote_cnt: int, release_status: str) -> float:
    """Vote-count-aware Bayesian TMDB quality in [0, 1] without zero-vote or low-rating inflation."""
    if vote_cnt > 0 and vote_avg > 0.0:
        prior_m = 20.0
        # Avoid pulling low-rated low-vote titles (e.g. 3.6/10 with 4 votes) up to 6.0+
        prior_c = min(5.6, vote_avg + 0.8) if vote_avg < 5.6 else 5.6
        score = ((vote_avg * vote_cnt) + (prior_c * prior_m)) / (vote_cnt + prior_m) / 10.0
        return max(0.0, min(1.0, float(score)))
    if release_status == "coming_soon":
        return 0.50
    return 0.42


MMR_LAMBDA_DESCRIPTION = "MMR trade-off: 1.0 = original ranking, lower = more diverse top-k (0 <= lambda <= 1)"

# Tier-1 personalised TMDB score when semantic embeddings are available:
# 0.40 Sem + 0.25 cosIDF(genres) + 0.15 Lang + 0.12 QualityBayes + 0.08 Pop + b_status, where
# Sem = min-max over the request's candidates of cos(e'_u, e'_i), e' = mean-centred embeddings.
SEMANTIC_TIER1_WEIGHTS = {"semantic": 0.40, "genre": 0.25, "lang": 0.15, "quality": 0.12, "pop": 0.08}
SEMANTIC_PROFILE_TOP_N = 50      # MovieLens-only favourites: e_u = mean e of the top-50 genre matches


def _get_ml_mmr_index(movies_dict: Dict[int, Any], all_genres: List[str]) -> Dict[str, Any]:
    """Genre one-hot rows, unit MF factors (global_mf/Q.npy) and series keys for every MovieLens movie."""
    factors = artifacts.get("mmr_item_factors")
    key = (id(movies_dict), len(movies_dict), tuple(all_genres), id(factors))
    cached = _runtime_caches.get("ml_mmr_index")
    if cached is not None and cached[0] == key:
        return cached[1]
    genre_pos = {g: idx for idx, g in enumerate(all_genres)}
    mids = [int(mid) for mid in movies_dict]
    genre = np.zeros((len(mids), len(all_genres)), dtype=float)
    for row, mid in enumerate(mids):
        for g in _genres_to_list(movies_dict[mid].get("genres", "")):
            if g in genre_pos:
                genre[row, genre_pos[g]] = 1.0
    titles = [str(movies_dict[mid].get("title", "")) for mid in mids]
    known_prefixes = series_connector_prefixes(titles)
    index: Dict[str, Any] = {
        "row": {mid: row for row, mid in enumerate(mids)},
        "genre": genre,
        "keys": [series_key(t, known_prefixes=known_prefixes) for t in titles],
        "known_prefixes": known_prefixes,
        "q": None,
        "has_q": None,
    }
    if factors is not None:
        q = np.zeros((len(mids), factors["unit"].shape[1]), dtype=float)
        has_q = np.zeros(len(mids), dtype=bool)
        for row, mid in enumerate(mids):
            q_row = factors["row"].get(mid)
            if q_row is not None:
                q[row] = factors["unit"][q_row]
                has_q[row] = True
        index["q"], index["has_q"] = q, has_q
    _runtime_caches["ml_mmr_index"] = (key, index)
    return index


def _ml_mmr_similarity(mids: List[int]) -> np.ndarray:
    """0.65 * max(0, cos(q_i, q_j)) + 0.35 * cos_genre (genre only without factors) + series penalty."""
    index = _get_ml_mmr_index(artifacts.get("movies_dict", {}), artifacts.get("all_genres", []))
    rows = np.array([index["row"].get(int(mid), -1) for mid in mids])
    known = rows >= 0
    safe = np.where(known, rows, 0)
    genre = index["genre"][safe] * known[:, None] if len(index["genre"]) else np.zeros((len(mids), 0))
    keys = [index["keys"][r] if r >= 0 else None for r in rows]
    content = has_content = None
    if index["q"] is not None:
        content = index["q"][safe]
        has_content = index["has_q"][safe] & known
    return blend_similarity(content, has_content, genre, ML_WEIGHTS, keys)


def _tmdb_embedding_matrix(vn_movies: List[Dict[str, Any]]) -> Optional[np.ndarray]:
    """Unit embeddings aligned row by row with ``vn_movies``; None when embeddings are not loaded
    or do not cover every movie of this catalogue (the TF-IDF branch is used instead)."""
    embeddings = artifacts.get("tmdb_embeddings")
    if embeddings is None or not vn_movies:
        return None
    key = (id(vn_movies), len(vn_movies), id(embeddings))
    cached = _runtime_caches.get("tmdb_embedding_matrix")
    if cached is not None and cached[0] == key:
        return cached[1]
    rows = [embeddings["row"].get(_tmdb_movie_id(m)) for m in vn_movies]
    matrix = None if any(r is None for r in rows) else embeddings["unit"][rows]
    _runtime_caches["tmdb_embedding_matrix"] = (key, matrix)
    return matrix


def _tmdb_sim_branch() -> str:
    """Which content vector the TMDB similarity uses: embedding, tfidf_overview or genre_only."""
    vn_movies = artifacts.get("vn_movies", [])
    if _tmdb_embedding_matrix(vn_movies) is not None:
        return "embedding"
    all_genres = artifacts.get("all_genres", [])
    if vn_movies and all_genres and _get_tmdb_content_index(vn_movies, all_genres)["tfidf_matrix"] is not None:
        return "tfidf_overview"
    return "genre_only"


def _ml_series_keys(mids: List[int]) -> List[Optional[str]]:
    index = _get_ml_mmr_index(artifacts.get("movies_dict", {}), artifacts.get("all_genres", []))
    return [index["keys"][index["row"][int(mid)]] if int(mid) in index["row"] else None for mid in mids]


def _tmdb_series_key_pair(
    movie: Mapping[str, Any],
    short_roots: Optional[Set[str]] = None,
    connector_prefixes: Optional[Collection[str]] = None,
) -> Tuple[Optional[str], ...]:
    keys: List[str] = []
    seen: Set[str] = set()

    def _add(val: Optional[str]) -> None:
        if val and val not in seen:
            seen.add(val)
            keys.append(val)

    for field in ("title", "original_title", "english_title"):
        raw = str(movie.get(field) or "")
        if not raw:
            continue
        _add(series_key(raw, known_prefixes=connector_prefixes))
        if short_roots:
            clean = _YEAR_SUFFIX_RE.sub("", unicodedata.normalize("NFC", raw)).strip().lower()
            prefix = clean.split(":", 1)[0].split(" - ", 1)[0].strip()
            tokens = prefix.split()
            if tokens and tokens[0] in short_roots and (len(tokens) == 1 or (len(tokens) >= 2 and tokens[-1].isdigit())):
                _add(tokens[0])
    while len(keys) < 3:
        keys.append("")  # keep tuple shape predictable
    return tuple(k if k else None for k in keys)


def _tmdb_mmr_similarity(rows: List[int], vn_movies: List[Dict[str, Any]], tmdb_idx: Dict[str, Any]) -> np.ndarray:
    """0.75 * max(0, cos(e_i, e_j)) + 0.25 * cos_genre, e = embedding or TF-IDF overview vector."""
    rows = list(rows)
    genre = tmdb_idx["raw_genre_unit"][rows]
    short_roots = tmdb_idx.get("short_franchise_roots")
    connector_prefixes = tmdb_idx.get("connector_prefixes")
    keys = [
        _tmdb_series_key_pair(vn_movies[r], short_roots=short_roots, connector_prefixes=connector_prefixes)
        for r in rows
    ]
    content = has_content = None
    emb_matrix = _tmdb_embedding_matrix(vn_movies)
    if emb_matrix is not None:
        content = emb_matrix[rows]
    elif tmdb_idx.get("tfidf_matrix") is not None:
        content = tmdb_idx["tfidf_matrix"][rows]
        has_content = np.asarray(content.getnnz(axis=1) > 0)
    return blend_similarity(content, has_content, genre, TMDB_WEIGHTS, keys)


def _model_relevance(rec_model: Any, user_id: int, mids: List[int]) -> Optional[List[float]]:
    """Unclipped MF scores of ``mids`` for a known user (ClusterAwareMF resolved to its sub-model);
    None when the model only exposes a ranked list (rank-based relevance is used instead)."""
    model = rec_model
    sub_models = getattr(model, "cluster_mf_models", None)
    if isinstance(sub_models, dict):
        sub = sub_models.get(getattr(model, "user_to_cluster", {}).get(user_id))
        model = sub if sub is not None and user_id in getattr(sub, "user_to_idx", {}) else getattr(model, "global_mf", None)
    scorer = getattr(model, "_user_item_scores", None)
    user_map = getattr(model, "user_to_idx", None)
    item_map = getattr(model, "item_to_idx", None)
    if scorer is None or not isinstance(user_map, dict) or not isinstance(item_map, dict) or user_id not in user_map:
        return None
    if any(mid not in item_map for mid in mids):
        return None
    try:
        scores = np.asarray(scorer(user_map[user_id]), dtype=float)
    except Exception:
        return None
    return [float(scores[item_map[mid]]) for mid in mids]


def _item_matches_series_keys(item: Any, fav_keys: Set[str]) -> bool:
    if isinstance(item, str):
        return item in fav_keys
    if isinstance(item, (tuple, list, set, frozenset)):
        return any(isinstance(k, str) and k in fav_keys for k in item)
    return False


API_MMR_MIN_POOL = 150


def _api_mmr_pool_size(k: int) -> int:
    """Keep API MMR candidate pool >= 150 so k=10..50 pagination preserves the top-k prefix."""
    return max(API_MMR_MIN_POOL, candidate_pool_size(k))


def _mmr_select(
    rows: List[Any],
    k: int,
    lam: float,
    relevance: Optional[List[float]],
    sim_fn,
    series_fn=None,
    fav_series_keys: Optional[Set[str]] = None,
    seed_groups: Optional[List[int]] = None,
    seed_coverage_bonus: float = 0.14,
) -> List[Any]:
    """Top-k of an already ranked list; for lam < 1 MMR over its first M = max(150, 3k) entries."""
    if lam >= 1.0:
        return list(rows[:k])
    if seed_groups is not None:
        pool = list(rows)
        pool_size: Optional[int] = len(pool)
        rel = list(relevance[:pool_size]) if relevance is not None else None
    else:
        pool = list(rows[: _api_mmr_pool_size(k)])
        pool_size = len(pool)
        rel = list(relevance[:pool_size]) if relevance is not None else None
    same_series = None
    max_per_series = None
    initial_series_mask = None
    if series_fn is not None and lam <= SERIES_CAP_MAX_LAMBDA:
        same_series = lambda idx: series_matrix(series_fn([pool[i] for i in idx]))
        max_per_series = DEFAULT_MAX_PER_SERIES
        if fav_series_keys:
            initial_series_mask = lambda idx: [
                _item_matches_series_keys(item, fav_series_keys) for item in series_fn([pool[i] for i in idx])
            ]
    picked = mmr_rerank(
        list(range(len(pool))),
        rel,
        lambda idx: sim_fn([pool[i] for i in idx]),
        k,
        lam,
        pool_size=pool_size,
        same_series=same_series,
        max_per_series=max_per_series,
        initial_series_mask=initial_series_mask,
        seed_groups=seed_groups,
        seed_coverage_bonus=seed_coverage_bonus,
    )
    return [pool[i] for i in picked]


class ColdStartRequest(BaseModel):
    favorite_movie_ids: List[int] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="List of movie IDs liked by user",
    )
    k: int = Field(default=10, ge=1, le=100)
    model: str = Field(
        default="cluster",
        pattern="^(cluster|mf|baseline|most_popular|cluster_popularity)$",
    )
    mmr_lambda: float = Field(default=1.0, ge=0.0, le=1.0, description=MMR_LAMBDA_DESCRIPTION)

    @field_validator("favorite_movie_ids", mode="before")
    @classmethod
    def _reject_bool_ids(cls, value: Any) -> Any:
        if isinstance(value, list) and any(isinstance(x, bool) for x in value):
            raise ValueError("favorite_movie_ids must contain integer IDs, not booleans")
        return value


@app.get("/health")
def health_check():
    loaded = [
        k
        for k in [
            "baseline_model",
            "global_mf",
            "cluster_mf",
            "cluster_model",
            "itemcf_model",
            "ncf_model",
            "most_popular_model",
            "cluster_bias_mf",
            "cluster_popularity",
        ]
        if k in artifacts
    ]
    return {
        "status": "healthy",
        "artifacts_version": ARTIFACTS_VERSION,
        "model_dir": str(MODELS_DIR),
        "models_loaded": loaded,
        "vn_movies_loaded": len(artifacts.get("vn_movies", [])),
        "tmdb_embeddings": {
            "status": artifacts.get("tmdb_embeddings_status", "missing"),
            "model": (artifacts.get("tmdb_embeddings") or {}).get("model"),
            "centered": bool((artifacts.get("tmdb_embeddings") or {}).get("centered", False)),
        },
    }


@app.get("/movies")
def get_movies(
    q: Optional[str] = Query(default=None, description="Keyword to search in movie title"),
    genre: Optional[str] = Query(default=None, description="Filter by genre"),
    source: str = Query(
        default="all",
        pattern="^(all|movielens|tmdb)$",
        description="Filter catalog source: all, movielens, or tmdb",
    ),
    limit: int = Query(default=20, ge=1, le=100),
):
    movies_df: Optional[pd.DataFrame] = artifacts.get("movies_df")
    if movies_df is None:
        raise HTTPException(status_code=503, detail="Movies metadata not loaded")

    q_clean = q.strip().lower() if q and q.strip() else None
    q_norm = _normalize_search_text(q_clean) if q_clean else None
    genre_clean = genre.strip().lower() if genre and genre.strip() else None

    def _ml_to_item(e: Dict[str, Any]) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "movie_id": e["movie_id"],
            "title": e["title"],
            "genres": e["genres"],
            "source": "movielens",
        }
        if e.get("poster_url"):
            item["poster_url"] = e["poster_url"]
        return item

    def _tmdb_to_item(e: Dict[str, Any]) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "movie_id": e["movie_id"],
            "tmdb_id": e["tmdb_id"],
            "title": e["title"],
            "original_title": e["original_title"],
            "english_title": e["english_title"],
            "genres": e["genres"],
            "source": "tmdb",
            "release_status": e["release_status"],
            "release_tag": e["release_tag"],
            "is_vietnamese": e["is_vietnamese"],
            "vote_average": e["vote_average"],
        }
        if e.get("poster_url"):
            item["poster_url"] = e["poster_url"]
        return item

    ml_index = _get_ml_search_index() if source in ("all", "movielens") else []
    tmdb_index = _get_tmdb_search_index() if source in ("all", "tmdb") else []

    if q_clean:
        unified_matches: List[Tuple[float, float, int, Dict[str, Any]]] = []
        word_q = f" {q_norm}" if q_norm else ""

        for e in ml_index:
            if genre_clean and genre_clean not in e["genres_low"]:
                continue
            t_norm = e["t_norm"]
            base_norm = e["base_norm"]
            alt_norm = e["alt_norm"]
            matched_norm = bool(q_norm) and (q_norm in t_norm or q_norm in alt_norm)
            if matched_norm or q_clean in e["t_low"]:
                if q_norm and (q_norm == base_norm or q_norm == alt_norm):
                    tier = 0.0
                elif (
                    (q_norm and (t_norm.startswith(q_norm) or alt_norm.startswith(q_norm)))
                    or e["t_low"].startswith(q_clean)
                ):
                    tier = 1.0
                elif q_norm and (word_q in t_norm or word_q in alt_norm):
                    tier = 2.0
                else:
                    tier = 3.0
                unified_matches.append((tier, -e["pop_score"], e["movie_id"], _ml_to_item(e)))

        for e in tmdb_index:
            if genre_clean and genre_clean not in e["genres_low"]:
                continue
            t_norm = e["t_norm"]
            base_norm = e["base_norm"]
            alt_norm = e["alt_norm"]
            o_norm = e["o_norm"]
            e_norm = e["e_norm"]
            matched_norm = bool(q_norm) and (
                q_norm in t_norm
                or q_norm in o_norm
                or q_norm in e_norm
                or q_norm in alt_norm
            )
            if (
                matched_norm
                or q_clean in e["t_low"]
                or q_clean in e["o_low"]
                or q_clean in e["e_low"]
            ):
                if q_norm and (
                    q_norm == base_norm or q_norm == alt_norm or q_norm == o_norm or q_norm == e_norm
                ):
                    tier = 0.0
                elif (
                    (
                        q_norm
                        and (
                            t_norm.startswith(q_norm)
                            or alt_norm.startswith(q_norm)
                            or o_norm.startswith(q_norm)
                            or e_norm.startswith(q_norm)
                        )
                    )
                    or e["t_low"].startswith(q_clean)
                    or e["o_low"].startswith(q_clean)
                    or e["e_low"].startswith(q_clean)
                ):
                    tier = 1.0
                elif q_norm and (
                    word_q in t_norm or word_q in alt_norm or word_q in o_norm or word_q in e_norm
                ):
                    tier = 2.0
                else:
                    tier = 3.0
                unified_matches.append((tier, -e["pop_score"], e["movie_id"], _tmdb_to_item(e)))

        # Only run fuzzy fallback when NO exact/prefix/word/substring match exists across queried source(s)
        if not unified_matches and q_norm and len(q_norm) >= 4:
            for e in ml_index:
                if genre_clean and genre_clean not in e["genres_low"]:
                    continue
                ratio = max(
                    _fuzzy_title_score(q_norm, e["base_norm"]),
                    _fuzzy_title_score(q_norm, e["alt_norm"]),
                )
                if ratio >= 0.72:
                    unified_matches.append((4.0 + (1.0 - ratio), -e["pop_score"], e["movie_id"], _ml_to_item(e)))

            for e in tmdb_index:
                if genre_clean and genre_clean not in e["genres_low"]:
                    continue
                ratio = max(
                    _fuzzy_title_score(q_norm, e["base_norm"]),
                    _fuzzy_title_score(q_norm, e["o_norm"]),
                    _fuzzy_title_score(q_norm, e["e_norm"]),
                )
                if ratio >= 0.72:
                    unified_matches.append((4.0 + (1.0 - ratio), -e["pop_score"], e["movie_id"], _tmdb_to_item(e)))

        unified_matches.sort(key=lambda row: (row[0], row[1], row[2]))
        results = [row[3] for row in unified_matches[:limit]]
    else:
        ml_results = [
            _ml_to_item(e)
            for e in ml_index
            if not genre_clean or genre_clean in e["genres_low"]
        ][:limit]
        tmdb_filtered = [
            e
            for e in tmdb_index
            if not genre_clean or genre_clean in e["genres_low"]
        ]
        tmdb_filtered.sort(key=lambda e: (-e["popularity"], e["movie_id"]))
        tmdb_results = [_tmdb_to_item(e) for e in tmdb_filtered[:limit]]

        if source == "movielens":
            results = ml_results[:limit]
        elif source == "tmdb":
            results = tmdb_results[:limit]
        elif not tmdb_results:
            results = ml_results[:limit]
        elif not ml_results:
            results = tmdb_results[:limit]
        else:
            ml_quota = min(len(ml_results), math.ceil(limit / 2))
            tmdb_quota = min(len(tmdb_results), limit - ml_quota)
            remaining = limit - (ml_quota + tmdb_quota)
            if remaining > 0:
                extra_ml = min(len(ml_results) - ml_quota, remaining)
                ml_quota += extra_ml
                remaining -= extra_ml
            if remaining > 0:
                tmdb_quota += min(len(tmdb_results) - tmdb_quota, remaining)
            results = ml_results[:ml_quota] + tmdb_results[:tmdb_quota]

    return {
        "total": len(results),
        "movies": results,
    }


@app.get("/stats/eda")
def get_eda_stats():
    stats = artifacts.get("eda_stats")
    if not stats:
        raise HTTPException(status_code=503, detail="EDA statistics not loaded")
    return stats


@app.get("/models/metrics")
def get_metrics():
    if "metrics" not in artifacts:
        raise HTTPException(status_code=503, detail="Metrics artifact not loaded")
    return artifacts["metrics"]


@app.get("/users/{user_id}/cluster")
def get_user_cluster(user_id: int):
    user_clusters = artifacts.get("user_clusters", {})
    if user_id not in user_clusters:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found in cluster map")

    c_id = int(user_clusters[user_id])
    profiles_df: pd.DataFrame = artifacts.get("cluster_profiles")
    profile_str = ""
    if profiles_df is not None:
        match = profiles_df[profiles_df["cluster"] == c_id]
        if not match.empty:
            profile_str = match.iloc[0]["top_genres"]

    user_meta = artifacts.get("users_dict", {}).get(user_id, {})
    return {
        "user_id": user_id,
        "cluster": c_id,
        "cluster_description": profile_str,
        "demographics": user_meta,
    }


@app.get("/clusters")
def get_clusters_summary():
    profiles_df: Optional[pd.DataFrame] = artifacts.get("cluster_profiles")
    if profiles_df is None or profiles_df.empty:
        raise HTTPException(status_code=503, detail="Cluster profiles not loaded")

    pca_df: Optional[pd.DataFrame] = artifacts.get("pca_sample_df")
    points = []
    if pca_df is not None and not pca_df.empty:
        for r in pca_df.to_dict(orient="records"):
            points.append(
                {
                    "user_id": int(r.get("user_id", 0)),
                    "cluster": int(r.get("cluster", r.get("cluster_id", 0))),
                    "pca_x": float(r.get("pca_x", 0.0)),
                    "pca_y": float(r.get("pca_y", 0.0)),
                    "gender": str(r.get("gender", "")),
                    "age_desc": str(r.get("age_desc", "")),
                    "occupation_desc": str(r.get("occupation_desc", "")),
                }
            )

    clusters = []
    records = profiles_df.to_dict(orient="records")
    total_users = sum(int(r.get("user_count", 0)) for r in records)
    for r in records:
        c_id = int(r.get("cluster", r.get("cluster_id", 0)))
        cnt = int(r.get("user_count", 0))
        pct = round((cnt / total_users * 100), 2) if total_users else 0.0
        clusters.append(
            {
                "cluster_id": c_id,
                "user_count": cnt,
                "percentage": pct,
                "top_genres": str(r.get("top_genres", "")),
            }
        )

    return {
        "total_clusters": len(clusters),
        "clusters": clusters,
        "pca_sample_points": points,
    }


MODEL_ARTIFACT_KEYS = {
    "cluster": "cluster_mf",
    "mf": "global_mf",
    "itemcf": "itemcf_model",
    "ncf": "ncf_model",
    "baseline": "baseline_model",
    "most_popular": "most_popular_model",
    "cluster_bias_mf": "cluster_bias_mf",
    "cluster_popularity": "cluster_popularity",
}


@app.get("/users/{user_id}/history")
def get_user_history(
    user_id: int,
    limit: int = Query(default=10, ge=1, le=50),
):
    user_ratings = _get_user_history(user_id)
    user_clusters = artifacts.get("user_clusters", {})
    users_dict = artifacts.get("users_dict", {})
    if not user_ratings and user_id not in user_clusters and user_id not in users_dict:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    movies_dict = artifacts.get("movies_dict", {})
    posters = artifacts.get("movie_posters", {})
    mp = artifacts.get("most_popular_model")
    pop_map = getattr(mp, "popularity", {}) if mp is not None else {}
    if not isinstance(pop_map, dict):
        pop_map = {}

    liked_count = sum(1 for r in user_ratings.values() if r >= 4.0)
    genre_counter: Dict[str, int] = {}
    scored_rows: List[Tuple[float, int, int]] = []
    for mid, rating in user_ratings.items():
        if rating >= 4.0:
            meta = movies_dict.get(mid, {})
            for g in _genres_to_list(meta.get("genres", "")):
                genre_counter[g] = genre_counter.get(g, 0) + 1
        scored_rows.append((-float(rating), -int(pop_map.get(mid, 0)), int(mid)))

    scored_rows.sort()
    top_genres = [g for g, _ in sorted(genre_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:4]]
    top_movies: List[Dict[str, Any]] = []
    for neg_rating, _, mid in scored_rows[:limit]:
        meta = movies_dict.get(mid, {"title": "Unknown Title", "genres": ""})
        entry: Dict[str, Any] = {
            "movie_id": int(mid),
            "title": str(meta.get("title", "Unknown Title")),
            "genres": str(meta.get("genres", "")),
            "rating": round(-neg_rating, 1),
        }
        if str(mid) in posters:
            entry["poster_url"] = posters[str(mid)]
        top_movies.append(entry)

    return {
        "user_id": int(user_id),
        "total_rated": len(user_ratings),
        "liked_count": liked_count,
        "top_genres": top_genres,
        "top_movies": top_movies,
    }


@app.get("/users/{user_id}/recommendations")
def get_recommendations(
    user_id: int,
    k: int = Query(default=10, ge=1, le=100),
    model: str = Query(
        default="cluster",
        pattern="^(cluster|mf|baseline|itemcf|ncf|most_popular|cluster_bias_mf|cluster_popularity)$",
    ),
    mmr_lambda: float = Query(default=1.0, ge=0.0, le=1.0, description=MMR_LAMBDA_DESCRIPTION),
):
    rec_model = artifacts.get(MODEL_ARTIFACT_KEYS[model])

    if rec_model is None:
        raise HTTPException(status_code=503, detail=f"Model '{model}' is not loaded")

    user_ratings = _get_user_history(user_id)
    user_clusters = artifacts.get("user_clusters", {})
    users_dict = artifacts.get("users_dict", {})
    if (
        (user_clusters or users_dict)
        and not user_ratings
        and user_id not in user_clusters
        and user_id not in users_dict
    ):
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    use_loaded_val = (
        artifacts.get("_loaded_itemcf_id") is None
        or id(artifacts.get("itemcf_model")) == artifacts.get("_loaded_itemcf_id")
    )
    val_ratings = artifacts.get("val_user_ratings", {}).get(int(user_id), {}) if use_loaded_val else {}
    watched_ids = set(user_ratings.keys()) | {int(mid) for mid in val_ratings.keys()}
    liked_ids = {mid for mid, r in user_ratings.items() if r >= 4.0}
    test_liked = artifacts.get("test_liked_items", {}).get(int(user_id), set()) if use_loaded_val else set()

    n_fetch = k if mmr_lambda >= 1.0 else _api_mmr_pool_size(k)
    try:
        rec_ids = [int(x) for x in rec_model.recommend(user_id=user_id, k=n_fetch, exclude_items=watched_ids)]
    except TypeError:
        raw_ids = [int(x) for x in rec_model.recommend(user_id=user_id, k=n_fetch + len(watched_ids))]
        rec_ids = [x for x in raw_ids if x not in watched_ids][:n_fetch]
    if mmr_lambda < 1.0:
        liked_series_keys = {sk for sk in _ml_series_keys(liked_ids) if sk}
        rec_ids = _mmr_select(
            rec_ids,
            k,
            mmr_lambda,
            _model_relevance(rec_model, user_id, rec_ids),
            _ml_mmr_similarity,
            series_fn=_ml_series_keys,
            fav_series_keys=liked_series_keys,
        )

    movies_dict = artifacts.get("movies_dict", {})
    posters = artifacts.get("movie_posters", {})
    user_cluster = artifacts.get("user_clusters", {}).get(user_id)
    cluster_id = int(user_cluster) if user_cluster is not None else None

    results = []
    for mid in rec_ids:
        meta = movies_dict.get(mid, {"title": "Unknown Title", "genres": ""})
        pred_score = max(1.0, min(5.0, _safe_predict_one(rec_model, None, user_id, mid, default=3.5)))
        reason, matched_rule = _build_reason(mid, cluster_id=cluster_id, favorite_ids=liked_ids, model=model)
        item: Dict[str, Any] = {
            "movie_id": int(mid),
            "title": str(meta.get("title", "Unknown Title")),
            "genres": str(meta.get("genres", "")),
            "predicted_rating": round(pred_score, 2),
            "reason": reason,
        }
        if test_liked:
            item["in_test_liked"] = int(mid) in test_liked
        if str(mid) in posters:
            item["poster_url"] = posters[str(mid)]
        if matched_rule is not None:
            item["matched_rule"] = matched_rule
        results.append(item)

    return {
        "user_id": int(user_id),
        "user_cluster": cluster_id,
        "model": model,
        "k": int(k),
        "excluded_watched_count": len(watched_ids),
        "mmr_lambda": float(mmr_lambda),
        "recommendations": results,
    }


@app.post("/recommend/cold-start")
def cold_start_recommend(request: ColdStartRequest):
    movies_dict = artifacts.get("movies_dict", {})
    vn_movies_dict = artifacts.get("vn_movies_dict", {})
    all_genres = artifacts.get("all_genres", [])
    cluster_model = artifacts.get("cluster_model")
    cluster_mf = artifacts.get("cluster_mf")

    if not cluster_model or not cluster_mf or not all_genres:
        raise HTTPException(status_code=503, detail="Required artifacts not loaded")

    vn_movies_list = artifacts.get("vn_movies", [])
    tmdb_idx_cs = _get_tmdb_content_index(vn_movies_list, all_genres) if vn_movies_list else None
    short_roots = tmdb_idx_cs["short_franchise_roots"] if tmdb_idx_cs else set()
    connector_prefixes = tmdb_idx_cs["connector_prefixes"] if tmdb_idx_cs else set()
    ml_work_idx = _get_ml_work_index(movies_dict) if movies_dict else None
    genre_counts: Dict[str, float] = {g: 0.0 for g in all_genres}
    valid_favs: Set[int] = set()
    valid_ml_favs: Set[int] = set()
    selected_tmdb_favs: List[Mapping[str, Any]] = []
    fav_series_keys: Set[str] = set()
    fav_kids_flags: List[bool] = []
    unique_fav_ids = list(dict.fromkeys(int(mid) for mid in request.favorite_movie_ids))
    invalid_ids = [
        mid for mid in unique_fav_ids if mid <= 0 or (mid not in movies_dict and mid not in vn_movies_dict)
    ]
    if invalid_ids:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown or invalid movie_id in favorite_movie_ids: {invalid_ids[:10]}",
        )

    for mid in unique_fav_ids:
        if mid in movies_dict:
            valid_favs.add(mid)
            valid_ml_favs.add(mid)
            sk = _ml_series_keys([mid])[0]
            if sk:
                fav_series_keys.add(sk)
            ml_g = _genres_to_list(movies_dict[mid].get("genres", ""))
            fav_kids_flags.append(_is_ml_kids_movie(ml_g))
            for g in ml_g:
                if g in genre_counts:
                    genre_counts[g] += 1.0
        elif mid in vn_movies_dict:
            valid_favs.add(mid)
            m_fav = vn_movies_dict[mid]
            selected_tmdb_favs.append(m_fav)
            for sk in _tmdb_series_key_pair(m_fav, short_roots=short_roots, connector_prefixes=connector_prefixes):
                if sk:
                    fav_series_keys.add(sk)
            tg_list = m_fav.get("tmdb_genres") or []
            ml_g = _genres_to_list(m_fav.get("genres", []))
            fav_kids_flags.append(_is_tmdb_kids_movie(ml_g, tg_list))
            for g in ml_g:
                if g in genre_counts:
                    genre_counts[g] += _tmdb_genre_weight(g, tg_list)

    is_kids_profile = bool(fav_kids_flags) and all(fav_kids_flags)

    total_genres = sum(genre_counts.values())
    if total_genres > 0:
        vector = np.array([[genre_counts[g] / total_genres for g in all_genres]])
    else:
        vector = np.zeros((1, len(all_genres)))

    predicted_cluster = int(cluster_model.predict(vector)[0])

    profiles_df: pd.DataFrame = artifacts.get("cluster_profiles")
    profile_str = ""
    if profiles_df is not None:
        match = profiles_df[profiles_df["cluster"] == predicted_cluster]
        if not match.empty:
            profile_str = str(match.iloc[0]["top_genres"])

    c_model = cluster_mf.cluster_mf_models.get(predicted_cluster, cluster_mf.global_mf)
    global_mf = artifacts.get("global_mf") or cluster_mf.global_mf
    cluster_pop_model = artifacts.get("cluster_popularity")
    if request.model == "mf":
        chosen_model = global_mf
    elif request.model == "baseline":
        chosen_model = artifacts.get("baseline_model") or cluster_mf.global_mf
    elif request.model == "most_popular":
        chosen_model = artifacts.get("most_popular_model") or cluster_mf.global_mf
    elif request.model == "cluster_popularity":
        chosen_model = cluster_pop_model or c_model
    else:
        chosen_model = c_model

    ml_stats = _get_ml_catalog_stats(movies_dict, all_genres)
    genre_pos = ml_stats["genre_pos"]
    idf_vec = ml_stats["idf_vec"]
    item_genres_map = ml_stats["item_genres_map"]
    item_unit_vecs = ml_stats["item_unit_vecs"]
    pop_map = ml_stats["pop_map"]
    max_log_pop = ml_stats["max_log_pop"]
    active_rated_items: Set[int] = ml_stats["active_rated_items"]

    # Build cluster-specific popularity score map from ClusterPopularityModel.cluster_ranked_items
    cluster_pop_norm_map: Dict[int, float] = {}
    if cluster_pop_model is not None and hasattr(cluster_pop_model, "cluster_ranked_items"):
        c_ranked = getattr(cluster_pop_model, "cluster_ranked_items", {}).get(predicted_cluster)
        if c_ranked:
            denom = math.log1p(len(c_ranked)) or 1.0
            for rank_idx, mid_r in enumerate(c_ranked):
                cluster_pop_norm_map[int(mid_r)] = max(0.0, 1.0 - (math.log1p(rank_idx) / denom))

    genre_sim_by_mid: Dict[int, float] = {}
    matched_genres_by_mid: Dict[int, List[str]] = {}
    latent_sim_by_mid: Dict[int, float] = {}
    pred_score_by_mid: Dict[int, float] = {}
    has_latent = False

    if total_genres > 0 and movies_dict:
        user_vec = vector[0]
        cluster_centroid = _get_cluster_genre_centroid(predicted_cluster, all_genres)
        if request.model == "cluster":
            raw_target = 0.80 * user_vec + 0.20 * cluster_centroid
        elif request.model == "cluster_popularity":
            raw_target = 0.75 * user_vec + 0.25 * cluster_centroid
        elif request.model == "mf":
            raw_target = 0.95 * user_vec + 0.05 * cluster_centroid
        else:
            raw_target = user_vec
        target_vec = raw_target * idf_vec
        target_norm = float(np.linalg.norm(target_vec))
        target_unit = (target_vec / target_norm) if target_norm > 0.0 else target_vec

        # Smooth continuous genre focus weight (no step cliff between 2 vs 3 selected movies)
        n_selected = max(1, len(valid_favs))
        user_top_genres = {g for g, cnt in genre_counts.items() if cnt > 0}
        focus_weights = {
            g: ((cnt / n_selected) ** 1.5) * float(idf_vec[genre_pos[g]])
            for g, cnt in genre_counts.items()
            if cnt > 0 and g in genre_pos
        }
        total_focus_weight = sum(focus_weights.values()) or 1.0

        excluded_ml_from_tmdb = (
            _matching_ml_ids_for_tmdb_movies(selected_tmdb_favs, ml_work_idx)
            if (selected_tmdb_favs and ml_work_idx is not None)
            else set()
        )
        candidate_ids: List[int] = []
        for mid_int in active_rated_items:
            if mid_int in valid_ml_favs or mid_int in excluded_ml_from_tmdb:
                continue
            item_genres = item_genres_map.get(mid_int, [])
            if not item_genres:
                continue
            item_unit = item_unit_vecs.get(mid_int)
            cos = float(np.dot(target_unit, item_unit)) if item_unit is not None else 0.0
            cos = max(0.0, min(1.0, cos))
            focus_hit = sum(focus_weights.get(g, 0.0) for g in item_genres) / total_focus_weight
            genre_sim = max(0.0, min(1.0, 0.72 * cos + 0.28 * focus_hit))
            genre_sim_by_mid[mid_int] = genre_sim
            matched_genres_by_mid[mid_int] = [g for g in item_genres if g in user_top_genres]
            candidate_ids.append(mid_int)

        # Compute latent collaborative similarity in MF Q-space for MF models when MovieLens favorites exist
        if request.model == "cluster" and valid_ml_favs:
            latent_sim_by_mid, has_latent = _compute_latent_similarities(
                c_model, valid_ml_favs, candidate_ids, fallback_mf=global_mf
            )
        elif request.model == "mf" and valid_ml_favs:
            latent_sim_by_mid, has_latent = _compute_latent_similarities(
                global_mf, valid_ml_favs, candidate_ids, fallback_mf=c_model
            )

        global_by_con, cluster_by_con = _get_rule_index() if valid_ml_favs else ({}, {})

        ranked: List[Tuple[float, float, float, int]] = []
        kids_strict_unsafe_mids: Set[int] = set()
        kids_hard_unsafe_mids: Set[int] = set()
        for mid_int in candidate_ids:
            genre_sim = genre_sim_by_mid[mid_int]
            item_genres = item_genres_map.get(mid_int, [])
            like_cnt = int(pop_map.get(mid_int, 0))
            global_pop_norm = (math.log1p(like_cnt) / max_log_pop) if like_cnt > 0 else 0.0
            c_pop_norm = cluster_pop_norm_map.get(mid_int, global_pop_norm)
            lat_sim = latent_sim_by_mid.get(mid_int, 0.0)

            if request.model in ("most_popular", "cluster_popularity"):
                pred_clamped = _smoothed_popularity_rating(
                    mid_int, chosen_model, c_model, like_count=like_cnt
                )
            else:
                base_pred = _safe_predict_one(chosen_model, c_model, -1, mid_int, default=3.5)
                if has_latent and lat_sim > 0.0:
                    base_pred = base_pred + 0.30 * lat_sim
                pred_clamped = max(1.0, min(5.0, base_pred))

            pred_score_by_mid[mid_int] = pred_clamped
            norm_quality = (pred_clamped - 1.0) / 4.0

            if request.model == "cluster":
                if has_latent:
                    combined = (
                        0.38 * genre_sim
                        + 0.27 * lat_sim
                        + 0.18 * norm_quality
                        + 0.17 * c_pop_norm
                    )
                else:
                    combined = 0.56 * genre_sim + 0.24 * norm_quality + 0.20 * c_pop_norm
            elif request.model == "mf":
                if has_latent:
                    combined = (
                        0.32 * genre_sim
                        + 0.38 * lat_sim
                        + 0.18 * norm_quality
                        + 0.12 * global_pop_norm
                    )
                else:
                    combined = 0.56 * genre_sim + 0.26 * norm_quality + 0.18 * global_pop_norm
            elif request.model == "cluster_popularity":
                combined = 0.50 * genre_sim + 0.50 * c_pop_norm
            elif request.model == "most_popular":
                combined = 0.42 * genre_sim + 0.58 * global_pop_norm
            else:  # baseline
                combined = 0.48 * genre_sim + 0.42 * norm_quality + 0.10 * global_pop_norm

            # Modest boost when a genuine association rule matches user's selected MovieLens favorites
            if valid_ml_favs:
                rule_lift = 0.0
                for rules_list in (
                    cluster_by_con.get((predicted_cluster, mid_int)),
                    global_by_con.get(mid_int),
                ):
                    if not rules_list:
                        continue
                    for rec in rules_list:
                        if rec["ant_set"] <= valid_ml_favs:
                            rule_lift = rec["lift"]
                            break
                    if rule_lift > 0.0:
                        break
                if rule_lift > 1.0:
                    combined += 0.04 * min(1.0, (rule_lift - 1.0) / 3.0)

            if "Horror" not in user_top_genres and "Horror" in item_genres:
                combined -= 0.08 if (user_top_genres & {"Thriller", "Mystery"}) else 0.18
            if not is_kids_profile and any(fav_kids_flags):
                if "Animation" in item_genres and "Children's" not in item_genres:
                    combined -= 0.18
            if is_kids_profile:
                item_gset = set(item_genres)
                if not _is_ml_kids_movie(item_genres):
                    kids_strict_unsafe_mids.add(mid_int)
                    combined -= 0.60
                if (item_gset & _KIDS_HARD_BLOCK) or ("Animation" in item_gset and "Children's" not in item_gset):
                    kids_hard_unsafe_mids.add(mid_int)

            ranked.append((combined, genre_sim, pred_clamped, mid_int))

        if is_kids_profile:
            strict_safe = [row for row in ranked if row[3] not in kids_strict_unsafe_mids]
            ranked = strict_safe if strict_safe else [row for row in ranked if row[3] not in kids_hard_unsafe_mids]

        ranked.sort(key=lambda row: (-round(row[0], 6), -row[2], row[3]))
        if request.mmr_lambda < 1.0:
            pool = ranked[: _api_mmr_pool_size(request.k)]
            rec_ids = _mmr_select(
                [row[3] for row in pool],
                request.k,
                request.mmr_lambda,
                [round(row[0], 6) for row in pool],
                _ml_mmr_similarity,
                series_fn=_ml_series_keys,
                fav_series_keys=fav_series_keys,
            )
        else:
            rec_ids = [row[3] for row in ranked[: request.k]]
    else:
        # Empty / unrecognized favorite_movie_ids fallback (rank-based relevance for MMR)
        n_fetch = request.k if request.mmr_lambda >= 1.0 else _api_mmr_pool_size(request.k)
        if (
            request.model == "cluster_popularity"
            and cluster_pop_model is not None
            and hasattr(cluster_pop_model, "cluster_ranked_items")
            and predicted_cluster in getattr(cluster_pop_model, "cluster_ranked_items", {})
        ):
            c_ranked = cluster_pop_model.cluster_ranked_items[predicted_cluster]
            rec_ids = [int(m) for m in c_ranked if int(m) not in valid_ml_favs][:n_fetch]
        elif hasattr(chosen_model, "recommend"):
            try:
                rec_ids = [
                    int(x) for x in chosen_model.recommend(user_id=-1, k=n_fetch, exclude_items=valid_ml_favs)
                ]
            except TypeError:
                raw_ids = [int(x) for x in chosen_model.recommend(user_id=-1, k=n_fetch + len(valid_ml_favs))]
                rec_ids = [x for x in raw_ids if x not in valid_ml_favs][:n_fetch]
        else:
            rec_ids = [int(x) for x in c_model.recommend(user_id=-1, k=n_fetch, exclude_items=valid_ml_favs)]
        if request.mmr_lambda < 1.0:
            rec_ids = _mmr_select(
                rec_ids,
                request.k,
                request.mmr_lambda,
                None,
                _ml_mmr_similarity,
                series_fn=_ml_series_keys,
                fav_series_keys=fav_series_keys,
            )

    posters = artifacts.get("movie_posters", {})
    results = []
    for mid in rec_ids:
        meta = movies_dict.get(mid, {"title": "Unknown Title", "genres": ""})
        if mid in pred_score_by_mid:
            pred_score = pred_score_by_mid[mid]
        elif request.model in ("most_popular", "cluster_popularity"):
            pred_score = _smoothed_popularity_rating(
                mid, chosen_model, c_model, like_count=int(pop_map.get(mid, 0))
            )
        else:
            pred_score = max(1.0, min(5.0, _safe_predict_one(chosen_model, c_model, -1, mid, default=3.5)))

        reason, matched_rule = _build_reason(
            mid, cluster_id=predicted_cluster, favorite_ids=valid_ml_favs
        )
        if matched_rule is None and mid in genre_sim_by_mid and total_genres > 0:
            cos_pct = int(round(genre_sim_by_mid[mid] * 100))
            overlap = matched_genres_by_mid.get(mid, [])
            overlap_str = f" ({', '.join(overlap[:3])})" if overlap else ""
            lat_sim = latent_sim_by_mid.get(mid, 0.0)
            if request.model == "cluster_popularity":
                reason = f"Phổ biến cụm #{predicted_cluster} · khớp {cos_pct}% thể loại{overlap_str}"
            elif request.model == "most_popular":
                reason = f"Phim kinh điển phổ biến · khớp {cos_pct}% gu đã chọn{overlap_str}"
            elif request.model == "baseline":
                reason = f"Điểm đánh giá chuẩn hóa cao · khớp {cos_pct}% thể loại{overlap_str}"
            elif has_latent and lat_sim >= 0.35:
                reason = f"Khớp {cos_pct}% gu đã chọn{overlap_str} · tương đồng tiềm ẩn cao · cụm #{predicted_cluster}"
            else:
                reason = f"Khớp {cos_pct}% gu đã chọn{overlap_str} · cụm #{predicted_cluster}"
        item: Dict[str, Any] = {
            "movie_id": int(mid),
            "title": str(meta.get("title", "Unknown Title")),
            "genres": str(meta.get("genres", "")),
            "predicted_rating": round(pred_score, 2),
            "reason": reason,
        }
        if str(mid) in posters:
            item["poster_url"] = posters[str(mid)]
        if matched_rule is not None:
            item["matched_rule"] = matched_rule
        results.append(item)

    return {
        "predicted_cluster": int(predicted_cluster),
        "cluster_description": profile_str,
        "model": request.model,
        "k": int(request.k),
        "mmr_lambda": float(request.mmr_lambda),
        "recommendations": results,
    }


@app.get("/recommend/new-releases")
def recommend_new_releases(
    cluster_id: Optional[int] = Query(
        default=None, ge=0, description="Cluster ID (0-4); omit to use global genre profile"
    ),
    category: str = Query(
        default="all",
        pattern="^(all|now_showing|coming_soon|vn)$",
        description="Filter category: all, now_showing, coming_soon, or vn",
    ),
    k: int = Query(default=10, ge=1, le=100),
    favorite_movie_ids: Optional[str] = Query(
        default=None,
        description="Comma-separated favorite movie IDs (MovieLens or TMDB) for personalized H5 ranking",
    ),
    user_id: Optional[int] = Query(
        default=None,
        ge=1,
        description="Optional existing MovieLens user ID to personalize TMDB ranking from liked history",
    ),
    mmr_lambda: float = Query(default=1.0, ge=0.0, le=1.0, description=MMR_LAMBDA_DESCRIPTION),
):
    vn_movies: List[Dict[str, Any]] = artifacts.get("vn_movies", [])
    vn_movies_dict: Dict[int, Any] = artifacts.get("vn_movies_dict", {})
    movies_dict: Dict[int, Any] = artifacts.get("movies_dict", {})
    all_genres: List[str] = artifacts.get("all_genres", [])
    if not vn_movies or not all_genres:
        raise HTTPException(status_code=503, detail="TMDB new-releases catalog not loaded")

    centroid = _get_cluster_genre_centroid(cluster_id, all_genres)
    tmdb_idx = _get_tmdb_content_index(vn_movies, all_genres)
    genre_pos = tmdb_idx["genre_pos"]
    idf_vec = tmdb_idx["idf_vec"]
    ml_genres_rows = tmdb_idx["ml_genres_rows"]
    ml_genre_sets = tmdb_idx["ml_genre_sets"]
    tmdb_genre_sets = tmdb_idx["tmdb_genre_sets"]
    raw_genre_unit = tmdb_idx["raw_genre_unit"]
    idf_genre_unit = tmdb_idx["idf_genre_unit"]
    tfidf_matrix = tmdb_idx["tfidf_matrix"]
    mid_to_row = tmdb_idx["mid_to_row"]
    max_log_pop = tmdb_idx["max_log_pop"]
    max_log_votes = tmdb_idx["max_log_votes"]
    short_roots: Set[str] = tmdb_idx.get("short_franchise_roots", set())
    connector_prefixes: Set[str] = tmdb_idx.get("connector_prefixes", set())

    # Parse optional personalized signals (favorite_movie_ids or user_id liked movies)
    parsed_fav_ids: List[int] = []
    fav_raw = (favorite_movie_ids or "").strip()
    if fav_raw:
        for tok in fav_raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                val = int(tok)
            except ValueError:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid movie_id in favorite_movie_ids: '{tok}'",
                )
            if val <= 0:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid movie_id in favorite_movie_ids: '{tok}'",
                )
            parsed_fav_ids.append(val)
        if not parsed_fav_ids:
            raise HTTPException(status_code=422, detail="favorite_movie_ids contains no valid IDs")
        unknown_fav_ids = [mid for mid in parsed_fav_ids if mid not in movies_dict and mid not in vn_movies_dict]
        if unknown_fav_ids:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown movie_id in favorite_movie_ids: {unknown_fav_ids[:10]}",
            )
    elif user_id is not None:
        u_hist = _get_user_history(user_id)
        user_clusters = artifacts.get("user_clusters", {})
        users_dict = artifacts.get("users_dict", {})
        if (
            (user_clusters or users_dict)
            and not u_hist
            and user_id not in user_clusters
            and user_id not in users_dict
        ):
            raise HTTPException(status_code=404, detail=f"User {user_id} not found")
        parsed_fav_ids = [mid for mid, r in u_hist.items() if r >= 4.0]
        if cluster_id is None:
            resolved_cluster = user_clusters.get(user_id)
            if resolved_cluster is not None:
                cluster_id = int(resolved_cluster)
                centroid = _get_cluster_genre_centroid(cluster_id, all_genres)
    parsed_fav_ids = list(dict.fromkeys(parsed_fav_ids))

    genre_counts: Dict[str, float] = {g: 0.0 for g in all_genres}
    selected_ml_mids: List[int] = []
    selected_tmdb_mids: Set[int] = set()
    selected_tmdb_ids: Set[int] = set()
    selected_tmdb_rows: List[int] = []
    selected_tmdb_genres: Set[str] = set()
    selected_series_keys: Set[str] = set()
    selected_ml_works: List[Tuple[str, Optional[int]]] = []
    fav_kids_flags: List[bool] = []
    lang_counts: Dict[str, int] = {}
    valid_fav_count = 0
    ml_work_idx = _get_ml_work_index(movies_dict) if movies_dict else None

    for mid in parsed_fav_ids:
        if mid in movies_dict:
            valid_fav_count += 1
            selected_ml_mids.append(mid)
            ml_title = str(movies_dict[mid].get("title", ""))
            sk = _ml_series_keys([mid])[0]
            if sk:
                selected_series_keys.add(sk)
            ml_norm, ml_yr = (
                ml_work_idx["mid_to_work"].get(mid, _normalize_work_info(ml_title))
                if ml_work_idx is not None
                else _normalize_work_info(ml_title)
            )
            if ml_norm:
                selected_ml_works.append((ml_norm, ml_yr))
            ml_g = _genres_to_list(movies_dict[mid].get("genres", ""))
            fav_kids_flags.append(_is_ml_kids_movie(ml_g))
            for g in ml_g:
                if g in genre_counts:
                    genre_counts[g] += 1.0
        elif mid in vn_movies_dict:
            valid_fav_count += 1
            m_fav = vn_movies_dict[mid]
            selected_tmdb_mids.add(mid)
            if m_fav.get("tmdb_id") is not None:
                selected_tmdb_ids.add(int(m_fav["tmdb_id"]))
            for sk in _tmdb_series_key_pair(m_fav, short_roots=short_roots, connector_prefixes=connector_prefixes):
                if sk:
                    selected_series_keys.add(sk)
            row_i = mid_to_row.get(mid)
            if row_i is not None:
                selected_tmdb_rows.append(row_i)
            tg_list = m_fav.get("tmdb_genres") or []
            ml_g = _genres_to_list(m_fav.get("genres", []))
            fav_kids_flags.append(_is_tmdb_kids_movie(ml_g, tg_list))
            for g in ml_g:
                if g in genre_counts:
                    genre_counts[g] += _tmdb_genre_weight(g, tg_list)
            for tg in tg_list:
                tg_s = str(tg).strip()
                if tg_s:
                    selected_tmdb_genres.add(tg_s)
            lang = str(m_fav.get("original_language") or "").strip().lower()
            if lang:
                lang_counts[lang] = lang_counts.get(lang, 0) + 1

    total_fav_genres = sum(genre_counts.values())
    is_personalized = valid_fav_count > 0 and total_fav_genres > 0
    is_kids_profile = is_personalized and bool(fav_kids_flags) and all(fav_kids_flags)

    cluster_short = _cluster_top_genres_short(cluster_id)
    profiles_df: Optional[pd.DataFrame] = artifacts.get("cluster_profiles")
    cluster_desc = ""
    if cluster_id is not None and profiles_df is not None:
        match = profiles_df[profiles_df["cluster"] == cluster_id]
        if not match.empty:
            cluster_desc = str(match.iloc[0]["top_genres"])

    excluded_tmdb_rows: Set[int] = set()
    if is_personalized:
        for row_idx, m in enumerate(vn_movies):
            tmdb_id_val = int(m.get("tmdb_id", m.get("movie_id", 0)))
            mid_val = int(m.get("movie_id", 1_000_000 + tmdb_id_val))
            if mid_val in selected_tmdb_mids or tmdb_id_val in selected_tmdb_ids:
                excluded_tmdb_rows.add(row_idx)
        if selected_ml_works:
            excluded_tmdb_rows |= _matching_tmdb_rows_for_ml_works(selected_ml_works, tmdb_idx)

    candidate_indices: List[int] = []
    for row_idx, m in enumerate(vn_movies):
        if row_idx in excluded_tmdb_rows:
            continue
        status = str(m.get("release_status") or "catalog")
        if category == "now_showing" and status != "now_showing":
            continue
        if category == "coming_soon" and status != "coming_soon":
            continue
        if category == "vn" and not bool(m.get("is_vietnamese", False)):
            continue
        candidate_indices.append(row_idx)

    results: List[Dict[str, Any]] = []
    if not is_personalized:
        # Cluster-browse mode: preserve now_showing > coming_soon > catalog priority
        centroid_norm = float(np.linalg.norm(centroid))
        centroid_unit = (centroid / centroid_norm) if centroid_norm > 0.0 else centroid
        scored_browse: List[tuple] = []
        for row_idx in candidate_indices:
            m = vn_movies[row_idx]
            cosine = float(np.dot(centroid_unit, raw_genre_unit[row_idx]))
            cosine = max(0.0, min(1.0, cosine))
            vote_avg = float(m.get("vote_average") or 0.0)
            vote_cnt = max(0, int(m.get("vote_count") or 0))
            status = str(m.get("release_status") or "catalog")
            tmdb_quality = _tmdb_bayesian_quality(vote_avg, vote_cnt, status)
            combined_score = 0.70 * cosine + 0.30 * tmdb_quality
            status_rank = RELEASE_STATUS_PRIORITY.get(status, 2)
            popularity = float(m.get("popularity") or 0.0)
            tmdb_id = int(m.get("tmdb_id", m.get("movie_id", 0)))
            scored_browse.append(
                (status_rank, -round(combined_score, 6), -popularity, tmdb_id, cosine, combined_score, m)
            )

        scored_browse.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
        row_of = {id(vn_movies[r]): r for r in candidate_indices}
        if mmr_lambda >= 1.0:
            top_browse = scored_browse[:k]
        else:
            # Run MMR per release-status tier
            sim_fn = lambda rows: _tmdb_mmr_similarity([row_of[id(r[6])] for r in rows], vn_movies, tmdb_idx)
            series_fn = lambda rows: [
                _tmdb_series_key_pair(r[6], short_roots=short_roots, connector_prefixes=connector_prefixes)
                for r in rows
            ]
            top_browse = []
            for rank in sorted({row[0] for row in scored_browse}):
                remaining = k - len(top_browse)
                if remaining <= 0:
                    break
                tier_rows = [row for row in scored_browse if row[0] == rank]
                top_browse.extend(
                    _mmr_select(
                        tier_rows,
                        remaining,
                        mmr_lambda,
                        [-row[1] for row in tier_rows],
                        sim_fn,
                        series_fn=series_fn,
                    )
                )
        for _, _, _, tmdb_id, cosine, combined_score, m in top_browse:
            status = str(m.get("release_status") or "catalog")
            tag = _release_tag(status)
            mid = int(m.get("movie_id", 1_000_000 + tmdb_id))
            genres_pipe = _genres_to_pipe(m.get("genres"))
            cosine_pct = int(round(cosine * 100))
            if cluster_id is not None:
                base_reason = (
                    f"Khớp cụm #{cluster_id} ({cluster_short}) · tương đồng thể loại {cosine_pct}%"
                    if cluster_short
                    else f"Khớp cụm #{cluster_id} · tương đồng thể loại {cosine_pct}%"
                )
            else:
                base_reason = f"Khớp gu thể loại chung · tương đồng {cosine_pct}%"
            if tag:
                reason = f"{base_reason} · {tag.lower()}"
            elif m.get("is_vietnamese"):
                reason = f"{base_reason} · phim Việt"
            else:
                reason = base_reason

            item: Dict[str, Any] = {
                "movie_id": mid,
                "tmdb_id": tmdb_id,
                "title": str(m.get("title") or "Unknown Title"),
                "original_title": str(m.get("original_title") or m.get("title") or ""),
                "english_title": str(m.get("english_title") or m.get("original_title") or m.get("title") or ""),
                "genres": genres_pipe,
                "tmdb_genres": list(m.get("tmdb_genres") or []),
                "release_date": str(m.get("release_date") or ""),
                "release_status": status,
                "release_tag": tag,
                "is_vietnamese": bool(m.get("is_vietnamese", False)),
                "vote_average": round(float(m.get("vote_average") or 0.0), 2),
                "vote_count": int(m.get("vote_count") or 0),
                "popularity": round(float(m.get("popularity") or 0.0), 3),
                "cosine_score": round(float(cosine), 4),
                "match_score": round(float(combined_score), 4),
                "reason": reason,
                "source": "tmdb",
            }
            if m.get("poster_url"):
                item["poster_url"] = str(m["poster_url"])
            if m.get("overview"):
                item["overview"] = str(m["overview"])
            results.append(item)
        algorithm_name = "cluster_centroid_cosine_tmdb"
        reported_total_candidates = len(candidate_indices)
    else:
        # Personalized H5 full-catalog mode (blend personal profile + cluster centroid + language + TF-IDF + quality + popularity)
        user_vec = np.array([genre_counts[g] / total_fav_genres for g in all_genres], dtype=float)
        if cluster_id is not None:
            raw_target = 0.82 * user_vec + 0.18 * centroid
        else:
            raw_target = user_vec
        target_idf = raw_target * idf_vec
        target_norm = float(np.linalg.norm(target_idf))
        target_unit = (target_idf / target_norm) if target_norm > 0.0 else target_idf

        if valid_fav_count > 5:
            ranked_genres = sorted(
                ((cnt, g) for g, cnt in genre_counts.items() if cnt > 0),
                key=lambda kv: (-kv[0], kv[1]),
            )
            min_cnt = max(2, math.ceil(valid_fav_count * 0.15))
            sig = {g for cnt, g in ranked_genres if cnt >= min_cnt}
            if len(sig) < 3:
                sig.update(g for _, g in ranked_genres[:3])
            user_selected_genres = sig
        else:
            user_selected_genres = {g for g, cnt in genre_counts.items() if cnt > 0}
        focus_weights = {
            g: ((cnt / max(1, valid_fav_count)) ** 1.5) * float(idf_vec[genre_pos[g]])
            for g, cnt in genre_counts.items()
            if cnt > 0 and g in genre_pos
        }
        total_focus = sum(focus_weights.values()) or 1.0

        # Softened language affinity across total selected favorites (prevents mixed ML+TMDB collapse)
        lang_denom = max(sum(lang_counts.values()), valid_fav_count if selected_tmdb_rows else 0)
        lang_shares = (
            {lang: min(1.0, (cnt / lang_denom) ** 0.5) for lang, cnt in lang_counts.items()}
            if lang_denom > 0
            else {}
        )
        has_tmdb_favs = len(selected_tmdb_rows) > 0

        # Precompute TF-IDF similarity vector against selected TMDB movies in one sparse matvec
        text_sims: Optional[np.ndarray] = None
        if has_tmdb_favs and tfidf_matrix is not None:
            fav_sub = tfidf_matrix[selected_tmdb_rows]
            query_vec = np.asarray(fav_sub.mean(axis=0)).ravel()
            q_norm = float(np.linalg.norm(query_vec))
            if q_norm > 0.0:
                query_vec = query_vec / q_norm
                text_sims = np.asarray(tfidf_matrix.dot(query_vec)).ravel()

        all_non_fav_indices = (
            [idx for idx in range(len(vn_movies)) if idx not in excluded_tmdb_rows]
            if is_personalized
            else list(candidate_indices)
        )

        # Semantic profile: Mean + Max pooling over selected TMDB movies + MovieLens genre-proxy seeds,
        # or centroid of top-50 IDF genre matches when only MovieLens favorites are selected.
        sem_cos: Optional[np.ndarray] = None
        seed_emb_list: List[np.ndarray] = []
        seed_genre_list: List[np.ndarray] = []
        seed_lang_list: List[str] = []
        seed_ml_gsets: List[frozenset] = []
        emb_matrix = _tmdb_embedding_matrix(vn_movies)
        if emb_matrix is not None:
            if has_tmdb_favs or (2 <= len(selected_ml_mids) <= 5):
                for r in selected_tmdb_rows:
                    seed_emb_list.append(emb_matrix[r])
                    seed_genre_list.append(idf_genre_unit[r])
                    seed_lang_list.append(str(vn_movies[r].get("original_language") or "").strip().lower())
                    seed_ml_gsets.append(ml_genre_sets[r])
                if selected_ml_mids and vn_movies:
                    log_pop_all = np.log1p([max(0.0, float(m.get("popularity") or 0.0)) for m in vn_movies])
                    excl_list = sorted(excluded_tmdb_rows) if excluded_tmdb_rows else []
                    for ml_mid in selected_ml_mids[:5]:
                        ml_g = _genres_to_list(movies_dict[ml_mid].get("genres", ""))
                        g_vec = np.zeros(len(all_genres), dtype=float)
                        for g in ml_g:
                            if g in genre_pos:
                                g_vec[genre_pos[g]] = float(idf_vec[genre_pos[g]])
                        g_norm = float(np.linalg.norm(g_vec))
                        if g_norm <= 0.0:
                            continue
                        g_u = g_vec / g_norm
                        g_scores = idf_genre_unit @ g_u
                        if excl_list:
                            g_scores = g_scores.copy()
                            g_scores[excl_list] = -1.0
                        top_proxy = np.lexsort((-log_pop_all, -g_scores))[:10]
                        v_ml = emb_matrix[top_proxy].mean(axis=0)
                        v_ml_norm = float(np.linalg.norm(v_ml))
                        if v_ml_norm > 0.0:
                            seed_emb_list.append(v_ml / v_ml_norm)
                            seed_genre_list.append(g_u)
                            seed_lang_list.append("")
                            seed_ml_gsets.append(frozenset(ml_g))
                if seed_emb_list:
                    seed_emb_mat = np.vstack(seed_emb_list)
                    e_u = seed_emb_mat.mean(axis=0)
                    e_u_norm = float(np.linalg.norm(e_u))
                    if e_u_norm > 0.0:
                        cos_mean = emb_matrix @ (e_u / e_u_norm)
                        if len(seed_emb_list) > 1:
                            cos_max = (emb_matrix @ seed_emb_mat.T).max(axis=1)
                            sem_cos = 0.55 * cos_mean + 0.45 * cos_max
                        else:
                            sem_cos = cos_mean
            else:
                genre_cos_all = idf_genre_unit @ target_unit
                log_pop_all = np.log1p([max(0.0, float(m.get("popularity") or 0.0)) for m in vn_movies])
                profile_rows = np.lexsort((-log_pop_all, -genre_cos_all))[:SEMANTIC_PROFILE_TOP_N]
                e_u = emb_matrix[profile_rows].mean(axis=0)
                e_u_norm = float(np.linalg.norm(e_u))
                if e_u_norm > 0.0:
                    sem_cos = emb_matrix @ (e_u / e_u_norm)
        # Normalize semantic_score across all non-favorite TMDB items BEFORE category filtering
        # so switching between All / Đang chiếu / Sắp chiếu keeps semantic scores calibrated consistently.
        sem_norm: Optional[np.ndarray] = None
        sem_reason_threshold = 1.0
        if sem_cos is not None:
            if all_non_fav_indices:
                sem_norm = np.zeros(len(vn_movies), dtype=float)
                sem_norm[all_non_fav_indices] = minmax01(sem_cos[all_non_fav_indices])
                sem_reason_threshold = float(np.quantile(sem_norm[all_non_fav_indices], 0.9))
        w_sem = SEMANTIC_TIER1_WEIGHTS

        applicable_genre_rules = [
            r for r in _get_genre_rules_list() if r["ant_set"] <= user_selected_genres
        ]

        scored_personal: List[tuple] = []
        kids_strict_unsafe_rows: Set[int] = set()
        kids_hard_unsafe_rows: Set[int] = set()
        for row_idx in candidate_indices:
            m = vn_movies[row_idx]
            ml_genres = ml_genres_rows[row_idx]
            ml_gset = ml_genre_sets[row_idx]
            cand_tg = tmdb_genre_sets[row_idx]
            cos_idf = max(0.0, min(1.0, float(np.dot(target_unit, idf_genre_unit[row_idx]))))
            focus_hit = sum(focus_weights.get(g, 0.0) for g in ml_genres) / total_focus
            genre_sim = 0.72 * cos_idf + 0.28 * focus_hit

            if selected_tmdb_genres:
                if cand_tg:
                    tg_overlap = len(cand_tg & selected_tmdb_genres) / len(cand_tg | selected_tmdb_genres)
                    genre_sim = 0.85 * genre_sim + 0.15 * tg_overlap
            genre_sim = max(0.0, min(1.0, genre_sim))

            lang = str(m.get("original_language") or "").strip().lower()
            lang_aff = float(lang_shares.get(lang, 0.0)) if lang_shares else 0.0
            txt_sim = max(0.0, min(1.0, float(text_sims[row_idx]))) if text_sims is not None else 0.0

            vote_avg = float(m.get("vote_average") or 0.0)
            vote_cnt = max(0, int(m.get("vote_count") or 0))
            popularity = max(0.0, float(m.get("popularity") or 0.0))
            status = str(m.get("release_status") or "catalog")

            tmdb_quality = _tmdb_bayesian_quality(vote_avg, vote_cnt, status)
            pop_norm = (
                0.55 * (math.log1p(popularity) / max_log_pop)
                + 0.45 * (math.log1p(vote_cnt) / max_log_votes)
            )
            pop_norm = max(0.0, min(1.0, pop_norm))

            # Gentle theatrical boost in "all" mode instead of a hard status wall
            if category == "all":
                status_boost = 0.04 if status == "now_showing" else (0.02 if status == "coming_soon" else 0.0)
            else:
                status_boost = 0.0

            # Guard against misleading "Animation -> Children's" / "Children's -> Animation" rule on family dramas or non-kids items
            cand_rules = applicable_genre_rules
            if cand_rules:
                child_w = _tmdb_genre_weight("Children's", cand_tg)
                if child_w < 0.5 or is_kids_profile:
                    cand_rules = [
                        r
                        for r in cand_rules
                        if not (child_w < 0.5 and "Children's" in r["con_set"])
                        and not (
                            is_kids_profile
                            and "Animation" in r["con_set"]
                            and ("Children's" not in ml_gset and "Family" not in cand_tg)
                        )
                    ]
            genre_rule = (
                _find_matching_genre_rule(ml_gset, user_selected_genres, rules=cand_rules)
                if cand_rules
                else None
            )
            rule_boost = (
                0.02 * min(1.0, max(0.0, (genre_rule["lift"] - 1.0) / 4.0))
                if genre_rule is not None
                else 0.0
            )

            # Quality & evidence guardrail for zero-vote / very-low-vote catalog stubs and low-rated titles
            quality_penalty = 0.0
            if status == "catalog" and vote_cnt == 0:
                has_overview = bool(str(m.get("overview") or "").strip())
                quality_penalty += 0.20 if not has_overview else 0.16
            elif status == "catalog" and 1 <= vote_cnt < 10:
                quality_penalty += 0.16 * (1.0 - math.log1p(vote_cnt) / math.log1p(10))
            if vote_cnt > 0 and vote_avg < 5.0:
                quality_penalty += 0.18 * min(1.0, (5.0 - vote_avg) / 2.5)

            # Prevent unwanted Horror leakage into pure non-Horror tastes (e.g. VN Romance or Kids)
            conflict_penalty = 0.0
            if "Horror" not in user_selected_genres and "Horror" in ml_gset:
                conflict_penalty += 0.10 if (user_selected_genres & {"Thriller", "Mystery"}) else 0.24

            if is_kids_profile:
                if not _is_tmdb_kids_movie(ml_genres, cand_tg):
                    kids_strict_unsafe_rows.add(row_idx)
                    conflict_penalty += 0.60
                if _is_tmdb_kids_hard_unsafe(ml_genres, cand_tg):
                    kids_hard_unsafe_rows.add(row_idx)

            sem_val: Optional[float] = None
            if sem_norm is not None:
                sem_val = float(sem_norm[row_idx])
                combined_score = (
                    w_sem["semantic"] * sem_val
                    + w_sem["genre"] * genre_sim
                    + w_sem["lang"] * lang_aff
                    + w_sem["quality"] * tmdb_quality
                    + w_sem["pop"] * pop_norm
                    + status_boost
                    + rule_boost
                    - quality_penalty
                    - conflict_penalty
                )
            elif has_tmdb_favs:
                combined_score = (
                    0.40 * genre_sim
                    + 0.16 * lang_aff
                    + 0.14 * txt_sim
                    + 0.15 * tmdb_quality
                    + 0.15 * pop_norm
                    + status_boost
                    + rule_boost
                    - quality_penalty
                    - conflict_penalty
                )
            else:
                combined_score = (
                    0.54 * genre_sim
                    + 0.24 * tmdb_quality
                    + 0.22 * pop_norm
                    + status_boost
                    + rule_boost
                    - quality_penalty
                    - conflict_penalty
                )
            combined_score = max(0.0, min(1.0, combined_score))
            tmdb_id = int(m.get("tmdb_id", m.get("movie_id", 0)))
            scored_personal.append(
                (
                    -round(combined_score, 6),
                    -popularity,
                    tmdb_id,
                    genre_sim,
                    combined_score,
                    lang_aff,
                    txt_sim,
                    genre_rule,
                    m,
                    sem_val,
                )
            )

        scored_personal.sort(key=lambda row: (row[0], row[1], row[2]))
        row_of = {id(vn_movies[r]): r for r in candidate_indices}
        active_cands = list(candidate_indices)
        if is_kids_profile:
            strict_safe = [e for e in scored_personal if row_of[id(e[8])] not in kids_strict_unsafe_rows]
            if strict_safe:
                scored_personal = strict_safe
                active_cands = [r for r in candidate_indices if r not in kids_strict_unsafe_rows]
            else:
                scored_personal = [e for e in scored_personal if row_of[id(e[8])] not in kids_hard_unsafe_rows]
                active_cands = [r for r in candidate_indices if r not in kids_hard_unsafe_rows]
        reported_total_candidates = len(active_cands)

        pool_rows: Optional[List[tuple]] = None
        seed_groups_for_pool: Optional[List[int]] = None
        n_cov_seeds = len(seed_emb_list) if seed_emb_list else len(selected_tmdb_rows)
        if (has_tmdb_favs or (2 <= len(selected_ml_mids) <= 5)) and n_cov_seeds > 1 and mmr_lambda < 1.0 and active_cands:
            cand_arr = np.asarray(active_cands, dtype=int)
            cand_langs = [str(vn_movies[r].get("original_language") or "").strip().lower() for r in active_cands]
            if seed_emb_list:
                seed_genre_mat = idf_genre_unit[cand_arr] @ np.vstack(seed_genre_list).T
                seed_sem_mat = emb_matrix[cand_arr] @ np.vstack(seed_emb_list).T
                seed_langs = seed_lang_list
                seed_gsets_ref = seed_ml_gsets
            else:
                seed_rows_arr = np.asarray(selected_tmdb_rows, dtype=int)
                seed_genre_mat = idf_genre_unit[cand_arr] @ idf_genre_unit[seed_rows_arr].T
                seed_sem_mat = (
                    emb_matrix[cand_arr] @ emb_matrix[seed_rows_arr].T
                    if emb_matrix is not None
                    else np.zeros_like(seed_genre_mat)
                )
                seed_langs = [
                    str(vn_movies[r].get("original_language") or "").strip().lower() for r in selected_tmdb_rows
                ]
                seed_gsets_ref = [ml_genre_sets[r] for r in selected_tmdb_rows]
            same_lang_mat = np.array(
                [[1.0 if (cl and cl == sl) else 0.0 for sl in seed_langs] for cl in cand_langs],
                dtype=float,
            )
            seed_score_mat = 0.55 * seed_sem_mat + 0.30 * seed_genre_mat + 0.15 * same_lang_mat
            # Protect distinctive genres, Vietnamese identity, and live-action Sci-Fi/Action per seed branch
            has_horror_vec = np.array(["Horror" in ml_genre_sets[r] for r in active_cands], dtype=bool)
            has_anim_vec = np.array(["Animation" in ml_genre_sets[r] for r in active_cands], dtype=bool)
            is_vn_vec = np.array([bool(vn_movies[r].get("is_vietnamese", False)) for r in active_cands], dtype=bool)
            for s_idx, s_ml_gset in enumerate(seed_gsets_ref):
                if "Horror" in s_ml_gset:
                    seed_score_mat[~has_horror_vec, s_idx] *= 0.50
                if "Animation" in s_ml_gset:
                    seed_score_mat[~has_anim_vec, s_idx] *= 0.60
                elif "Sci-Fi" in s_ml_gset or "Action" in s_ml_gset:
                    seed_score_mat[has_anim_vec, s_idx] *= 0.55
                if seed_langs[s_idx] == "vi":
                    seed_score_mat[~is_vn_vec, s_idx] *= 0.50

            row_to_cand_pos = {r: pos for pos, r in enumerate(active_cands)}
            row_to_personal_entry = {row_of[id(entry[8])]: entry for entry in scored_personal}

            pool_rows = list(scored_personal[: _api_mmr_pool_size(k)])
            seen_pool_rows = {row_of[id(entry[8])] for entry in pool_rows}
            for s_idx in range(n_cov_seeds):
                order_s = np.argsort(-seed_score_mat[:, s_idx], kind="stable")
                added = 0
                for cand_pos in order_s:
                    r_idx = active_cands[int(cand_pos)]
                    if r_idx in seen_pool_rows:
                        continue
                    entry = row_to_personal_entry.get(r_idx)
                    if entry is None or entry[4] < 0.20:
                        continue
                    pool_rows.append(entry)
                    seen_pool_rows.add(r_idx)
                    added += 1
                    if added >= 6:
                        break

            seed_groups_for_pool = []
            for entry in pool_rows:
                cand_pos = row_to_cand_pos[row_of[id(entry[8])]]
                best_s = int(np.argmax(seed_score_mat[cand_pos]))
                seed_groups_for_pool.append(best_s if float(seed_score_mat[cand_pos, best_s]) >= 0.25 else -1)

        mmr_input_rows = pool_rows if pool_rows is not None else scored_personal
        mmr_rel_slice = (
            [-row[0] for row in pool_rows]
            if pool_rows is not None
            else [-row[0] for row in scored_personal[: _api_mmr_pool_size(k)]]
        )
        top_personal = _mmr_select(
            mmr_input_rows,
            k,
            mmr_lambda,
            mmr_rel_slice,
            lambda rows: _tmdb_mmr_similarity([row_of[id(r[8])] for r in rows], vn_movies, tmdb_idx),
            series_fn=lambda rows: [
                _tmdb_series_key_pair(r[8], short_roots=short_roots, connector_prefixes=connector_prefixes)
                for r in rows
            ],
            fav_series_keys=selected_series_keys,
            seed_groups=seed_groups_for_pool,
            seed_coverage_bonus=1.10,
        )
        for _, _, tmdb_id, genre_sim, combined_score, lang_aff, txt_sim, genre_rule, m, sem_val in top_personal:
            status = str(m.get("release_status") or "catalog")
            tag = _release_tag(status)
            mid = int(m.get("movie_id", 1_000_000 + tmdb_id))
            ml_genres = _genres_to_list(m.get("genres"))
            genres_pipe = "|".join(ml_genres)
            overlap = [g for g in ml_genres if g in user_selected_genres]
            sim_pct = int(round(genre_sim * 100))

            reason_parts: List[str] = []
            if overlap:
                reason_parts.append(f"Khớp {sim_pct}% gu đã chọn ({', '.join(overlap[:3])})")
            else:
                reason_parts.append(f"Khớp {sim_pct}% hồ sơ thể loại")

            lang = str(m.get("original_language") or "").strip().lower()
            if lang_aff >= 0.4 and lang in LANGUAGE_DISPLAY_NAMES:
                reason_parts.append(f"cùng phim {LANGUAGE_DISPLAY_NAMES[lang]}")
            if genre_rule is not None:
                ant_txt = ", ".join(genre_rule["antecedents"])
                con_txt = ", ".join(genre_rule["consequents"])
                reason_parts.append(f"Luật thể loại {ant_txt} → {con_txt} (lift {genre_rule['lift']:.2f})")
            elif (sem_val is not None and sem_val > 0.5 and sem_val >= sem_reason_threshold) or (
                sem_val is None and txt_sim >= 0.18
            ):
                reason_parts.append("tương đồng chủ đề nội dung")
            if tag:
                reason_parts.append(tag.lower())
            elif m.get("is_vietnamese") and lang_aff < 0.4:
                reason_parts.append("phim Việt")

            item = {
                "movie_id": mid,
                "tmdb_id": tmdb_id,
                "title": str(m.get("title") or "Unknown Title"),
                "original_title": str(m.get("original_title") or m.get("title") or ""),
                "english_title": str(m.get("english_title") or m.get("original_title") or m.get("title") or ""),
                "genres": genres_pipe,
                "tmdb_genres": list(m.get("tmdb_genres") or []),
                "release_date": str(m.get("release_date") or ""),
                "release_status": status,
                "release_tag": tag,
                "is_vietnamese": bool(m.get("is_vietnamese", False)),
                "vote_average": round(float(m.get("vote_average") or 0.0), 2),
                "vote_count": int(m.get("vote_count") or 0),
                "popularity": round(float(m.get("popularity") or 0.0), 3),
                "cosine_score": round(float(genre_sim), 4),
                "match_score": round(float(combined_score), 4),
                "reason": " · ".join(reason_parts),
                "source": "tmdb",
            }
            if sem_val is not None:
                item["semantic_score"] = round(sem_val, 4)
            if genre_rule is not None:
                item["genre_rule"] = genre_rule
            if m.get("poster_url"):
                item["poster_url"] = str(m["poster_url"])
            if m.get("overview"):
                item["overview"] = str(m["overview"])
            results.append(item)
        algorithm_name = "personal_blend_tmdb"

    meta = artifacts.get("vn_movies_meta", {})
    return {
        "cluster_id": cluster_id,
        "cluster_description": cluster_desc,
        "category": category,
        "algorithm": algorithm_name,
        "personalized": is_personalized,
        "n_favorites_used": valid_fav_count if is_personalized else 0,
        "k": int(k),
        "mmr_lambda": float(mmr_lambda),
        "content_similarity": _tmdb_sim_branch(),
        "total_candidates": reported_total_candidates,
        "fetched_at": meta.get("fetched_at"),
        "tmdb_attribution": TMDB_ATTRIBUTION,
        "recommendations": results,
    }


@app.get("/rules")
def get_rules(
    cluster_id: Optional[int] = Query(default=None, description="Optional cluster ID filter"),
    movie_id: Optional[int] = Query(default=None, description="Filter rules containing this movie ID"),
    min_lift: float = Query(default=1.0, ge=0.0),
    min_support: float = Query(default=0.01, ge=0.0),
    limit: int = Query(default=20, ge=1, le=100),
):
    if cluster_id is not None:
        source_df: pd.DataFrame = artifacts.get("cluster_rules_df", pd.DataFrame())
        if not source_df.empty and "cluster_id" in source_df.columns:
            source_df = source_df[source_df["cluster_id"] == cluster_id]
    else:
        source_df = artifacts.get("rules_df", pd.DataFrame())

    if source_df.empty:
        return {"total": 0, "cluster_id": cluster_id, "rules": []}

    filtered = source_df[
        (source_df["lift"] >= min_lift) & (source_df["support"] >= min_support)
    ]

    if movie_id is not None:
        filtered = filtered[
            filtered["antecedents"].apply(lambda items: movie_id in items)
            | filtered["consequents"].apply(lambda items: movie_id in items)
        ]

    movies_dict = artifacts.get("movies_dict", {})
    results = []
    for _, row in filtered.head(limit).iterrows():
        ant_ids = [int(mid) for mid in row["antecedents"]]
        con_ids = [int(mid) for mid in row["consequents"]]

        ant_titles = [movies_dict.get(mid, {}).get("title", str(mid)) for mid in ant_ids]
        con_titles = [movies_dict.get(mid, {}).get("title", str(mid)) for mid in con_ids]

        item = {
            "antecedent_ids": ant_ids,
            "antecedent_titles": ant_titles,
            "consequent_ids": con_ids,
            "consequent_titles": con_titles,
            "support": round(float(row["support"]), 4),
            "confidence": round(float(row["confidence"]), 4),
            "lift": round(float(row["lift"]), 4),
        }
        if "cluster_id" in row and pd.notna(row["cluster_id"]):
            item["cluster_id"] = int(row["cluster_id"])
        results.append(item)

    return {"total": len(results), "cluster_id": cluster_id, "rules": results}


def _warm_caches() -> None:
    if artifacts.get("movies_df") is not None:
        _get_ml_search_index()
    if artifacts.get("vn_movies"):
        _get_tmdb_search_index()
    if artifacts.get("movies_dict") and artifacts.get("all_genres"):
        _get_ml_catalog_stats(artifacts["movies_dict"], artifacts["all_genres"])
        _get_ml_mmr_index(artifacts["movies_dict"], artifacts["all_genres"])
    if artifacts.get("vn_movies") and artifacts.get("all_genres"):
        _get_tmdb_content_index(artifacts["vn_movies"], artifacts["all_genres"])
        _tmdb_embedding_matrix(artifacts["vn_movies"])
    _get_rule_index()
    _get_genre_rules_list()


_warm_caches()
