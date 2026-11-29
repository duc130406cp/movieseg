import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.ncf import NCFRecommender
from src.preprocessing import get_unique_genres

TMDB_ATTRIBUTION = "This product uses the TMDB API but is not endorsed or certified by TMDB."
RELEASE_STATUS_PRIORITY = {"now_showing": 0, "coming_soon": 1, "catalog": 2}
RELEASE_STATUS_TAGS = {"now_showing": "Đang chiếu", "coming_soon": "Sắp chiếu"}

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


def _find_matching_rule(
    movie_id: int,
    cluster_id: Optional[int] = None,
    favorite_ids: Optional[set] = None,
) -> Optional[Dict[str, Any]]:
    candidates: List[pd.DataFrame] = []
    cluster_rules_df: pd.DataFrame = artifacts.get("cluster_rules_df", pd.DataFrame())
    if cluster_id is not None and not cluster_rules_df.empty and "cluster_id" in cluster_rules_df.columns:
        c_df = cluster_rules_df[cluster_rules_df["cluster_id"] == cluster_id]
        if not c_df.empty:
            candidates.append(c_df)
    global_rules_df: pd.DataFrame = artifacts.get("rules_df", pd.DataFrame())
    if not global_rules_df.empty:
        candidates.append(global_rules_df)

    movies_dict = artifacts.get("movies_dict", {})
    for df in candidates:
        matched = df[df["consequents"].apply(lambda items: movie_id in items)]
        if matched.empty:
            continue
        if favorite_ids:
            fav_matched = matched[
                matched["antecedents"].apply(lambda items: bool(set(int(x) for x in items) & favorite_ids))
            ]
            if not fav_matched.empty:
                matched = fav_matched
        best = matched.sort_values(by=["lift", "confidence"], ascending=False).iloc[0]
        ant_ids = [int(mid) for mid in best["antecedents"]]
        ant_titles = [movies_dict.get(mid, {}).get("title", str(mid)) for mid in ant_ids]
        return {
            "antecedent_ids": ant_ids,
            "antecedent_titles": ant_titles,
            "lift": round(float(best["lift"]), 2),
            "confidence": round(float(best["confidence"]), 2),
            "scope": "cluster" if "cluster_id" in best and pd.notna(best["cluster_id"]) else "global",
        }
    return None


def _build_reason(
    movie_id: int,
    cluster_id: Optional[int] = None,
    favorite_ids: Optional[set] = None,
) -> tuple[str, Optional[Dict[str, Any]]]:
    rule = _find_matching_rule(movie_id, cluster_id=cluster_id, favorite_ids=favorite_ids)
    genres_short = _cluster_top_genres_short(cluster_id)
    if rule:
        ants = ", ".join(rule["antecedent_titles"][:2])
        if cluster_id is not None:
            return (
                f"Cụm #{cluster_id} · Luật kết hợp từ {ants} (lift {rule['lift']:.2f})",
                rule,
            )
        return (f"Luật kết hợp từ {ants} (lift {rule['lift']:.2f})", rule)
    if cluster_id is not None:
        if genres_short:
            return (f"Phù hợp Cụm #{cluster_id} ({genres_short})", None)
        return (f"Phù hợp đặc trưng sở thích của Cụm #{cluster_id}", None)
    return ("Dự đoán điểm số cá nhân hóa từ lịch sử đánh giá", None)


class ColdStartRequest(BaseModel):
    favorite_movie_ids: List[int] = Field(..., description="List of movie IDs liked by user")
    k: int = Field(default=10, ge=1, le=100)
    model: str = Field(
        default="cluster",
        pattern="^(cluster|mf|baseline|most_popular|cluster_popularity)$",
    )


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
    genre_clean = genre.strip().lower() if genre and genre.strip() else None

    ml_results: List[Dict[str, Any]] = []
    if source in ("all", "movielens"):
        filtered = movies_df
        if q_clean:
            title_lower = filtered["title"].str.lower().fillna("")
            filtered = filtered[title_lower.str.contains(q_clean, regex=False)]
            if not filtered.empty:
                tl = filtered["title"].str.lower().fillna("")
                rank_key = np.where(
                    tl.str.startswith(q_clean),
                    0,
                    np.where(tl.str.contains(f" {q_clean}", regex=False), 1, 2),
                )
                filtered = filtered.assign(_rank=rank_key).sort_values(
                    by=["_rank", "movie_id"], kind="stable"
                )
        if genre_clean:
            filtered = filtered[
                filtered["genres"].str.lower().str.contains(genre_clean, regex=False, na=False)
            ]
        posters = artifacts.get("movie_posters", {})
        for _, row in filtered.head(limit).iterrows():
            mid = int(row["movie_id"])
            item: Dict[str, Any] = {
                "movie_id": mid,
                "title": str(row["title"]),
                "genres": str(row["genres"]),
                "source": "movielens",
            }
            if str(mid) in posters:
                item["poster_url"] = posters[str(mid)]
            ml_results.append(item)

    tmdb_scored: List[tuple] = []
    if source in ("all", "tmdb"):
        vn_movies: List[Dict[str, Any]] = artifacts.get("vn_movies", [])
        for m in vn_movies:
            title = str(m.get("title") or "")
            orig_title = str(m.get("original_title") or "")
            t_low = title.lower()
            o_low = orig_title.lower()
            if q_clean and q_clean not in t_low and q_clean not in o_low:
                continue
            genres_list = _genres_to_list(m.get("genres"))
            genres_pipe = "|".join(genres_list)
            if genre_clean and genre_clean not in genres_pipe.lower():
                continue
            mid = int(m.get("movie_id", 1_000_000 + int(m.get("tmdb_id", 0))))
            status = str(m.get("release_status") or "catalog")
            if q_clean:
                if t_low.startswith(q_clean) or o_low.startswith(q_clean):
                    match_rank = 0
                elif f" {q_clean}" in t_low or f" {q_clean}" in o_low:
                    match_rank = 1
                else:
                    match_rank = 2
            else:
                match_rank = 0
            tmdb_item: Dict[str, Any] = {
                "movie_id": mid,
                "tmdb_id": int(m.get("tmdb_id", mid)),
                "title": title,
                "original_title": orig_title,
                "genres": genres_pipe,
                "source": "tmdb",
                "release_status": status,
                "release_tag": _release_tag(status),
                "is_vietnamese": bool(m.get("is_vietnamese", False)),
                "vote_average": round(float(m.get("vote_average") or 0.0), 2),
            }
            if m.get("poster_url"):
                tmdb_item["poster_url"] = str(m["poster_url"])
            tmdb_scored.append((match_rank, -float(m.get("popularity") or 0.0), mid, tmdb_item))

    tmdb_scored.sort(key=lambda row: (row[0], row[1], row[2]))
    tmdb_results = [row[3] for row in tmdb_scored[:limit]]

    if source == "movielens":
        results = ml_results[:limit]
    elif source == "tmdb":
        results = tmdb_results[:limit]
    else:
        if not tmdb_results:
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


@app.get("/users/{user_id}/recommendations")
def get_recommendations(
    user_id: int,
    k: int = Query(default=10, ge=1, le=100),
    model: str = Query(
        default="cluster",
        pattern="^(cluster|mf|baseline|itemcf|ncf|most_popular|cluster_bias_mf|cluster_popularity)$",
    ),
):
    rec_model = artifacts.get(MODEL_ARTIFACT_KEYS[model])

    if rec_model is None:
        raise HTTPException(status_code=503, detail=f"Model '{model}' is not loaded")

    rec_ids = [int(x) for x in rec_model.recommend(user_id=user_id, k=k)]
    movies_dict = artifacts.get("movies_dict", {})
    posters = artifacts.get("movie_posters", {})
    user_cluster = artifacts.get("user_clusters", {}).get(user_id)
    cluster_id = int(user_cluster) if user_cluster is not None else None

    results = []
    for mid in rec_ids:
        meta = movies_dict.get(mid, {"title": "Unknown Title", "genres": ""})
        pred_score = float(rec_model.predict_one(user_id, mid))
        reason, matched_rule = _build_reason(mid, cluster_id=cluster_id)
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
        "user_id": int(user_id),
        "user_cluster": cluster_id,
        "model": model,
        "k": int(k),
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

    genre_counts = {g: 0 for g in all_genres}
    valid_favs = set()
    valid_ml_favs = set()
    for mid in request.favorite_movie_ids:
        mid = int(mid)
        if mid in movies_dict:
            valid_favs.add(mid)
            valid_ml_favs.add(mid)
            for g in _genres_to_list(movies_dict[mid].get("genres", "")):
                if g in genre_counts:
                    genre_counts[g] += 1
        elif mid in vn_movies_dict:
            valid_favs.add(mid)
            for g in _genres_to_list(vn_movies_dict[mid].get("genres", [])):
                if g in genre_counts:
                    genre_counts[g] += 1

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
    if request.model == "mf":
        chosen_model = artifacts.get("global_mf") or cluster_mf.global_mf
    elif request.model == "baseline":
        chosen_model = artifacts.get("baseline_model") or cluster_mf.global_mf
    elif request.model == "most_popular":
        chosen_model = artifacts.get("most_popular_model") or cluster_mf.global_mf
    elif request.model == "cluster_popularity":
        chosen_model = artifacts.get("cluster_popularity") or c_model
    else:
        chosen_model = c_model

    if hasattr(chosen_model, "recommend"):
        try:
            rec_ids = [int(x) for x in chosen_model.recommend(user_id=-1, k=request.k, exclude_items=valid_ml_favs)]
        except TypeError:
            raw_ids = [int(x) for x in chosen_model.recommend(user_id=-1, k=request.k + len(valid_ml_favs))]
            rec_ids = [x for x in raw_ids if x not in valid_ml_favs][: request.k]
    else:
        rec_ids = [int(x) for x in c_model.recommend(user_id=-1, k=request.k, exclude_items=valid_ml_favs)]

    posters = artifacts.get("movie_posters", {})
    results = []
    for mid in rec_ids:
        meta = movies_dict.get(mid, {"title": "Unknown Title", "genres": ""})
        try:
            pred_score = float(chosen_model.predict_one(-1, mid))
        except Exception:
            pred_score = float(c_model.predict_one(-1, mid))
        pred_score = max(1.0, min(5.0, pred_score))
        reason, matched_rule = _build_reason(
            mid, cluster_id=predicted_cluster, favorite_ids=valid_ml_favs
        )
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
):
    vn_movies: List[Dict[str, Any]] = artifacts.get("vn_movies", [])
    all_genres: List[str] = artifacts.get("all_genres", [])
    if not vn_movies or not all_genres:
        raise HTTPException(status_code=503, detail="TMDB new-releases catalog not loaded")

    centroid = _get_cluster_genre_centroid(cluster_id, all_genres)
    genre_pos = {g: idx for idx, g in enumerate(all_genres)}

    if category == "now_showing":
        candidates = [m for m in vn_movies if m.get("release_status") == "now_showing"]
    elif category == "coming_soon":
        candidates = [m for m in vn_movies if m.get("release_status") == "coming_soon"]
    elif category == "vn":
        candidates = [m for m in vn_movies if bool(m.get("is_vietnamese", False))]
    else:
        candidates = list(vn_movies)

    cluster_short = _cluster_top_genres_short(cluster_id)
    profiles_df: Optional[pd.DataFrame] = artifacts.get("cluster_profiles")
    cluster_desc = ""
    if cluster_id is not None and profiles_df is not None:
        match = profiles_df[profiles_df["cluster"] == cluster_id]
        if not match.empty:
            cluster_desc = str(match.iloc[0]["top_genres"])

    scored: List[tuple] = []
    for m in candidates:
        ml_genres = _genres_to_list(m.get("genres"))
        item_vec = np.zeros(len(all_genres), dtype=float)
        for g in ml_genres:
            if g in genre_pos:
                item_vec[genre_pos[g]] = 1.0

        cosine = _cosine_similarity(centroid, item_vec)
        vote_avg = float(m.get("vote_average") or 0.0)
        vote_cnt = max(0, int(m.get("vote_count") or 0))
        # Bayesian smoothed TMDB score in [0, 1] so upcoming/low-vote titles stay comparable
        tmdb_quality = ((vote_avg * vote_cnt) + (6.5 * 10.0)) / (vote_cnt + 10.0) / 10.0
        tmdb_quality = max(0.0, min(1.0, tmdb_quality))
        combined_score = 0.70 * cosine + 0.30 * tmdb_quality

        status = str(m.get("release_status") or "catalog")
        status_rank = RELEASE_STATUS_PRIORITY.get(status, 2)
        popularity = float(m.get("popularity") or 0.0)
        tmdb_id = int(m.get("tmdb_id", m.get("movie_id", 0)))

        scored.append((status_rank, -round(combined_score, 6), -popularity, tmdb_id, cosine, combined_score, m))

    scored.sort(key=lambda row: (row[0], row[1], row[2], row[3]))

    results: List[Dict[str, Any]] = []
    for _, _, _, tmdb_id, cosine, combined_score, m in scored[:k]:
        status = str(m.get("release_status") or "catalog")
        tag = _release_tag(status)
        mid = int(m.get("movie_id", 1_000_000 + tmdb_id))
        genres_pipe = _genres_to_pipe(m.get("genres"))

        cosine_pct = int(round(cosine * 100))
        if cluster_id is not None:
            base_reason = (
                f"Khớp Cụm #{cluster_id} ({cluster_short}) · Tương đồng thể loại {cosine_pct}%"
                if cluster_short
                else f"Khớp Cụm #{cluster_id} · Tương đồng thể loại {cosine_pct}%"
            )
        else:
            base_reason = f"Khớp gu thể loại chung · Tương đồng {cosine_pct}%"
        if tag:
            reason = f"{base_reason} · {tag}"
        elif m.get("is_vietnamese"):
            reason = f"{base_reason} · Phim Việt"
        else:
            reason = base_reason

        item: Dict[str, Any] = {
            "movie_id": mid,
            "tmdb_id": tmdb_id,
            "title": str(m.get("title") or "Unknown Title"),
            "original_title": str(m.get("original_title") or m.get("title") or ""),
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

    meta = artifacts.get("vn_movies_meta", {})
    return {
        "cluster_id": cluster_id,
        "cluster_description": cluster_desc,
        "category": category,
        "algorithm": "cluster_centroid_cosine_tmdb",
        "k": int(k),
        "total_candidates": len(candidates),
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
