"""Multilingual semantic embeddings for the TMDB catalogue (offline, run once).

    $env:HF_HOME = "D:\\hf_cache"          # where the model is downloaded (keep it off C:)
    python -m src.build_embeddings        # intfloat/multilingual-e5-small, 384 dims, CPU

Writes ``models/artifacts/vn_embeddings.npy`` (float32, (N, dim), L2-normalised rows in the order of
``vn_movies.json``) and ``models/artifacts/vn_embeddings_meta.json`` (model, dim, creation date,
number of movies, text template + samples, movie_ids in row order).

``sentence-transformers`` (requirements-embed.txt) is only needed here and is imported lazily inside
:func:`encode_texts`; the API reads the .npy with NumPy and the tests use a fake encoder.
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
FALLBACK_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MODEL_DIR = Path("models/artifacts")
EMBEDDINGS_FILE = "vn_embeddings.npy"
META_FILE = "vn_embeddings_meta.json"
TEXT_TEMPLATE = (
    "{prefix}{title} ({english_title}). Thể loại: {tmdb_genres}. Quốc gia/Ngôn ngữ: {language}. Nội dung: {overview}"
)

LANGUAGE_LABELS = {
    "vi": "Việt Nam, tiếng Việt",
    "en": "Anh/Mỹ, tiếng Anh",
    "ja": "Nhật Bản, tiếng Nhật",
    "ko": "Hàn Quốc, tiếng Hàn",
    "zh": "Trung Quốc, tiếng Trung",
    "cn": "Hồng Kông, tiếng Quảng Đông",
    "th": "Thái Lan, tiếng Thái",
    "id": "Indonesia, tiếng Indonesia",
    "tl": "Philippines, tiếng Tagalog",
    "hi": "Ấn Độ, tiếng Hindi",
    "fr": "Pháp, tiếng Pháp",
    "es": "Tây Ban Nha, tiếng Tây Ban Nha",
    "de": "Đức, tiếng Đức",
    "it": "Ý, tiếng Ý",
    "ru": "Nga, tiếng Nga",
    "no": "Na Uy, tiếng Na Uy",
}

Encoder = Callable[[List[str]], np.ndarray]
_YEAR_RE = re.compile(r"\s*\((?:18|19|20)\d{2}\)\s*$")
_SPACE_RE = re.compile(r"\s+")


def _clean(text: Any) -> str:
    return _SPACE_RE.sub(" ", str(text or "")).strip()


def _as_list(value: Any) -> List[str]:
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in value if _clean(v)]
    return [_clean(v) for v in str(value or "").split("|") if _clean(v)]


def default_prefix(model_name: str) -> str:
    """E5 models expect "passage: " on documents; other sentence-transformers models do not."""
    return "passage: " if "e5" in model_name.lower() else ""


def movie_id_of(movie: Mapping[str, Any]) -> int:
    return int(movie.get("movie_id", 1_000_000 + int(movie.get("tmdb_id", 0))))


def movie_text(movie: Mapping[str, Any], prefix: str = "passage: ") -> str:
    """One passage per movie; missing fields are dropped together with their label."""
    title = _YEAR_RE.sub("", _clean(movie.get("title")))
    english = _YEAR_RE.sub("", _clean(movie.get("english_title")))
    if not english and str(movie.get("original_language") or "") == "en":
        english = _YEAR_RE.sub("", _clean(movie.get("original_title")))
    head = title or english
    if english and title and english.casefold() != title.casefold():
        head = f"{title} ({english})"
    parts = [head] if head else []
    genres = _as_list(movie.get("tmdb_genres")) or _as_list(movie.get("genres"))
    if genres:
        parts.append("Thể loại: " + ", ".join(genres))
    lang = _clean(movie.get("original_language")).lower()
    if lang:
        parts.append("Quốc gia/Ngôn ngữ: " + LANGUAGE_LABELS.get(lang, lang))
    overview = _clean(movie.get("overview"))
    if overview:
        parts.append("Nội dung: " + overview)
    body = ". ".join([p.rstrip(". ") for p in parts[:-1]] + parts[-1:])
    return f"{prefix}{body}".strip()


def load_movies(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return list(raw.get("movies") or []) if isinstance(raw, dict) else list(raw or [])


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0).astype(np.float32)


def encode_texts(texts: Sequence[str], model_name: str, batch_size: int = 32, device: str = "cpu") -> np.ndarray:
    """Encode with sentence-transformers (lazy import: only needed when building)."""
    try:
        __import__("pyarrow")
    except ImportError:
        pass
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - depends on the optional install
        raise SystemExit(
            "sentence-transformers is not installed. Run: pip install -r requirements-embed.txt"
        ) from exc
    model = SentenceTransformer(model_name, device=device)
    return model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def build(
    model_dir: Path = DEFAULT_MODEL_DIR,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
    device: str = "cpu",
    encoder: Optional[Encoder] = None,
    prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Embed every movie of ``model_dir/vn_movies.json`` and write the .npy + meta files."""
    model_dir = Path(model_dir)
    movies = load_movies(model_dir / "vn_movies.json")
    if not movies:
        raise ValueError(f"No movies in {model_dir / 'vn_movies.json'}")
    prefix = default_prefix(model_name) if prefix is None else prefix
    texts = [movie_text(m, prefix) for m in movies]
    movie_ids = [movie_id_of(m) for m in movies]
    if len(set(movie_ids)) != len(movie_ids):
        raise ValueError("Duplicate movie_id in vn_movies.json")

    start = time.perf_counter()
    raw = encoder(texts) if encoder is not None else encode_texts(texts, model_name, batch_size, device)
    emb = l2_normalize(raw)
    seconds = time.perf_counter() - start
    if emb.ndim != 2 or emb.shape[0] != len(movies):
        raise ValueError(f"Encoder returned shape {emb.shape}, expected ({len(movies)}, dim)")

    emb_path, meta_path = model_dir / EMBEDDINGS_FILE, model_dir / META_FILE
    np.save(emb_path, emb, allow_pickle=False)
    meta = {
        "model": model_name,
        "dim": int(emb.shape[1]),
        "dtype": "float32",
        "normalized": "l2",
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_movies": len(movies),
        "n_missing_overview": sum(1 for m in movies if not _clean(m.get("overview"))),
        "text_prefix": prefix,
        "text_template": TEXT_TEMPLATE,
        "text_samples": texts[:3],
        "encode_seconds": round(seconds, 2),
        "movie_ids": movie_ids,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return {"embeddings": emb, "meta": meta, "paths": (emb_path, meta_path), "seconds": seconds}


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"default {DEFAULT_MODEL}; fallback {FALLBACK_MODEL}")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if not os.environ.get("HF_HOME"):
        print("WARNING: HF_HOME is not set; the model goes to the default Hugging Face cache.", file=sys.stderr)
    out = build(args.model_dir, args.model, args.batch_size, args.device)
    emb_path, meta_path = out["paths"]
    print(
        f"{out['meta']['n_movies']} movies -> {out['embeddings'].shape} {out['embeddings'].dtype} in "
        f"{out['seconds']:.1f}s | {emb_path} {emb_path.stat().st_size / 1e6:.2f} MB | "
        f"{meta_path} {meta_path.stat().st_size / 1e3:.1f} KB"
    )


if __name__ == "__main__":
    main()
