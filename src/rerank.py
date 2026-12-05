"""MMR (Maximal Marginal Relevance) re-ranking for top-k lists (NumPy only).

    i* = argmax_{i in C \\ S} [ lam * r~(i) - (1 - lam) * max_{j in S} Sim(i, j) ]

C = the top M = max(40, 3k) candidates by relevance (already filtered of watched / selected items),
r~ = min-max normalised relevance on C (1 - rank/M when every score is equal), S = items picked so
far (no penalty for the first pick). Ties keep the original order; lam = 1 returns the original top-k.

Similarity between two candidates:
  MovieLens: 0.65 * max(0, cos(q_i, q_j)) + 0.35 * cos_genre(i, j); q = MF item factors
             (cos_genre only when an item has no factor vector);
  TMDB:      0.75 * max(0, cos(e_i, e_j)) + 0.25 * cos_genre(i, j); e = item embedding, or the
             TF-IDF text vector when no embedding exists (cos_genre only when neither exists);
  + SERIES_PENALTY when both titles share a series key (capped at 1.0).
"""
import re
import unicodedata
from typing import Callable, Dict, Hashable, List, Mapping, Optional, Sequence, Union

import numpy as np

MIN_CANDIDATES = 40
SERIES_PENALTY = 0.25
ML_WEIGHTS = (0.65, 0.35)       # (latent factors, genre)
TMDB_WEIGHTS = (0.75, 0.25)     # (embedding / TF-IDF, genre)

SimInput = Union[np.ndarray, Callable[[List[Hashable]], np.ndarray]]

_YEAR_RE = re.compile(r"\s*\((?:19|20)\d{2}\)\s*$")
_ARTICLE_RE = re.compile(r",\s*(the|a|an|l'|le|la|les|il|el|der|die|das)$")
_ROMAN_RE = re.compile(r"^(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})$")      # i .. xxxix
_PART_WORDS = {"part", "chapter", "episode", "vol", "vol.", "volume", "phần", "tập"}


def _is_sequel_number(token: str) -> bool:
    return token.isdigit() or bool(_ROMAN_RE.match(token))


# ----------------------------------------------------------------------------- series
def series_key(title: str) -> Optional[str]:
    """Series key of a title, or None when the key is too short to identify a series.

    Year in brackets removed, lower case, cut before ':' or ' - ', trailing ", The"-style article
    dropped, trailing sequel numbers / roman numerals / "part N" removed. A key counts only with
    >= 2 words or >= 8 characters ("Heat (1995)" is not a series; "Toy Story 2" -> "toy story").
    """
    s = unicodedata.normalize("NFC", str(title or "")).strip()
    s = _YEAR_RE.sub("", s).strip().lower()
    for sep in (":", " - "):
        pos = s.find(sep)
        if pos > 0:
            s = s[:pos]
    s = _ARTICLE_RE.sub("", s.strip()).strip()
    tokens = re.sub(r"[\s\-–—,.]+$", "", s).split()
    while len(tokens) > 1 and _is_sequel_number(tokens[-1]):
        tokens.pop()
        if len(tokens) > 1 and tokens[-1] in _PART_WORDS:
            tokens.pop()
    s = re.sub(r"[\s\-–—,.]+$", "", " ".join(tokens)).strip()
    if not s or s.isdigit() or _ROMAN_RE.match(s):
        return None
    if len(s.split()) >= 2 or len(s) >= 8:
        return s
    return None


def series_matrix(keys: Sequence[Optional[str]]) -> np.ndarray:
    """Boolean matrix: same non-empty series key (diagonal False)."""
    n = len(keys)
    same = np.zeros((n, n), dtype=bool)
    groups: Dict[str, List[int]] = {}
    for i, key in enumerate(keys):
        if key:
            groups.setdefault(key, []).append(i)
    for idx in groups.values():
        if len(idx) > 1:
            same[np.ix_(idx, idx)] = True
    np.fill_diagonal(same, False)
    return same


def count_same_series(ids: Sequence[Hashable], titles: Mapping[Hashable, str]) -> int:
    """Number of items in ``ids`` that share a series key with at least one other item."""
    keys = [series_key(titles.get(i, "")) for i in ids]
    return int(series_matrix(keys).any(axis=1).sum())


# ----------------------------------------------------------------------------- similarity
def unit_rows(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def _cosine_rows(x) -> np.ndarray:
    """Pairwise cosine of the rows of a dense array or a scipy sparse matrix."""
    if hasattr(x, "toarray"):           # scipy sparse (e.g. TF-IDF)
        x = x.toarray()
    unit = unit_rows(x)
    return unit @ unit.T


def blend_similarity(
    content: Optional[np.ndarray],
    has_content: Optional[np.ndarray],
    genres: np.ndarray,
    weights: Sequence[float],
    keys: Optional[Sequence[Optional[str]]] = None,
    series_penalty: float = SERIES_PENALTY,
) -> np.ndarray:
    """w_c * max(0, cos(content)) + w_g * cos(genre) for pairs where both items have content,
    cos(genre) otherwise; + series_penalty for the same series key; clipped to [0, 1]."""
    genre_sim = np.clip(_cosine_rows(genres), 0.0, 1.0)
    sim = genre_sim.copy()
    if content is not None:
        content_sim = np.maximum(0.0, _cosine_rows(content))
        mask = np.ones(len(genre_sim), dtype=bool) if has_content is None else np.asarray(has_content, dtype=bool)
        both = mask[:, None] & mask[None, :]
        sim = np.where(both, weights[0] * content_sim + weights[1] * genre_sim, genre_sim)
    if keys is not None:
        sim = sim + series_penalty * series_matrix(keys)
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def intra_list_diversity(ids: Sequence[Hashable], sim: SimInput) -> float:
    """Mean (1 - Sim) over all pairs of ``ids`` (0 for fewer than two items)."""
    ids = list(ids)
    if len(ids) < 2:
        return 0.0
    matrix = sim(ids) if callable(sim) else np.asarray(sim, dtype=float)
    iu = np.triu_indices(len(ids), k=1)
    return float(np.mean(1.0 - matrix[iu]))


# ----------------------------------------------------------------------------- MMR
def candidate_pool_size(k: int, min_candidates: int = MIN_CANDIDATES) -> int:
    return max(int(min_candidates), 3 * int(k))


def normalize_relevance(relevance: np.ndarray) -> np.ndarray:
    """Min-max to [0, 1]; constant scores -> 1 - rank / M (keeps the given order)."""
    r = np.asarray(relevance, dtype=float)
    span = float(r.max() - r.min()) if len(r) else 0.0
    if not np.isfinite(span) or span <= 0.0:
        return 1.0 - np.arange(len(r)) / max(len(r), 1)
    return (r - r.min()) / span


def mmr_rerank(
    candidate_ids: Sequence[Hashable],
    relevance: Optional[Sequence[float]],
    sim: SimInput,
    k: int,
    lam: float,
    pool_size: Optional[int] = None,
) -> List[Hashable]:
    """MMR re-ranking of ``candidate_ids``.

    ``relevance``: one score per candidate (higher = better) or None for rank-based relevance.
    ``sim``: a square matrix aligned with ``candidate_ids`` or a function mapping the list of pool
    ids to their square similarity matrix. Returns at most k distinct ids; lam = 1 returns the top-k
    in the original order.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    ids = list(candidate_ids)
    n_all = len(ids)
    if relevance is None:
        rel_all = 1.0 - np.arange(n_all) / max(n_all, 1)
    else:
        rel_all = np.asarray(relevance, dtype=float)
        if len(rel_all) != n_all:
            raise ValueError("relevance and candidate_ids differ in length")
    order = np.argsort(-rel_all, kind="stable")              # ties keep the original order
    m = min(n_all, pool_size or candidate_pool_size(k))
    pool = order[:m]
    pool_ids = [ids[i] for i in pool]
    k = min(int(k), m)
    if k <= 0:
        return []
    if lam >= 1.0:
        return pool_ids[:k]

    r = normalize_relevance(rel_all[pool]) if relevance is not None else 1.0 - np.arange(m) / m
    if callable(sim):
        matrix = np.asarray(sim(pool_ids), dtype=float)
    else:
        matrix = np.asarray(sim, dtype=float)[np.ix_(pool, pool)]

    selected: List[int] = []
    max_sim = np.zeros(m)
    available = np.ones(m, dtype=bool)
    for _ in range(k):
        score = lam * r - (1.0 - lam) * max_sim
        score[~available] = -np.inf
        best = int(np.argmax(score))                       # first max -> original order on ties
        selected.append(best)
        available[best] = False
        max_sim = np.maximum(max_sim, matrix[best])
    return [pool_ids[i] for i in selected]
