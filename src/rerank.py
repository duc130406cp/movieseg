"""MMR (Maximal Marginal Relevance) re-ranking for top-k lists (NumPy only).

    i* = argmax_{i in C \\ S} [ lam * r~(i) - (1 - lam) * max_{j in S} Sim(i, j) ]

C = the top M = max(40, 3k) candidates by relevance (already filtered of watched / selected items),
r~ = min-max normalised relevance on C (1 - rank/M when every score is equal), S = items picked so
far (no penalty for the first pick). Ties keep the original order; lam = 1 returns the original top-k.

Similarity between two candidates:
  MovieLens: 0.65 * max(0, cos(q_i, q_j)) + 0.35 * cos_genre(i, j); q = MF item factors
             (cos_genre only when an item has no factor vector);
  TMDB:      0.75 * max(0, cos(e_i, e_j)) + 0.25 * cos_genre(i, j); e = mean-centred item
             embedding (see center_rows), or the TF-IDF text vector when no embedding exists
             (cos_genre only when neither exists);
  + SERIES_PENALTY when both titles share a series key (capped at 1.0).
"""
import re
import unicodedata
from typing import Callable, Collection, Dict, Hashable, List, Mapping, Optional, Sequence, Set, Union

import numpy as np

MIN_CANDIDATES = 40
SERIES_PENALTY = 0.25
SERIES_CAP_MAX_LAMBDA = 0.75
DEFAULT_MAX_PER_SERIES = 2
ML_WEIGHTS = (0.65, 0.35)       # (latent factors, genre)
TMDB_WEIGHTS = (0.75, 0.25)     # (embedding / TF-IDF, genre)

SimInput = Union[np.ndarray, Callable[[List[Hashable]], np.ndarray]]
SeriesKeyItem = Union[Optional[str], Sequence[Optional[str]]]

_YEAR_RE = re.compile(r"\s*\((?:19|20)\d{2}\)\s*$")
_ARTICLE_RE = re.compile(r",\s*(the|a|an|l'|le|la|les|il|el|der|die|das)$")
_ROMAN_RE = re.compile(r"^(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})$")      # i .. xxxix
_PART_WORDS = {"part", "chapter", "episode", "vol", "vol.", "volume", "phần", "tập"}
_SUBTITLE_CONN_RE = re.compile(r"\s+(?:và|and the)\s+")
_LEADING_ARTICLES = {"the", "a", "an"}


def _is_sequel_number(token: str) -> bool:
    return token.isdigit() or bool(_ROMAN_RE.match(token))


# ----------------------------------------------------------------------------- series
def _strip_title_prefix(title: str) -> str:
    s = unicodedata.normalize("NFC", str(title or "")).strip()
    s = _YEAR_RE.sub("", s).strip().lower()
    for sep in (":", " - "):
        pos = s.find(sep)
        if pos > 0:
            s = s[:pos]
    return _ARTICLE_RE.sub("", s.strip()).strip()


def _allow_connector_prefix(prefix: str, known_prefixes: Optional[Collection[str]]) -> bool:
    """Cut before 'và' / 'and the' only when prefix is a comma-free >=3-word phrase
    or is explicitly confirmed in ``known_prefixes``."""
    if not prefix or "," in prefix:
        return False
    if known_prefixes is not None and prefix in known_prefixes:
        return True
    return len(prefix.split()) >= 3


def series_key(title: str, known_prefixes: Optional[Collection[str]] = None) -> Optional[str]:
    """Series key of a title, or None when the key is too short to identify a series.

    Year in brackets removed, lower case, cut before ':' or ' - ', trailing ", The"-style article
    dropped, cut before 'và' / 'and the' only when the comma-free prefix has >= 3 words or is
    confirmed in ``known_prefixes`` (>= 2 distinct movies), and trailing sequel numbers / roman
    numerals / "part N" removed. A key counts only with >= 2 words or >= 8 characters.
    """
    s = _strip_title_prefix(title)
    conn_match = _SUBTITLE_CONN_RE.search(s)
    if conn_match:
        prefix = s[: conn_match.start()].strip()
        if _allow_connector_prefix(prefix, known_prefixes):
            s = prefix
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


def series_connector_prefixes(
    title_groups: Sequence[Union[str, Sequence[Optional[str]]]],
) -> Set[str]:
    """Return connector prefixes (before 'và' / 'and the') confirmed by >= 2 distinct movies.

    Each entry in ``title_groups`` is either one title string or a sequence of alternate titles
    for the same movie (e.g. title, original_title, english_title), so multiple fields of a
    single movie count once. A comma-free prefix ``p`` qualifies when either:
    - ``p`` is already the base ``series_key`` of >= 2 distinct movies (e.g. 'deadpool' from
      'Deadpool' + 'Deadpool 2'), or
    - ``p`` appears as the connector prefix of >= 2 distinct movies with >= 2 words, >= 10 chars,
      and is not a bare English-article + noun pair like 'the princess'.
    """
    base_counts: Dict[str, int] = {}
    conn_counts: Dict[str, int] = {}
    for group in title_groups:
        titles = (group,) if isinstance(group, str) else group
        movie_bases: Set[str] = set()
        movie_conns: Set[str] = set()
        for raw in titles:
            if not raw:
                continue
            bk = series_key(raw)
            if bk:
                movie_bases.add(bk)
            s = _strip_title_prefix(raw)
            m = _SUBTITLE_CONN_RE.search(s)
            if m:
                prefix = s[: m.start()].strip()
                if prefix and "," not in prefix:
                    movie_conns.add(prefix)
        for bk in movie_bases:
            base_counts[bk] = base_counts.get(bk, 0) + 1
        for cp in movie_conns:
            conn_counts[cp] = conn_counts.get(cp, 0) + 1

    confirmed: Set[str] = set()
    for p, cnt in base_counts.items():
        if cnt >= 2 and "," not in p:
            confirmed.add(p)
    for p, cnt in conn_counts.items():
        if cnt >= 2 and "," not in p:
            toks = p.split()
            if len(toks) >= 2 and len(p) >= 10 and not (len(toks) == 2 and toks[0] in _LEADING_ARTICLES):
                confirmed.add(p)
    return confirmed


def _iter_series_keys(item: SeriesKeyItem) -> List[str]:
    if item is None:
        return []
    if isinstance(item, str):
        return [item] if item else []
    return [k for k in item if isinstance(k, str) and k]


def series_matrix(keys: Sequence[SeriesKeyItem]) -> np.ndarray:
    """Boolean matrix: items share at least one non-empty series key (diagonal False).

    Each entry may be a single ``Optional[str]`` key or a sequence of keys (e.g. from both
    localised ``title`` and ``original_title``).
    """
    n = len(keys)
    same = np.zeros((n, n), dtype=bool)
    groups: Dict[str, List[int]] = {}
    for i, item in enumerate(keys):
        for key in _iter_series_keys(item):
            groups.setdefault(key, []).append(i)
    for idx in groups.values():
        if len(idx) > 1:
            same[np.ix_(idx, idx)] = True
    np.fill_diagonal(same, False)
    return same


def count_same_series(ids: Sequence[Hashable], titles: Mapping[Hashable, str]) -> int:
    """Number of items in ``ids`` that share a series key with at least one other item."""
    raw_titles = [titles.get(i, "") for i in ids]
    known = series_connector_prefixes(raw_titles)
    keys = [series_key(t, known_prefixes=known) for t in raw_titles]
    return int(series_matrix(keys).any(axis=1).sum())


# ----------------------------------------------------------------------------- similarity
def unit_rows(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def center_rows(x) -> np.ndarray:
    """e' = normalize(e - mu), mu = mean of the (L2-normalised) rows.

    Sentence embeddings such as E5 are anisotropic: every pair has cosine ~0.8, so raw cosines
    barely separate items. Removing the common mean direction spreads them around 0."""
    unit = unit_rows(x)
    if len(unit) == 0:
        return unit
    return unit_rows(unit - unit.mean(axis=0, keepdims=True))


def minmax01(values, constant: float = 0.5) -> np.ndarray:
    """Min-max scaling to [0, 1]; ``constant`` for every entry when all values are equal."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return v
    lo, hi = float(np.min(v)), float(np.max(v))
    if not np.isfinite(hi - lo) or hi - lo <= 1e-12:
        return np.full(v.shape, float(constant))
    return (v - lo) / (hi - lo)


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
    keys: Optional[Sequence[SeriesKeyItem]] = None,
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
    same_series: Optional[SimInput] = None,
    max_per_series: Optional[int] = None,
    initial_series_mask: Optional[Union[Sequence[bool], Callable[[List[Hashable]], Sequence[bool]]]] = None,
    initial_series_penalty: float = SERIES_PENALTY,
    seed_groups: Optional[Sequence[int]] = None,
    seed_coverage_bonus: float = 0.12,
) -> List[Hashable]:
    """MMR re-ranking of ``candidate_ids``.

    ``relevance``: one score per candidate (higher = better) or None for rank-based relevance.
    ``sim``: a square matrix aligned with ``candidate_ids`` or a function mapping the list of pool
    ids to their square similarity matrix. When ``same_series`` and ``max_per_series`` (>= 1) are
    provided with ``lam < 1``, candidates whose series already appears ``max_per_series`` times are
    deferred behind uncapped candidates (falling back if needed so up to k items are still returned).
    When ``initial_series_mask`` is provided, candidates matching any input favorite's series start
    with count 1 (so at most ``max_per_series - 1`` sequels appear) and initial penalty
    ``initial_series_penalty``.
    When ``seed_groups`` (>= 0 group index per candidate, -1 for none) is provided, the first item
    picked from each uncovered seed group receives ``(1 - lam) * seed_coverage_bonus`` when its
    normalized relevance ``r >= 0.25``.
    Returns at most k distinct ids; lam = 1 returns the top-k in the original order.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    if max_per_series is not None and int(max_per_series) < 1:
        raise ValueError(f"max_per_series must be >= 1, got {max_per_series}")
    ids = list(candidate_ids)
    n_all = len(ids)
    if relevance is None:
        rel_all = 1.0 - np.arange(n_all) / max(n_all, 1)
    else:
        rel_all = np.asarray(relevance, dtype=float)
        if len(rel_all) != n_all:
            raise ValueError("relevance and candidate_ids differ in length")
    seed_groups_arr: Optional[np.ndarray] = None
    if seed_groups is not None:
        seed_groups_arr = np.asarray(seed_groups, dtype=int)
        if len(seed_groups_arr) != n_all:
            raise ValueError("seed_groups and candidate_ids differ in length")
    order = np.argsort(-rel_all, kind="stable")              # ties keep the original order
    m = min(n_all, pool_size or candidate_pool_size(k))
    pool = order[:m]
    pool_ids = [ids[i] for i in pool]
    seed_pool = seed_groups_arr[pool] if seed_groups_arr is not None else None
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

    series_mat: Optional[np.ndarray] = None
    cap = int(max_per_series) if (max_per_series is not None and same_series is not None) else None
    if cap is not None:
        if callable(same_series):
            series_mat = np.asarray(same_series(pool_ids), dtype=bool)
        else:
            series_mat = np.asarray(same_series, dtype=bool)[np.ix_(pool, pool)]
        np.fill_diagonal(series_mat, False)

    selected: List[int] = []
    max_sim = np.zeros(m)
    same_selected = np.zeros(m, dtype=int)
    if initial_series_mask is not None:
        init_raw = (
            initial_series_mask(pool_ids)
            if callable(initial_series_mask)
            else np.asarray(initial_series_mask, dtype=bool)[pool]
        )
        init_mask = np.asarray(init_raw, dtype=bool)
        if init_mask.shape == (m,):
            same_selected = init_mask.astype(int)
            max_sim = np.where(init_mask, float(initial_series_penalty), 0.0)
    covered_seeds: Set[int] = set()
    available = np.ones(m, dtype=bool)
    for _ in range(k):
        score = lam * r - (1.0 - lam) * max_sim
        if seed_pool is not None and seed_coverage_bonus > 0.0:
            cov_step = (1.0 - lam) * float(seed_coverage_bonus)
            for idx in range(m):
                sg = int(seed_pool[idx])
                if sg >= 0 and sg not in covered_seeds and r[idx] >= 0.25:
                    score[idx] += cov_step
        if cap is not None:
            eligible = available & (same_selected < cap)
            mask = eligible if eligible.any() else available
        else:
            mask = available
        score[~mask] = -np.inf
        best = int(np.argmax(score))                       # first max -> original order on ties
        selected.append(best)
        available[best] = False
        if seed_pool is not None and int(seed_pool[best]) >= 0:
            covered_seeds.add(int(seed_pool[best]))
        max_sim = np.maximum(max_sim, matrix[best])
        if series_mat is not None:
            same_selected += series_mat[best].astype(int)
    return [pool_ids[i] for i in selected]
