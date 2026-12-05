import numpy as np
import pytest

from src.rerank import (
    blend_similarity,
    candidate_pool_size,
    count_same_series,
    intra_list_diversity,
    mmr_rerank,
    normalize_relevance,
    series_key,
)

STAR_WARS = {
    1: "Star Wars (1977)",
    2: "Star Wars: Episode V - The Empire Strikes Back (1980)",
    3: "Star Wars: Episode VI - Return of the Jedi (1983)",
    4: "Star Wars: Episode I - The Phantom Menace (1999)",
}


def _catalog(n_other=46, seed=0):
    """4 Star Wars films on top (same genres, near-identical factors) + varied other films."""
    rng = np.random.default_rng(seed)
    titles = dict(STAR_WARS)
    titles.update({100 + i: f"Distinct Story {i}a ({1980 + i % 20})" for i in range(n_other)})
    ids = list(titles)
    n_genres = 6
    genres = np.zeros((len(ids), n_genres))
    genres[:4, [0, 1, 2]] = 1.0                                   # Action|Adventure|Sci-Fi
    for row in range(4, len(ids)):
        genres[row, rng.choice(n_genres, size=2, replace=False)] = 1.0
    factors = rng.normal(size=(len(ids), 8))
    factors[:4] = factors[0] + rng.normal(0, 0.05, size=(4, 8))
    relevance = np.r_[[5.0, 4.95, 4.9, 4.85], np.linspace(4.8, 3.0, n_other)]
    keys = [series_key(titles[i]) for i in ids]
    sim = blend_similarity(factors, None, genres, (0.65, 0.35), keys)
    return ids, titles, relevance, sim


def test_series_key_examples():
    assert series_key(STAR_WARS[2]) == "star wars"
    assert series_key(STAR_WARS[1]) == series_key(STAR_WARS[4]) == "star wars"
    assert series_key("Toy Story 2 (1999)") == series_key("Toy Story (1995)") == "toy story"
    assert series_key("Thám Tử Lừng Danh Conan: Dư Ảnh Của Độc Nhãn") == "thám tử lừng danh conan"
    assert series_key("Thám Tử Lừng Danh Conan: Ngôi Sao 5 Cánh 1 Triệu Đô") == "thám tử lừng danh conan"
    assert series_key("Godfather: Part II, The (1974)") == series_key("Godfather, The (1972)") == "godfather"
    assert series_key("Back to the Future Part III (1990)") == "back to the future"


def test_short_titles_are_not_series():
    for title in ("Heat (1995)", "Alien (1979)", "Rocky III (1982)", "Se7en (1995)", "Up", "2001: A Space Odyssey (1968)"):
        assert series_key(title) is None, title
    # "Heat" twice is not counted as a series
    assert count_same_series([1, 2], {1: "Heat (1995)", 2: "Heat (2020)"}) == 0
    assert count_same_series([1, 2, 3], {1: "Toy Story (1995)", 2: "Toy Story 2 (1999)", 3: "Heat (1995)"}) == 2


def test_lambda_one_returns_original_top_k():
    ids, _, relevance, sim = _catalog()
    for k in (1, 5, 10, 30):
        assert mmr_rerank(ids, relevance, sim, k, 1.0) == ids[:k]
    shuffled = np.random.default_rng(1).permutation(len(ids))
    ids_s = [ids[i] for i in shuffled]
    out = mmr_rerank(ids_s, relevance[shuffled], sim[np.ix_(shuffled, shuffled)], 10, 1.0)
    assert out == ids[:10]


def test_small_lambda_reduces_same_series():
    ids, titles, relevance, sim = _catalog()
    base = mmr_rerank(ids, relevance, sim, 10, 1.0)
    diverse = mmr_rerank(ids, relevance, sim, 10, 0.5)
    assert count_same_series(base, titles) == 4
    assert count_same_series(diverse, titles) < 4
    assert diverse[0] == ids[0]                                   # first pick = most relevant
    index = {mid: i for i, mid in enumerate(ids)}
    sub = lambda chosen: sim[np.ix_([index[m] for m in chosen], [index[m] for m in chosen])]
    assert intra_list_diversity(diverse, sub(diverse)) > intra_list_diversity(base, sub(base))


@pytest.mark.parametrize("lam", [0.0, 0.3, 0.55, 0.75, 0.99, 1.0])
@pytest.mark.parametrize("k", [1, 10, 25])
def test_exactly_k_unique_ids(lam, k):
    ids, _, relevance, sim = _catalog()
    out = mmr_rerank(ids, relevance, sim, k, lam)
    assert len(out) == k and len(set(out)) == k and set(out) <= set(ids)
    # only the top M = max(40, 3k) candidates are eligible
    eligible = set(ids[: candidate_pool_size(k)])
    assert set(out) <= eligible


def test_callable_similarity_matches_matrix():
    ids, _, relevance, sim = _catalog()
    index = {mid: i for i, mid in enumerate(ids)}
    fn = lambda pool: sim[np.ix_([index[m] for m in pool], [index[m] for m in pool])]
    assert mmr_rerank(ids, relevance, fn, 10, 0.6) == mmr_rerank(ids, relevance, sim, 10, 0.6)


def test_constant_relevance_no_division_by_zero():
    ids, _, _, sim = _catalog()
    flat = np.full(len(ids), 3.0)
    with np.errstate(all="raise"):
        out = mmr_rerank(ids, flat, sim, 10, 0.7)
        assert mmr_rerank(ids, flat, sim, 10, 1.0) == ids[:10]
        r = normalize_relevance(flat[:40])
    assert len(out) == 10 and len(set(out)) == 10
    np.testing.assert_allclose(r, 1.0 - np.arange(40) / 40)
    assert mmr_rerank(ids, None, sim, 10, 1.0) == ids[:10]


def test_ties_keep_original_order_and_small_inputs():
    sim = np.eye(3)
    assert mmr_rerank(["a", "b", "c"], [1.0, 1.0, 1.0], sim, 3, 0.5) == ["a", "b", "c"]
    assert mmr_rerank(["a", "b"], [2.0, 1.0], np.eye(2), 5, 0.5) == ["a", "b"]
    assert mmr_rerank([], [], np.zeros((0, 0)), 5, 0.5) == []
    with pytest.raises(ValueError):
        mmr_rerank(["a"], [1.0], np.eye(1), 1, 1.5)


def test_blend_similarity_rules():
    genres = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    content = np.array([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]])
    sim = blend_similarity(content, np.array([True, True, False]), genres, (0.65, 0.35))
    assert sim[0, 1] == pytest.approx(0.35)            # negative content cosine clipped to 0
    assert sim[0, 2] == pytest.approx(0.0)             # item 2 has no content -> genre only
    keys = ["star wars", "star wars", None]
    sim_s = blend_similarity(content, None, genres, (0.65, 0.35), keys)
    assert sim_s[0, 1] == pytest.approx(0.60)          # 0.35 + 0.25 series penalty
    sim_cap = blend_similarity(np.ones((2, 2)), None, np.ones((2, 2)), (0.65, 0.35), ["toy story"] * 2)
    assert sim_cap[0, 1] == pytest.approx(1.0)         # capped at 1
    assert np.allclose(np.diag(sim_s), 1.0)
    assert intra_list_diversity([0, 1], sim_s[:2, :2]) == pytest.approx(0.40)
    assert intra_list_diversity([0], sim_s[:1, :1]) == 0.0
