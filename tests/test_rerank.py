import numpy as np
import pytest

from src.rerank import (
    blend_similarity,
    candidate_pool_size,
    center_rows,
    minmax01,
    count_same_series,
    intra_list_diversity,
    mmr_rerank,
    normalize_relevance,
    series_connector_prefixes,
    series_key,
    series_matrix,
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


def test_series_key_vietnamese_and_english_connectors():
    # Standalone >=3-word comma-free prefixes split without needing catalog confirmation
    assert series_key("Sinh Vật Huyền Bí và Nơi Tìm Ra Chúng (2016)") == "sinh vật huyền bí"
    assert series_key("Winnie the Pooh and the Blustery Day (1968)") == "winnie the pooh"

    # Without catalog confirmation, a 2-word connector prefix is not split blindly
    hp_titles = [
        "Harry Potter và Hòn Đá Phù Thủy (2001)",
        "Harry Potter và Tù Nhân Azkaban (2022)",
        "Harry Potter và Bảo Bối Tử Thần: Phần 1 (2010)",
        "Harry Potter and the Philosopher's Stone (2001)",
    ]
    assert series_key(hp_titles[0]) == "harry potter và hòn đá phù thủy"

    # With >=2 distinct movies in catalog, confirmed 2-word prefixes split cleanly
    ij_titles = [
        "Indiana Jones and the Last Crusade (1989)",
        "Indiana Jones and the Temple of Doom (1984)",
    ]
    known = series_connector_prefixes(hp_titles + ij_titles)
    assert {"harry potter", "indiana jones"} <= known
    assert {series_key(t, known_prefixes=known) for t in hp_titles} == {"harry potter"}
    assert {series_key(t, known_prefixes=known) for t in ij_titles} == {"indiana jones"}
    assert count_same_series(range(len(hp_titles)), dict(enumerate(hp_titles))) == 4

    # Generic short 2-word Vietnamese noun ("người đẹp", len 9 < 10) must not collapse even with 3 titles
    nguoi_dep = [
        "Người Đẹp và Quái Vật (2017)",
        "Người Đẹp và Thủy Quái (2018)",
        "Người Đẹp Và Quái Lạ (2026)",
    ]
    assert "người đẹp" not in series_connector_prefixes(nguoi_dep)
    assert count_same_series([1, 2, 3], {1: nguoi_dep[0], 2: nguoi_dep[1], 3: nguoi_dep[2]}) == 0


def test_series_matrix_multi_key_matches_original_title():
    pairs = [
        (series_key("Kung Fu Gấu Trúc (2008)"), series_key("Kung Fu Panda (2008)")),
        (series_key("Kung Fu Gấu Trúc 2 (2011)"), series_key("Kung Fu Panda 2 (2011)")),
        (series_key("Kung Fu Panda 3 (2016)"), series_key("Kung Fu Panda 3 (2016)")),
        (series_key("Kẻ Trộm Mặt Trăng (2010)"), series_key("Despicable Me (2010)")),
        (series_key("Kẻ Cắp Mặt Trăng 3 (2017)"), series_key("Despicable Me 3 (2017)")),
        (series_key("Heat (1995)"), series_key("Heat (1995)")),
    ]
    mat = series_matrix(pairs)
    assert mat[0, 2] and mat[1, 2] and mat[0, 1]            # all Kung Fu Panda films linked
    assert mat[3, 4] and not mat[0, 3]                      # Despicable Me linked, separate from KFP
    assert not mat[5].any()                                 # short title stays unlinked
    assert not np.diag(mat).any()


def test_mmr_soft_series_cap_enforces_limit_and_falls_back():
    # 5 same-series items with huge relevance gap over 10 unrelated items
    ids = [f"sw_{i}" for i in range(5)] + [f"other_{i}" for i in range(10)]
    rel = np.array([10.0, 9.9, 9.8, 9.7, 9.6] + list(np.linspace(1.0, 0.1, 10)))
    keys = ["star wars"] * 5 + [None] * 10
    same = series_matrix(keys)
    sim = np.eye(len(ids)) + 0.8 * same
    sim = np.clip(sim, 0.0, 1.0)

    # At lam = 1.0 cap is inactive (original top-10 preserved)
    out_one = mmr_rerank(ids, rel, sim, 10, 1.0, same_series=same, max_per_series=2)
    assert sum(x.startswith("sw_") for x in out_one) == 5

    # At lam = 0.75 and 0.55 soft cap limits same-series to 2 while keeping #1; at lam = 0.0 pure diversity picks 1
    for lam in (0.75, 0.55, 0.0):
        out = mmr_rerank(ids, rel, sim, 10, lam, same_series=same, max_per_series=2)
        assert len(out) == 10 and len(set(out)) == 10
        assert out[0] == "sw_0"
        assert sum(x.startswith("sw_") for x in out) <= 2
        if lam >= 0.55:
            assert sum(x.startswith("sw_") for x in out) == 2

    # Tiny catalog fallback: 5 same-series + 1 other, k=5 -> still returns 5 unique items
    out_small = mmr_rerank(ids[:6], rel[:6], sim[:6, :6], 5, 0.55, same_series=same[:6, :6], max_per_series=2)
    assert len(out_small) == 5 and len(set(out_small)) == 5 and "other_0" in out_small

    with pytest.raises(ValueError):
        mmr_rerank(ids, rel, sim, 5, 0.55, same_series=same, max_per_series=0)


def test_center_rows_on_l2_normalised_anisotropic_vectors():
    rng = np.random.default_rng(3)
    common = rng.normal(size=32)
    raw = common * 4.0 + rng.normal(size=(200, 32))                    # one dominant shared direction
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    iu = np.triu_indices(len(unit), k=1)
    assert np.mean((unit @ unit.T)[iu]) > 0.8                          # compressed raw cosines

    centred = center_rows(unit)
    np.testing.assert_allclose(np.linalg.norm(centred, axis=1), 1.0, atol=1e-9)
    cos = (centred @ centred.T)[iu]
    assert abs(np.mean(cos)) < 0.05 and np.quantile(cos, 0.9) - np.quantile(cos, 0.1) > 0.2
    np.testing.assert_allclose(center_rows(raw), centred, atol=1e-9)    # input already normalised or not
    np.testing.assert_allclose(center_rows(unit[:1]), np.zeros((1, 32)))  # single row -> zero, no NaN
    assert center_rows(np.zeros((0, 4))).shape == (0, 4)


def test_minmax01_constant_and_regular():
    np.testing.assert_allclose(minmax01([0.2, 0.6, 0.4]), [0.0, 1.0, 0.5])
    with np.errstate(all="raise"):
        np.testing.assert_allclose(minmax01([0.7, 0.7, 0.7]), [0.5, 0.5, 0.5])
        np.testing.assert_allclose(minmax01([3.0]), [0.5])
    assert minmax01([]).size == 0


def test_mmr_initial_series_mask_limits_favorite_sequels_to_one():
    ids = [f"fav_{i}" for i in range(4)] + [f"other_{i}" for i in range(10)]
    rel = np.array([10.0, 9.9, 9.8, 9.7] + list(np.linspace(9.5, 8.0, 10)))
    keys = ["the conjuring"] * 4 + [None] * 10
    same = series_matrix(keys)
    sim = np.clip(np.eye(len(ids)) + 0.7 * same, 0.0, 1.0)
    init_mask = [k == "the conjuring" for k in keys]

    out = mmr_rerank(
        ids,
        rel,
        sim,
        10,
        0.75,
        same_series=same,
        max_per_series=2,
        initial_series_mask=init_mask,
    )
    assert len(out) == 10
    # Because favorite series starts with count=1 under max_per_series=2, at most 1 sequel enters top-10
    assert sum(x.startswith("fav_") for x in out) <= 1


def test_mmr_seed_coverage_bonus_diversifies_multi_taste():
    # Pool where group 0 fills top ranks and group 1 has good relevance (r >= 0.25) just below top-5
    ids = [f"g0_{i}" for i in range(10)] + [f"g1_{i}" for i in range(4)]
    rel = np.array([1.0 - 0.02 * i for i in range(10)] + [0.80, 0.78, 0.76, 0.68])
    sim = np.eye(len(ids))
    # Intra-group similarity among group 0 items
    sim[:10, :10] += 0.50
    np.fill_diagonal(sim, 1.0)
    seed_groups = [0] * 10 + [1] * 4

    out_no_cov = mmr_rerank(ids, rel, sim, k=5, lam=0.75, pool_size=len(ids))
    out_with_cov = mmr_rerank(
        ids, rel, sim, k=5, lam=0.75, pool_size=len(ids), seed_groups=seed_groups, seed_coverage_bonus=0.80
    )
    assert not any(x.startswith("g1_") for x in out_no_cov)
    assert any(x.startswith("g1_") for x in out_with_cov)


def test_series_key_avoids_overbroad_generic_and_comma_prefixes():
    # "The Princess and the Frog" must not collapse to "the princess" even alongside another movie
    assert series_key("The Princess and the Frog (2009)") == "the princess and the frog"
    assert series_key("The Princess and the Frog (2009)") != series_key("The Princess (2022)")
    princess_catalog = [
        "The Princess and the Frog (2009)",
        "The Princess (2022)",
        "The Princess and the Pea (2002)",
    ]
    known_princess = series_connector_prefixes(princess_catalog)
    assert "the princess" not in known_princess
    assert not series_matrix([series_key(t, known_prefixes=known_princess) for t in princess_catalog]).any()
    assert count_same_series(range(len(princess_catalog)), dict(enumerate(princess_catalog))) == 0

    # Short 2-word Vietnamese prefix "thiếu niên" (len 10) must not split when seen only once
    thieu_nien_catalog = [
        "Thiếu Niên và Chim Diệc (2023)",
        "Thiếu Niên (2020)",
        "Thiếu Niên Bạch Mã Túy Xuân Phong",
    ]
    known_tn = series_connector_prefixes(thieu_nien_catalog)
    assert "thiếu niên" not in known_tn
    assert series_key(thieu_nien_catalog[0], known_prefixes=known_tn) == "thiếu niên và chim diệc"
    assert count_same_series(range(len(thieu_nien_catalog)), dict(enumerate(thieu_nien_catalog))) == 0

    # Comma enumerations (3+ words before "and the" / "và") must never be truncated
    assert series_key("Good, The Bad and The Ugly, The (1966)") == "good, the bad and the ugly"
    assert series_key("The Good, the Bad and the Ugly (1966)") == "the good, the bad and the ugly"
    assert series_key("Mục Sư, Thầy Đồng Và Con Quỷ Âm Trì (2025)") == "mục sư, thầy đồng và con quỷ âm trì"
    western_catalog = [
        "Good, The Bad and The Ugly, The (1966)",
        "Good (2008)",
        "The Bad (2015)",
    ]
    assert count_same_series(range(len(western_catalog)), dict(enumerate(western_catalog))) == 0


def test_series_connector_prefixes_requires_two_distinct_movies():
    # Base series key confirmed by >=2 distinct movies enables connector cut for related title
    deadpool = ["Deadpool (2016)", "Deadpool 2 (2018)", "Deadpool và Wolverine (2024)"]
    known_dp = series_connector_prefixes(deadpool)
    assert "deadpool" in known_dp
    assert {series_key(t, known_prefixes=known_dp) for t in deadpool} == {"deadpool"}
    assert count_same_series([1, 2, 3], {1: deadpool[0], 2: deadpool[1], 3: deadpool[2]}) == 3

    # Multiple title fields belonging to ONE movie must only count once
    single_princess = [("Công Chúa và Chàng Ếch (2010)", "The Princess and the Frog", "The Princess and the Frog")]
    single_hp = [("Harry Potter và Hòn Đá Phù Thủy (2001)", "Harry Potter and the Philosopher's Stone", "Harry Potter and the Philosopher's Stone")]
    assert "the princess" not in series_connector_prefixes(single_princess)
    assert "harry potter" not in series_connector_prefixes(single_hp)
