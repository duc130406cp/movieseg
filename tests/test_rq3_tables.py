from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from src.rq3_tables import (
    activity_tertiles,
    align_to_reference,
    cluster_labels_by_seed,
    consensus_labels,
    group_diff_table,
    group_table,
)
from src.significance import holm_adjust


def test_activity_tertiles_cuts_and_coverage():
    rng = np.random.default_rng(3)
    counts = rng.integers(5, 300, size=301)
    train = pd.DataFrame({"user_id": np.repeat(np.arange(1, 302), counts), "movie_id": 1, "rating": 4.0})
    group, cuts = activity_tertiles(train)
    q1, q2 = np.quantile(counts, [1 / 3, 2 / 3])
    assert (cuts["q1"], cuts["q2"]) == pytest.approx((q1, q2))
    assert len(group) == 301 and group.index.is_unique and set(group.index) == set(range(1, 302))
    per_user = pd.Series(counts, index=np.arange(1, 302))
    assert (per_user[group[group == "low"].index] <= q1).all()
    mid = per_user[group[group == "mid"].index]
    assert ((mid > q1) & (mid <= q2)).all()
    assert (per_user[group[group == "high"].index] > q2).all()
    sizes = group.value_counts()
    assert sizes.sum() == 301 and sizes.min() >= 95  # near-equal thirds (few ties)


def test_hungarian_alignment_recovers_permuted_labels():
    reference = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    perm = np.array([2, 0, 3, 1])          # cluster j of the new run is reference cluster perm[j]
    centers = reference[perm] + 0.1
    mapping = align_to_reference(reference, centers)
    np.testing.assert_array_equal(mapping, perm)
    labels = np.array([0, 1, 2, 3, 3, 0])
    np.testing.assert_array_equal(mapping[labels], perm[labels])


def test_cluster_labels_aligned_across_seeds():
    rng = np.random.default_rng(0)
    centers = np.eye(5)
    X = np.vstack([c + rng.normal(0, 0.02, size=(40, 5)) for c in centers])
    profiles = pd.DataFrame(X, index=pd.Index(np.arange(200), name="user_id"))
    raw, aligned = cluster_labels_by_seed(profiles, seeds=[0, 1, 2], k=5)
    assert adjusted_rand_score(raw[0], raw[1]) == pytest.approx(1.0)
    for seed in (1, 2):
        np.testing.assert_array_equal(aligned[seed], aligned[0])
    np.testing.assert_array_equal(aligned[0], raw[0])
    np.testing.assert_array_equal(consensus_labels(aligned), aligned[0])


def test_consensus_labels_majority_and_tie():
    aligned = pd.DataFrame({0: [1, 2, 3], 1: [1, 4, 0], 2: [0, 4, 2]}, index=[10, 11, 12])
    assert consensus_labels(aligned).tolist() == [1, 4, 3]  # majority, majority, 3-way tie -> seed 0


def _per_user():
    # 2 seeds, 4 users; user 4 has no liked item (NaN ranking metrics) but has test ratings.
    rows = []
    for seed in (0, 1):
        for user, ndcg, sq, n in ((1, 0.2, 4.0, 4), (2, 0.4, 1.0, 1), (3, 0.9, 9.0, 9), (4, np.nan, 16.0, 4)):
            for model, shift in (("global_mf", 0.0), ("most_popular", 0.1)):
                value = np.nan if np.isnan(ndcg) else ndcg + shift + 0.01 * seed
                rows.append({"model": model, "seed": seed, "user_id": user, "P@10": value, "R@10": value,
                             "NDCG@10": value, "n_test_ratings": n, "sq_err_sum": sq + seed})
    return pd.DataFrame(rows)


def test_group_table_user_means_and_pooled_rmse():
    per_user = _per_user()
    groups = pd.DataFrame({0: {1: "a", 2: "a", 3: "b", 4: "b"}, 1: {1: "a", 2: "b", 3: "b", 4: "b"}})
    table = group_table(per_user, groups, ["global_mf", "most_popular"], "grp").set_index(["grp", "model"])
    # seed 0: a = {1, 2}, b = {3, 4 (NaN)};  seed 1: a = {1}, b = {2, 3, 4 (NaN)}
    a0, a1 = np.mean([0.2, 0.4]), 0.21
    b0, b1 = 0.9, np.mean([0.41, 0.91])
    row = table.loc[("a", "global_mf")]
    assert row["NDCG@10_mean"] == pytest.approx(np.mean([a0, a1]))
    assert row["NDCG@10_std"] == pytest.approx(np.std([a0, a1], ddof=1))
    assert row["n_users"] == pytest.approx(1.5)
    assert table.loc[("b", "global_mf"), "NDCG@10_mean"] == pytest.approx(np.mean([b0, b1]))
    assert table.loc[("b", "global_mf"), "n_users"] == pytest.approx(1.5)  # NaN user not counted
    # RMSE pooled over ratings of all group users (incl. user 4): seed 0 b = sqrt((9+16)/13)
    rmse_b = [np.sqrt((9 + 16) / 13), np.sqrt((2 + 10 + 17) / 14)]
    assert table.loc[("b", "global_mf"), "RMSE_mean"] == pytest.approx(np.mean(rmse_b))
    assert np.isnan(table.loc[("a", "most_popular"), "RMSE_mean"])
    # n_users-weighted mean of the group means = overall per-user mean within a seed
    one_seed = pd.DataFrame({0: groups[0]})
    t0 = group_table(per_user[per_user.seed == 0], one_seed, ["global_mf"], "grp")
    weighted = (t0["NDCG@10_mean"] * t0["n_users"]).sum() / t0["n_users"].sum()
    overall = per_user.query("seed == 0 and model == 'global_mf'")["NDCG@10"].mean()
    assert weighted == pytest.approx(overall)


def test_group_diff_table_holm_family_and_best_group():
    rng = np.random.default_rng(5)
    users = np.arange(1, 121)
    group = pd.Series(np.where(users <= 60, "low", "high"), index=users)
    rows = []
    for seed in (0, 1):
        ref = rng.uniform(0, 0.5, size=len(users))
        gain = np.where(users <= 60, 0.2, 0.01) + rng.normal(0, 0.01, size=len(users))
        for model, values in (("ref", ref), ("new", ref + gain)):
            for metric_user, v in zip(users, values):
                rows.append({"model": model, "seed": seed, "user_id": metric_user, "P@10": v, "NDCG@10": v})
    table = group_diff_table(pd.DataFrame(rows), group, [("H", "new", "ref")], "activity", n_bootstrap=200)
    assert len(table) == 4 and set(table["n_users"]) == {60}
    np.testing.assert_allclose(table["p_holm"], holm_adjust(table["p_value"]))
    assert table.loc[table.most_benefit_ndcg, "activity"].unique().tolist() == ["low"]
    assert (table["ci95_low"] <= table["mean_diff"]).all() and (table["mean_diff"] <= table["ci95_high"]).all()


def test_rq3_script_never_reads_test_split():
    source = (Path(__file__).resolve().parents[1] / "src" / "rq3_tables.py").read_text(encoding="utf-8")
    assert "test.parquet" not in source
