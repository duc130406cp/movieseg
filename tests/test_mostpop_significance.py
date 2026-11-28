import json
import math

import numpy as np
import pandas as pd
import pytest

from src.recsys import (
    BaselineModel,
    MostPopModel,
    compute_catalog_coverage,
    compute_mae,
    compute_precision_recall_ndcg_at_k,
    compute_rmse,
    evaluate,
)
from src.significance import build_significance, holm_adjust, paired_comparison, write_significance
from src.train import DEFAULT_MF_PARAMS, load_mf_config


def _legacy_evaluate(model, train, test, k=10, users=None, *, popularity_train=None, movie_genres=None):
    """Verbatim copy of evaluate() before return_per_user was added (reference)."""
    eligible_users = None if users is None else set(users)
    rating_rows = test if eligible_users is None else test[test["user_id"].isin(eligible_users)]
    predictions = model.predict(rating_rows)
    actual = rating_rows["rating"].to_numpy(dtype=float)
    rmse = compute_rmse(actual, predictions) if len(actual) else 0.0
    mae = compute_mae(actual, predictions) if len(actual) else 0.0
    positives = test[test["rating"] >= 4.0]
    if eligible_users is not None:
        positives = positives[positives["user_id"].isin(eligible_users)]
    truth = {int(u): set(g["movie_id"].astype(int)) for u, g in positives.groupby("user_id")}
    exclusions = {int(u): set(g["movie_id"].astype(int)) for u, g in train.groupby("user_id")}
    recommendations = {u: model.recommend(u, k=k, exclude_items=exclusions.get(u, set())) for u in truth}
    ranking = compute_precision_recall_ndcg_at_k(recommendations, truth, k=k)
    catalog = set(train["movie_id"].astype(int)) | set(test["movie_id"].astype(int))
    coverage = compute_catalog_coverage(recommendations, catalog, k=k)
    distances = []
    for items in recommendations.values():
        genre_sets = [movie_genres.get(int(item), set()) for item in items[:k]] if movie_genres else []
        for left in range(len(genre_sets)):
            for right in range(left + 1, len(genre_sets)):
                union = genre_sets[left] | genre_sets[right]
                distances.append(1.0 - len(genre_sets[left] & genre_sets[right]) / len(union) if union else 0.0)
    diversity = float(np.mean(distances)) if distances else 0.0
    popularity_data = train if popularity_train is None else popularity_train
    n_users = popularity_data["user_id"].nunique()
    item_counts = popularity_data.groupby("movie_id")["user_id"].nunique()
    novelty_scores = [
        -np.log2(item_counts.get(item, 0) / n_users)
        for items in recommendations.values()
        for item in items[:k]
        if n_users and item_counts.get(item, 0) > 0
    ]
    novelty = float(np.mean(novelty_scores)) if novelty_scores else 0.0
    return {
        "RMSE": rmse, "MAE": mae, f"P@{k}": ranking[f"precision@{k}"], f"R@{k}": ranking[f"recall@{k}"],
        f"NDCG@{k}": ranking[f"ndcg@{k}"], "coverage": coverage, "diversity": diversity, "novelty": novelty,
    }


@pytest.fixture
def split():
    rng = np.random.default_rng(3)
    rows = [(u, m, float(rng.integers(1, 6))) for u in range(1, 61) for m in rng.choice(np.arange(1, 41), 15, replace=False)]
    df = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"]).sample(frac=1.0, random_state=0)
    train, test = df.iloc[: int(len(df) * 0.75)], df.iloc[int(len(df) * 0.75):]
    genres = {m: {"A", "B", "C"[: m % 2]} - {""} | ({"D"} if m % 3 == 0 else set()) for m in range(1, 41)}
    return train.reset_index(drop=True), test.reset_index(drop=True), genres


def test_mostpop_ranking_ties_and_exclusion():
    train = pd.DataFrame(
        {
            "user_id": [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 4],
            "movie_id": [20, 20, 20, 10, 10, 10, 30, 30, 30, 30, 30, 40],
            "rating": [5, 4, 4, 4, 5, 4, 1, 2, 3, 2, 1, 4],
        }
    )
    model = MostPopModel().fit(train)
    # 10 and 20 both have 3 likes -> tie broken by movie_id; 40 has 1 like; 30 has 0 likes (5 low ratings).
    assert model.ranked_items == [10, 20, 40, 30]
    assert model.popularity == {10: 3, 20: 3, 30: 0, 40: 1}
    assert model.recommend(1, k=2) == [10, 20]
    assert model.recommend(1, k=2, exclude_items={10}) == [20, 40]
    assert model.recommend(99, k=10, exclude_items={10, 20, 30, 40}) == []
    assert model.predict_one(1, 30) == pytest.approx(1.8)
    assert model.predict_one(1, 999) == pytest.approx(train["rating"].mean())


@pytest.mark.parametrize("model_cls", [MostPopModel, BaselineModel])
def test_default_evaluate_unchanged(split, model_cls):
    train, test, genres = split
    model = model_cls().fit(train)
    kwargs = dict(k=10, popularity_train=train, movie_genres=genres)
    new = evaluate(model, train, test, **kwargs)
    assert isinstance(new, dict)
    assert new == _legacy_evaluate(model, train, test, **kwargs)
    with_users = evaluate(model, train, test, k=5, users=range(1, 30))
    assert with_users == _legacy_evaluate(model, train, test, k=5, users=range(1, 30))
    metrics, _ = evaluate(model, train, test, return_per_user=True, **kwargs)
    assert metrics == new


@pytest.mark.parametrize("model_cls", [MostPopModel, BaselineModel])
def test_per_user_means_match_aggregate(split, model_cls):
    train, test, genres = split
    model = model_cls().fit(train)
    metrics, per_user = evaluate(model, train, test, k=10, popularity_train=train, movie_genres=genres, return_per_user=True)
    expected_cols = ["user_id", "P@10", "R@10", "NDCG@10", "diversity", "novelty", "n_test_ratings", "sq_err_sum", "abs_err_sum"]
    assert list(per_user.columns[: len(expected_cols)]) == expected_cols
    assert per_user["user_id"].is_unique
    for key in ("P@10", "R@10", "NDCG@10"):
        assert per_user[key].mean() == pytest.approx(metrics[key], abs=1e-12)
    n_ranked = per_user["P@10"].notna().sum()
    assert n_ranked == test.loc[test["rating"] >= 4, "user_id"].nunique()
    assert per_user["n_test_ratings"].sum() == len(test)
    assert math.sqrt(per_user["sq_err_sum"].sum() / per_user["n_test_ratings"].sum()) == pytest.approx(metrics["RMSE"])
    assert per_user["abs_err_sum"].sum() / per_user["n_test_ratings"].sum() == pytest.approx(metrics["MAE"])


def _fake_per_user(n_users=300, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 0.3, n_users)
    frames = []
    for s in (0, 1, 2):
        noise = rng.normal(0, 0.01, n_users)
        for name, values in (
            ("most_popular", base),
            ("global_mf", base + 0.002 * rng.standard_normal(n_users)),
            ("strong", base + 0.08 + noise),
            ("clone", base),
        ):
            frames.append(pd.DataFrame({"model": name, "seed": s, "user_id": np.arange(n_users),
                                        "P@10": values, "R@10": values / 2, "NDCG@10": values * 1.1}))
    return pd.concat(frames, ignore_index=True)


def test_significance_detects_clear_winner_and_identical_models(tmp_path):
    per_user = _fake_per_user()
    result = write_significance(per_user, tmp_path / "significance.json")
    saved = json.loads((tmp_path / "significance.json").read_text(encoding="utf-8"))
    assert saved["meta"]["test"].startswith("Wilcoxon")
    vs_pop = {(r["model"], r["metric"]): r for r in result["comparisons"]["vs_most_popular"]}
    strong = vs_pop[("strong", "NDCG@10")]
    assert strong["n_users"] == 300
    assert strong["p_value"] < 1e-10 and strong["p_holm"] < 1e-10 and strong["significant_holm"]
    assert strong["frac_better"] > 0.95 and strong["rank_biserial"] > 0.9
    low, high = strong["ci95_mean_diff"]
    assert low < strong["mean_diff"] < high and low > 0
    clone = vs_pop[("clone", "P@10")]
    assert clone["p_value"] == 1.0 and clone["wilcoxon_statistic"] is None
    assert clone["frac_tied"] == 1.0 and clone["rank_biserial"] == 0.0 and clone["mean_diff"] == 0.0
    assert not clone["significant_holm"]
    assert {r["model"] for r in result["comparisons"]["vs_global_mf"]} == {"most_popular", "strong", "clone"}


def test_significance_averages_seeds_and_drops_nan_users():
    per_user = _fake_per_user(n_users=50)
    per_user.loc[(per_user["user_id"] < 5), ["P@10", "R@10", "NDCG@10"]] = np.nan
    result = build_significance(per_user, references=("most_popular",), metrics=("P@10",))
    rows = result["comparisons"]["vs_most_popular"]
    assert all(r["n_users"] == 45 for r in rows)
    assert "vs_global_mf" not in result["comparisons"]


def test_holm_and_paired_edge_cases():
    np.testing.assert_allclose(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    out = holm_adjust([np.nan, 0.02])
    assert np.isnan(out[0]) and out[1] == pytest.approx(0.02)
    empty = paired_comparison(pd.Series(dtype=float), pd.Series(dtype=float))
    assert empty["n_users"] == 0


def test_load_mf_config(tmp_path):
    assert {k: v for k, v in load_mf_config(None).items() if k != "source"} == DEFAULT_MF_PARAMS
    path = tmp_path / "tuning.json"
    path.write_text(json.dumps({"global_mf": {"final": {"n_factors": 16, "reg": 0.005, "lr": 0.01, "epochs_used": 14}}}))
    cfg = load_mf_config(path)
    assert (cfg["n_factors"], cfg["n_epochs"], cfg["lr"], cfg["reg"]) == (16, 14, 0.01, 0.005)
