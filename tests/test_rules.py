import json

import pandas as pd
import pytest

from src.rules import (
    compare_global_and_cluster_rules,
    create_user_baskets,
    create_user_genre_baskets,
    encode_transactions,
    export_rules_artifacts,
    extract_rules,
    filter_rules_by_item,
    mine_rules_by_cluster,
)


@pytest.fixture
def transaction_data():
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3, 3, 3, 4, 4],
            "movie_id": [10, 20, 30, 10, 20, 10, 20, 30, 10, 30],
            "rating": [5.0, 4.5, 4.0, 5.0, 4.0, 4.5, 5.0, 4.0, 4.0, 4.0],
        }
    )


@pytest.fixture
def movies_sample():
    return pd.DataFrame(
        {
            "movie_id": [10, 20, 30],
            "title": ["Movie A", "Movie B", "Movie C"],
            "genres": ["Action|Sci-Fi", "Sci-Fi|Adventure", "Action|Drama"],
        }
    )


def test_create_user_baskets(transaction_data):
    baskets = create_user_baskets(transaction_data, min_rating=4.0)
    assert len(baskets) == 4
    assert baskets[1] == [10, 20, 30]
    assert baskets[2] == [10, 20]


def test_create_user_genre_baskets(transaction_data, movies_sample):
    baskets = create_user_genre_baskets(transaction_data, movies_sample, min_rating=4.0, min_share=0.1)
    assert len(baskets) == 4
    assert "Action" in baskets[1]
    assert "Sci-Fi" in baskets[1]


def test_encode_and_extract_rules(transaction_data):
    baskets = list(create_user_baskets(transaction_data).values())
    encoded = encode_transactions(baskets)
    assert encoded.shape == (4, 3)

    rules = extract_rules(encoded, min_support=0.5, min_threshold=1.0, min_confidence=0.5)
    assert not rules.empty
    assert (rules["confidence"] >= 0.5).all()
    assert "lift" in rules.columns


def test_filter_rules_by_item(transaction_data):
    baskets = list(create_user_baskets(transaction_data).values())
    encoded = encode_transactions(baskets)
    rules = extract_rules(encoded, min_support=0.5, min_threshold=1.0)
    filtered = filter_rules_by_item(rules, target_item=10, min_lift=1.0)
    assert not filtered.empty


def test_mine_rules_by_cluster(transaction_data):
    user_clusters = pd.Series([0, 0, 0, 0], index=[1, 2, 3, 4])
    rules_dict = mine_rules_by_cluster(transaction_data, user_clusters)
    assert 0 in rules_dict
    assert isinstance(rules_dict[0], pd.DataFrame)


def test_compare_global_and_cluster_rules():
    global_df = pd.DataFrame(
        {
            "antecedents": [frozenset({10}), frozenset({20})],
            "consequents": [frozenset({20}), frozenset({30})],
            "support": [0.5, 0.4],
            "confidence": [0.8, 0.7],
            "lift": [2.0, 1.5],
        }
    )
    c0_df = pd.DataFrame(
        {
            "antecedents": [frozenset({10}), frozenset({30})],
            "consequents": [frozenset({20}), frozenset({40})],
            "support": [0.5, 0.3],
            "confidence": [0.8, 0.6],
            "lift": [2.0, 3.0],
        }
    )
    summary = compare_global_and_cluster_rules(global_df, {0: c0_df})
    assert summary["n_global_rules"] == 2
    assert summary["n_unique_cluster_rules"] == 2
    assert summary["n_overlap_unique"] == 1
    assert summary["n_cluster_only_unique"] == 1
    assert summary["per_cluster"]["0"]["overlap_ratio"] == 0.5
    assert summary["per_cluster"]["0"]["cluster_only_ratio"] == 0.5


def test_export_rules_artifacts(tmp_path, movies_sample):
    rows = []
    for uid in range(1, 15):
        rows.extend(
            [
                {"user_id": uid, "movie_id": 10, "rating": 5.0},
                {"user_id": uid, "movie_id": 20, "rating": 4.0},
                {"user_id": uid, "movie_id": 30, "rating": 4.0},
            ]
        )
    ratings = pd.DataFrame(rows)
    user_clusters = pd.Series([0] * 14, index=range(1, 15))

    summary = export_rules_artifacts(
        ratings,
        movies_sample,
        user_clusters,
        tmp_path,
        min_support=0.5,
        min_confidence=0.5,
        min_lift=1.0,
        genre_min_support=0.5,
        genre_min_confidence=0.5,
        genre_min_lift=1.0,
    )
    assert (tmp_path / "global_rules.parquet").exists()
    assert (tmp_path / "cluster_rules.parquet").exists()
    assert (tmp_path / "genre_rules.parquet").exists()
    assert (tmp_path / "rules_comparison.json").exists()
    loaded = json.loads((tmp_path / "rules_comparison.json").read_text(encoding="utf-8"))
    assert loaded["n_global_rules"] == summary["n_global_rules"]
