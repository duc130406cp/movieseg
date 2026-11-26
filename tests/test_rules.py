import pandas as pd
import pytest
from src.rules import (
    create_user_baskets,
    encode_transactions,
    extract_rules,
    filter_rules_by_item,
    mine_rules_by_cluster,
)


@pytest.fixture
def transaction_data():
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3, 3, 3, 4, 4],
            "movie_id": [10, 20, 30, 10, 20, 10, 20, 30, 10, 30],
            "rating": [5.0, 4.5, 4.0, 5.0, 4.0, 4.5, 5.0, 4.0, 4.0, 4.0],
            "timestamp": list(range(10)),
        }
    )
    return ratings


def test_create_user_baskets(transaction_data):
    baskets = create_user_baskets(transaction_data, min_rating=4.0)
    assert len(baskets) == 4
    assert baskets[1] == [10, 20, 30]
    assert baskets[2] == [10, 20]


def test_encode_and_extract_rules(transaction_data):
    baskets = list(create_user_baskets(transaction_data).values())
    encoded = encode_transactions(baskets)
    assert encoded.shape == (4, 3)

    rules = extract_rules(encoded, min_support=0.5, min_threshold=1.0)
    assert not rules.empty
    assert "lift" in rules.columns
    assert "antecedents" in rules.columns


def test_filter_rules_by_item(transaction_data):
    baskets = list(create_user_baskets(transaction_data).values())
    encoded = encode_transactions(baskets)
    rules = extract_rules(encoded, min_support=0.5, min_threshold=1.0)
    filtered = filter_rules_by_item(rules, target_item=10, min_lift=1.0)
    assert not filtered.empty


def test_mine_rules_by_cluster(transaction_data):
    # Cluster 0: users 1, 2, 3, 4
    user_clusters = pd.Series([0, 0, 0, 0], index=[1, 2, 3, 4])
    # With fewer than 10 baskets in cluster, it should safely return empty DataFrame
    rules_dict = mine_rules_by_cluster(transaction_data, user_clusters)
    assert 0 in rules_dict
    assert isinstance(rules_dict[0], pd.DataFrame)

