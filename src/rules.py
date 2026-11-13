from typing import Dict, List, Optional, Set, Union
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


def create_user_baskets(
    ratings: pd.DataFrame,
    item_col: str = "movie_id",
    min_rating: float = 4.0,
    min_basket_size: int = 2,
) -> Dict[int, List[Union[int, str]]]:
    positive_ratings = ratings[ratings["rating"] >= min_rating]
    grouped = positive_ratings.groupby("user_id")[item_col].apply(lambda s: sorted(list(set(s))))
    baskets = {uid: items for uid, items in grouped.items() if len(items) >= min_basket_size}
    return baskets


def encode_transactions(baskets: List[List[Union[int, str]]]) -> pd.DataFrame:
    te = TransactionEncoder()
    te_ary = te.fit(baskets).transform(baskets)
    df = pd.DataFrame(te_ary, columns=te.columns_)
    return df


def extract_rules(
    encoded_df: pd.DataFrame,
    min_support: float = 0.03,
    metric: str = "lift",
    min_threshold: float = 1.0,
    max_len: int = 3,
    use_fpgrowth: bool = True,
) -> pd.DataFrame:
    if encoded_df.empty:
        return pd.DataFrame()

    algorithm = fpgrowth if use_fpgrowth else apriori
    frequent_itemsets = algorithm(
        encoded_df, min_support=min_support, use_colnames=True, max_len=max_len
    )

    if frequent_itemsets.empty:
        return pd.DataFrame()

    rules = association_rules(frequent_itemsets, metric=metric, min_threshold=min_threshold)
    if rules.empty:
        return pd.DataFrame()

    rules = rules.sort_values(by="lift", ascending=False).reset_index(drop=True)
    return rules


def mine_rules_by_cluster(
    ratings: pd.DataFrame,
    user_clusters: pd.Series,
    item_col: str = "movie_id",
    min_rating: float = 4.0,
    min_support: float = 0.05,
    min_lift: float = 1.0,
    max_len: int = 3,
) -> Dict[int, pd.DataFrame]:
    cluster_rules: Dict[int, pd.DataFrame] = {}
    unique_clusters = sorted(user_clusters.unique())

    for cluster_id in unique_clusters:
        cluster_users = set(user_clusters[user_clusters == cluster_id].index)
        cluster_ratings = ratings[ratings["user_id"].isin(cluster_users)]

        baskets_dict = create_user_baskets(
            cluster_ratings, item_col=item_col, min_rating=min_rating
        )
        basket_list = list(baskets_dict.values())

        if len(basket_list) < 10:
            cluster_rules[cluster_id] = pd.DataFrame()
            continue

        encoded = encode_transactions(basket_list)
        rules = extract_rules(
            encoded,
            min_support=min_support,
            metric="lift",
            min_threshold=min_lift,
            max_len=max_len,
        )
        cluster_rules[cluster_id] = rules

    return cluster_rules


def filter_rules_by_item(
    rules_df: pd.DataFrame,
    target_item: Union[int, str],
    min_lift: float = 1.0,
    top_k: int = 10,
) -> pd.DataFrame:
    if rules_df.empty:
        return pd.DataFrame()

    matched = rules_df[
        rules_df["antecedents"].apply(lambda s: target_item in s)
        | rules_df["consequents"].apply(lambda s: target_item in s)
    ]
    matched = matched[matched["lift"] >= min_lift]
    return matched.sort_values(by="lift", ascending=False).head(top_k).reset_index(drop=True)

