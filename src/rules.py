import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple, Union

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from src.clustering import fit_best_clustering
from src.preprocessing import build_user_genre_matrix, load_raw_movielens_metadata


def create_user_baskets(
    ratings: pd.DataFrame,
    item_col: str = "movie_id",
    min_rating: float = 4.0,
    min_basket_size: int = 2,
) -> Dict[int, List[Union[int, str]]]:
    positive_ratings = ratings[ratings["rating"] >= min_rating]
    grouped = positive_ratings.groupby("user_id")[item_col].apply(lambda s: sorted(list(set(s))))
    return {uid: items for uid, items in grouped.items() if len(items) >= min_basket_size}


def create_user_genre_baskets(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    min_rating: float = 4.0,
    min_share: float = 0.05,
    min_basket_size: int = 2,
) -> Dict[int, List[str]]:
    positive = ratings[ratings["rating"] >= min_rating][["user_id", "movie_id"]]
    merged = positive.merge(movies[["movie_id", "genres"]], on="movie_id", how="inner")
    if merged.empty:
        return {}

    exploded = merged.assign(genre=merged["genres"].str.split("|")).explode("genre")
    exploded = exploded[exploded["genre"].notna() & (exploded["genre"] != "")]
    if exploded.empty:
        return {}

    counts = exploded.groupby(["user_id", "genre"]).size().unstack(fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0)

    baskets: Dict[int, List[str]] = {}
    for uid, row in shares.iterrows():
        selected = sorted(row[row >= min_share].index.tolist())
        if len(selected) >= min_basket_size:
            baskets[int(uid)] = selected
    return baskets


def encode_transactions(baskets: List[List[Union[int, str]]]) -> pd.DataFrame:
    if not baskets:
        return pd.DataFrame()
    te = TransactionEncoder()
    te_ary = te.fit(baskets).transform(baskets)
    return pd.DataFrame(te_ary, columns=te.columns_)


def extract_rules(
    encoded_df: pd.DataFrame,
    min_support: float = 0.05,
    metric: str = "lift",
    min_threshold: float = 1.5,
    min_confidence: float = 0.0,
    max_len: int = 2,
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

    if min_confidence > 0.0:
        rules = rules[rules["confidence"] >= min_confidence]
        if rules.empty:
            return pd.DataFrame()

    return rules.sort_values(by=["lift", "confidence"], ascending=False).reset_index(drop=True)


def mine_rules_by_cluster(
    ratings: pd.DataFrame,
    user_clusters: pd.Series,
    item_col: str = "movie_id",
    min_rating: float = 4.0,
    min_support: float = 0.05,
    min_lift: float = 1.5,
    min_confidence: float = 0.0,
    max_len: int = 2,
) -> Dict[int, pd.DataFrame]:
    cluster_rules: Dict[int, pd.DataFrame] = {}
    for cluster_id in sorted(user_clusters.unique()):
        cluster_users = set(user_clusters[user_clusters == cluster_id].index)
        cluster_ratings = ratings[ratings["user_id"].isin(cluster_users)]

        baskets = list(
            create_user_baskets(cluster_ratings, item_col=item_col, min_rating=min_rating).values()
        )
        if len(baskets) < 10:
            cluster_rules[int(cluster_id)] = pd.DataFrame()
            continue

        encoded = encode_transactions(baskets)
        cluster_rules[int(cluster_id)] = extract_rules(
            encoded,
            min_support=min_support,
            metric="lift",
            min_threshold=min_lift,
            min_confidence=min_confidence,
            max_len=max_len,
        )
    return cluster_rules


def _rule_key_set(rules_df: pd.DataFrame) -> Set[Tuple[frozenset, frozenset]]:
    if rules_df.empty:
        return set()
    return {
        (frozenset(ant), frozenset(con))
        for ant, con in zip(rules_df["antecedents"], rules_df["consequents"])
    }


def compare_global_and_cluster_rules(
    global_rules: pd.DataFrame,
    cluster_rules: Dict[int, pd.DataFrame],
) -> Dict[str, Any]:
    global_keys = _rule_key_set(global_rules)
    all_cluster_keys: Set[Tuple[frozenset, frozenset]] = set()
    per_cluster: Dict[str, Dict[str, Any]] = {}

    for c_id, df in sorted(cluster_rules.items()):
        c_keys = _rule_key_set(df)
        all_cluster_keys.update(c_keys)
        overlap = global_keys & c_keys
        cluster_only = c_keys - global_keys
        union = global_keys | c_keys

        n_rules = len(c_keys)
        per_cluster[str(c_id)] = {
            "n_rules": n_rules,
            "n_overlap": len(overlap),
            "overlap_ratio": round(len(overlap) / n_rules, 4) if n_rules else 0.0,
            "n_cluster_only": len(cluster_only),
            "cluster_only_ratio": round(len(cluster_only) / n_rules, 4) if n_rules else 0.0,
            "jaccard_with_global": round(len(overlap) / len(union), 4) if union else 0.0,
            "mean_lift": round(float(df["lift"].mean()), 4) if not df.empty else 0.0,
            "max_lift": round(float(df["lift"].max()), 4) if not df.empty else 0.0,
        }

    overall_overlap = global_keys & all_cluster_keys
    overall_cluster_only = all_cluster_keys - global_keys
    n_unique_cluster = len(all_cluster_keys)
    return {
        "n_global_rules": len(global_keys),
        "n_unique_cluster_rules": n_unique_cluster,
        "n_overlap_unique": len(overall_overlap),
        "n_cluster_only_unique": len(overall_cluster_only),
        "overall_overlap_ratio": round(len(overall_overlap) / n_unique_cluster, 4)
        if n_unique_cluster
        else 0.0,
        "overall_cluster_only_ratio": round(len(overall_cluster_only) / n_unique_cluster, 4)
        if n_unique_cluster
        else 0.0,
        "per_cluster": per_cluster,
    }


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


def _prepare_rules_for_parquet(rules_df: pd.DataFrame) -> pd.DataFrame:
    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    if "cluster_id" in rules_df.columns:
        cols.append("cluster_id")
    out = rules_df[cols].copy()
    out["antecedents"] = out["antecedents"].apply(lambda x: sorted(list(x)))
    out["consequents"] = out["consequents"].apply(lambda x: sorted(list(x)))
    return out


def export_rules_artifacts(
    train_ratings: pd.DataFrame,
    movies: pd.DataFrame,
    user_clusters: pd.Series,
    output_dir: Path,
    min_support: float = 0.05,
    min_confidence: float = 0.4,
    min_lift: float = 1.5,
    max_len: int = 2,
    genre_min_share: float = 0.05,
    genre_min_support: float = 0.05,
    genre_min_confidence: float = 0.3,
    genre_min_lift: float = 1.2,
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    movie_baskets = list(create_user_baskets(train_ratings, min_rating=4.0).values())
    global_rules = extract_rules(
        encode_transactions(movie_baskets),
        min_support=min_support,
        metric="lift",
        min_threshold=min_lift,
        min_confidence=min_confidence,
        max_len=max_len,
    )
    if not global_rules.empty:
        _prepare_rules_for_parquet(global_rules).to_parquet(
            output_dir / "global_rules.parquet", index=False
        )

    cluster_rules = mine_rules_by_cluster(
        train_ratings,
        user_clusters=user_clusters,
        min_rating=4.0,
        min_support=min_support,
        min_lift=min_lift,
        min_confidence=min_confidence,
        max_len=max_len,
    )
    cluster_frames = []
    for c_id, df in sorted(cluster_rules.items()):
        if not df.empty:
            part = df.copy()
            part["cluster_id"] = int(c_id)
            cluster_frames.append(_prepare_rules_for_parquet(part))
    if cluster_frames:
        pd.concat(cluster_frames, ignore_index=True).to_parquet(
            output_dir / "cluster_rules.parquet", index=False
        )

    genre_baskets = list(
        create_user_genre_baskets(
            train_ratings, movies, min_rating=4.0, min_share=genre_min_share
        ).values()
    )
    genre_rules = extract_rules(
        encode_transactions(genre_baskets),
        min_support=genre_min_support,
        metric="lift",
        min_threshold=genre_min_lift,
        min_confidence=genre_min_confidence,
        max_len=max_len,
    )
    if not genre_rules.empty:
        _prepare_rules_for_parquet(genre_rules).to_parquet(
            output_dir / "genre_rules.parquet", index=False
        )

    comparison = compare_global_and_cluster_rules(global_rules, cluster_rules)
    comparison["n_genre_rules"] = len(genre_rules)
    comparison["thresholds"] = {
        "movie": {
            "min_support": min_support,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
            "max_len": max_len,
        },
        "genre": {
            "min_share": genre_min_share,
            "min_support": genre_min_support,
            "min_confidence": genre_min_confidence,
            "min_lift": genre_min_lift,
            "max_len": max_len,
        },
    }
    (output_dir / "rules_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine and export association rules artifacts.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("models/artifacts"))
    parser.add_argument("--k-clusters", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_df = pd.read_parquet(args.processed_dir / "train.parquet")
    _, movies_df = load_raw_movielens_metadata(args.data_dir)
    uc_path = args.out / "user_clusters.parquet"
    if uc_path.exists():
        uc_df = pd.read_parquet(uc_path)
        clusters = pd.Series(uc_df["cluster"].values, index=uc_df["user_id"], name="cluster")
    else:
        genre_profiles = build_user_genre_matrix(train_df, movies_df, normalize="l1")
        _, labels = fit_best_clustering(
            genre_profiles.values, k=args.k_clusters, algorithm="kmeans", random_state=0
        )
        clusters = pd.Series(labels, index=genre_profiles.index, name="cluster")

    summary = export_rules_artifacts(train_df, movies_df, clusters, args.out)
    print(json.dumps(summary, indent=2))
