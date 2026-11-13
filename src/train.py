import argparse
import json
from pathlib import Path
from typing import Dict, List, Set
import joblib
import numpy as np
import pandas as pd

from src.clustering import fit_best_clustering, profile_clusters
from src.mf import ClusterAwareMF, MatrixFactorization
from src.preprocessing import (
    build_user_genre_matrix,
    load_raw_movielens_1m,
    split_train_test,
)
from src.recsys import (
    BaselineModel,
    compute_catalog_coverage,
    compute_mae,
    compute_precision_recall_ndcg_at_k,
    compute_rmse,
)
from src.rules import create_user_baskets, encode_transactions, extract_rules


def run_training_pipeline(
    data_dir: Path,
    output_dir: Path,
    k_clusters: int = 5,
    sample_ratings: int = 0,
    random_state: int = 42,
) -> Dict[str, any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw data from {data_dir}...")
    users, movies, ratings = load_raw_movielens_1m(data_dir)

    if sample_ratings > 0 and sample_ratings < len(ratings):
        print(f"Sampling {sample_ratings} ratings for fast execution...")
        ratings = ratings.sample(n=sample_ratings, random_state=random_state).reset_index(drop=True)

    print(f"Splitting ratings (total: {len(ratings)}) into train and test sets...")
    train_ratings, test_ratings = split_train_test(
        ratings, test_size=0.2, random_state=random_state
    )

    print("Building user-genre preference matrix on train ratings only...")
    user_genre_df = build_user_genre_matrix(train_ratings, movies, normalize="l1")

    print(f"Clustering users into {k_clusters} segments...")
    cluster_model, cluster_labels = fit_best_clustering(
        user_genre_df.values, k=k_clusters, algorithm="kmeans", random_state=random_state
    )
    user_clusters = pd.Series(cluster_labels, index=user_genre_df.index, name="cluster")
    cluster_profiles_df = profile_clusters(user_genre_df, cluster_labels)

    print("Mining association rules on train transactions...")
    baskets_dict = create_user_baskets(train_ratings, min_rating=4.0)
    baskets = list(baskets_dict.values())
    if len(baskets) > 0:
        encoded_baskets = encode_transactions(baskets)
        global_rules = extract_rules(
            encoded_baskets, min_support=0.03, metric="lift", min_threshold=1.1
        )
    else:
        global_rules = pd.DataFrame()

    print("Training recommender models (Baseline, Global MF, Cluster-Aware MF)...")
    baseline_model = BaselineModel().fit(train_ratings)

    global_mf = MatrixFactorization(
        n_factors=20, n_epochs=12, lr=0.005, reg=0.02, random_state=random_state
    ).fit(train_ratings)

    cluster_mf = ClusterAwareMF.train_cluster_models(
        train_ratings,
        user_clusters=user_clusters,
        n_factors=20,
        n_epochs=12,
        lr=0.005,
        reg=0.02,
        random_state=random_state,
    )

    print("Evaluating models on test set...")
    actual_test_ratings = test_ratings["rating"].values

    preds_base = baseline_model.predict(test_ratings)
    preds_gmf = global_mf.predict(test_ratings)
    preds_cmf = cluster_mf.predict(test_ratings)

    eval_users = test_ratings[test_ratings["rating"] >= 4.0]["user_id"].unique()
    test_positive_per_user: Dict[int, Set[int]] = {}
    for uid, group in test_ratings[test_ratings["rating"] >= 4.0].groupby("user_id"):
        test_positive_per_user[uid] = set(group["movie_id"])

    # Sample top 200 evaluation users to compute ranking metrics efficiently
    rng = np.random.default_rng(random_state)
    sample_eval_users = rng.choice(eval_users, size=min(200, len(eval_users)), replace=False)

    rec_base = {uid: baseline_model.recommend(uid, k=10) for uid in sample_eval_users}
    rec_gmf = {uid: global_mf.recommend(uid, k=10) for uid in sample_eval_users}
    rec_cmf = {uid: cluster_mf.recommend(uid, k=10) for uid in sample_eval_users}

    rank_base = compute_precision_recall_ndcg_at_k(rec_base, test_positive_per_user, k=10)
    rank_gmf = compute_precision_recall_ndcg_at_k(rec_gmf, test_positive_per_user, k=10)
    rank_cmf = compute_precision_recall_ndcg_at_k(rec_cmf, test_positive_per_user, k=10)

    all_movie_ids = set(movies["movie_id"])
    cov_base = compute_catalog_coverage(rec_base, all_movie_ids, k=10)
    cov_gmf = compute_catalog_coverage(rec_gmf, all_movie_ids, k=10)
    cov_cmf = compute_catalog_coverage(rec_cmf, all_movie_ids, k=10)

    metrics = {
        "baseline": {
            "rmse": compute_rmse(actual_test_ratings, preds_base),
            "mae": compute_mae(actual_test_ratings, preds_base),
            **rank_base,
            "coverage@10": cov_base,
        },
        "global_mf": {
            "rmse": compute_rmse(actual_test_ratings, preds_gmf),
            "mae": compute_mae(actual_test_ratings, preds_gmf),
            **rank_gmf,
            "coverage@10": cov_gmf,
        },
        "cluster_aware_mf": {
            "rmse": compute_rmse(actual_test_ratings, preds_cmf),
            "mae": compute_mae(actual_test_ratings, preds_cmf),
            **rank_cmf,
            "coverage@10": cov_cmf,
        },
    }

    print("\nEvaluation Results Summary:")
    print("-" * 65)
    for model_name, m_dict in metrics.items():
        print(
            f"{model_name:<18} | RMSE: {m_dict['rmse']:.4f} | MAE: {m_dict['mae']:.4f} | "
            f"P@10: {m_dict['precision@10']:.4f} | NDCG@10: {m_dict['ndcg@10']:.4f} | "
            f"Cov: {m_dict['coverage@10']:.4f}"
        )
    print("-" * 65)

    print(f"Exporting artifacts to {output_dir}...")
    user_clusters_df = user_clusters.reset_index()
    user_clusters_df.columns = ["user_id", "cluster"]
    user_clusters_df.to_parquet(output_dir / "user_clusters.parquet", index=False)

    cluster_profiles_df.to_parquet(output_dir / "cluster_profiles.parquet", index=False)

    if not global_rules.empty:
        # Convert frozensets to lists or strings for parquet serialization
        rules_export = global_rules.copy()
        rules_export["antecedents"] = rules_export["antecedents"].apply(lambda s: list(s))
        rules_export["consequents"] = rules_export["consequents"].apply(lambda s: list(s))
        rules_export.to_parquet(output_dir / "global_rules.parquet", index=False)

    movies[["movie_id", "title", "genres"]].to_parquet(
        output_dir / "movies_meta.parquet", index=False
    )
    users[["user_id", "gender", "age", "age_desc", "occupation", "occupation_desc"]].to_parquet(
        output_dir / "users_meta.parquet", index=False
    )

    joblib.dump(cluster_model, output_dir / "cluster_model.joblib")
    joblib.dump(baseline_model, output_dir / "baseline_model.joblib")
    joblib.dump(global_mf, output_dir / "global_mf.joblib")
    joblib.dump(cluster_mf, output_dir / "cluster_mf.joblib")

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Pipeline training completed successfully.")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Offline training pipeline for MovieLens recommender.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/ml-1m"),
        help="Path to raw MovieLens 1M directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/v1"),
        help="Path to output artifacts directory",
    )
    parser.add_argument(
        "--k-clusters",
        type=int,
        default=5,
        help="Number of audience clusters",
    )
    parser.add_argument(
        "--sample-ratings",
        type=int,
        default=0,
        help="Number of ratings to sample (0 for full dataset)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training_pipeline(
        data_dir=args.data_dir,
        output_dir=args.out,
        k_clusters=args.k_clusters,
        sample_ratings=args.sample_ratings,
        random_state=args.seed,
    )

