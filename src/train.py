import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.clustering import fit_best_clustering, profile_clusters
from src.itemcf import ItemBasedCF
from src.mf import ClusterAwareMF, MatrixFactorization
from src.preprocessing import build_user_genre_matrix, load_raw_movielens_metadata
from src.recsys import BaselineModel, evaluate
from src.rules import create_user_baskets, encode_transactions, extract_rules


MODEL_SEEDS = (0, 1, 2)


def _aggregate_metrics(runs: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    return {
        metric: {
            "mean": float(np.mean([result[metric] for result in runs])),
            "std": float(np.std([result[metric] for result in runs], ddof=1)),
        }
        for metric in runs[0]
    }


def _build_metrics(
    metric_runs: Dict[str, List[Dict[str, float]]], n_eval_users: int
) -> Dict[str, Any]:
    return {
        "meta": {
            "split_seed": 42,
            "model_seeds": list(MODEL_SEEDS),
            "k": 10,
            "n_eval_users": n_eval_users,
        },
        "models": {name: _aggregate_metrics(runs) for name, runs in metric_runs.items()},
    }


def run_training_pipeline(
    data_dir: Path,
    output_dir: Path,
    processed_dir: Path = Path("data/processed"),
    k_clusters: int = 5,
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    processed_dir = Path(processed_dir)
    Path("models/v1").mkdir(parents=True, exist_ok=True)
    Path("models/v2").mkdir(parents=True, exist_ok=True)
    split_paths = {name: processed_dir / f"{name}.parquet" for name in ("train", "val", "test")}
    missing = [str(path) for path in split_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Canonical split missing: {', '.join(missing)}. Run python -m src.split first."
        )

    train = pd.read_parquet(split_paths["train"])
    val = pd.read_parquet(split_paths["val"])
    users, movies = load_raw_movielens_metadata(Path(data_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    genre_profiles = build_user_genre_matrix(train, movies, normalize="l1")
    movie_genres = {
        int(row.movie_id): set(row.genres.split("|")) - {""}
        for row in movies[["movie_id", "genres"]].itertuples(index=False)
    }
    metric_runs: Dict[str, List[Dict[str, float]]] = {
        "baseline": [],
        "global_mf": [],
        "cluster_aware_mf": [],
    }
    saved_artifacts: Dict[str, Any] = {}
    models_by_seed: Dict[int, Dict[str, Any]] = {}

    for seed in MODEL_SEEDS:
        print(f"Training model seed {seed}...")
        baseline = BaselineModel().fit(train)
        global_mf = MatrixFactorization(
            n_factors=20, n_epochs=12, lr=0.005, reg=0.02, random_state=seed
        ).fit(train)

        cluster_model, cluster_labels = fit_best_clustering(
            genre_profiles.values,
            k=k_clusters,
            algorithm="kmeans",
            random_state=seed,
        )
        user_clusters = pd.Series(cluster_labels, index=genre_profiles.index, name="cluster")
        cluster_mf = ClusterAwareMF.train_cluster_models(
            train,
            user_clusters=user_clusters,
            n_factors=20,
            n_epochs=12,
            lr=0.005,
            reg=0.02,
            random_state=seed,
        )

        models_by_seed[seed] = {
            "baseline": baseline,
            "global_mf": global_mf,
            "cluster_aware_mf": cluster_mf,
        }

        if seed == MODEL_SEEDS[0]:
            saved_artifacts = {
                "baseline_model": baseline,
                "global_mf": global_mf,
                "cluster_mf": cluster_mf,
                "cluster_model": cluster_model,
                "user_clusters": user_clusters,
                "cluster_profiles": profile_clusters(genre_profiles, cluster_labels),
                "itemcf_model": ItemBasedCF().fit(train),
            }

    test = pd.read_parquet(split_paths["test"])
    eval_exclusions = pd.concat([train, val], ignore_index=True)
    eval_users = int(test.loc[test["rating"] >= 4, "user_id"].nunique())
    for seed in MODEL_SEEDS:
        for name, model in models_by_seed[seed].items():
            metric_runs[name].append(
                evaluate(
                    model,
                    eval_exclusions,
                    test,
                    k=10,
                    popularity_train=train,
                    movie_genres=movie_genres,
                )
            )

    metrics = _build_metrics(metric_runs, eval_users)

    user_clusters_df = saved_artifacts["user_clusters"].rename("cluster").reset_index()
    user_clusters_df.columns = ["user_id", "cluster"]
    user_clusters_df.to_parquet(output_dir / "user_clusters.parquet", index=False)
    saved_artifacts["cluster_profiles"].to_parquet(output_dir / "cluster_profiles.parquet", index=False)

    baskets = list(create_user_baskets(train, min_rating=4.0).values())
    if baskets:
        global_rules = extract_rules(
            encode_transactions(baskets), min_support=0.03, metric="lift", min_threshold=1.1
        )
        if not global_rules.empty:
            rules_export = global_rules.copy()
            rules_export["antecedents"] = rules_export["antecedents"].apply(list)
            rules_export["consequents"] = rules_export["consequents"].apply(list)
            rules_export.to_parquet(output_dir / "global_rules.parquet", index=False)

    movies[["movie_id", "title", "genres"]].to_parquet(output_dir / "movies_meta.parquet", index=False)
    users[["user_id", "gender", "age", "age_desc", "occupation", "occupation_desc"]].to_parquet(
        output_dir / "users_meta.parquet", index=False
    )
    for key, filename in (
        ("cluster_model", "cluster_model.joblib"),
        ("baseline_model", "baseline_model.joblib"),
        ("global_mf", "global_mf.joblib"),
        ("cluster_mf", "cluster_mf.joblib"),
        ("itemcf_model", "itemcf_model.joblib"),
    ):
        joblib.dump(saved_artifacts[key], output_dir / filename)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print(f"Metrics written to {output_dir / 'metrics.json'}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MovieLens recommendation models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("models/v1"))
    parser.add_argument("--k-clusters", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training_pipeline(
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        output_dir=args.out,
        k_clusters=args.k_clusters,
    )
