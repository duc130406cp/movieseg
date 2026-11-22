import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd

from src.clustering import fit_best_clustering, profile_clusters
from src.itemcf import ItemBasedCF
from src.mf import ClusterAwareMF, ClusterBiasMF, MatrixFactorization
from src.preprocessing import build_user_genre_matrix, load_raw_movielens_metadata
from src.recsys import BaselineModel, ClusterPopularityModel, MostPopModel, evaluate
from src.rules import create_user_baskets, encode_transactions, extract_rules
from src.significance import write_significance


MODEL_SEEDS = (0, 1, 2)
# Previous fixed MF hyper-parameters (used when --mf-config is not given, and for Cluster-Aware MF).
DEFAULT_MF_PARAMS: Dict[str, Any] = {"n_factors": 20, "n_epochs": 12, "lr": 0.005, "reg": 0.02}


def load_mf_config(path: Optional[Path]) -> Dict[str, Any]:
    """Global MF hyper-parameters: tuned ones from tuning.json (global_mf.final) or the old defaults.

    The tuned config is trained for a fixed ``epochs_used`` epochs (no early stopping on test).
    """
    if path is None:
        return {**DEFAULT_MF_PARAMS, "source": "default (fixed)"}
    final = json.loads(Path(path).read_text(encoding="utf-8"))["global_mf"]["final"]
    return {
        "n_factors": int(final["n_factors"]),
        "n_epochs": int(final["epochs_used"]),
        "lr": float(final["lr"]),
        "reg": float(final["reg"]),
        "source": f"{Path(path).as_posix()} (global_mf.final)",
    }


CLUSTER_ES_MAX_EPOCHS = 60
CLUSTER_ES_PATIENCE = 3


def load_cluster_configs(path: Optional[Path]) -> Dict[str, Optional[Dict[str, Any]]]:
    """Tuned cluster-model configs from tuning.json, or None per model when absent / no --mf-config.

    cluster_aware_mf: shared (n_factors, reg, lr); cluster models early-stop on VAL per cluster.
    cluster_bias_mf:  base params + lambda_c, fixed epochs_used (median over seeds), no early stopping.
    cluster_popularity: w.
    """
    configs: Dict[str, Optional[Dict[str, Any]]] = {
        "cluster_aware_mf": None, "cluster_bias_mf": None, "cluster_popularity": None,
    }
    if path is None:
        return configs
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    source = Path(path).as_posix()
    if "final" in data.get("cluster_aware_mf", {}):
        final = data["cluster_aware_mf"]["final"]
        configs["cluster_aware_mf"] = {
            "n_factors": int(final["n_factors"]), "reg": float(final["reg"]), "lr": float(final["lr"]),
            "early_stopping": {"on": "val (per cluster)", "max_epochs": CLUSTER_ES_MAX_EPOCHS,
                               "patience": CLUSTER_ES_PATIENCE},
            "fallback": "tuned global_mf of the same seed",
            "source": f"{source} (cluster_aware_mf.final)",
        }
    if "final" in data.get("cluster_bias_mf", {}):
        final = data["cluster_bias_mf"]["final"]
        configs["cluster_bias_mf"] = {
            "n_factors": int(final["n_factors"]), "reg": float(final["reg"]), "lr": float(final["lr"]),
            "lambda_c": float(final["lambda_c"]), "n_epochs": int(final["epochs_used"]),
            "source": f"{source} (cluster_bias_mf.final)",
        }
    if "final" in data.get("cluster_popularity", {}):
        configs["cluster_popularity"] = {
            "w": float(data["cluster_popularity"]["final"]["w"]),
            "source": f"{source} (cluster_popularity.final)",
        }
    return configs


def _tag(per_user: pd.DataFrame, model: str, seed: int) -> pd.DataFrame:
    tagged = per_user.copy()
    tagged.insert(0, "seed", int(seed))
    tagged.insert(0, "model", model)
    return tagged


def _aggregate_metrics(runs: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    aggregated = {}
    for metric in runs[0]:
        values = np.array([result[metric] for result in runs], dtype=float)
        identical = bool(np.all(values == values[0]))
        aggregated[metric] = {
            "mean": float(values[0] if identical else np.mean(values)),
            "std": 0.0 if identical else float(np.std(values, ddof=1)),
        }
    return aggregated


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


def fit_and_evaluate_itemcf(
    train: pd.DataFrame,
    exclusions: pd.DataFrame,
    test: pd.DataFrame,
    movie_genres: Dict[int, Set[str]],
    return_per_user: bool = False,
):
    """Returns (model, metrics, timing), plus a per-user DataFrame when return_per_user=True."""
    start = perf_counter()
    model = ItemBasedCF().fit(train)
    fit_seconds = perf_counter() - start
    print(f"Item-CF fitted in {fit_seconds:.2f}s; evaluating on test...", flush=True)
    start = perf_counter()
    result = evaluate(
        model, exclusions, test, k=10, popularity_train=train, movie_genres=movie_genres,
        return_per_user=return_per_user,
    )
    metrics, per_user = result if return_per_user else (result, None)
    evaluation_seconds = perf_counter() - start
    timing = {
        "fit_seconds": fit_seconds,
        "evaluation_seconds": evaluation_seconds,
        "total_seconds": fit_seconds + evaluation_seconds,
        "n_train_ratings": len(train),
        "n_test_ratings": len(test),
        "n_eval_users": int(test.loc[test["rating"] >= 4, "user_id"].nunique()),
        "fit_count": 1,
        "evaluation_count": 1,
        "deterministic": True,
        "model_seeds": list(MODEL_SEEDS),
    }
    print(f"Item-CF: fit={fit_seconds:.2f}s, evaluate={evaluation_seconds:.2f}s", flush=True)
    if return_per_user:
        return model, metrics, timing, per_user
    return model, metrics, timing


def run_itemcf_pipeline(
    data_dir: Path, output_dir: Path, processed_dir: Path = Path("data/processed")
) -> Dict[str, Any]:
    """Add Item-CF results without retraining or replacing other models."""
    output_dir = Path(output_dir)
    processed_dir = Path(processed_dir)
    train, val, test = (
        pd.read_parquet(processed_dir / f"{name}.parquet") for name in ("train", "val", "test")
    )
    n_eval_users = int(test.loc[test["rating"] >= 4, "user_id"].nunique())
    metrics_path = output_dir / "metrics.json"
    metrics = _build_metrics({}, n_eval_users)
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        expected_meta = _build_metrics({}, n_eval_users)["meta"]
        if any(metrics["meta"].get(key) != value for key, value in expected_meta.items()):
            raise ValueError("Existing metrics use a different evaluation protocol; use a new --out directory.")
    _, movies = load_raw_movielens_metadata(Path(data_dir))
    movie_genres = {
        int(row.movie_id): set(row.genres.split("|")) - {""}
        for row in movies[["movie_id", "genres"]].itertuples(index=False)
    }
    model, result, timing = fit_and_evaluate_itemcf(
        train, pd.concat([train, val], ignore_index=True), test, movie_genres
    )
    metrics["models"]["itemcf"] = _aggregate_metrics([result] * len(MODEL_SEEDS))
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "itemcf_model.joblib")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "itemcf_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"Item-CF artifacts written to {output_dir}")
    return metrics


def run_training_pipeline(
    data_dir: Path,
    output_dir: Path,
    processed_dir: Path = Path("data/processed"),
    k_clusters: int = 5,
    mf_config: Optional[Path] = None,
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    processed_dir = Path(processed_dir)
    mf_params = load_mf_config(mf_config)
    cluster_configs = load_cluster_configs(mf_config)
    print(f"Global MF params: {mf_params}", flush=True)
    print(f"Cluster model configs: {cluster_configs}", flush=True)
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
        "itemcf": [],
        "most_popular": [],
    }
    for name in ("cluster_bias_mf", "cluster_popularity"):
        if cluster_configs[name] is not None:
            metric_runs[name] = []
    saved_artifacts: Dict[str, Any] = {}
    models_by_seed: Dict[int, Dict[str, Any]] = {}
    per_user_frames: List[pd.DataFrame] = []

    for seed in MODEL_SEEDS:
        print(f"Training model seed {seed}...")
        baseline = BaselineModel().fit(train)
        global_mf = MatrixFactorization(
            n_factors=mf_params["n_factors"],
            n_epochs=mf_params["n_epochs"],
            lr=mf_params["lr"],
            reg=mf_params["reg"],
            random_state=seed,
        ).fit(train)

        cluster_model, cluster_labels = fit_best_clustering(
            genre_profiles.values,
            k=k_clusters,
            algorithm="kmeans",
            random_state=seed,
        )
        user_clusters = pd.Series(cluster_labels, index=genre_profiles.index, name="cluster")
        cmf_cfg = cluster_configs["cluster_aware_mf"]
        if cmf_cfg is None:
            cluster_mf = ClusterAwareMF.train_cluster_models(
                train,
                user_clusters=user_clusters,
                n_factors=DEFAULT_MF_PARAMS["n_factors"],
                n_epochs=DEFAULT_MF_PARAMS["n_epochs"],
                lr=DEFAULT_MF_PARAMS["lr"],
                reg=DEFAULT_MF_PARAMS["reg"],
                random_state=seed,
            )
        else:
            # Tuned shared params; each cluster model early-stops on VAL (never test); fallback = tuned global MF.
            cluster_mf = ClusterAwareMF.train_cluster_models(
                train,
                user_clusters=user_clusters,
                n_factors=cmf_cfg["n_factors"],
                n_epochs=CLUSTER_ES_MAX_EPOCHS,
                lr=cmf_cfg["lr"],
                reg=cmf_cfg["reg"],
                random_state=seed,
                global_mf=global_mf,
                val_df=val,
                patience=CLUSTER_ES_PATIENCE,
                max_epochs=CLUSTER_ES_MAX_EPOCHS,
            )
            print(f"  cluster_aware_mf epochs per cluster (seed {seed}): {cluster_mf.cluster_epochs_used}", flush=True)

        models_by_seed[seed] = {
            "baseline": baseline,
            "global_mf": global_mf,
            "cluster_aware_mf": cluster_mf,
        }
        b1_cfg = cluster_configs["cluster_bias_mf"]
        if b1_cfg is not None:
            models_by_seed[seed]["cluster_bias_mf"] = ClusterBiasMF(
                user_clusters=user_clusters,
                reg_cluster=b1_cfg["lambda_c"],
                n_factors=b1_cfg["n_factors"],
                n_epochs=b1_cfg["n_epochs"],
                lr=b1_cfg["lr"],
                reg=b1_cfg["reg"],
                random_state=seed,
            ).fit(train)
        b2_cfg = cluster_configs["cluster_popularity"]
        if b2_cfg is not None:
            models_by_seed[seed]["cluster_popularity"] = ClusterPopularityModel(w=b2_cfg["w"]).fit(train, user_clusters)

        if seed == MODEL_SEEDS[0]:
            saved_artifacts = {
                "baseline_model": baseline,
                "global_mf": global_mf,
                "cluster_mf": cluster_mf,
                "cluster_model": cluster_model,
                "user_clusters": user_clusters,
                "cluster_profiles": profile_clusters(genre_profiles, cluster_labels),
            }
            for name, artifact in (("cluster_bias_mf", "cluster_bias_mf_model"),
                                   ("cluster_popularity", "cluster_popularity_model")):
                if name in models_by_seed[seed]:
                    saved_artifacts[artifact] = models_by_seed[seed][name]

    test = pd.read_parquet(split_paths["test"])
    eval_exclusions = pd.concat([train, val], ignore_index=True)
    eval_users = int(test.loc[test["rating"] >= 4, "user_id"].nunique())
    itemcf_model, itemcf_metrics, itemcf_timing, itemcf_per_user = fit_and_evaluate_itemcf(
        train, eval_exclusions, test, movie_genres, return_per_user=True
    )
    saved_artifacts["itemcf_model"] = itemcf_model
    metric_runs["itemcf"] = [itemcf_metrics] * len(MODEL_SEEDS)

    # MostPop is deterministic: fit once on train, evaluate once, reuse for every seed (std = 0).
    most_popular = MostPopModel().fit(train)
    saved_artifacts["most_popular_model"] = most_popular
    mostpop_metrics, mostpop_per_user = evaluate(
        most_popular, eval_exclusions, test, k=10, popularity_train=train,
        movie_genres=movie_genres, return_per_user=True,
    )
    metric_runs["most_popular"] = [mostpop_metrics] * len(MODEL_SEEDS)
    for seed in MODEL_SEEDS:
        per_user_frames.append(_tag(itemcf_per_user, "itemcf", seed))
        per_user_frames.append(_tag(mostpop_per_user, "most_popular", seed))

    for seed in MODEL_SEEDS:
        for name, model in models_by_seed[seed].items():
            result, per_user = evaluate(
                model,
                eval_exclusions,
                test,
                k=10,
                popularity_train=train,
                movie_genres=movie_genres,
                return_per_user=True,
            )
            metric_runs[name].append(result)
            per_user_frames.append(_tag(per_user, name, seed))

    metrics = _build_metrics(metric_runs, eval_users)

    per_user_all = pd.concat(per_user_frames, ignore_index=True)
    per_user_all.to_parquet(output_dir / "per_user_metrics.parquet", index=False)
    write_significance(
        per_user_all,
        output_dir / "significance.json",
        extra_meta={
            "split": "test",
            "exclusion": "train + val",
            "popularity": "train",
            "deterministic_models_repeated_per_seed": ["itemcf", "most_popular"],
        },
    )
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "global_mf": mf_params,
                "cluster_aware_mf": cluster_configs["cluster_aware_mf"]
                or {**DEFAULT_MF_PARAMS, "source": "default (fixed)"},
                "cluster_bias_mf": cluster_configs["cluster_bias_mf"],
                "cluster_popularity": cluster_configs["cluster_popularity"],
                "clustering": f"KMeans k={k_clusters} on l1 genre profiles from train, random_state = seed",
                "model_seeds": list(MODEL_SEEDS),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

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
        ("most_popular_model", "most_popular_model.joblib"),
        ("cluster_bias_mf_model", "cluster_bias_mf.joblib"),
        ("cluster_popularity_model", "cluster_popularity.joblib"),
    ):
        if key in saved_artifacts:
            joblib.dump(saved_artifacts[key], output_dir / filename)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    with open(output_dir / "itemcf_timing.json", "w", encoding="utf-8") as file:
        json.dump(itemcf_timing, file, indent=2)
    print(f"Metrics written to {output_dir / 'metrics.json'}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MovieLens recommendation models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("models/v1"))
    parser.add_argument("--k-clusters", type=int, default=5)
    parser.add_argument("--itemcf-only", action="store_true", help="Fit/evaluate Item-CF and preserve other model results.")
    parser.add_argument(
        "--mf-config", type=Path, default=None,
        help="tuning.json (e.g. models/v2/tuning.json): Global MF uses global_mf.final (fixed epochs_used); "
             "if present, cluster_aware_mf.final (per-cluster early stopping on val), cluster_bias_mf.final "
             "(fixed epochs_used) and cluster_popularity.final are used and the last two are added to the "
             "evaluation. Omit to keep the previous fixed params and model set.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.itemcf_only:
        run_itemcf_pipeline(args.data_dir, args.out, args.processed_dir)
    else:
        run_training_pipeline(
            data_dir=args.data_dir,
            processed_dir=args.processed_dir,
            output_dir=args.out,
            k_clusters=args.k_clusters,
            mf_config=args.mf_config,
        )
