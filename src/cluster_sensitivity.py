"""Cluster sensitivity analysis (k=3 vs k=5 with n_init=50) using frozen split & evaluation protocol.

Writes strictly additive results to ``results/cluster_sensitivity.csv`` without touching
any frozen artifacts under ``models/artifacts/`` or existing ``results/*.csv`` files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from src.clustering import fit_best_clustering, profile_clusters
from src.mf import ClusterAwareMF, ClusterBiasMF, MatrixFactorization
from src.preprocessing import build_user_genre_matrix, load_raw_movielens_metadata
from src.recsys import ClusterPopularityModel, MostPopModel, evaluate
from src.train import (
    CLUSTER_ES_MAX_EPOCHS,
    CLUSTER_ES_PATIENCE,
    MODEL_SEEDS,
    load_cluster_configs,
    load_mf_config,
)


def run_cluster_sensitivity(
    data_dir: Path = Path("data/raw/ml-1m"),
    processed_dir: Path = Path("data/processed"),
    tuning_path: Path = Path("models/artifacts/tuning.json"),
    out_csv: Path = Path("results/cluster_sensitivity.csv"),
    configs_k_ninit: Tuple[Tuple[int, int], ...] = ((3, 50), (5, 50)),
) -> pd.DataFrame:
    train = pd.read_parquet(processed_dir / "train.parquet")
    val = pd.read_parquet(processed_dir / "val.parquet")
    test = pd.read_parquet(processed_dir / "test.parquet")
    eval_exclusions = pd.concat([train, val], ignore_index=True)

    _, movies = load_raw_movielens_metadata(data_dir)
    genre_profiles = build_user_genre_matrix(train, movies, normalize="l1")
    movie_genres = {
        int(row.movie_id): set(str(row.genres).split("|")) - {""}
        for row in movies[["movie_id", "genres"]].itertuples(index=False)
    }

    mf_params = load_mf_config(tuning_path if tuning_path.exists() else None)
    cluster_configs = load_cluster_configs(tuning_path if tuning_path.exists() else None)
    cmf_cfg = cluster_configs["cluster_aware_mf"]
    b1_cfg = cluster_configs["cluster_bias_mf"]
    b2_cfg = cluster_configs["cluster_popularity"]

    most_pop = MostPopModel().fit(train)
    mp_metrics, _ = evaluate(
        most_pop,
        eval_exclusions,
        test,
        k=10,
        popularity_train=train,
        movie_genres=movie_genres,
        return_per_user=True,
    )

    global_by_seed: Dict[int, Tuple[MatrixFactorization, Dict[str, float], pd.DataFrame]] = {}
    for seed in MODEL_SEEDS:
        print(f"[sensitivity] Training shared Global MF (seed={seed})...", flush=True)
        g_mf = MatrixFactorization(
            n_factors=mf_params["n_factors"],
            n_epochs=mf_params["n_epochs"],
            lr=mf_params["lr"],
            reg=mf_params["reg"],
            random_state=seed,
        ).fit(train)
        g_metrics, g_per_user = evaluate(
            g_mf,
            eval_exclusions,
            test,
            k=10,
            popularity_train=train,
            movie_genres=movie_genres,
            return_per_user=True,
        )
        global_by_seed[seed] = (g_mf, g_metrics, g_per_user)

    raw_rows: List[Dict[str, Any]] = []
    for k_clusters, n_init in configs_k_ninit:
        for seed in MODEL_SEEDS:
            print(f"[sensitivity] Fitting k={k_clusters}, n_init={n_init}, seed={seed}...", flush=True)
            _, cluster_labels = fit_best_clustering(
                genre_profiles.values,
                k=k_clusters,
                algorithm="kmeans",
                random_state=seed,
                n_init=n_init,
            )
            user_clusters = pd.Series(cluster_labels, index=genre_profiles.index, name="cluster")
            sil = float(silhouette_score(genre_profiles.values, cluster_labels))
            min_cluster_size = int(np.bincount(cluster_labels).min())
            profiles_df = profile_clusters(genre_profiles, cluster_labels, top_n_genres=3)
            has_horror_cluster = bool(
                any("Horror" in str(top_g) for top_g in profiles_df["top_genres"])
            )

            g_mf, g_metrics, g_per_user = global_by_seed[seed]
            raw_rows.append(
                {
                    "k_clusters": k_clusters,
                    "n_init": n_init,
                    "seed": seed,
                    "model": "global_mf",
                    "RMSE": g_metrics["RMSE"],
                    "MAE": g_metrics["MAE"],
                    "P@10": g_metrics["P@10"],
                    "R@10": g_metrics["R@10"],
                    "NDCG@10": g_metrics["NDCG@10"],
                    "coverage": g_metrics["coverage"],
                    "diversity": g_metrics["diversity"],
                    "novelty": g_metrics["novelty"],
                    "silhouette": sil,
                    "min_cluster_size": min_cluster_size,
                    "has_horror_cluster": has_horror_cluster,
                    "ndcg_diff_vs_ref": 0.0,
                }
            )
            raw_rows.append(
                {
                    "k_clusters": k_clusters,
                    "n_init": n_init,
                    "seed": seed,
                    "model": "most_popular",
                    "RMSE": mp_metrics["RMSE"],
                    "MAE": mp_metrics["MAE"],
                    "P@10": mp_metrics["P@10"],
                    "R@10": mp_metrics["R@10"],
                    "NDCG@10": mp_metrics["NDCG@10"],
                    "coverage": mp_metrics["coverage"],
                    "diversity": mp_metrics["diversity"],
                    "novelty": mp_metrics["novelty"],
                    "silhouette": sil,
                    "min_cluster_size": min_cluster_size,
                    "has_horror_cluster": has_horror_cluster,
                    "ndcg_diff_vs_ref": 0.0,
                }
            )

            # 1. Cluster-Aware MF
            if cmf_cfg is not None:
                c_mf = ClusterAwareMF.train_cluster_models(
                    train,
                    user_clusters=user_clusters,
                    n_factors=cmf_cfg["n_factors"],
                    n_epochs=CLUSTER_ES_MAX_EPOCHS,
                    lr=cmf_cfg["lr"],
                    reg=cmf_cfg["reg"],
                    random_state=seed,
                    global_mf=g_mf,
                    val_df=val,
                    patience=CLUSTER_ES_PATIENCE,
                    max_epochs=CLUSTER_ES_MAX_EPOCHS,
                )
            else:
                c_mf = ClusterAwareMF.train_cluster_models(
                    train, user_clusters=user_clusters, random_state=seed, global_mf=g_mf
                )
            c_metrics, _ = evaluate(
                c_mf, eval_exclusions, test, k=10, popularity_train=train,
                movie_genres=movie_genres, return_per_user=True,
            )
            raw_rows.append(
                {
                    "k_clusters": k_clusters,
                    "n_init": n_init,
                    "seed": seed,
                    "model": "cluster_aware_mf",
                    **c_metrics,
                    "silhouette": sil,
                    "min_cluster_size": min_cluster_size,
                    "has_horror_cluster": has_horror_cluster,
                    "ndcg_diff_vs_ref": c_metrics["NDCG@10"] - g_metrics["NDCG@10"],
                }
            )

            # 2. ClusterBias MF
            if b1_cfg is not None:
                cb_mf = ClusterBiasMF(
                    user_clusters=user_clusters,
                    reg_cluster=b1_cfg["lambda_c"],
                    n_factors=b1_cfg["n_factors"],
                    n_epochs=b1_cfg["n_epochs"],
                    lr=b1_cfg["lr"],
                    reg=b1_cfg["reg"],
                    random_state=seed,
                ).fit(train)
                cb_metrics, _ = evaluate(
                    cb_mf, eval_exclusions, test, k=10, popularity_train=train,
                    movie_genres=movie_genres, return_per_user=True,
                )
                raw_rows.append(
                    {
                        "k_clusters": k_clusters,
                        "n_init": n_init,
                        "seed": seed,
                        "model": "cluster_bias_mf",
                        **cb_metrics,
                        "silhouette": sil,
                        "min_cluster_size": min_cluster_size,
                        "has_horror_cluster": has_horror_cluster,
                        "ndcg_diff_vs_ref": cb_metrics["NDCG@10"] - g_metrics["NDCG@10"],
                    }
                )

            # 3. ClusterPopularity
            if b2_cfg is not None:
                c_pop = ClusterPopularityModel(w=b2_cfg["w"]).fit(train, user_clusters)
                cp_metrics, _ = evaluate(
                    c_pop, eval_exclusions, test, k=10, popularity_train=train,
                    movie_genres=movie_genres, return_per_user=True,
                )
                raw_rows.append(
                    {
                        "k_clusters": k_clusters,
                        "n_init": n_init,
                        "seed": seed,
                        "model": "cluster_popularity",
                        **cp_metrics,
                        "silhouette": sil,
                        "min_cluster_size": min_cluster_size,
                        "has_horror_cluster": has_horror_cluster,
                        "ndcg_diff_vs_ref": cp_metrics["NDCG@10"] - mp_metrics["NDCG@10"],
                    }
                )

    raw_df = pd.DataFrame(raw_rows)
    agg_cols = [
        "RMSE",
        "MAE",
        "P@10",
        "R@10",
        "NDCG@10",
        "coverage",
        "diversity",
        "novelty",
        "silhouette",
        "min_cluster_size",
        "ndcg_diff_vs_ref",
    ]
    summary_records: List[Dict[str, Any]] = []
    for (k_clusters, n_init, model), grp in raw_df.groupby(["k_clusters", "n_init", "model"], sort=False):
        rec: Dict[str, Any] = {
            "k_clusters": int(k_clusters),
            "n_init": int(n_init),
            "model": str(model),
            "n_seeds": int(len(grp)),
            "horror_cluster_seeds": int(grp["has_horror_cluster"].sum()),
        }
        for col in agg_cols:
            vals = grp[col].to_numpy(dtype=float)
            rec[f"{col}_mean"] = float(np.mean(vals))
            rec[f"{col}_std"] = 0.0 if np.all(vals == vals[0]) else float(np.std(vals, ddof=1))
        summary_records.append(rec)

    summary_df = pd.DataFrame(summary_records)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)
    print(f"Saved cluster sensitivity summary ({len(summary_df)} rows) to {out_csv}", flush=True)
    return summary_df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run k=3 vs k=5 (n_init=50) cluster sensitivity on frozen split.")
    p.add_argument("--out", type=Path, default=Path("results/cluster_sensitivity.csv"))
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cluster_sensitivity(out_csv=args.out)
