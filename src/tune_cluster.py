"""Tune the cluster-based models on the validation split.

Run:  python -m src.tune_cluster --stages cluster_mf,cluster_bias,cluster_pop

Stages
  cluster_mf    (A)  Cluster-Aware MF: ONE shared (n_factors, reg, lr) for every cluster model,
                     grid on seed 0, top-3 rerun with seeds 0,1,2 -> cluster_mf_tuning.csv,
                     tuning.json["cluster_aware_mf"].
  cluster_bias  (B1) ClusterBiasMF: base (n_factors, reg, lr) = tuning.json global_mf.final, grid
                     over lambda_c on seed 0, top-2 rerun with 3 seeds -> b1_tuning.csv,
                     tuning.json["cluster_bias_mf"].
  cluster_pop   (B2) ClusterPopularityModel: w grid x seeds 0,1,2 -> b2_tuning.csv,
                     tuning.json["cluster_popularity"].

Protocol (frozen evaluation rules): models and clusterings are fitted on the TRAIN split only;
early stopping and selection use the VAL split only (shared evaluate(), exclusion = train,
popularity = train); this module never reads the held-out evaluation split. Clustering is the one
used by src/train.py: KMeans k=5 on the l1-normalised genre profile built from train,
random_state = seed. The tuning.json key "global_mf" is read, never written.
"""
import argparse
import itertools
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.clustering import fit_best_clustering
from src.mf import ClusterAwareMF, ClusterBiasMF, MatrixFactorization
from src.preprocessing import build_user_genre_matrix, load_raw_movielens_metadata
from src.recsys import ClusterPopularityModel
from src.tune_mf import (
    CRITERION,
    K,
    MAX_EPOCHS,
    METRIC_KEYS,
    PATIENCE,
    edge_of_grid,
    evaluate_on_val,
    first_nonfinite_epoch,
    load_train_val,
)

SEEDS = (0, 1, 2)
GRID_SEED = 0
K_CLUSTERS = 5
CMF_GRID: Dict[str, List[Any]] = {"n_factors": [8, 16, 32], "reg": [0.005, 0.01, 0.02, 0.05], "lr": [0.005, 0.01]}
CMF_TOP_N = 3
B1_GRID: Dict[str, List[Any]] = {"lambda_c": [0.005, 0.02, 0.05, 0.1, 0.5, 2.0]}
B1_TOP_N = 2
B2_GRID: Dict[str, List[Any]] = {"w": [0.0, 0.25, 0.5, 0.75, 1.0]}
B2_REFERENCE = {"w": 0.75, CRITERION: 0.115, "source": "team plan (approximate)"}
VAL_COLS = [f"val_{m}" for m in METRIC_KEYS]
ALL_STAGES = ("cluster_mf", "cluster_bias", "cluster_pop")
PROTOCOL = "fit on train, early stopping and selection on val; evaluate() with exclusion=train, popularity=train"
CLUSTERING = "KMeans k=5 on l1-normalised user genre profiles from train (as src/train.py), random_state = seed"


class Context:
    """Data plus per-seed caches of the clustering and of the fallback Global MF."""

    def __init__(self, train: pd.DataFrame, val: pd.DataFrame, movies: pd.DataFrame, global_final: Mapping[str, Any]):
        self.train = train
        self.val = val
        self.movies = movies
        self.movie_genres = {
            int(row.movie_id): set(row.genres.split("|")) - {""}
            for row in movies[["movie_id", "genres"]].itertuples(index=False)
        }
        self.global_final = dict(global_final)
        self._profiles: Optional[pd.DataFrame] = None
        self._clusters: Dict[int, pd.Series] = {}
        self._global: Dict[int, MatrixFactorization] = {}

    def clusters(self, seed: int) -> pd.Series:
        if seed not in self._clusters:
            if self._profiles is None:
                self._profiles = build_user_genre_matrix(self.train, self.movies, normalize="l1")
            _, labels = fit_best_clustering(self._profiles.values, k=K_CLUSTERS, algorithm="kmeans", random_state=seed)
            self._clusters[seed] = pd.Series(labels, index=self._profiles.index, name="cluster")
        return self._clusters[seed]

    def global_mf(self, seed: int) -> MatrixFactorization:
        """Tuned Global MF (global_mf.final, fixed epochs_used), the fallback of Cluster-Aware MF."""
        if seed not in self._global:
            g = self.global_final
            self._global[seed] = MatrixFactorization(
                n_factors=g["n_factors"], n_epochs=g["epochs_used"], lr=g["lr"], reg=g["reg"], random_state=seed
            ).fit(self.train)
        return self._global[seed]

    def evaluate(self, model) -> Dict[str, float]:
        return evaluate_on_val(model, self.train, self.val, self.movie_genres)


# ---------------------------------------------------------------- shared helpers
def read_tuning(out_dir: Path) -> Dict[str, Any]:
    path = Path(out_dir) / "tuning.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_tuning_key(out_dir: Path, key: str, value: Dict[str, Any]) -> None:
    """Replace one top-level key of tuning.json, leaving every other key untouched."""
    if key == "global_mf":
        raise ValueError("tune_cluster never writes the global_mf key")
    data = read_tuning(out_dir)
    data[key] = value
    (Path(out_dir) / "tuning.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_global_final(out_dir: Path) -> Dict[str, Any]:
    data = read_tuning(out_dir)
    if "global_mf" not in data or "final" not in data["global_mf"]:
        raise SystemExit("tuning.json has no global_mf.final; run python -m src.tune_mf first.")
    final = data["global_mf"]["final"]
    return {k: final[k] for k in ("n_factors", "reg", "lr", "epochs_used")} | {
        "val_metrics_mean_std": final.get("val_metrics_mean_std", {})
    }


def summarize_seeds(rows: pd.DataFrame, keys: Sequence[str]) -> Tuple[List[Dict[str, Any]], float, bool]:
    """mean/std (ddof=1) over seeds per config, ranked by mean val NDCG@10; (ranked, gap, within_noise)."""
    results = []
    for values, group in rows.groupby(list(keys), sort=False):
        values = values if isinstance(values, tuple) else (values,)
        record: Dict[str, Any] = {k: (int(v) if k == "n_factors" else float(v)) for k, v in zip(keys, values)}
        record["seeds"] = [int(s) for s in group["seed"]]
        if "epochs_used" in group:
            record["epochs_used_per_seed"] = [str(e) for e in group["epochs_used"]]
        for col in (CRITERION, f"val_P@{K}", f"val_R@{K}", "val_RMSE"):
            vals = group[col].astype(float)
            record[f"{col}_mean"] = float(vals.mean())
            record[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        results.append(record)
    ranked = sorted(results, key=lambda r: r[f"{CRITERION}_mean"], reverse=True)
    for position, record in enumerate(ranked, start=1):
        record["rank"] = position
    gap = ranked[0][f"{CRITERION}_mean"] - ranked[1][f"{CRITERION}_mean"] if len(ranked) > 1 else float("inf")
    return ranked, float(gap), bool(gap < ranked[0][f"{CRITERION}_std"])


def mean_std(record: Mapping[str, Any]) -> Dict[str, Dict[str, float]]:
    return {
        col: {"mean": record[f"{col}_mean"], "std": record[f"{col}_std"]}
        for col in (CRITERION, f"val_P@{K}", f"val_R@{K}", "val_RMSE")
    }


def print_seed_table(title: str, ranked: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> None:
    print(f"\n{title} (mean ± std over seeds {list(SEEDS)}, ddof=1):")
    for r in ranked:
        label = " ".join(f"{k}={r[k]}" for k in keys)
        epochs = f" epochs={r['epochs_used_per_seed']}" if "epochs_used_per_seed" in r else ""
        print(f"  #{r['rank']} {label}  NDCG@{K}={r[f'{CRITERION}_mean']:.4f} ± {r[f'{CRITERION}_std']:.4f}  "
              f"P@{K}={r[f'val_P@{K}_mean']:.4f} ± {r[f'val_P@{K}_std']:.4f}  "
              f"RMSE={r['val_RMSE_mean']:.4f} ± {r['val_RMSE_std']:.4f}{epochs}", flush=True)


def print_top(table: pd.DataFrame, title: str, n: int = 5) -> None:
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(f"\n{title} — top-{n} by {CRITERION}:")
        print(table.sort_values(CRITERION, ascending=False).head(n).to_string(index=False), flush=True)


# ---------------------------------------------------------------- A: Cluster-Aware MF
CMF_COLUMNS = ["stage", "seed", "n_factors", "reg", "lr", "epochs_used", "epochs_max", "n_cluster_models"] + VAL_COLS + ["seconds"]


def run_cluster_mf(ctx: Context, n_factors: int, reg: float, lr: float, seed: int) -> Dict[str, Any]:
    start = perf_counter()
    gmf = ctx.global_mf(seed)
    model = ClusterAwareMF.train_cluster_models(
        ctx.train, ctx.clusters(seed), n_factors=n_factors, n_epochs=MAX_EPOCHS, lr=lr, reg=reg,
        random_state=seed, global_mf=gmf, val_df=ctx.val, patience=PATIENCE, max_epochs=MAX_EPOCHS,
    )
    epochs = [model.cluster_epochs_used[c] for c in sorted(model.cluster_epochs_used)]
    row: Dict[str, Any] = {
        "seed": seed, "n_factors": n_factors, "reg": reg, "lr": lr,
        "epochs_used": "|".join(str(e) for e in epochs), "epochs_max": max(epochs) if epochs else 0,
        "n_cluster_models": len(epochs),
    }
    row["diverged"] = any(first_nonfinite_epoch(m.history) is not None for m in model.cluster_mf_models.values())
    if not row["diverged"]:
        row.update(ctx.evaluate(model))
    row["seconds"] = round(perf_counter() - start, 2)
    return row


def stage_cluster_mf(ctx: Context, out_dir: Path) -> Dict[str, Any]:
    stage_start = perf_counter()
    rows, diverged = [], []
    configs = list(itertools.product(CMF_GRID["n_factors"], CMF_GRID["reg"], CMF_GRID["lr"]))
    csv_path = Path(out_dir) / "cluster_mf_tuning.csv"

    def record(row: Dict[str, Any], stage: str, prefix: str) -> None:
        row["stage"] = stage
        if row["diverged"]:
            diverged.append({k: row[k] for k in ("stage", "seed", "n_factors", "reg", "lr")})
            print(f"{prefix} k={row['n_factors']} reg={row['reg']} lr={row['lr']} seed={row['seed']} DIVERGED", flush=True)
            return
        rows.append(row)
        pd.DataFrame(rows).reindex(columns=CMF_COLUMNS).to_csv(csv_path, index=False)
        print(f"{prefix} k={row['n_factors']} reg={row['reg']} lr={row['lr']} seed={row['seed']} "
              f"epochs={row['epochs_used']} RMSE={row['val_RMSE']:.4f} NDCG@{K}={row[CRITERION]:.4f} ({row['seconds']:.1f}s)",
              flush=True)

    for idx, (n_factors, reg, lr) in enumerate(configs, start=1):
        record(run_cluster_mf(ctx, n_factors, reg, lr, GRID_SEED), "grid", f"[A grid {idx}/{len(configs)}]")
    grid_table = pd.DataFrame([r for r in rows if r["stage"] == "grid"]).reindex(columns=CMF_COLUMNS)
    grid_seconds = perf_counter() - stage_start
    print_top(grid_table, "A Cluster-Aware MF grid (seed 0)")

    seed_start = perf_counter()
    top = grid_table.sort_values(CRITERION, ascending=False).head(CMF_TOP_N)
    n_runs = len(top) * len(SEEDS)
    for cand in top.itertuples(index=False):
        for seed in SEEDS:
            record(run_cluster_mf(ctx, int(cand.n_factors), float(cand.reg), float(cand.lr), seed), "seeds",
                   f"[A seeds {sum(r['stage'] == 'seeds' for r in rows) + 1}/{n_runs}]")
    seed_rows = pd.DataFrame([r for r in rows if r["stage"] == "seeds"])
    ranked, gap, within_noise = summarize_seeds(seed_rows, ["n_factors", "reg", "lr"])
    print_seed_table("A Cluster-Aware MF seed selection", ranked, ["n_factors", "reg", "lr"])

    best = ranked[0]
    epochs_max = int(seed_rows[(seed_rows["n_factors"] == best["n_factors"]) & np.isclose(seed_rows["reg"], best["reg"])
                               & np.isclose(seed_rows["lr"], best["lr"])]["epochs_max"].max())
    final = {
        "n_factors": best["n_factors"], "reg": best["reg"], "lr": best["lr"],
        "cluster_epochs_used_per_seed": dict(zip([str(s) for s in best["seeds"]], best["epochs_used_per_seed"])),
        "epochs_used": epochs_max,
        "val_metrics_mean_std": mean_std(best),
        "within_seed_noise": within_noise,
        "selected_by": f"highest mean {CRITERION} over seeds {list(SEEDS)} among the top-{CMF_TOP_N} seed-{GRID_SEED} configs",
        "train_py_usage": "cluster models early-stop on val per cluster (max_epochs, patience); fallback = tuned global_mf",
    }
    final["edge_of_grid"] = edge_of_grid(final, CMF_GRID)
    best_rmse = grid_table.sort_values("val_RMSE").iloc[0]
    summary = {
        "model": "ClusterAwareMF",
        "shared_params": "ONE (n_factors, reg, lr) shared by every cluster model",
        "clustering": CLUSTERING,
        "fallback": {
            "rule": "cluster with < 100 train ratings -> no own model; user/item unknown to the cluster model -> global model",
            "global_mf": {k: ctx.global_final[k] for k in ("n_factors", "reg", "lr", "epochs_used")},
            "note": "fallback Global MF = tuning.json global_mf.final trained for fixed epochs_used",
        },
        "early_stopping": "each cluster model on val RMSE of the users in that cluster",
        "criterion": CRITERION, "grid": CMF_GRID, "grid_seed": GRID_SEED,
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "protocol": PROTOCOL,
        f"best_by_{CRITERION}_seed{GRID_SEED}": grid_table.sort_values(CRITERION, ascending=False).iloc[0][CMF_COLUMNS[2:-1]].to_dict(),
        f"best_by_val_RMSE_seed{GRID_SEED}": best_rmse[CMF_COLUMNS[2:-1]].to_dict(),
        "seed_selection": {"seeds": list(SEEDS), "top_n": CMF_TOP_N, "std_ddof": 1, "results": ranked,
                           "rank1_minus_rank2": gap, "rank1_std": ranked[0][f"{CRITERION}_std"],
                           "within_seed_noise": within_noise},
        "final": final,
        "within_seed_noise": within_noise,
        "warnings": [{"edge_of_grid": final["edge_of_grid"], "for": "final"}] if final["edge_of_grid"] else [],
        "diverged": diverged,
        "seconds": {"grid": round(grid_seconds, 1), "seeds": round(perf_counter() - seed_start, 1)},
        "run_date": datetime.now().isoformat(timespec="seconds"),
    }
    write_tuning_key(out_dir, "cluster_aware_mf", _jsonable(summary))
    _print_final("A cluster_aware_mf", final, gap, within_noise)
    return summary


# ---------------------------------------------------------------- B1: ClusterBiasMF
B1_COLUMNS = ["stage", "seed", "lambda_c", "n_factors", "reg", "lr", "epochs_used"] + VAL_COLS + ["seconds"]


def run_cluster_bias(ctx: Context, lambda_c: float, seed: int) -> Dict[str, Any]:
    start = perf_counter()
    g = ctx.global_final
    model = ClusterBiasMF(
        user_clusters=ctx.clusters(seed), reg_cluster=lambda_c, n_factors=g["n_factors"], n_epochs=MAX_EPOCHS,
        lr=g["lr"], reg=g["reg"], random_state=seed,
    ).fit(ctx.train, val_df=ctx.val, patience=PATIENCE, max_epochs=MAX_EPOCHS)
    row: Dict[str, Any] = {"seed": seed, "lambda_c": lambda_c, "n_factors": g["n_factors"], "reg": g["reg"],
                           "lr": g["lr"], "epochs_used": model.epochs_used}
    row["diverged"] = first_nonfinite_epoch(model.history) is not None
    if not row["diverged"]:
        row.update(ctx.evaluate(model))
    row["seconds"] = round(perf_counter() - start, 2)
    return row


def stage_cluster_bias(ctx: Context, out_dir: Path) -> Dict[str, Any]:
    stage_start = perf_counter()
    rows, diverged = [], []
    csv_path = Path(out_dir) / "b1_tuning.csv"

    def record(row: Dict[str, Any], stage: str, prefix: str) -> None:
        row["stage"] = stage
        if row["diverged"]:
            diverged.append({k: row[k] for k in ("stage", "seed", "lambda_c")})
            print(f"{prefix} lambda_c={row['lambda_c']} seed={row['seed']} DIVERGED", flush=True)
            return
        rows.append(row)
        pd.DataFrame(rows).reindex(columns=B1_COLUMNS).to_csv(csv_path, index=False)
        print(f"{prefix} lambda_c={row['lambda_c']} seed={row['seed']} epochs={row['epochs_used']} "
              f"RMSE={row['val_RMSE']:.4f} NDCG@{K}={row[CRITERION]:.4f} ({row['seconds']:.1f}s)", flush=True)

    for idx, lambda_c in enumerate(B1_GRID["lambda_c"], start=1):
        record(run_cluster_bias(ctx, lambda_c, GRID_SEED), "grid", f"[B1 grid {idx}/{len(B1_GRID['lambda_c'])}]")
    grid_table = pd.DataFrame([r for r in rows if r["stage"] == "grid"]).reindex(columns=B1_COLUMNS)
    grid_seconds = perf_counter() - stage_start
    print_top(grid_table, "B1 ClusterBiasMF grid (seed 0)", n=len(grid_table))

    seed_start = perf_counter()
    top = grid_table.sort_values(CRITERION, ascending=False).head(B1_TOP_N)
    n_runs = len(top) * len(SEEDS)
    for cand in top.itertuples(index=False):
        for seed in SEEDS:
            record(run_cluster_bias(ctx, float(cand.lambda_c), seed), "seeds",
                   f"[B1 seeds {sum(r['stage'] == 'seeds' for r in rows) + 1}/{n_runs}]")
    seed_rows = pd.DataFrame([r for r in rows if r["stage"] == "seeds"])
    ranked, gap, within_noise = summarize_seeds(seed_rows, ["lambda_c"])
    print_seed_table("B1 ClusterBiasMF seed selection", ranked, ["lambda_c"])

    best = ranked[0]
    epochs = [int(e) for e in best["epochs_used_per_seed"]]
    final = {
        "lambda_c": best["lambda_c"],
        "n_factors": ctx.global_final["n_factors"], "reg": ctx.global_final["reg"], "lr": ctx.global_final["lr"],
        "epochs_used": int(np.median(epochs)), "epochs_used_per_seed": epochs,
        "val_metrics_mean_std": mean_std(best),
        "within_seed_noise": within_noise,
        "selected_by": f"highest mean {CRITERION} over seeds {list(SEEDS)} among the top-{B1_TOP_N} seed-{GRID_SEED} lambda_c",
        "train_py_usage": "fixed epochs_used (median over seeds), no early stopping",
    }
    final["edge_of_grid"] = edge_of_grid(final, B1_GRID)
    global_ms = ctx.global_final.get("val_metrics_mean_std", {})
    h2 = {
        "question": "does b_{c,i} lower val RMSE vs Global MF (same base params)?",
        "cluster_bias_mf_val_RMSE": final["val_metrics_mean_std"]["val_RMSE"],
        "global_mf_val_RMSE": global_ms.get("val_RMSE"),
        "cluster_bias_mf_val_NDCG@10": final["val_metrics_mean_std"][CRITERION],
        "global_mf_val_NDCG@10": global_ms.get(CRITERION),
        "rmse_by_lambda_c_seed0": {str(r.lambda_c): float(r.val_RMSE) for r in grid_table.itertuples(index=False)},
    }
    summary = {
        "model": "ClusterBiasMF (B1): r = mu + b_u + b_i + b_{c(u),i} + p_u.q_i",
        "base_params": {k: ctx.global_final[k] for k in ("n_factors", "reg", "lr")} | {"source": "tuning.json global_mf.final"},
        "clustering": CLUSTERING,
        "criterion": CRITERION, "grid": B1_GRID, "grid_seed": GRID_SEED,
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "early_stopping_metric": "val_RMSE", "protocol": PROTOCOL,
        "seed_selection": {"seeds": list(SEEDS), "top_n": B1_TOP_N, "std_ddof": 1, "results": ranked,
                           "rank1_minus_rank2": gap, "rank1_std": ranked[0][f"{CRITERION}_std"],
                           "within_seed_noise": within_noise},
        "final": final,
        "h2": h2,
        "within_seed_noise": within_noise,
        "warnings": [{"edge_of_grid": final["edge_of_grid"], "for": "final"}] if final["edge_of_grid"] else [],
        "diverged": diverged,
        "seconds": {"grid": round(grid_seconds, 1), "seeds": round(perf_counter() - seed_start, 1)},
        "run_date": datetime.now().isoformat(timespec="seconds"),
    }
    write_tuning_key(out_dir, "cluster_bias_mf", _jsonable(summary))
    _print_final("B1 cluster_bias_mf", final, gap, within_noise)
    return summary


# ---------------------------------------------------------------- B2: ClusterPopularityModel
B2_COLUMNS = ["seed", "w"] + VAL_COLS + ["seconds"]


def stage_cluster_pop(ctx: Context, out_dir: Path) -> Dict[str, Any]:
    stage_start = perf_counter()
    rows = []
    for seed in SEEDS:
        clusters = ctx.clusters(seed)
        for w in B2_GRID["w"]:
            start = perf_counter()
            model = ClusterPopularityModel(w=w).fit(ctx.train, clusters)
            row = {"seed": seed, "w": w, **ctx.evaluate(model), "seconds": round(perf_counter() - start, 2)}
            rows.append(row)
            pd.DataFrame(rows).reindex(columns=B2_COLUMNS).to_csv(Path(out_dir) / "b2_tuning.csv", index=False)
            print(f"[B2 {len(rows)}/{len(SEEDS) * len(B2_GRID['w'])}] w={w} seed={seed} "
                  f"P@{K}={row[f'val_P@{K}']:.4f} NDCG@{K}={row[CRITERION]:.4f} ({row['seconds']:.1f}s)", flush=True)
    table = pd.DataFrame(rows)
    ranked, gap, within_noise = summarize_seeds(table, ["w"])
    print_seed_table("B2 ClusterPopularity", ranked, ["w"])

    best = ranked[0]
    final = {
        "w": best["w"],
        "val_metrics_mean_std": mean_std(best),
        "within_seed_noise": within_noise,
        "selected_by": f"highest mean {CRITERION} over seeds {list(SEEDS)}",
        "train_py_usage": "fit on train with the seed's clustering",
    }
    boundary = []
    if best["w"] in (min(B2_GRID["w"]), max(B2_GRID["w"])):
        boundary.append(f"w={best['w']} is a bound of [0, 1] (cannot be extended)")
    ours_at_ref = next((r for r in ranked if np.isclose(r["w"], B2_REFERENCE["w"])), None)
    summary = {
        "model": "ClusterPopularityModel (B2): w * cluster like-share + (1 - w) * global like-share",
        "clustering": CLUSTERING, "criterion": CRITERION, "grid": B2_GRID, "seeds": list(SEEDS), "protocol": PROTOCOL,
        "results": ranked,
        "rank1_minus_rank2": gap, "rank1_std": ranked[0][f"{CRITERION}_std"],
        "final": final,
        "within_seed_noise": within_noise,
        "reference": B2_REFERENCE | {
            "ours_mean": None if ours_at_ref is None else ours_at_ref[f"{CRITERION}_mean"],
            "ours_std": None if ours_at_ref is None else ours_at_ref[f"{CRITERION}_std"],
        },
        "warnings": [{"boundary": boundary, "for": "final"}] if boundary else [],
        "seconds": round(perf_counter() - stage_start, 1),
        "run_date": datetime.now().isoformat(timespec="seconds"),
    }
    write_tuning_key(out_dir, "cluster_popularity", _jsonable(summary))
    _print_final("B2 cluster_popularity", final, gap, within_noise)
    if ours_at_ref is not None:
        print(f"Reference: w={B2_REFERENCE['w']} val NDCG@{K} ~ {B2_REFERENCE[CRITERION]} ; ours "
              f"{ours_at_ref[f'{CRITERION}_mean']:.4f} ± {ours_at_ref[f'{CRITERION}_std']:.4f}")
    return summary


# ---------------------------------------------------------------- misc
def _print_final(name: str, final: Mapping[str, Any], gap: float, within_noise: bool) -> None:
    flags = final.get("edge_of_grid") or []
    print(f"Selected {name}: " + ", ".join(f"{k}={final[k]}" for k in ("n_factors", "reg", "lr", "lambda_c", "w", "epochs_used") if k in final)
          + f"; rank1-rank2 gap={gap:.5f}, within_seed_noise={within_noise}"
          + (f"; WARNING edge_of_grid: {', '.join(flags)}" if flags else ""), flush=True)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune cluster-based models on the validation split.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("models/v2"))
    parser.add_argument("--stages", default=",".join(ALL_STAGES),
                        help=f"Comma-separated subset of {','.join(ALL_STAGES)}.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(ALL_STAGES)
    if unknown:
        raise SystemExit(f"Unknown stage(s): {sorted(unknown)}")
    train, val = load_train_val(args.processed_dir)
    _, movies = load_raw_movielens_metadata(Path(args.data_dir))
    ctx = Context(train, val, movies, load_global_final(args.out))
    runners = {"cluster_mf": stage_cluster_mf, "cluster_bias": stage_cluster_bias, "cluster_pop": stage_cluster_pop}
    for stage in ALL_STAGES:
        if stage in stages:
            print(f"\n=== stage {stage} ===", flush=True)
            start = perf_counter()
            runners[stage](ctx, args.out)
            print(f"=== stage {stage} done in {perf_counter() - start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
