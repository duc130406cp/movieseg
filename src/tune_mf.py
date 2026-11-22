"""Tune Global MF on the validation split and export the chosen model for TV3.

Run:  python -m src.tune_mf                                  (all stages)
      python -m src.tune_mf --stages round2,seeds,export     (selected stages)

Stages
  round1  grid GRID_ROUND1, seed 0; rewrites mf_tuning.csv and tuning.json
  round2  grid GRID_ROUND2 minus configs already in mf_tuning.csv, seed 0; appends (round=2)
  seeds   top-N configs by single-seed val NDCG@10 rerun with seeds 0,1,2 -> mf_tuning_seeds.csv;
          final config = highest mean val NDCG@10
  export  fit the final config (seed 0, early stopping on val) and export arrays to global_mf/

Protocol (frozen evaluation rules): every model is fitted on the TRAIN split only, early
stopping and model selection use the VAL split only, and this module never reads the held-out
evaluation split. Ranking metrics use the shared evaluate() with exclusion = train and
popularity from train.
"""
import argparse
import itertools
import json
import math
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.mf import MatrixFactorization
from src.preprocessing import load_raw_movielens_metadata
from src.recsys import compute_rmse, evaluate

GRID_ROUND1: Dict[str, List[Any]] = {
    "n_factors": [16, 32, 64],
    "reg": [0.02, 0.05, 0.1],
    "lr": [0.005, 0.01],
}
GRID_ROUND2: Dict[str, List[Any]] = {
    "n_factors": [8, 16, 32],
    "reg": [0.005, 0.01, 0.02],
    "lr": [0.005, 0.01, 0.02],
}
GRID = GRID_ROUND1
MAX_EPOCHS = 60
PATIENCE = 3
SEED = 0
SELECTION_SEEDS = (0, 1, 2)
TOP_N_FOR_SEEDS = 5
K = 10
CRITERION = f"val_NDCG@{K}"
METRIC_KEYS = ("RMSE", "MAE", f"P@{K}", f"R@{K}", f"NDCG@{K}")
CSV_COLUMNS = ["round", "n_factors", "reg", "lr", "epochs_used"] + [f"val_{m}" for m in METRIC_KEYS] + ["seconds"]
SEED_CSV_COLUMNS = ["n_factors", "reg", "lr", "seed", "epochs_used", "val_RMSE", f"val_P@{K}", CRITERION, "seconds"]
ALL_STAGES = ("round1", "round2", "seeds", "export")


# ---------------------------------------------------------------- data
def load_train_val(processed_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    processed_dir = Path(processed_dir)
    train = pd.read_parquet(processed_dir / "train.parquet")
    val = pd.read_parquet(processed_dir / "val.parquet")
    return train, val


def load_movie_genres(data_dir: Path) -> Dict[int, Set[str]]:
    _, movies = load_raw_movielens_metadata(Path(data_dir))
    return {
        int(row.movie_id): set(row.genres.split("|")) - {""}
        for row in movies[["movie_id", "genres"]].itertuples(index=False)
    }


# ---------------------------------------------------------------- single run
def evaluate_on_val(
    model: MatrixFactorization,
    train: pd.DataFrame,
    val: pd.DataFrame,
    movie_genres: Mapping[int, Set[str]],
) -> Dict[str, float]:
    """Shared evaluate() on VAL: exclusion = train, popularity from train."""
    metrics = evaluate(model, train, val, k=K, popularity_train=train, movie_genres=movie_genres)
    return {f"val_{key}": float(metrics[key]) for key in METRIC_KEYS}


def first_nonfinite_epoch(history: Sequence[Mapping[str, float]]) -> Optional[int]:
    """1-based epoch where train or val RMSE first became NaN/inf, else None."""
    for record in history:
        if any(not math.isfinite(value) for key, value in record.items() if key != "epoch"):
            return int(record["epoch"])
    return None


def fit_early_stopped(train: pd.DataFrame, val: pd.DataFrame, n_factors: int, reg: float, lr: float, seed: int) -> MatrixFactorization:
    return MatrixFactorization(
        n_factors=n_factors, n_epochs=MAX_EPOCHS, lr=lr, reg=reg, random_state=seed
    ).fit(train, val_df=val, patience=PATIENCE, max_epochs=MAX_EPOCHS)


def run_config(
    train: pd.DataFrame,
    val: pd.DataFrame,
    movie_genres: Mapping[int, Set[str]],
    n_factors: int,
    reg: float,
    lr: float,
    seed: int = SEED,
) -> Dict[str, Any]:
    start = perf_counter()
    model = fit_early_stopped(train, val, n_factors, reg, lr, seed)
    row: Dict[str, Any] = {
        "n_factors": n_factors, "reg": reg, "lr": lr, "seed": seed, "epochs_used": model.epochs_used,
    }
    bad_epoch = first_nonfinite_epoch(model.history)
    row["diverged"] = bad_epoch is not None
    if bad_epoch is not None:
        row["diverged_at_epoch"] = bad_epoch
    else:
        row.update(evaluate_on_val(model, train, val, movie_genres))
    row["seconds"] = round(perf_counter() - start, 2)
    return row


# ---------------------------------------------------------------- grid helpers
def combined_grid(grids: Iterable[Mapping[str, Sequence[Any]]]) -> Dict[str, List[Any]]:
    merged: Dict[str, Set[Any]] = {}
    for grid in grids:
        for name, values in grid.items():
            merged.setdefault(name, set()).update(values)
    return {name: sorted(values) for name, values in merged.items()}


def edge_of_grid(config: Mapping[str, Any], grid: Mapping[str, Sequence[Any]] = GRID_ROUND1) -> List[str]:
    """Hyper-parameters whose chosen value is the smallest or largest value tried."""
    flags = []
    for name, values in grid.items():
        if config[name] == max(values):
            flags.append(f"{name}={config[name]} (max of grid)")
        elif config[name] == min(values):
            flags.append(f"{name}={config[name]} (min of grid)")
    if config["epochs_used"] >= MAX_EPOCHS:
        flags.append(f"epochs_used={config['epochs_used']} (hit max_epochs)")
    return flags


def pending_configs(grid: Mapping[str, Sequence[Any]], table: pd.DataFrame) -> List[Tuple[int, float, float]]:
    """Configs of ``grid`` not already present in ``table``."""
    pending = []
    for n_factors, reg, lr in itertools.product(grid["n_factors"], grid["reg"], grid["lr"]):
        done = (
            (table["n_factors"] == n_factors)
            & np.isclose(table["reg"].astype(float), reg)
            & np.isclose(table["lr"].astype(float), lr)
        ).any()
        if not done:
            pending.append((n_factors, reg, lr))
    return pending


def load_table(out_dir: Path) -> pd.DataFrame:
    table = pd.read_csv(Path(out_dir) / "mf_tuning.csv")
    if "round" not in table.columns:
        table.insert(0, "round", 1)
    return table[CSV_COLUMNS]


def save_table(table: pd.DataFrame, out_dir: Path) -> None:
    table.reindex(columns=CSV_COLUMNS).to_csv(Path(out_dir) / "mf_tuning.csv", index=False)


def _config_record(row: pd.Series, grid: Mapping[str, Sequence[Any]]) -> Dict[str, Any]:
    record = {
        "round": int(row["round"]),
        "n_factors": int(row["n_factors"]),
        "reg": float(row["reg"]),
        "lr": float(row["lr"]),
        "epochs_used": int(row["epochs_used"]),
        "val_metrics": {f"val_{m}": float(row[f"val_{m}"]) for m in METRIC_KEYS},
    }
    record["edge_of_grid"] = edge_of_grid(record, grid)
    return record


def _grids_run(summary: Mapping[str, Any]) -> List[Mapping[str, Sequence[Any]]]:
    return [summary.get("grid", GRID_ROUND1)] + ([summary["grid_round2"]] if "grid_round2" in summary else [])


def refresh_bests(summary: Dict[str, Any], table: pd.DataFrame) -> None:
    grid = combined_grid(_grids_run(summary))
    summary[f"best_by_{CRITERION}"] = _config_record(table.sort_values(CRITERION, ascending=False).iloc[0], grid)
    summary["best_by_val_RMSE"] = _config_record(table.sort_values("val_RMSE").iloc[0], grid)
    summary["grid_combined"] = grid
    summary["warnings"] = [
        {"edge_of_grid": summary[key]["edge_of_grid"], "for": key}
        for key in (f"best_by_{CRITERION}", "best_by_val_RMSE", "final")
        if key in summary and summary[key]["edge_of_grid"]
    ]


def read_summary(out_dir: Path) -> Dict[str, Any]:
    return json.loads((Path(out_dir) / "tuning.json").read_text(encoding="utf-8"))["global_mf"]


def write_summary(summary: Dict[str, Any], out_dir: Path) -> None:
    summary["updated_at"] = datetime.now().isoformat(timespec="seconds")
    (Path(out_dir) / "tuning.json").write_text(json.dumps({"global_mf": summary}, indent=2), encoding="utf-8")


def print_top5(table: pd.DataFrame, title: str) -> None:
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(f"\nTop-5 by {CRITERION} ({title}):")
        print(table.sort_values(CRITERION, ascending=False).head(5).to_string(index=False))
        print(f"\nTop-5 by val_RMSE ({title}):")
        print(table.sort_values("val_RMSE").head(5).to_string(index=False))


def _log_row(prefix: str, row: Mapping[str, Any]) -> None:
    if row["diverged"]:
        print(f"{prefix} k={row['n_factors']} reg={row['reg']} lr={row['lr']} seed={row['seed']} "
              f"DIVERGED at epoch {row['diverged_at_epoch']} ({row['seconds']:.1f}s)", flush=True)
    else:
        print(f"{prefix} k={row['n_factors']} reg={row['reg']} lr={row['lr']} seed={row['seed']} "
              f"epochs={row['epochs_used']} RMSE={row['val_RMSE']:.4f} NDCG@{K}={row[CRITERION]:.4f} "
              f"({row['seconds']:.1f}s)", flush=True)


# ---------------------------------------------------------------- stages
def run_grid_round(
    train: pd.DataFrame,
    val: pd.DataFrame,
    movie_genres: Mapping[int, Set[str]],
    out_dir: Path,
    round_no: int,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = GRID_ROUND1 if round_no == 1 else GRID_ROUND2
    if round_no == 1:
        table = pd.DataFrame(columns=CSV_COLUMNS)
        summary: Dict[str, Any] = {
            "criterion": CRITERION,
            "grid": GRID_ROUND1,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "early_stopping_metric": "val_RMSE",
            "random_state": SEED,
            "k": K,
            "protocol": "fit on train, early stopping and selection on val; evaluate() with exclusion=train, popularity=train",
        }
    else:
        table = load_table(out_dir)
        summary = read_summary(out_dir)
        summary["grid_round2"] = GRID_ROUND2

    configs = pending_configs(grid, table)
    n_full = len(list(itertools.product(*grid.values())))
    rows: List[Dict[str, Any]] = []
    diverged: List[Dict[str, Any]] = []
    start = perf_counter()
    for idx, (n_factors, reg, lr) in enumerate(configs, start=1):
        row = run_config(train, val, movie_genres, n_factors, reg, lr, seed=SEED)
        _log_row(f"[round {round_no} {idx}/{len(configs)}]", row)
        if row["diverged"]:
            diverged.append({k: row[k] for k in ("n_factors", "reg", "lr", "seed", "diverged_at_epoch")})
            continue
        row["round"] = round_no
        rows.append(row)
        table = pd.concat([table, pd.DataFrame([row]).reindex(columns=CSV_COLUMNS)], ignore_index=True)
        save_table(table, out_dir)
    seconds = round(perf_counter() - start, 1)

    for col in ("round", "n_factors", "epochs_used"):
        table[col] = table[col].astype(int)
    info = {
        "n_configs_in_grid": n_full,
        "n_skipped_already_run": n_full - len(configs),
        "n_run": len(configs),
        "n_diverged": len(diverged),
        "diverged": diverged,
        "total_seconds": seconds,
        "run_date": datetime.now().isoformat(timespec="seconds"),
    }
    summary[f"round{round_no}"] = info
    if round_no == 1:  # legacy top-level fields kept for round 1
        summary.update({"n_configs": len(rows), "total_seconds": seconds, "run_date": info["run_date"]})
    refresh_bests(summary, table)
    write_summary(summary, out_dir)

    if rows:
        print_top5(pd.DataFrame(rows).reindex(columns=CSV_COLUMNS), f"round {round_no} only")
    print_top5(table, "all rounds")
    print(f"\nRound {round_no}: ran {len(configs)} configs ({n_full - len(configs)} skipped as already run), "
          f"{len(diverged)} diverged, {seconds:.1f}s")
    for warning in summary["warnings"]:
        print(f"WARNING edge_of_grid ({warning['for']}): {', '.join(warning['edge_of_grid'])}")
    return summary


def _aggregate_seed_runs(seed_rows: pd.DataFrame) -> List[Dict[str, Any]]:
    results = []
    for (n_factors, reg, lr), group in seed_rows.groupby(["n_factors", "reg", "lr"], sort=False):
        record: Dict[str, Any] = {
            "n_factors": int(n_factors),
            "reg": float(reg),
            "lr": float(lr),
            "seeds": [int(s) for s in group["seed"]],
            "diverged_seeds": [int(s) for s in group.loc[group["diverged"], "seed"]],
            "epochs_used_per_seed": [int(e) for e in group["epochs_used"]],
            "epochs_used_median": int(np.median(group["epochs_used"])),
        }
        for col in (CRITERION, f"val_P@{K}", "val_RMSE", "epochs_used"):
            values = group[col].astype(float)
            record[f"{col}_mean"] = float(values.mean())
            record[f"{col}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        results.append(record)
    return results


def run_seed_selection(
    train: pd.DataFrame,
    val: pd.DataFrame,
    movie_genres: Mapping[int, Set[str]],
    out_dir: Path,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    table = load_table(out_dir)
    summary = read_summary(out_dir)
    candidates = table.sort_values(CRITERION, ascending=False).head(TOP_N_FOR_SEEDS)

    rows: List[Dict[str, Any]] = []
    start = perf_counter()
    total = len(candidates) * len(SELECTION_SEEDS)
    for cand in candidates.itertuples(index=False):
        for seed in SELECTION_SEEDS:
            row = run_config(train, val, movie_genres, int(cand.n_factors), float(cand.reg), float(cand.lr), seed=seed)
            rows.append(row)
            _log_row(f"[seeds {len(rows)}/{total}]", row)
            pd.DataFrame(rows).reindex(columns=SEED_CSV_COLUMNS).to_csv(out_dir / "mf_tuning_seeds.csv", index=False)
    seconds = round(perf_counter() - start, 1)

    seed_df = pd.DataFrame(rows)
    results = _aggregate_seed_runs(seed_df)
    ranked = sorted(
        (r for r in results if not r["diverged_seeds"]), key=lambda r: r[f"{CRITERION}_mean"], reverse=True
    )
    rank1 = ranked[0]
    gap = rank1[f"{CRITERION}_mean"] - ranked[1][f"{CRITERION}_mean"] if len(ranked) > 1 else float("inf")
    within_noise = bool(gap < rank1[f"{CRITERION}_std"])
    for position, record in enumerate(ranked, start=1):
        record["rank"] = position

    grid = combined_grid(_grids_run(summary))
    final = {
        "n_factors": rank1["n_factors"],
        "reg": rank1["reg"],
        "lr": rank1["lr"],
        "epochs_used": rank1["epochs_used_median"],
        "epochs_used_per_seed": rank1["epochs_used_per_seed"],
        "seeds": list(SELECTION_SEEDS),
        "val_metrics_mean_std": {
            col: {"mean": rank1[f"{col}_mean"], "std": rank1[f"{col}_std"]}
            for col in (CRITERION, f"val_P@{K}", "val_RMSE")
        },
        "selected_by": f"highest mean {CRITERION} over seeds {list(SELECTION_SEEDS)} among the top-{TOP_N_FOR_SEEDS} single-seed configs",
        "within_seed_noise": within_noise,
    }
    final["edge_of_grid"] = edge_of_grid(final, grid)
    summary["seed_selection"] = {
        "seeds": list(SELECTION_SEEDS),
        "top_n": TOP_N_FOR_SEEDS,
        "candidates_from": f"top-{TOP_N_FOR_SEEDS} by single-seed (seed {SEED}) {CRITERION} over all rounds",
        "std_ddof": 1,
        "results": ranked + [r for r in results if r["diverged_seeds"]],
        "rank1_minus_rank2": gap,
        "rank1_std": rank1[f"{CRITERION}_std"],
        "within_seed_noise": within_noise,
        "total_seconds": seconds,
        "run_date": datetime.now().isoformat(timespec="seconds"),
    }
    summary["within_seed_noise"] = within_noise
    summary["final"] = final
    summary["selection_rule"] = final["selected_by"]
    refresh_bests(summary, table)
    write_summary(summary, out_dir)

    print(f"\nSeed selection (mean ± std over seeds {list(SELECTION_SEEDS)}, ddof=1):")
    for record in ranked:
        print(
            f"  #{record['rank']} k={record['n_factors']:>2} reg={record['reg']:<5} lr={record['lr']:<5} "
            f"NDCG@{K}={record[f'{CRITERION}_mean']:.4f} ± {record[f'{CRITERION}_std']:.4f}  "
            f"P@{K}={record[f'val_P@{K}_mean']:.4f} ± {record[f'val_P@{K}_std']:.4f}  "
            f"RMSE={record['val_RMSE_mean']:.4f} ± {record['val_RMSE_std']:.4f}  "
            f"epochs={record['epochs_used_per_seed']} (median {record['epochs_used_median']})"
        )
    print(f"Selected: k={final['n_factors']} reg={final['reg']} lr={final['lr']} epochs(median)={final['epochs_used']}; "
          f"rank1-rank2 gap={gap:.5f}, rank1 std={rank1[f'{CRITERION}_std']:.5f}, within_seed_noise={within_noise}; "
          f"{seconds:.1f}s")
    for warning in summary["warnings"]:
        print(f"WARNING edge_of_grid ({warning['for']}): {', '.join(warning['edge_of_grid'])}")
    return summary


def export_best(
    train: pd.DataFrame,
    val: pd.DataFrame,
    movie_genres: Mapping[int, Set[str]],
    out_dir: Path,
) -> Path:
    """Fit the final config (seed 0, early stopping on val) on TRAIN and export arrays to global_mf/."""
    out_dir = Path(out_dir)
    summary = read_summary(out_dir)
    choice = summary.get("final") or summary[f"best_by_{CRITERION}"]
    model = fit_early_stopped(train, val, choice["n_factors"], choice["reg"], choice["lr"], SEED)
    if first_nonfinite_epoch(model.history) is not None:
        raise RuntimeError("Selected config diverged during export fit.")
    val_metrics = evaluate_on_val(model, train, val, movie_genres)
    export_dir = model.save_arrays(
        out_dir / "global_mf",
        extra_config={
            "selected_by": summary.get("selection_rule", CRITERION),
            "trained_on": "train split only (data/processed/train.parquet)",
            "early_stopping": {"metric": "val_RMSE", "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                               "note": "params.n_epochs is the max; weights are from epoch epochs_used"},
            "epochs_used_median_over_seeds": choice.get("epochs_used"),
            "val_metrics": val_metrics,
            "val_metrics_mean_std_over_seeds": choice.get("val_metrics_mean_std"),
            "within_seed_noise": summary.get("within_seed_noise"),
            "edge_of_grid": choice.get("edge_of_grid", []),
            "exported_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    reloaded = MatrixFactorization.load_arrays(export_dir)
    actual = val["rating"].to_numpy(dtype=float)
    rmse_reloaded = compute_rmse(actual, reloaded.predict(val))
    if not math.isclose(rmse_reloaded, val_metrics["val_RMSE"], abs_tol=1e-9):
        raise RuntimeError(f"Reload check failed: {rmse_reloaded} != {val_metrics['val_RMSE']}")
    print(f"Exported Global MF (k={choice['n_factors']}, reg={choice['reg']}, lr={choice['lr']}, seed={SEED}, "
          f"epochs_used={model.epochs_used}) to {export_dir}: {json.dumps(val_metrics)}")
    print(f"Reload check: val RMSE {rmse_reloaded:.10f} == {val_metrics['val_RMSE']:.10f}")
    return export_dir


# ---------------------------------------------------------------- CLI
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune Global MF on the validation split.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("models/v2"))
    parser.add_argument(
        "--stages", default=",".join(ALL_STAGES),
        help=f"Comma-separated subset of {','.join(ALL_STAGES)} (run in this order).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(ALL_STAGES)
    if unknown:
        raise SystemExit(f"Unknown stage(s): {sorted(unknown)}")
    train, val = load_train_val(args.processed_dir)
    movie_genres = load_movie_genres(args.data_dir)
    for stage in ALL_STAGES:
        if stage not in stages:
            continue
        print(f"\n=== stage {stage} ===", flush=True)
        if stage == "round1":
            run_grid_round(train, val, movie_genres, args.out, round_no=1)
        elif stage == "round2":
            run_grid_round(train, val, movie_genres, args.out, round_no=2)
        elif stage == "seeds":
            run_seed_selection(train, val, movie_genres, args.out)
        else:
            export_best(train, val, movie_genres, args.out)


if __name__ == "__main__":
    main()
