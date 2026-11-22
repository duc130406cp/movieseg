"""Tune Global MF on the validation split and export the chosen model for TV3.

Run:  python -m src.tune_mf            (grid search + export)
      python -m src.tune_mf --export-only   (re-export from an existing tuning.json)

Protocol (frozen evaluation rules): every model is fitted on the TRAIN split only, early
stopping and model selection use the VAL split only, and this module never reads the held-out
evaluation split. Ranking metrics use the shared evaluate() with exclusion = train and
popularity from train.
"""
import argparse
import itertools
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Set, Tuple

import pandas as pd

from src.mf import MatrixFactorization
from src.preprocessing import load_raw_movielens_metadata
from src.recsys import evaluate

GRID: Dict[str, List[Any]] = {
    "n_factors": [16, 32, 64],
    "reg": [0.02, 0.05, 0.1],
    "lr": [0.005, 0.01],
}
MAX_EPOCHS = 60
PATIENCE = 3
SEED = 0
K = 10
CRITERION = f"val_NDCG@{K}"
METRIC_KEYS = ("RMSE", "MAE", f"P@{K}", f"R@{K}", f"NDCG@{K}")
CSV_COLUMNS = ["n_factors", "reg", "lr", "epochs_used"] + [f"val_{m}" for m in METRIC_KEYS] + ["seconds"]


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


def evaluate_on_val(
    model: MatrixFactorization,
    train: pd.DataFrame,
    val: pd.DataFrame,
    movie_genres: Mapping[int, Set[str]],
) -> Dict[str, float]:
    """Shared evaluate() on VAL: exclusion = train, popularity from train."""
    metrics = evaluate(model, train, val, k=K, popularity_train=train, movie_genres=movie_genres)
    return {f"val_{key}": float(metrics[key]) for key in METRIC_KEYS}


def run_config(
    train: pd.DataFrame,
    val: pd.DataFrame,
    movie_genres: Mapping[int, Set[str]],
    n_factors: int,
    reg: float,
    lr: float,
) -> Dict[str, Any]:
    start = perf_counter()
    model = MatrixFactorization(
        n_factors=n_factors, n_epochs=MAX_EPOCHS, lr=lr, reg=reg, random_state=SEED
    ).fit(train, val_df=val, patience=PATIENCE, max_epochs=MAX_EPOCHS)
    row: Dict[str, Any] = {"n_factors": n_factors, "reg": reg, "lr": lr, "epochs_used": model.epochs_used}
    row.update(evaluate_on_val(model, train, val, movie_genres))
    row["seconds"] = round(perf_counter() - start, 2)
    return row


def edge_of_grid(config: Mapping[str, Any]) -> List[str]:
    """Hyper-parameters whose chosen value is the smallest or largest value tried."""
    flags = []
    for name, values in GRID.items():
        if config[name] == max(values):
            flags.append(f"{name}={config[name]} (max of grid)")
        elif config[name] == min(values):
            flags.append(f"{name}={config[name]} (min of grid)")
    if config["epochs_used"] >= MAX_EPOCHS:
        flags.append(f"epochs_used={config['epochs_used']} (hit max_epochs)")
    return flags


def _config_record(row: pd.Series) -> Dict[str, Any]:
    record = {
        "n_factors": int(row["n_factors"]),
        "reg": float(row["reg"]),
        "lr": float(row["lr"]),
        "epochs_used": int(row["epochs_used"]),
        "val_metrics": {f"val_{m}": float(row[f"val_{m}"]) for m in METRIC_KEYS},
    }
    record["edge_of_grid"] = edge_of_grid(record)
    return record


def run_grid(train: pd.DataFrame, val: pd.DataFrame, movie_genres: Mapping[int, Set[str]], out_dir: Path) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = list(itertools.product(GRID["n_factors"], GRID["reg"], GRID["lr"]))
    rows = []
    grid_start = perf_counter()
    for idx, (n_factors, reg, lr) in enumerate(configs, start=1):
        row = run_config(train, val, movie_genres, n_factors, reg, lr)
        rows.append(row)
        print(
            f"[{idx}/{len(configs)}] k={n_factors} reg={reg} lr={lr} epochs={row['epochs_used']} "
            f"RMSE={row['val_RMSE']:.4f} NDCG@{K}={row[CRITERION]:.4f} ({row['seconds']:.1f}s)",
            flush=True,
        )
        pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(out_dir / "mf_tuning.csv", index=False)
    total_seconds = perf_counter() - grid_start

    table = pd.DataFrame(rows, columns=CSV_COLUMNS)
    best_ndcg = _config_record(table.sort_values(CRITERION, ascending=False).iloc[0])
    best_rmse = _config_record(table.sort_values("val_RMSE", ascending=True).iloc[0])
    warnings = []
    if best_ndcg["edge_of_grid"]:
        warnings.append({"edge_of_grid": best_ndcg["edge_of_grid"], "for": f"best_by_{CRITERION}"})
    if best_rmse["edge_of_grid"]:
        warnings.append({"edge_of_grid": best_rmse["edge_of_grid"], "for": "best_by_val_RMSE"})

    tuning = {
        "global_mf": {
            "criterion": CRITERION,
            f"best_by_{CRITERION}": best_ndcg,
            "best_by_val_RMSE": best_rmse,
            "grid": GRID,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "early_stopping_metric": "val_RMSE",
            "random_state": SEED,
            "k": K,
            "protocol": "fit on train, early stopping and selection on val; evaluate() with exclusion=train, popularity=train",
            "n_configs": len(rows),
            "total_seconds": round(total_seconds, 1),
            "run_date": datetime.now().isoformat(timespec="seconds"),
            "warnings": warnings,
        }
    }
    (out_dir / "tuning.json").write_text(json.dumps(tuning, indent=2), encoding="utf-8")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\nTop-5 by {CRITERION}:")
        print(table.sort_values(CRITERION, ascending=False).head(5).to_string(index=False))
        print("\nTop-5 by val_RMSE:")
        print(table.sort_values("val_RMSE").head(5).to_string(index=False))
    print(f"\nGrid finished in {total_seconds:.1f}s; wrote {out_dir / 'mf_tuning.csv'} and {out_dir / 'tuning.json'}")
    for warning in warnings:
        print(f"WARNING edge_of_grid ({warning['for']}): {', '.join(warning['edge_of_grid'])}")
    return tuning


def export_best(
    train: pd.DataFrame,
    val: pd.DataFrame,
    movie_genres: Mapping[int, Set[str]],
    out_dir: Path,
) -> Path:
    """Retrain the best-by-val-NDCG config on TRAIN for exactly epochs_used epochs and export arrays."""
    out_dir = Path(out_dir)
    tuning = json.loads((out_dir / "tuning.json").read_text(encoding="utf-8"))["global_mf"]
    best = tuning[f"best_by_{CRITERION}"]
    model = MatrixFactorization(
        n_factors=best["n_factors"],
        n_epochs=best["epochs_used"],
        lr=best["lr"],
        reg=best["reg"],
        random_state=SEED,
    ).fit(train)
    val_metrics = evaluate_on_val(model, train, val, movie_genres)
    export_dir = model.save_arrays(
        out_dir / "global_mf",
        extra_config={
            "selected_by": CRITERION,
            "trained_on": "train split only (data/processed/train.parquet)",
            "val_metrics": val_metrics,
            "tuning_val_metrics": best["val_metrics"],
            "edge_of_grid": best["edge_of_grid"],
            "exported_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    print(f"Exported best Global MF to {export_dir}: {json.dumps(val_metrics)}")
    return export_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune Global MF on the validation split.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/ml-1m"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("models/v2"))
    parser.add_argument("--export-only", action="store_true", help="Skip the grid; export from existing tuning.json.")
    parser.add_argument("--skip-export", action="store_true", help="Run the grid only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train, val = load_train_val(args.processed_dir)
    movie_genres = load_movie_genres(args.data_dir)
    if not args.export_only:
        run_grid(train, val, movie_genres, args.out)
    if not args.skip_export:
        export_best(train, val, movie_genres, args.out)


if __name__ == "__main__":
    main()
