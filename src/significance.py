"""Paired significance tests on per-user ranking metrics.

Input: a long per-user DataFrame with columns ``model``, ``seed``, ``user_id`` and metric columns
(as produced by evaluate(..., return_per_user=True) and concatenated in src.train).

Method (also written to significance.json["meta"]):
  1. For each (model, user_id) the metric is averaged over seeds.
  2. Each model is paired with a reference model on the users both have a value for
     (users without a liked test item have NaN ranking metrics and are dropped).
  3. Per pair and metric: Wilcoxon signed-rank test (scipy, zero_method="pratt", two-sided),
     mean and median of the per-user difference (model - reference), 95% percentile bootstrap
     CI of the mean difference (resampling users, 1000 resamples, seed 42), share of users
     better / worse / tied, matched-pairs rank-biserial correlation, and Holm-adjusted p-values
     within each comparison group (all models x metrics compared with the same reference).
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, wilcoxon

DEFAULT_METRICS = ("P@10", "R@10", "NDCG@10")
DEFAULT_REFERENCES = ("most_popular", "global_mf")
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42
ALPHA = 0.05


def average_over_seeds(per_user: pd.DataFrame, metrics: Sequence[str] = DEFAULT_METRICS) -> pd.DataFrame:
    """Mean of each metric over seeds per (model, user_id). NaN values are ignored."""
    return per_user.groupby(["model", "user_id"])[list(metrics)].mean()


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN entries stay NaN and are not counted)."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    m = len(valid)
    if m == 0:
        return adjusted
    order = valid[np.argsort(p[valid], kind="mergesort")]
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted


def rank_biserial(diff: np.ndarray) -> float:
    """Matched-pairs rank-biserial r = (R+ - R-) / (R+ + R-) over non-zero differences (in [-1, 1])."""
    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero))
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    return float((positive - negative) / (positive + negative))


def bootstrap_mean_ci(diff: np.ndarray, n_bootstrap: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_bootstrap)
    chunk = max(1, min(n_bootstrap, 20_000_000 // max(n, 1)))
    for start in range(0, n_bootstrap, chunk):
        stop = min(n_bootstrap, start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = diff[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired_comparison(
    model_values: pd.Series,
    reference_values: pd.Series,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Paired statistics for model - reference on the users both have (index = user_id)."""
    paired = pd.concat({"model": model_values, "reference": reference_values}, axis=1, join="inner").dropna()
    diff = (paired["model"] - paired["reference"]).to_numpy(dtype=float)
    n = len(diff)
    result: Dict[str, Any] = {"n_users": int(n)}
    if n == 0:
        result.update({"note": "no paired users"})
        return result

    statistic: Optional[float]
    if np.all(diff == 0):
        statistic, p_value, note = None, 1.0, "all differences are zero; p set to 1"
    else:
        test = wilcoxon(diff, zero_method="pratt", alternative="two-sided")
        statistic, p_value, note = float(test.statistic), float(test.pvalue), None

    result.update(
        {
            "model_mean": float(paired["model"].mean()),
            "reference_mean": float(paired["reference"].mean()),
            "mean_diff": float(diff.mean()),
            "median_diff": float(np.median(diff)),
            "ci95_mean_diff": bootstrap_mean_ci(diff, n_bootstrap, seed),
            "frac_better": float(np.mean(diff > 0)),
            "frac_worse": float(np.mean(diff < 0)),
            "frac_tied": float(np.mean(diff == 0)),
            "rank_biserial": rank_biserial(diff),
            "wilcoxon_statistic": statistic,
            "p_value": p_value,
        }
    )
    if note:
        result["note"] = note
    return result


def compare_models(
    per_user: pd.DataFrame,
    references: Sequence[str] = DEFAULT_REFERENCES,
    metrics: Sequence[str] = DEFAULT_METRICS,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, List[Dict[str, Any]]]:
    """Every model vs each reference present in ``per_user``; Holm within each reference group."""
    averaged = average_over_seeds(per_user, metrics)
    models = list(dict.fromkeys(per_user["model"]))
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for reference in references:
        if reference not in models:
            continue
        rows = []
        for model in models:
            if model == reference:
                continue
            for metric in metrics:
                stats = paired_comparison(
                    averaged.loc[model, metric], averaged.loc[reference, metric], n_bootstrap, seed
                )
                rows.append({"model": model, "reference": reference, "metric": metric, **stats})
        adjusted = holm_adjust([row.get("p_value", np.nan) for row in rows])
        for row, p_holm in zip(rows, adjusted):
            row["p_holm"] = None if np.isnan(p_holm) else float(p_holm)
            row["significant_holm"] = bool(row["p_holm"] is not None and row["p_holm"] < ALPHA)
        groups[f"vs_{reference}"] = rows
    return groups


def build_significance(
    per_user: pd.DataFrame,
    references: Sequence[str] = DEFAULT_REFERENCES,
    metrics: Sequence[str] = DEFAULT_METRICS,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    meta = {
        "unit": "user (paired by user_id)",
        "seed_aggregation": "per-user metric averaged over seeds before pairing",
        "models": list(dict.fromkeys(per_user["model"])),
        "seeds": sorted(int(s) for s in per_user["seed"].unique()),
        "metrics": list(metrics),
        "references": [r for r in references if r in set(per_user["model"])],
        "difference": "model - reference (positive = model better)",
        "users": "users with at least one liked (rating >= 4) item in the evaluated split; others have NaN ranking metrics and are dropped",
        "test": "Wilcoxon signed-rank, two-sided, scipy.stats.wilcoxon(zero_method='pratt'); all-zero differences -> p = 1",
        "effect_size": "matched-pairs rank-biserial r = (R+ - R-)/(R+ + R-) over non-zero differences",
        "ci": f"95% percentile bootstrap of the mean difference, resampling users, {n_bootstrap} resamples, seed {seed}",
        "multiple_testing": "Holm step-down within each comparison group (vs_<reference>: all models x metrics)",
        "alpha": ALPHA,
        "scipy_version": scipy.__version__,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    if extra_meta:
        meta.update(extra_meta)
    return {"meta": meta, "comparisons": compare_models(per_user, references, metrics, n_bootstrap, seed)}


def write_significance(per_user: pd.DataFrame, path: Path, **kwargs: Any) -> Dict[str, Any]:
    """Compute significance results and write them as JSON to ``path``."""
    result = build_significance(per_user, **kwargs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False, default=_json_default), encoding="utf-8")
    return result


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")
