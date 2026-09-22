"""
Comprehensive evaluation metrics:
- Accuracy, Macro-F1, Micro-F1 (overall, and separated for Core Nodes vs Boundary Nodes)
- PR-AUC, Recall (critical for imbalanced financial fraud datasets like Elliptic)
- Dirichlet Energy tracking
"""

from typing import Dict, Any, Optional
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, auc, recall_score
from src.analysis.dirichlet_energy import compute_localized_dirichlet_energy


def evaluate_predictions(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    boundary_mask: Optional[torch.Tensor] = None,
    is_binary: bool = False,
) -> Dict[str, float]:
    """
    Evaluates predictions on the masked subset of nodes.
    Separates metrics for overall, core nodes, and boundary nodes.

    Args:
        logits: Model output logits [N, C]
        labels: Ground truth labels [N]
        mask: Evaluation mask (e.g. val_mask or test_mask) [N]
        boundary_mask: Boolean tensor [N], True for boundary nodes
        is_binary: Whether task is binary classification (e.g. fraud detection)

    Returns:
        Dictionary of computed metric scores.
    """
    if mask.sum().item() == 0:
        return {}

    probs = torch.softmax(logits, dim=-1)
    preds = probs.argmax(dim=-1)

    y_true = labels[mask].cpu().numpy()
    y_pred = preds[mask].cpu().numpy()

    metrics: Dict[str, float] = {}

    # Overall metrics
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["micro_f1"] = float(f1_score(y_true, y_pred, average="micro", zero_division=0))

    if is_binary and logits.size(-1) == 2:
        y_score = probs[mask, 1].detach().cpu().numpy()
        precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_score)
        metrics["pr_auc"] = float(auc(recall_vals, precision_vals))
        metrics["recall_illicit"] = float(recall_score(y_true, y_pred, zero_division=0))

    # Stratified metrics: Boundary vs Core
    if boundary_mask is not None:
        boundary_eval_mask = mask & boundary_mask
        core_eval_mask = mask & (~boundary_mask)

        if boundary_eval_mask.sum().item() > 0:
            b_true = labels[boundary_eval_mask].cpu().numpy()
            b_pred = preds[boundary_eval_mask].cpu().numpy()
            metrics["boundary_acc"] = float(accuracy_score(b_true, b_pred))
            metrics["boundary_macro_f1"] = float(f1_score(b_true, b_pred, average="macro", zero_division=0))
        else:
            metrics["boundary_acc"] = 0.0
            metrics["boundary_macro_f1"] = 0.0

        if core_eval_mask.sum().item() > 0:
            c_true = labels[core_eval_mask].cpu().numpy()
            c_pred = preds[core_eval_mask].cpu().numpy()
            metrics["core_acc"] = float(accuracy_score(c_true, c_pred))
            metrics["core_macro_f1"] = float(f1_score(c_true, c_pred, average="macro", zero_division=0))
        else:
            metrics["core_acc"] = 0.0
            metrics["core_macro_f1"] = 0.0

    return metrics


def evaluate_with_dirichlet(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    boundary_mask: Optional[torch.Tensor] = None,
    is_binary: bool = False,
) -> Dict[str, float]:
    """
    Runs model evaluation and appends localized Dirichlet energy.
    """
    model.eval()
    with torch.no_grad():
        logits, embeddings = model(x, edge_index, return_embeddings=True)
        results = evaluate_predictions(logits, labels, mask, boundary_mask, is_binary=is_binary)

        if embeddings is not None and boundary_mask is not None:
            energy_dict = compute_localized_dirichlet_energy(embeddings, edge_index, boundary_mask)
            results.update(energy_dict)

    return results
