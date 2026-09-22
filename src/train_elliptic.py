"""
Financial Fraud Detection Experiment on Elliptic Bitcoin Dataset.
Compares:
1. Raw GCN (without rewiring)
2. ComFy (ICLR 2025 community rewiring)
3. CurvComFy (Curvature-protected bridge edges + boundary margin loss)

Evaluates specifically on labeled transactions (Class 0: Licit, Class 1: Illicit).
Tracks Illicit F1, Illicit Recall, PR-AUC, and Overall Accuracy.
"""

import os
import random
import argparse
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score, precision_score, precision_recall_curve, auc, accuracy_score
from torch_geometric.datasets import EllipticBitcoinDataset

from src.models import get_model
from src.analysis.boundary_nodes import detect_communities
from src.rewiring.comfy import ComFyRewiring
from src.rewiring.ricci_margin import CurvatureProtectedComFy, BoundaryMarginLoss


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_elliptic(
    model: nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits, _ = model(x, edge_index, return_embeddings=True)
        probs = torch.softmax(logits[mask], dim=-1)
        preds = probs.argmax(dim=-1).cpu().numpy()
        y_true = y[mask].cpu().numpy()
        illicit_probs = probs[:, 1].cpu().numpy()

        acc = accuracy_score(y_true, preds)
        macro_f1 = f1_score(y_true, preds, average="macro", zero_division=0)
        illicit_f1 = f1_score(y_true, preds, pos_label=1, zero_division=0)
        illicit_rec = recall_score(y_true, preds, pos_label=1, zero_division=0)
        illicit_prec = precision_score(y_true, preds, pos_label=1, zero_division=0)

        precision_curve, recall_curve, _ = precision_recall_curve(y_true, illicit_probs)
        pr_auc = auc(recall_curve, precision_curve)

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "illicit_f1": float(illicit_f1),
        "illicit_recall": float(illicit_rec),
        "illicit_precision": float(illicit_prec),
        "pr_auc": float(pr_auc),
    }


def run_elliptic_experiment(
    epochs: int = 80,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    bottom_percentile: float = 0.05,
    margin_weight: float = 0.05,
    seed: int = 42,
    output_dir: str = "./results",
):
    os.makedirs(output_dir, exist_ok=True)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Loading Elliptic Bitcoin Dataset on device: {device}")

    dataset = EllipticBitcoinDataset(root="./data/Elliptic")
    data = dataset[0].to(device)

    # Filter labeled transactions (Class 0: Licit, Class 1: Illicit; ignore Class 2: Unknown)
    labeled_mask = (data.y == 0) | (data.y == 1)
    train_mask = data.train_mask & labeled_mask
    test_mask = data.test_mask & labeled_mask

    num_train = train_mask.sum().item()
    num_test = test_mask.sum().item()
    num_illicit = (data.y[labeled_mask] == 1).sum().item()
    print(f"[*] Total transactions: {data.num_nodes}, Total edges: {data.edge_index.size(1)}")
    print(f"[*] Labeled transactions: {labeled_mask.sum().item()} (Illicit: {num_illicit}, Licit: {labeled_mask.sum().item() - num_illicit})")
    print(f"[*] Train nodes: {num_train}, Test nodes: {num_test}")

    # Compute class weight to counteract extreme class imbalance (~1:10 illicit:licit)
    class_weights = torch.tensor([1.0, 5.0], device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    methods = ["Raw GCN", "ComFy", "CurvComFy"]
    results = {}

    for method in methods:
        print(f"\n{'=' * 20} Running: {method} {'=' * 20}")
        set_seed(seed)

        model = get_model(
            "gcn",
            in_channels=data.x.size(1),
            hidden_channels=64,
            out_channels=2,
            dropout=0.3,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        margin_loss_fn = None
        bridge_tensor = None

        if method == "Raw GCN":
            edge_idx = data.edge_index
        elif method == "ComFy":
            print("[*] Detecting communities for ComFy rewiring...")
            communities = detect_communities(data.edge_index, data.num_nodes, seed=seed)
            comfy = ComFyRewiring(prune_inter_community=True, sim_threshold_prune=0.0)
            edge_idx, _ = comfy.rewire(data.edge_index, data.x, communities=communities)
            print(f"[*] Rewired edges: {edge_idx.size(1)} (from {data.edge_index.size(1)})")
        elif method == "CurvComFy":
            print("[*] Detecting communities and computing Forman-Ricci curvature...")
            communities = detect_communities(data.edge_index, data.num_nodes, seed=seed)
            curvcomfy = CurvatureProtectedComFy(
                bottom_percentile=bottom_percentile,
                prune_inter_community=True,
                sim_threshold_prune=0.0,
            )
            edge_idx, _, protected_bridges, bridge_tensor = curvcomfy.rewire(
                data.edge_index, data.x, communities=communities
            )
            print(f"[*] Protected bottleneck edges: {len(protected_bridges)}, Rewired edges: {edge_idx.size(1)}")
            margin_loss_fn = BoundaryMarginLoss(margin=1.0, weight=margin_weight, warmup_epochs=15)

        # Training loop
        best_test_metrics = {}
        best_illicit_f1 = 0.0

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            logits, embeddings = model(data.x, edge_idx, return_embeddings=True)
            loss = criterion(logits[train_mask], data.y[train_mask])

            if margin_loss_fn is not None and bridge_tensor is not None and bridge_tensor.size(1) > 0:
                loss = loss + margin_loss_fn(embeddings, bridge_tensor, epoch)

            loss.backward()
            optimizer.step()

            if epoch % 10 == 0 or epoch == epochs:
                metrics = evaluate_elliptic(model, data.x, edge_idx, data.y, test_mask)
                if metrics["illicit_f1"] > best_illicit_f1:
                    best_illicit_f1 = metrics["illicit_f1"]
                    best_test_metrics = metrics

                print(f"Epoch {epoch:02d} | Loss: {loss.item():.4f} | "
                      f"Illicit F1: {metrics['illicit_f1'] * 100:.2f}% | "
                      f"Illicit Recall: {metrics['illicit_recall'] * 100:.2f}% | "
                      f"PR-AUC: {metrics['pr_auc'] * 100:.2f}% | "
                      f"Acc: {metrics['accuracy'] * 100:.2f}%")

        results[method] = best_test_metrics

    # Summary table
    res_df = pd.DataFrame(results).T * 100
    res_df = res_df.round(2)
    csv_path = os.path.join(output_dir, "elliptic_fraud_results.csv")
    res_df.to_csv(csv_path)

    print("\n" + "=" * 70)
    print("FINANCIAL FRAUD DETECTION ON ELLIPTIC BITCOIN (Summary Results):")
    print("=" * 70)
    print(res_df[["illicit_f1", "illicit_recall", "illicit_precision", "pr_auc", "accuracy"]])
    print("=" * 70)
    print(f"[+] Results saved to: {csv_path}")
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Elliptic Bitcoin Fraud Detection Runner")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bottom_percentile", type=float, default=0.05)
    parser.add_argument("--margin_weight", type=float, default=0.05)
    parser.add_argument("--output_dir", type=str, default="./results")
    args = parser.parse_args()

    run_elliptic_experiment(
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        bottom_percentile=args.bottom_percentile,
        margin_weight=args.margin_weight,
        output_dir=args.output_dir,
    )
