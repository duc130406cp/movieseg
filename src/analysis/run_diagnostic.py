"""
Diagnostic Experiment (Part A):
Quantifying the impact of ComFy rewiring on Boundary Nodes vs Core Nodes.
Compares:
1. Raw GCN (No rewiring)
2. ComFy (ICLR 2025: Louvain inter-community pruning + cosine sim)
3. CurvComFy (Proposed: Curvature-protected bridges + Margin loss)

Runs over multiple random seeds to compute mean +/- standard deviation.
Saves quantitative CSV tables and visualization plots to results/.
"""

import os
import random
import argparse
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from torch_geometric.datasets import Planetoid

from src.models import get_model
from src.analysis.boundary_nodes import detect_communities, identify_boundary_nodes
from src.analysis.dirichlet_energy import compute_localized_dirichlet_energy
from src.rewiring.comfy import ComFyRewiring
from src.rewiring.ricci_margin import CurvatureProtectedComFy, BoundaryMarginLoss
from src.evaluate import evaluate_predictions, evaluate_with_dirichlet


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_single_run(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    data,
    rewired_edge_index: torch.Tensor,
    boundary_mask: torch.Tensor,
    margin_loss_fn: torch.nn.Module = None,
    bridge_edge_index: torch.Tensor = None,
    epochs: int = 150,
) -> Dict[str, float]:
    best_val_acc = 0.0
    best_test_metrics = {}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits, embeddings = model(data.x, rewired_edge_index, return_embeddings=True)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])

        if margin_loss_fn is not None and bridge_edge_index is not None and bridge_edge_index.size(1) > 0:
            loss_m = margin_loss_fn(embeddings, bridge_edge_index, epoch)
            loss = loss + loss_m

        loss.backward()
        optimizer.step()

        # Evaluate periodically
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                val_metrics = evaluate_with_dirichlet(
                    model, data.x, rewired_edge_index, data.y, data.val_mask, boundary_mask
                )
                if val_metrics.get("accuracy", 0.0) > best_val_acc:
                    best_val_acc = val_metrics["accuracy"]
                    best_test_metrics = evaluate_with_dirichlet(
                        model, data.x, rewired_edge_index, data.y, data.test_mask, boundary_mask
                    )

    return best_test_metrics


def run_diagnostic_experiment(
    dataset_name: str = "Cora",
    seeds: List[int] = [42, 43, 44, 45, 46],
    epochs: int = 150,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    boundary_threshold: float = 0.30,
    output_dir: str = "./results",
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Running Diagnostic Experiment on {dataset_name} using device: {device}")
    print(f"[*] Seeds: {seeds}")

    dataset = Planetoid(root="./data", name=dataset_name.capitalize())
    data = dataset[0].to(device)

    methods = ["Raw GCN", "ComFy", "CurvComFy"]
    results_records = []

    for seed in seeds:
        print(f"\n--- Running Seed: {seed} ---")
        set_seed(seed)

        # 1. Detect communities & boundary nodes on base graph
        communities = detect_communities(data.edge_index, data.num_nodes, seed=seed)
        boundary_mask, _ = identify_boundary_nodes(
            data.edge_index, data.num_nodes, communities=communities, threshold=boundary_threshold
        )
        num_boundary = boundary_mask.sum().item()
        print(f"[*] Boundary nodes: {num_boundary} / {data.num_nodes} ({num_boundary / data.num_nodes * 100:.1f}%)")

        for method in methods:
            set_seed(seed)
            model = get_model("gcn", dataset.num_features, 64, dataset.num_classes, dropout=0.5).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

            if method == "Raw GCN":
                edge_idx = data.edge_index
                margin_fn = None
                bridge_idx = None
            elif method == "ComFy":
                comfy = ComFyRewiring(prune_inter_community=True, sim_threshold_prune=0.0)
                edge_idx, _ = comfy.rewire(data.edge_index, data.x, communities=communities)
                margin_fn = None
                bridge_idx = None
            elif method == "CurvComFy":
                curv = CurvatureProtectedComFy(bottom_percentile=0.10, prune_inter_community=True, sim_threshold_prune=0.0)
                edge_idx, _, _, bridge_idx = curv.rewire(data.edge_index, data.x, communities=communities)
                margin_fn = BoundaryMarginLoss(margin=1.0, weight=0.1, warmup_epochs=20)

            metrics = train_single_run(
                model=model,
                optimizer=optimizer,
                data=data,
                rewired_edge_index=edge_idx,
                boundary_mask=boundary_mask,
                margin_loss_fn=margin_fn,
                bridge_edge_index=bridge_idx,
                epochs=epochs,
            )

            record = {
                "seed": seed,
                "method": method,
                "overall_accuracy": metrics.get("accuracy", 0.0) * 100,
                "overall_macro_f1": metrics.get("macro_f1", 0.0) * 100,
                "core_macro_f1": metrics.get("core_macro_f1", 0.0) * 100,
                "boundary_macro_f1": metrics.get("boundary_macro_f1", 0.0) * 100,
                "global_dirichlet_energy": metrics.get("global_energy", 0.0),
                "core_dirichlet_energy": metrics.get("core_energy", 0.0),
                "boundary_dirichlet_energy": metrics.get("boundary_energy", 0.0),
            }
            results_records.append(record)
            print(f"[{method}] Acc: {record['overall_accuracy']:.2f}% | "
                  f"Core F1: {record['core_macro_f1']:.2f}% | "
                  f"Boundary F1: {record['boundary_macro_f1']:.2f}% | "
                  f"Boundary Energy: {record['boundary_dirichlet_energy']:.4f}")

    # Summary analysis
    df = pd.DataFrame(results_records)
    csv_path = os.path.join(output_dir, "diagnostic_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[+] Raw results saved to: {csv_path}")

    # Grouped stats
    summary = df.groupby("method").agg({
        "overall_accuracy": ["mean", "std"],
        "overall_macro_f1": ["mean", "std"],
        "core_macro_f1": ["mean", "std"],
        "boundary_macro_f1": ["mean", "std"],
        "boundary_dirichlet_energy": ["mean", "std"],
        "core_dirichlet_energy": ["mean", "std"],
    }).reset_index()

    print("\n" + "=" * 70)
    print(f"DIAGNOSTIC SUMMARY TABLE ({dataset_name} across {len(seeds)} seeds):")
    print("=" * 70)
    for m in methods:
        sub = df[df["method"] == m]
        print(f"\nMethod: {m}")
        print(f"  Overall Accuracy:      {sub['overall_accuracy'].mean():.2f} +/- {sub['overall_accuracy'].std():.2f}%")
        print(f"  Overall Macro-F1:      {sub['overall_macro_f1'].mean():.2f} +/- {sub['overall_macro_f1'].std():.2f}%")
        print(f"  Core Nodes Macro-F1:   {sub['core_macro_f1'].mean():.2f} +/- {sub['core_macro_f1'].std():.2f}%")
        print(f"  Boundary Nodes Macro-F1:{sub['boundary_macro_f1'].mean():.2f} +/- {sub['boundary_macro_f1'].std():.2f}%")
        print(f"  Boundary Dirichlet E:  {sub['boundary_dirichlet_energy'].mean():.4f} +/- {sub['boundary_dirichlet_energy'].std():.4f}")
    print("=" * 70)

    # Plot 1: Macro-F1 Comparison (Core vs Boundary)
    plt.figure(figsize=(9, 5))
    plot_df = pd.melt(
        df,
        id_vars=["method"],
        value_vars=["core_macro_f1", "boundary_macro_f1"],
        var_name="Node_Type",
        value_name="Macro_F1",
    )
    plot_df["Node_Type"] = plot_df["Node_Type"].map({
        "core_macro_f1": "Core Nodes",
        "boundary_macro_f1": "Boundary Nodes",
    })

    palette = {"Core Nodes": "#2b5c8f", "Boundary Nodes": "#d95f02"}
    ax = sns.barplot(
        data=plot_df,
        x="method",
        y="Macro_F1",
        hue="Node_Type",
        palette=palette,
        errorbar="sd",
        capsize=0.1,
    )
    plt.title(f"Macro-F1 on Core vs Boundary Nodes ({dataset_name})", fontsize=14, pad=12)
    plt.xlabel("Method", fontsize=12)
    plt.ylabel("Macro-F1 (%)", fontsize=12)
    plt.ylim(50, 90)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(title="", frameon=True)
    plt.tight_layout()
    plot_path1 = os.path.join(output_dir, "diagnostic_f1_core_vs_boundary.png")
    plt.savefig(plot_path1, dpi=300)
    plt.close()
    print(f"[+] Saved F1 comparison plot to: {plot_path1}")

    # Plot 2: Dirichlet Energy Comparison
    plt.figure(figsize=(9, 5))
    energy_df = pd.melt(
        df,
        id_vars=["method"],
        value_vars=["core_dirichlet_energy", "boundary_dirichlet_energy"],
        var_name="Node_Type",
        value_name="Dirichlet_Energy",
    )
    energy_df["Node_Type"] = energy_df["Node_Type"].map({
        "core_dirichlet_energy": "Core Nodes",
        "boundary_dirichlet_energy": "Boundary Nodes",
    })
    sns.barplot(
        data=energy_df,
        x="method",
        y="Dirichlet_Energy",
        hue="Node_Type",
        palette={"Core Nodes": "#4575b4", "Boundary Nodes": "#d73027"},
        errorbar="sd",
        capsize=0.1,
    )
    plt.title(f"Dirichlet Energy Representation Dynamics ({dataset_name})", fontsize=14, pad=12)
    plt.xlabel("Method", fontsize=12)
    plt.ylabel("Dirichlet Energy E(H)", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(title="", frameon=True)
    plt.tight_layout()
    plot_path2 = os.path.join(output_dir, "diagnostic_dirichlet_energy.png")
    plt.savefig(plot_path2, dpi=300)
    plt.close()
    print(f"[+] Saved Dirichlet energy plot to: {plot_path2}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Part A Diagnostic Experiment Runner")
    parser.add_argument("--dataset", type=str, default="Cora")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--output_dir", type=str, default="./results")
    args = parser.parse_args()

    run_diagnostic_experiment(
        dataset_name=args.dataset,
        seeds=args.seeds,
        epochs=args.epochs,
        output_dir=args.output_dir,
    )
