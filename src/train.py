"""
Unified Training and Evaluation Script.
Supports:
- Raw Baselines (GCN, GAT)
- Rewired Baselines (ComFy, SDRF, FoSR)
- Proposed Method (CurvComFy: Curvature-Protected ComFy + Boundary Margin Loss)
"""

import argparse
import os
import random
from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch_geometric.datasets import Planetoid

from src.models import get_model
from src.analysis.boundary_nodes import detect_communities, identify_boundary_nodes
from src.analysis.dirichlet_energy import compute_localized_dirichlet_energy
from src.rewiring.comfy import ComFyRewiring
from src.rewiring.ricci_margin import CurvatureProtectedComFy, BoundaryMarginLoss
from src.evaluate import evaluate_with_dirichlet


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(name: str, root: str = "./data"):
    name_lower = name.lower()
    if name_lower in ["cora", "citeseer", "pubmed"]:
        dataset = Planetoid(root=root, name=name.capitalize())
        return dataset[0], dataset.num_features, dataset.num_classes
    else:
        raise ValueError(f"Dataset {name} loading logic not yet configured. Use Cora/Citeseer.")


def train_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    labels: torch.Tensor,
    train_mask: torch.Tensor,
    margin_loss_fn: Optional[BoundaryMarginLoss] = None,
    bridge_edge_index: Optional[torch.Tensor] = None,
    current_epoch: int = 0,
) -> float:
    model.train()
    optimizer.zero_grad()

    logits, embeddings = model(x, edge_index, return_embeddings=True)
    loss = F.cross_entropy(logits[train_mask], labels[train_mask])

    if margin_loss_fn is not None and bridge_edge_index is not None and bridge_edge_index.size(1) > 0:
        loss_m = margin_loss_fn(embeddings, bridge_edge_index, current_epoch)
        loss = loss + loss_m

    loss.backward()
    optimizer.step()
    return loss.item()


def run_experiment(config: Dict[str, Any]):
    set_seed(config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() and config.get("cuda", True) else "cpu")
    print(f"[*] Running on device: {device}")

    # 1. Load Data
    dataset_name = config.get("dataset", "Cora")
    data_root = config.get("data_root", "./data")
    data, num_features, num_classes = load_dataset(dataset_name, root=data_root)
    data = data.to(device)

    # 2. Identify Boundary Nodes on the original graph
    print("[*] Detecting community structure and identifying boundary nodes...")
    communities = detect_communities(data.edge_index, data.num_nodes, seed=config.get("seed", 42))
    boundary_mask, boundary_ratios = identify_boundary_nodes(
        data.edge_index, data.num_nodes, communities=communities, threshold=config.get("boundary_threshold", 0.3)
    )
    print(f"[*] Total nodes: {data.num_nodes}, Boundary nodes: {boundary_mask.sum().item()} "
          f"({boundary_mask.sum().item() / data.num_nodes * 100:.1f}%)")

    # 3. Apply Rewiring
    method = config.get("method", "curvcomfy").lower()
    rewired_edge_index = data.edge_index
    bridge_edge_index = None
    margin_loss_fn = None

    if method == "comfy":
        print("[*] Applying baseline ComFy rewiring...")
        comfy = ComFyRewiring(
            prune_inter_community=config.get("prune_inter_community", True),
            sim_threshold_prune=config.get("sim_threshold_prune", 0.0),
        )
        rewired_edge_index, _ = comfy.rewire(data.edge_index, data.x, communities=communities)
        print(f"[*] Original edges: {data.edge_index.size(1)}, Rewired edges: {rewired_edge_index.size(1)}")

    elif method == "curvcomfy":
        print("[*] Applying CurvComFy (Curvature-Protected ComFy + Margin Loss)...")
        curv_comfy = CurvatureProtectedComFy(
            bottom_percentile=config.get("bottom_percentile", 0.10),
            prune_inter_community=config.get("prune_inter_community", True),
            sim_threshold_prune=config.get("sim_threshold_prune", 0.0),
        )
        rewired_edge_index, _, protected_bridges, bridge_edge_index = curv_comfy.rewire(
            data.edge_index, data.x, communities=communities
        )
        print(f"[*] Original edges: {data.edge_index.size(1)}, Protected bridges: {len(protected_bridges)}, "
              f"Rewired edges: {rewired_edge_index.size(1)}")

        margin_loss_fn = BoundaryMarginLoss(
            margin=config.get("margin", 1.0),
            weight=config.get("margin_weight", 0.1),
            warmup_epochs=config.get("warmup_epochs", 20),
        )
    elif method == "none":
        print("[*] No rewiring applied (Raw graph baseline).")
    else:
        raise NotImplementedError(f"Method '{method}' not implemented yet.")

    # 4. Model Setup
    model = get_model(
        model_name=config.get("model", "gcn"),
        in_channels=num_features,
        hidden_channels=config.get("hidden_channels", 64),
        out_channels=num_classes,
        dropout=config.get("dropout", 0.5),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.get("lr", 0.01),
        weight_decay=config.get("weight_decay", 5e-4),
    )

    # 5. Training Loop
    epochs = config.get("epochs", 150)
    best_val_acc = 0.0
    best_test_metrics = {}

    for epoch in range(1, epochs + 1):
        loss = train_epoch(
            model=model,
            optimizer=optimizer,
            x=data.x,
            edge_index=rewired_edge_index,
            labels=data.y,
            train_mask=data.train_mask,
            margin_loss_fn=margin_loss_fn,
            bridge_edge_index=bridge_edge_index,
            current_epoch=epoch,
        )

        if epoch % config.get("eval_interval", 10) == 0 or epoch == epochs:
            val_metrics = evaluate_with_dirichlet(
                model=model,
                x=data.x,
                edge_index=rewired_edge_index,
                labels=data.y,
                mask=data.val_mask,
                boundary_mask=boundary_mask,
            )
            test_metrics = evaluate_with_dirichlet(
                model=model,
                x=data.x,
                edge_index=rewired_edge_index,
                labels=data.y,
                mask=data.test_mask,
                boundary_mask=boundary_mask,
            )

            if val_metrics.get("accuracy", 0.0) > best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                best_test_metrics = test_metrics

            print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | "
                  f"Val Acc: {val_metrics.get('accuracy', 0):.4f} | "
                  f"Test Acc: {test_metrics.get('accuracy', 0):.4f} | "
                  f"Boundary F1: {test_metrics.get('boundary_macro_f1', 0):.4f} | "
                  f"Core F1: {test_metrics.get('core_macro_f1', 0):.4f}")

    print("\n" + "=" * 50)
    print(f"[*] Final Test Results (Best Val checkpoint):")
    for k, v in best_test_metrics.items():
        print(f"    - {k}: {v:.4f}")
    print("=" * 50)
    return best_test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CurvComFy Training Runner")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--dataset", type=str, default="Cora", help="Dataset name")
    parser.add_argument("--method", type=str, default="curvcomfy", choices=["none", "comfy", "curvcomfy", "sdrf", "fosr"])
    parser.add_argument("--model", type=str, default="gcn", choices=["gcn", "gat"])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.config and os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {
            "dataset": args.dataset,
            "method": args.method,
            "model": args.model,
            "epochs": args.epochs,
            "lr": args.lr,
            "seed": args.seed,
            "hidden_channels": 64,
            "dropout": 0.5,
            "weight_decay": 5e-4,
            "boundary_threshold": 0.3,
            "bottom_percentile": 0.10,
            "margin": 1.0,
            "margin_weight": 0.1,
            "warmup_epochs": 20,
            "eval_interval": 10,
        }

    run_experiment(cfg)
