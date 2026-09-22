"""
GNNExplainer wrapper for inspecting important edges around boundary nodes
before and after graph rewiring.
Uses torch_geometric.explain.Explainer (PyG official API).
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig


class BoundaryExplainer:
    """
    Explains predictions for target boundary nodes to diagnose which
    cross-community edges are deemed essential by the GNN model.
    """
    def __init__(
        self,
        model: nn.Module,
        epochs: int = 200,
        lr: float = 0.01,
    ):
        self.model = model
        self.epochs = epochs
        self.lr = lr

        self.explainer = Explainer(
            model=self.model,
            algorithm=GNNExplainer(epochs=self.epochs, lr=self.lr),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type="object",
            model_config=ModelConfig(
                mode="multiclass_classification",
                task_level="node",
                return_type="raw",
            ),
        )

    def explain_node(
        self,
        node_idx: int,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        **kwargs,
    ) -> Any:
        """
        Generates explanation for a specific node.

        Returns:
            Explanation object containing edge_mask, node_mask, and subgraph data.
        """
        explanation = self.explainer(
            x=x,
            edge_index=edge_index,
            index=node_idx,
            **kwargs,
        )
        return explanation

    def get_top_k_edges(
        self,
        explanation: Any,
        top_k: int = 10,
    ) -> torch.Tensor:
        """
        Extracts the indices of the top-k most important edges contributing to the prediction.
        """
        edge_mask = explanation.edge_mask
        top_indices = torch.topk(edge_mask, min(top_k, edge_mask.size(0))).indices
        return top_indices
