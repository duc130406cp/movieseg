"""
GNN Architectures (GCN, GAT) used across baselines and proposed methods.
Supports returning intermediate representations for Dirichlet Energy & Margin Loss.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv


class GCN(nn.Module):
    """
    Standard 2-layer or multi-layer Graph Convolutional Network (Kipf & Welling).
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.convs = nn.ModuleList()

        if num_layers == 1:
            self.convs.append(GCNConv(in_channels, out_channels))
        else:
            self.convs.append(GCNConv(in_channels, hidden_channels))
            for _ in range(num_layers - 2):
                self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.convs.append(GCNConv(hidden_channels, out_channels))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_embeddings: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        If return_embeddings is True, returns (out, intermediate_embedding).
        """
        h = x
        for i, conv in enumerate(self.convs[:-1]):
            h = conv(h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        emb = h  # Embedding right before classifier head
        out = self.convs[-1](h, edge_index)

        if return_embeddings:
            return out, emb
        return out, None


class GAT(nn.Module):
    """
    Standard Graph Attention Network (Veličković et al.).
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        heads: int = 8,
        out_heads: int = 1,
        dropout: float = 0.6,
    ):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=out_heads, concat=False, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_embeddings: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.conv1(h, edge_index)
        h = F.elu(h)
        emb = h
        h = F.dropout(h, p=self.dropout, training=self.training)
        out = self.conv2(h, edge_index)

        if return_embeddings:
            return out, emb
        return out, None


def get_model(
    model_name: str,
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    **kwargs,
) -> nn.Module:
    """
    Factory function for GNN models.
    """
    name = model_name.lower()
    if name == "gcn":
        return GCN(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=kwargs.get("num_layers", 2),
            dropout=kwargs.get("dropout", 0.5),
        )
    elif name == "gat":
        return GAT(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            heads=kwargs.get("heads", 8),
            dropout=kwargs.get("dropout", 0.6),
        )
    else:
        raise ValueError(f"Unsupported model architecture: {model_name}. Use 'gcn' or 'gat'.")
