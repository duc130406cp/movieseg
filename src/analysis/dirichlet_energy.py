"""
Dirichlet Energy computation for measuring representation smoothing and boundary preservation.
Based on Cai & Wang (2020) - "A Note on Over-Smoothing for Graph Neural Networks".
"""

from typing import Dict
import torch
from torch_geometric.utils import add_remaining_self_loops, degree


def compute_dirichlet_energy(
    embeddings: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int = None,
) -> float:
    """
    Computes global Dirichlet energy E(H) = (1 / |V|) * Tr(H^T * L_tilde * H)
    where L_tilde = I - D_tilde^(-1/2) * A_tilde * D_tilde^(-1/2) (augmented normalized Laplacian).

    Args:
        embeddings: Node representation matrix H of shape [N, D]
        edge_index: Graph edge index of shape [2, E]
        num_nodes: Total number of nodes (defaults to embeddings.size(0))

    Returns:
        float: Normalized Dirichlet energy value.
    """
    if num_nodes is None:
        num_nodes = embeddings.size(0)

    # 1. Add self-loops to get augmented adjacency A_tilde
    edge_index_tilde, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
    row, col = edge_index_tilde

    # 2. Compute degrees d_tilde
    deg = degree(row, num_nodes=num_nodes, dtype=embeddings.dtype)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt.isinf()] = 0.0

    # 3. Normalize embeddings: h_norm_i = h_i / sqrt(deg_i)
    norm_emb = embeddings * deg_inv_sqrt.unsqueeze(-1)

    # 4. Pairwise squared distance: sum over all edges (i, j)
    diff = norm_emb[row] - norm_emb[col]
    energy = 0.5 * torch.sum(diff.pow(2)) / num_nodes

    return energy.item()


def compute_localized_dirichlet_energy(
    embeddings: torch.Tensor,
    edge_index: torch.Tensor,
    boundary_mask: torch.Tensor,
) -> Dict[str, float]:
    """
    Computes Dirichlet energy partitioned for Boundary Nodes vs Core Nodes.

    Args:
        embeddings: Node representations of shape [N, D]
        edge_index: Graph edge index of shape [2, E]
        boundary_mask: Boolean tensor of shape [N], True for boundary nodes.

    Returns:
        Dict with keys:
            'global_energy': overall graph Dirichlet energy
            'boundary_energy': energy contribution of boundary nodes
            'core_energy': energy contribution of non-boundary (core) nodes
    """
    num_nodes = embeddings.size(0)
    edge_index_tilde, _ = add_remaining_self_loops(edge_index, num_nodes=num_nodes)
    row, col = edge_index_tilde

    deg = degree(row, num_nodes=num_nodes, dtype=embeddings.dtype)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt.isinf()] = 0.0

    norm_emb = embeddings * deg_inv_sqrt.unsqueeze(-1)
    diff_sq = (norm_emb[row] - norm_emb[col]).pow(2).sum(dim=-1)  # per edge distance

    # Attribute half of each edge's contribution to its endpoint
    node_energy = torch.zeros(num_nodes, device=embeddings.device, dtype=embeddings.dtype)
    node_energy.scatter_add_(0, row, 0.5 * 0.5 * diff_sq)
    node_energy.scatter_add_(0, col, 0.5 * 0.5 * diff_sq)

    num_boundary = boundary_mask.sum().item()
    num_core = num_nodes - num_boundary

    boundary_energy = (
        (node_energy[boundary_mask].sum().item() / max(num_boundary, 1))
        if num_boundary > 0
        else 0.0
    )
    core_energy = (
        (node_energy[~boundary_mask].sum().item() / max(num_core, 1))
        if num_core > 0
        else 0.0
    )
    global_energy = node_energy.sum().item() / num_nodes

    return {
        "global_energy": global_energy,
        "boundary_energy": boundary_energy,
        "core_energy": core_energy,
    }
