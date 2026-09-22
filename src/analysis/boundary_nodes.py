"""
Boundary Node Identification via Community Partitioning.
A node is classified as a Boundary Node if a significant fraction of its neighbors
belong to external communities (cross-community ratio >= threshold).
"""

from typing import Tuple, Dict, Optional
import torch
import networkx as nx
from torch_geometric.utils import to_networkx, degree


def detect_communities(
    edge_index: torch.Tensor,
    num_nodes: int,
    seed: int = 42,
) -> torch.Tensor:
    """
    Detects community partition using Louvain modularity optimization (or fallback).

    Args:
        edge_index: Graph edge index [2, E]
        num_nodes: Total number of nodes
        seed: Random seed for partition reproducibility

    Returns:
        torch.Tensor of shape [num_nodes] containing integer community ID for each node.
    """
    # Build NetworkX undirected graph
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    edges = edge_index.cpu().t().numpy()
    G.add_edges_from(edges)

    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G, random_state=seed)
    except ImportError:
        # Fallback to NetworkX greedy modularity if python-louvain is not installed
        from networkx.algorithms.community import greedy_modularity_communities
        communities_sets = greedy_modularity_communities(G)
        partition = {}
        for comm_id, node_set in enumerate(communities_sets):
            for node in node_set:
                partition[node] = comm_id
        # Ensure all nodes are assigned
        for node in range(num_nodes):
            if node not in partition:
                partition[node] = 0

    comm_tensor = torch.tensor(
        [partition[i] for i in range(num_nodes)],
        dtype=torch.long,
        device=edge_index.device,
    )
    return comm_tensor


def identify_boundary_nodes(
    edge_index: torch.Tensor,
    num_nodes: int,
    communities: Optional[torch.Tensor] = None,
    threshold: float = 0.3,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Identifies boundary nodes based on cross-community neighbor ratio.

    r(u) = |{v in N(u) : c(v) != c(u)}| / |N(u)|
    Boundary Node if r(u) >= threshold.

    Args:
        edge_index: Graph edge index [2, E]
        num_nodes: Total number of nodes
        communities: Optional precomputed community tensor [num_nodes].
                     If None, computed automatically via detect_communities.
        threshold: Minimum cross-community neighbor ratio to be considered boundary (default: 0.3).
        seed: Random seed for community detection.

    Returns:
        boundary_mask: Boolean tensor [num_nodes], True for boundary nodes.
        boundary_ratios: Float tensor [num_nodes], cross-community neighbor ratio r(u).
    """
    if communities is None:
        communities = detect_communities(edge_index, num_nodes, seed=seed)

    row, col = edge_index
    # Edge is cross-community if endpoint communities differ
    is_cross_edge = communities[row] != communities[col]

    # Count cross-community edges incident to each node
    cross_degrees = torch.zeros(num_nodes, dtype=torch.float, device=edge_index.device)
    cross_degrees.scatter_add_(0, row, is_cross_edge.float())

    total_degrees = degree(row, num_nodes=num_nodes, dtype=torch.float)

    # Cross-community ratio: r(u) = cross_deg(u) / deg(u)
    # If node has degree 0 (isolated), ratio is 0.0
    valid_deg_mask = total_degrees > 0
    boundary_ratios = torch.zeros(num_nodes, dtype=torch.float, device=edge_index.device)
    boundary_ratios[valid_deg_mask] = cross_degrees[valid_deg_mask] / total_degrees[valid_deg_mask]

    boundary_mask = boundary_ratios >= threshold

    return boundary_mask, boundary_ratios
