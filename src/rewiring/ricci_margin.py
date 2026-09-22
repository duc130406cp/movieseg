"""
Part B - Curvature-Aware Graph Rewiring & Boundary Margin Loss.
Protects critical bottleneck bridge edges (negative Forman-Ricci curvature)
from being mistakenly pruned by ComFy, and regularizes their representations.
"""

from typing import Tuple, Set, Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from torch_geometric.utils import to_undirected, remove_self_loops
from .comfy import ComFyRewiring


def compute_forman_curvature(
    edge_index: torch.Tensor,
    num_nodes: int,
) -> Dict[Tuple[int, int], float]:
    """
    Computes Forman-Ricci curvature for each undirected edge in the graph.
    Attempts using GraphRicciCurvature library; falls back to exact analytical formula:
        F(u, v) = 4 - deg(u) - deg(v) + 3 * triangles(u, v)

    Args:
        edge_index: Graph edge index [2, E]
        num_nodes: Total number of nodes

    Returns:
        Dict mapping undirected edge tuple (min(u,v), max(u,v)) -> curvature float
    """
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    edges = edge_index.cpu().t().tolist()
    for u, v in edges:
        if u != v:
            G.add_edge(u, v)

    curvatures: Dict[Tuple[int, int], float] = {}

    try:
        from GraphRicciCurvature.FormanRicci import FormanRicci
        frc = FormanRicci(G, verbose="ERROR")
        frc.compute_ricci_curvature()
        for u, v, data in frc.G.edges(data=True):
            pair = (min(u, v), max(u, v))
            curvatures[pair] = float(data.get("formanCurvature", 0.0))
    except (ImportError, Exception):
        # Exact analytical fallback for unweighted Forman-Ricci curvature
        degrees = dict(G.degree())
        adj = {n: set(G.neighbors(n)) for n in G.nodes()}

        for u, v in G.edges():
            pair = (min(u, v), max(u, v))
            # Number of triangles containing edge (u, v) is |N(u) cap N(v)|
            triangles = len(adj[u].intersection(adj[v]))
            f_uv = 4.0 - degrees[u] - degrees[v] + 3.0 * triangles
            curvatures[pair] = float(f_uv)

    return curvatures


def get_bridge_edges(
    curvatures: Dict[Tuple[int, int], float],
    bottom_percentile: float = 0.10,
) -> Set[Tuple[int, int]]:
    """
    Selects the edges with the lowest (most negative) Forman-Ricci curvature.
    These edges represent critical bottlenecks / bridges between graph regions.

    Args:
        curvatures: Edge curvature dictionary
        bottom_percentile: Fraction of lowest-curvature edges to protect (e.g. 0.10 for bottom 10%)

    Returns:
        Set of undirected pairs (u, v) designated as bridge edges.
    """
    if not curvatures:
        return set()

    sorted_edges = sorted(curvatures.items(), key=lambda item: item[1])
    k = max(1, int(len(sorted_edges) * bottom_percentile))
    bridge_edges = {edge for edge, _ in sorted_edges[:k]}
    return bridge_edges


class CurvatureProtectedComFy:
    """
    Combines ComFy community-guided rewiring with Forman-Ricci curvature protection.
    """
    def __init__(
        self,
        bottom_percentile: float = 0.10,
        prune_inter_community: bool = True,
        sim_threshold_prune: float = 0.0,
        add_intra_community: bool = False,
        sim_threshold_add: float = 0.8,
    ):
        self.bottom_percentile = bottom_percentile
        self.comfy = ComFyRewiring(
            prune_inter_community=prune_inter_community,
            sim_threshold_prune=sim_threshold_prune,
            add_intra_community=add_intra_community,
            sim_threshold_add=sim_threshold_add,
        )

    def rewire(
        self,
        edge_index: torch.Tensor,
        x: torch.Tensor,
        communities: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Set[Tuple[int, int]], torch.Tensor]:
        """
        Executes curvature-protected rewiring.

        Returns:
            new_edge_index: Rewired edge index
            communities: Community partition tensor
            protected_bridges: Set of protected bridge edge pairs
            bridge_edge_index: Edge index [2, 2 * |bridges|] formatted for PyTorch loss
        """
        num_nodes = x.size(0)

        # 1. Compute Forman-Ricci curvature
        curvatures = compute_forman_curvature(edge_index, num_nodes)

        # 2. Extract bottleneck bridge edges
        protected_bridges = get_bridge_edges(curvatures, self.bottom_percentile)

        # 3. Rewire with ComFy while preserving protected bridges
        new_edge_index, communities = self.comfy.rewire(
            edge_index=edge_index,
            x=x,
            communities=communities,
            protected_edges=protected_bridges,
        )

        # 4. Format bridge edges as a directed PyG edge_index for loss computation
        if protected_bridges:
            bridge_list = []
            for u, v in protected_bridges:
                bridge_list.append([u, v])
                bridge_list.append([v, u])
            bridge_tensor = torch.tensor(bridge_list, dtype=torch.long, device=edge_index.device).t()
        else:
            bridge_tensor = torch.empty((2, 0), dtype=torch.long, device=edge_index.device)

        return new_edge_index, communities, protected_bridges, bridge_tensor


class BoundaryMarginLoss(nn.Module):
    """
    Boundary-aware Margin Loss for protected bridge edges.
    Regularizes the embeddings across bridge edges so that cross-community
    connections retain discriminative distinction without exploding distance:
        L_margin = (1 / |E_bridge|) * sum max(0, ||h_u - h_v||_2 - margin)
    """
    def __init__(self, margin: float = 1.0, weight: float = 0.1, warmup_epochs: int = 20):
        super().__init__()
        self.margin = margin
        self.weight = weight
        self.warmup_epochs = warmup_epochs

    def forward(
        self,
        embeddings: torch.Tensor,
        bridge_edge_index: torch.Tensor,
        current_epoch: int,
    ) -> torch.Tensor:
        """
        Computes the boundary margin loss with epoch-based warmup.
        """
        if current_epoch < self.warmup_epochs or bridge_edge_index.size(1) == 0 or self.weight <= 0.0:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        row, col = bridge_edge_index
        dist = torch.norm(embeddings[row] - embeddings[col], p=2, dim=-1)
        loss = F.relu(dist - self.margin).mean()
        return self.weight * loss
