"""
ComFy: Community and Feature Similarity Guided Rewiring (ICLR 2025).
Reference: Rubio-Madrigal, Jamadandi, Burkholz - arXiv:2502.04891.
"""

from typing import Optional, Tuple, Set
import torch
import torch.nn.functional as F
from torch_geometric.utils import to_undirected, remove_self_loops
from src.analysis.boundary_nodes import detect_communities


class ComFyRewiring:
    """
    Rewires a graph using community structure and feature cosine similarity.
    - Pruning: removes edges crossing communities (or with low feature similarity).
    - Addition: adds high-similarity edges within the same community.
    """
    def __init__(
        self,
        prune_inter_community: bool = True,
        sim_threshold_prune: float = 0.0,
        add_intra_community: bool = False,
        sim_threshold_add: float = 0.8,
        k_neighbors_add: int = 5,
    ):
        self.prune_inter_community = prune_inter_community
        self.sim_threshold_prune = sim_threshold_prune
        self.add_intra_community = add_intra_community
        self.sim_threshold_add = sim_threshold_add
        self.k_neighbors_add = k_neighbors_add

    def rewire(
        self,
        edge_index: torch.Tensor,
        x: torch.Tensor,
        communities: Optional[torch.Tensor] = None,
        protected_edges: Optional[Set[Tuple[int, int]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Rewires the input graph.

        Args:
            edge_index: Original edge index [2, E]
            x: Node feature matrix [N, D]
            communities: Optional precomputed community IDs [N]
            protected_edges: Optional set of undirected node pairs (u, v) with u <= v
                             that MUST NOT be deleted (used by CurvComFy in Part B).

        Returns:
            new_edge_index: Rewired edge index [2, E_new]
            communities: Detected or provided community IDs [N]
        """
        num_nodes = x.size(0)
        edge_index, _ = remove_self_loops(edge_index)

        if communities is None:
            communities = detect_communities(edge_index, num_nodes)

        # 1. Normalize features to compute cosine similarities
        x_norm = F.normalize(x, p=2, dim=-1)

        row, col = edge_index
        cos_sim = (x_norm[row] * x_norm[col]).sum(dim=-1)

        # 2. Pruning mask: keep edge if (same community AND sim >= threshold)
        same_community = communities[row] == communities[col]

        if self.prune_inter_community:
            # Drop inter-community edges unless protected
            keep_mask = same_community & (cos_sim >= self.sim_threshold_prune)
        else:
            keep_mask = cos_sim >= self.sim_threshold_prune

        # If protected_edges are specified (Part B), override keep_mask to True
        if protected_edges:
            for idx in range(edge_index.size(1)):
                u, v = int(row[idx].item()), int(col[idx].item())
                pair = (min(u, v), max(u, v))
                if pair in protected_edges:
                    keep_mask[idx] = True

        pruned_edge_index = edge_index[:, keep_mask]

        # 3. Optional intra-community edge addition
        if self.add_intra_community:
            # Identify candidate additions within the same community
            added_edges = []
            unique_comms = torch.unique(communities)
            for c in unique_comms:
                node_indices = torch.nonzero(communities == c, as_tuple=True)[0]
                if node_indices.size(0) <= 1:
                    continue
                c_feats = x_norm[node_indices]
                sim_matrix = torch.matmul(c_feats, c_feats.t())
                high_sim = (sim_matrix >= self.sim_threshold_add) & (
                    ~torch.eye(node_indices.size(0), dtype=torch.bool, device=x.device)
                )
                src_local, dst_local = torch.nonzero(high_sim, as_tuple=True)
                if src_local.size(0) > 0:
                    src_global = node_indices[src_local]
                    dst_global = node_indices[dst_local]
                    added_edges.append(torch.stack([src_global, dst_global], dim=0))

            if added_edges:
                added_edges_tensor = torch.cat(added_edges, dim=1)
                new_edge_index = torch.cat([pruned_edge_index, added_edges_tensor], dim=1)
            else:
                new_edge_index = pruned_edge_index
        else:
            new_edge_index = pruned_edge_index

        new_edge_index = to_undirected(new_edge_index, num_nodes=num_nodes)
        return new_edge_index, communities
