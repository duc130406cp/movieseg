"""
Baseline: Stochastic Discrete Ricci Flow (SDRF).
Reference: Topping, Di Giovanni, Chamberlain, Dong, Bronstein - ICLR 2022
"Understanding Over-Squashing and Bottlenecks on Graphs via Curvature".
"""

from typing import Tuple, Optional
import torch
import networkx as nx
from torch_geometric.utils import to_networkx, from_networkx


class SDRFRewiring:
    """
    SDRF rewires graphs by adding edges to support bottlenecks (negative curvature)
    and removing redundant edges to reduce over-squashing.
    """
    def __init__(
        self,
        max_iterations: int = 40,
        tau: float = 1.0,
        c: float = 0.0,
        removal_bound: float = 0.5,
    ):
        self.max_iterations = max_iterations
        self.tau = tau
        self.c = c
        self.removal_bound = removal_bound

    def rewire(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        """
        Rewires the graph using SDRF algorithm.
        Placeholder hook for teammate responsible for Baseline reproducing Topping et al.
        """
        # Teammate TODO: integrate official repo logic from github.com/jctopp/drf-pipeline
        return edge_index
