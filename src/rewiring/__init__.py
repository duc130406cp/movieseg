"""
Graph Rewiring modules:
- comfy: Community & Feature similarity guided rewiring (Rubio-Madrigal et al., ICLR 2025)
- sdrf: Stochastic Discrete Ricci Flow baseline (Topping et al., ICLR 2022)
- fosr: First-order Spectral Rewiring baseline (Karhadkar et al., ICLR 2023)
- ricci_margin: [Proposed Part B] Curvature-protected rewiring & Boundary-aware margin loss
"""

from .comfy import ComFyRewiring
from .ricci_margin import compute_forman_curvature, get_bridge_edges, CurvatureProtectedComFy, BoundaryMarginLoss

__all__ = [
    "ComFyRewiring",
    "compute_forman_curvature",
    "get_bridge_edges",
    "CurvatureProtectedComFy",
    "BoundaryMarginLoss",
]
