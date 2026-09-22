"""
Analysis modules for boundary node identification, Dirichlet Energy, and model explanation.
"""

from .dirichlet_energy import compute_dirichlet_energy, compute_localized_dirichlet_energy
from .boundary_nodes import detect_communities, identify_boundary_nodes
from .explain import BoundaryExplainer

__all__ = [
    "compute_dirichlet_energy",
    "compute_localized_dirichlet_energy",
    "detect_communities",
    "identify_boundary_nodes",
    "BoundaryExplainer",
]
