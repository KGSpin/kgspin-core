"""graph_topology — structural health scoring for extracted knowledge graphs.

Computes a composite ``TopologicalHealth`` score over four metrics:
largest connected component, articulation-point bridge density, mean
shortest path on the largest CC, and degree distribution.
"""

from .compute_health import compute_health
from .types import KnowledgeGraphDict, TopologicalHealth, DegreeStats

__all__ = [
    "compute_health",
    "TopologicalHealth",
    "KnowledgeGraphDict",
    "DegreeStats",
]
