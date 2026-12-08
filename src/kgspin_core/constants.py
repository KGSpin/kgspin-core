"""Cluster-wide mathematical / sentinel constants promoted out of bundle YAML.

CONSTANT category — values that are not tuning-mutable
and whose cross-bundle stability is required for reproducibility. New
additions require an ADR amendment so the cluster knows the value's home.
"""

from __future__ import annotations

# RRF reciprocal-rank fusion constant (a mathematical
# hyperparameter, not tuning-mutable).
RRF_K: float = 60.0


__all__ = ["RRF_K"]
