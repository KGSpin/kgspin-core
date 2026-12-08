"""Slug-handling utilities for the Emergent Extraction Strategy.

Wave E carve (2026-04-22): this package collects the slug registry
post-processing steps (condensation, overlap coalescence, winner
selection) carved out of ``fan_out.py`` per the Wave B blueprint.

Public API is re-exported here and from ``fan_out.py`` so existing
callers keep working unchanged.
"""

from .merger import (
    _coalesce_overlapping_slugs,
    _condense_slugs,
    _pick_slug_winner,
)

__all__ = [
    "_coalesce_overlapping_slugs",
    "_condense_slugs",
    "_pick_slug_winner",
]
