"""Slug-handling utilities for the Emergent Extraction Strategy.

This package collects the slug registry post-processing steps
(condensation, overlap coalescence, winner selection). Its public API is
re-exported here.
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
