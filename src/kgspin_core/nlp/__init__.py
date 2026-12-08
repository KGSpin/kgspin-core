"""Shared NLP primitives for the kgspin-core pipeline.

This package owns the
single source of truth for sentence segmentation. Both the chunker and
the anchor scanner consume it, eliminating the cross-pipeline drift that
broke ``fan_out_deep`` anchor binding.

Public surface:
    Sentence                  — (text, start, end) dataclass; text == source[start:end]
    canonicalize_text(text)   — Canonical Document State (NFC + line endings + whitespace)
    segment_sentences(text)   — Offset-preserving sentence segmentation
"""

from .segmentation import (
    Sentence,
    canonicalize_text,
    segment_sentences,
)

__all__ = [
    "Sentence",
    "canonicalize_text",
    "segment_sentences",
]
