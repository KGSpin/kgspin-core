"""Execution layer - deterministic extraction components.

``KnowledgeGraphExtractor`` is
no longer re-exported here. It was the single import edge through which the
ENTIRE legacy extractor path entered the v6.3 flow engine's import closure —
``flow.spine_bindings`` imports ``execution._precision_levers``, which is a
submodule of this package, so importing it executed this ``__init__`` and
pulled ``extractor`` → ``kg_orchestrator`` → the nine extractor subclasses →
36k lines the engine never runs. Cutting it is what makes the deletion set
non-empty; see ``deletion-ledger.md``.
"""

from .embeddings import EmbeddingEngine
from .h_module import (
    DocumentContext,
    ExtractedEntity,
    EntityAlias,
    generate_identifier,
    load_cached_h_module,
)

__all__ = [
    "EmbeddingEngine",
    "DocumentContext",
    "ExtractedEntity",
    "EntityAlias",
    "generate_identifier",
    "load_cached_h_module",
]
