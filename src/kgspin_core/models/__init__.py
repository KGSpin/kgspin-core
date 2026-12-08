"""Data models for kgspin-core."""

from .lineage import (
    Entity,
    Relationship,
    DerivedFact,
    Provenance,
    ExtractionResult,
    GlobalContext,
    Evidence,
    EntityType,
    RelationshipType,
)
from .memory import (
    GlobalDocumentMemory,
    DefinitionMoment,
    ResolutionResult,
)

__all__ = [
    "Entity",
    "Relationship",
    "DerivedFact",
    "Provenance",
    "ExtractionResult",
    "GlobalContext",
    "Evidence",
    "EntityType",
    "RelationshipType",
    "GlobalDocumentMemory",
    "DefinitionMoment",
    "ResolutionResult",
]
