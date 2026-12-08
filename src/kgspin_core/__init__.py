"""KGSpin Core: a deterministic knowledge-graph extraction engine.

Given a document, a compiled bundle (the schema of a domain: entity types, relationship types, evidence weights,
vocabulary) and a flow (an ordered list of extraction steps), the engine returns the entities and relationships it
admitted, with a ledger recording every decision and the evidence behind it. The same document, flow, bundle, genre
and engine commit give the same graph; the six non-agentic flows use local models only, and the two agentic flows
call an LLM the user configures. The engine holds no domain content: every domain word comes from the bundle.
"""

__version__ = "0.3.0"

from .models.lineage import (
    Entity,
    Relationship,
    DerivedFact,
    Provenance,
    ExtractionResult,
    GlobalContext,
)

__all__ = [
    "Entity",
    "Relationship",
    "DerivedFact",
    "Provenance",
    "ExtractionResult",
    "GlobalContext",
]
