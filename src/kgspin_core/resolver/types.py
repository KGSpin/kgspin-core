"""Shared contracts for the entity-mastering resolver cascade.

This module defines the request/response interface that flows through the
resolution cascade and the persistence/read service interface that ``core``
*calls* (it is never called by loom).

Interface contract:

* :class:`ResolutionRequest` — the standard input every cascade stage
  consumes. The surface to resolve, its detected type, the (already
  PII-scrubbed) context, and any composite-key scoping for products.
* :class:`ResolutionResponse` — the standard output. Carries the mandated
  metadata so downstream tooling and lineage can aggregate without parsing
  free text: ``decision``, ``calibrated_confidence``, ``stage_id``,
  ``model_id``, ``model_hash``.
* :class:`LoomService` — the persist/read service ``core`` calls. ``core``
  owns the orchestration entry point and *invokes* loom; loom does not
  invoke core. The cheap-retrieve tier reads master candidates through
  :meth:`LoomService.read_candidates`; the (gated) write path persists a
  merge through :meth:`LoomService.persist_resolution`.

Nothing here imports a model implementation — models are supplied by
a separate model package and reached through the model-agnostic client.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable


class ResolutionDecision(str, Enum):
    """Terminal disposition of a resolution attempt.

    Inherits from ``str`` so it compares equal to its wire value, matching
    the convention in :mod:`kgspin_core.execution.rejection_codes`.
    """

    RESOLVED = "resolved"
    """Surface bound to an existing master id."""

    NEW_MASTER = "new_master"
    """No existing master matched; surface would seed a new master."""

    REJECTED = "rejected"
    """Resolution refused (e.g. Duck-Test found no corroborating edge)."""

    CORPUS_LOCAL = "corpus_local"
    """Surface stays local to this document — not promoted to a master.

    The safe default for ungated/uncorroborated products."""

    DEFERRED = "deferred"
    """Cascade exhausted cheap tiers; would hand off to the learned tier.

    Used when the (gated) Tier-2/3 judge is mocked/non-writing."""


@dataclass(frozen=True, slots=True)
class MasterCandidate:
    """A master-store record offered as a resolution target.

    Returned by the cheap-retrieve tier and by :meth:`LoomService.read_candidates`.
    """

    master_id: str
    canonical_name: str
    entity_type: str
    aliases: tuple[str, ...] = ()
    score: float = 0.0
    """Retrieval score (fused RRF score for hybrid retrieval); 1.0 for an
    exact-alias hit. Not a calibrated probability."""
    provenance: str = "retrieved"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ResolutionRequest:
    """Standard input consumed by every cascade stage.

    ``context`` MUST already be PII-scrubbed before it reaches any model
    boundary — see :class:`kgspin_core.resolver.pii_scrubber.PIIScrubber`.
    The cascade only ever forwards :attr:`scrubbed_context`.
    """

    surface: str
    entity_type: str
    scrubbed_context: str = ""
    """The redacted context. The cascade NEVER carries raw context."""

    document_id: str = ""
    # Composite-key scoping for products: [company_canonical_id]::[product]
    company_canonical_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def composite_key(self) -> Optional[str]:
        """``[company_canonical_id]::[surface]`` when company-scoped, else None."""
        if self.company_canonical_id is None:
            return None
        return f"{self.company_canonical_id}::{self.surface}"


@dataclass(frozen=True, slots=True)
class ResolutionResponse:
    """Standard output of the cascade and of every individual stage.

    Carries the mandated lineage metadata (decision, calibrated_confidence,
    stage_id, model_id, model_hash) so a write/lineage consumer never has to
    parse free text.
    """

    decision: ResolutionDecision
    surface: str
    stage_id: str
    """Identifier of the cascade stage that produced this response
    (e.g. ``"exact_alias"``, ``"cheap_retrieve"``, ``"model_judge"``)."""

    master_id: Optional[str] = None
    calibrated_confidence: float = 0.0
    """Calibrated probability in [0, 1]. Cheap deterministic stages report
    1.0 for an exact hit; retrieval/judge stages report their calibrated
    score. NOT a raw similarity."""

    model_id: Optional[str] = None
    """Identity of the model that produced the decision, or None for a
    purely deterministic stage."""

    model_hash: Optional[str] = None
    """Content hash of the model artifact, for reproducibility/lineage."""

    cascade_version: Optional[str] = None
    """Version of the resolution cascade that produced this decision, taken
    from the calibrated-thresholds artifact. Optional/defaulted for
    backwards-compat with in-flight/older payloads (sprint revision F);
    populated only on the gate-aware ``model_judge`` path."""

    calibration_map_id: Optional[str] = None
    """Identity of the calibration map (threshold set + gate verdicts) whose
    handshake authorized this decision. Lets the loom ``MergeReceipt`` bind a
    write back to the exact calibration artifact it was graded against.
    Optional/defaulted (revision F)."""

    n_graded: Optional[int] = None
    """Number of graded samples behind the gate verdict for this master-type
    (revision E). Surfaced so downstream trust is not blind to statistical
    power. ``None`` off the gate-aware path."""

    candidates: tuple[MasterCandidate, ...] = ()
    """Candidates considered (top-K from retrieval), most-confident first."""

    rejection_reason: Optional[str] = None
    """Set when ``decision == REJECTED`` (e.g. ``NO_CORROBORATING_EDGE``)."""

    trace: tuple[str, ...] = ()
    """Ordered human-readable trace of the stages visited. Powers the
    demo signals (early short-circuit, fall-through, etc.)."""


@runtime_checkable
class LoomService(Protocol):
    """Persist/read service that ``core`` CALLS.

    Core owns the orchestration entry point and invokes this service; loom
    never invokes core. Implementations live in ``kgspin-loom``; an
    in-memory implementation for tests/demos is provided in this package
    (:class:`kgspin_core.resolver.model_agnostic_client.InMemoryLoom`).
    """

    def read_candidates(
        self, surface: str, *, entity_type: str, company_canonical_id: Optional[str] = None
    ) -> Sequence[MasterCandidate]:
        """Return master candidates for a surface, optionally company-scoped."""
        ...

    def read_corroborating_edges(
        self, edges_query: "EdgeQuery"
    ) -> Dict[str, List["GraphEdge"]]:
        """Batch-fetch corroborating edges for many (product, company) pairs.

        Returns a mapping keyed by :attr:`EdgeQuery.composite_key` order —
        a SINGLE batch call, never per-candidate (no N+1)."""
        ...

    def persist_resolution(self, response: ResolutionResponse) -> bool:
        """Persist a resolution + lineage stamp. Returns True on write.

        The mock/Tier-2 path MUST NOT call this (gate preserved)."""
        ...


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """A corroborating edge in the local extraction graph."""

    subject_id: str
    predicate: str
    object_id: str


@dataclass(frozen=True, slots=True)
class EdgeQuery:
    """A batch query for corroborating product->company edges.

    One :class:`EdgeQuery` carries ALL (product, company) pairs so the loom
    service answers them in a single call (no N+1 — sprint MINOR F)."""

    pairs: tuple[tuple[str, str], ...]
    """Each pair is (product_surface, company_canonical_id)."""

    predicates: tuple[str, ...]
    """The predicates that count as corroboration: the bundle's declared hierarchy predicates
    (``relationships.<REL>.hierarchy``), passed by the caller. Required (vocabulary review rule 7):
    no predicate name in code, so the former ``("made_by", "offers")`` default is gone."""

    @staticmethod
    def composite_key(product_surface: str, company_canonical_id: str) -> str:
        return f"{company_canonical_id}::{product_surface}"
