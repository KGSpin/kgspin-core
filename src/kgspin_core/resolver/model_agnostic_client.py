"""Model-agnostic client + in-memory loom service for the resolver cascade.

The cascade never imports a concrete model. The learned tier is reached
through :class:`ModelAgnosticClient`, a generic interface that
a domain-morphology package implements with fastText / SLM cross-encoders.
Because the cascade is config-driven, the tier can be swapped (fastText ->
SLM) entirely via the bundle YAML with no change to ``core`` engine code.

:class:`MockJudge` is the Tier-2 stand-in used in tests/demos. It honors the
full :class:`ResolutionResponse` contract (decision, calibrated_confidence,
stage_id, model_id, model_hash) and is wired into the cascade — but it
**writes nothing live**: it never calls :meth:`LoomService.persist_resolution`.
The Tier-3 write gate is preserved.

:class:`InMemoryLoom` is the in-process :class:`LoomService` for
tests/demos. Production wires the real ``kgspin-loom`` service; ``core``
*calls* it (loom never calls core).
"""

from __future__ import annotations

import hashlib
import logging
from typing import Dict, List, Optional, Protocol, Sequence

from .types import (
    EdgeQuery,
    GraphEdge,
    MasterCandidate,
    ResolutionDecision,
    ResolutionRequest,
    ResolutionResponse,
)

logger = logging.getLogger(__name__)


class ModelAgnosticClient(Protocol):
    """Generic learned-tier interface implemented by domain-morphology.

    The cascade hands the client a request (carrying ``scrubbed_context``)
    plus the retrieved candidates, and gets back a contract-conforming
    response. The client owns its own ``model_id`` / ``model_hash``.
    """

    @property
    def model_id(self) -> str: ...

    @property
    def model_hash(self) -> str: ...

    def judge(
        self, request: ResolutionRequest, candidates: Sequence[MasterCandidate]
    ) -> ResolutionResponse: ...


class MockJudge:
    """Non-writing Tier-2 judge stand-in.

    Picks the top candidate, reports a calibrated confidence, and conforms to
    the response contract. It NEVER persists — the write gate stays closed.
    The instance records the ``scrubbed_context`` it last saw so tests can
    assert (a) it was invoked and (b) it received scrubbed (not raw) context.
    """

    STAGE_ID = "model_judge"

    def __init__(self, model_id: str = "mock-judge-v0", confidence: float = 0.91):
        self._model_id = model_id
        self._confidence = confidence
        self._model_hash = hashlib.sha256(model_id.encode()).hexdigest()[:16]
        self.invocations: List[Dict[str, object]] = []
        """Audit log: one entry per judge() call. Demo/test evidence."""

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_hash(self) -> str:
        return self._model_hash

    def judge(
        self, request: ResolutionRequest, candidates: Sequence[MasterCandidate]
    ) -> ResolutionResponse:
        # Record what we were handed — proves scrubbed_context (not raw)
        # crossed the boundary, and that we never wrote anything.
        self.invocations.append(
            {
                "surface": request.surface,
                "scrubbed_context": request.scrubbed_context,
                "n_candidates": len(candidates),
                "wrote": False,
            }
        )
        logger.debug(
            "MockJudge invoked for %r with %d candidates (non-writing)",
            request.surface,
            len(candidates),
        )

        if not candidates:
            return ResolutionResponse(
                decision=ResolutionDecision.DEFERRED,
                surface=request.surface,
                stage_id=self.STAGE_ID,
                calibrated_confidence=0.0,
                model_id=self._model_id,
                model_hash=self._model_hash,
                trace=("model_judge:no_candidates",),
            )

        best = candidates[0]
        # Tier-2 is mocked + non-writing: we DEFER rather than RESOLVE so the
        # live write path (Tier-3) is never exercised by the mock.
        return ResolutionResponse(
            decision=ResolutionDecision.DEFERRED,
            surface=request.surface,
            stage_id=self.STAGE_ID,
            master_id=best.master_id,
            calibrated_confidence=self._confidence,
            model_id=self._model_id,
            model_hash=self._model_hash,
            candidates=tuple(candidates),
            trace=("model_judge:deferred_no_write",),
        )


class InMemoryLoom:
    """In-process :class:`LoomService` for tests and demos.

    Holds a master candidate table and a local extraction-graph edge set.
    :meth:`read_corroborating_edges` answers an entire :class:`EdgeQuery` in
    a single pass (no per-candidate round-trips).
    """

    def __init__(
        self,
        candidates_by_surface: Optional[Dict[str, List[MasterCandidate]]] = None,
        edges: Optional[Sequence[GraphEdge]] = None,
    ):
        self._candidates = candidates_by_surface or {}
        self._edges = list(edges or [])
        self.persisted: List[ResolutionResponse] = []
        self.read_corroborating_calls = 0
        """Counter — a test asserts this is 1 for a multi-candidate Duck-Test
        (proves the batch query, not N+1)."""

    def read_candidates(
        self,
        surface: str,
        *,
        entity_type: str,  # noqa: ARG002 — LoomService contract param; in-memory impl keys on surface only
        company_canonical_id: Optional[str] = None,  # noqa: ARG002 — contract param
    ) -> Sequence[MasterCandidate]:
        return self._candidates.get(surface.lower(), [])

    def read_corroborating_edges(self, edges_query: EdgeQuery) -> Dict[str, List[GraphEdge]]:
        self.read_corroborating_calls += 1
        wanted = set(edges_query.pairs)
        predicates = set(edges_query.predicates)
        result: Dict[str, List[GraphEdge]] = {
            EdgeQuery.composite_key(prod, comp): [] for prod, comp in edges_query.pairs
        }
        for edge in self._edges:
            if edge.predicate not in predicates:
                continue
            for prod, comp in wanted:
                # Corroboration: product--made_by/offers-->company in either
                # direction (offers: company->product; made_by: product->company).
                connects_pair = {edge.subject_id, edge.object_id} == {prod, comp}
                if connects_pair:
                    result[EdgeQuery.composite_key(prod, comp)].append(edge)
        return result

    def persist_resolution(self, response: ResolutionResponse) -> bool:
        self.persisted.append(response)
        return True
