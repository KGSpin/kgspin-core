"""Entity-mastering resolver cascade (PRD-RESOLVER-CORE-cascade).

Foundation components:

* :mod:`pii_scrubber` — ReDoS-safe PII redaction at the model boundary.
* :mod:`candidate_retriever` — hybrid BM25 + dense + RRF cheap-retrieve tier.
* :mod:`model_agnostic_client` — generic learned-tier interface + mock judge
  + in-memory loom service.
* :mod:`types` — request/response + loom service contracts.

``core`` owns the orchestration entry point and CALLS the loom persist/read
service; loom never calls core.
"""

from __future__ import annotations

from .candidate_retriever import CandidateRetriever, DenseIndex, MasterRecord
from .config import (
    CalibratedThresholdsDoc,
    GateAwareJudgeConfig,
    GateDecision,
    GateVerdictDoc,
    MasterTypeVerdict,
)
from .model_agnostic_client import InMemoryLoom, MockJudge, ModelAgnosticClient
from .pii_scrubber import PIIScrubber, ScrubReport, scrub_context
from .types import (
    EdgeQuery,
    GraphEdge,
    LoomService,
    MasterCandidate,
    ResolutionDecision,
    ResolutionRequest,
    ResolutionResponse,
)

__all__ = [
    "CandidateRetriever",
    "DenseIndex",
    "MasterRecord",
    "CalibratedThresholdsDoc",
    "GateAwareJudgeConfig",
    "GateDecision",
    "GateVerdictDoc",
    "MasterTypeVerdict",
    "InMemoryLoom",
    "MockJudge",
    "ModelAgnosticClient",
    "PIIScrubber",
    "ScrubReport",
    "scrub_context",
    "EdgeQuery",
    "GraphEdge",
    "LoomService",
    "MasterCandidate",
    "ResolutionDecision",
    "ResolutionRequest",
    "ResolutionResponse",
]
