"""Deterministic evidence validation.

The one public entry point is :func:`validate_evidence`; the verdict it returns
is :class:`EvidenceVerdict`. The contract — reason codes, spans and what
``verified`` means (text containment, never truth) — is
``docs/architecture/contracts/evidence-validation.md``.
"""

from kgspin_core.evidence.validate import (
    AMBIGUOUS,
    DIGEST_MISMATCH,
    EVIDENCE_STATUSES,
    LOCATED,
    NO_EVIDENCE_RETURNED,
    POSITION_OUT_OF_BOUNDS,
    QUOTE_NOT_FOUND,
    REASONS,
    SURFACE_MISSING,
    UNVERIFIED,
    VALIDATOR_VERSION,
    VERIFIED,
    EvidenceVerdict,
    PreparedText,
    normalise,
    normalise_with_projection,
    text_digest,
    validate_evidence,
)

__all__ = [
    "AMBIGUOUS", "DIGEST_MISMATCH", "EVIDENCE_STATUSES", "LOCATED", "NO_EVIDENCE_RETURNED",
    "POSITION_OUT_OF_BOUNDS", "QUOTE_NOT_FOUND", "REASONS", "SURFACE_MISSING", "UNVERIFIED",
    "VALIDATOR_VERSION", "VERIFIED", "EvidenceVerdict", "PreparedText", "normalise",
    "normalise_with_projection", "text_digest", "validate_evidence",
]
