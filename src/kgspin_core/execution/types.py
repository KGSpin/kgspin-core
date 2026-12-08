"""
Shared data types for the execution layer.

Contains data-holding classes (dataclasses) shared across execution modules:
extractor, structural_patterns, cleaning_sieve, stitcher.

Constraint: This module must contain ONLY data-holding
classes (dataclasses/NamedTuples) and TypeAliases. NO logic, factory methods,
or external service clients.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional



@dataclass
class SieveCandidate:
    """Unified candidate from any relationship head."""

    subject_text: str
    subject_type: str
    predicate: str
    object_text: str
    object_type: str
    confidence: float
    evidence_sentence: str
    chunk_id: str
    sentence_idx: int
    source_path: str  # which head produced it: "discovery", "anchor",
                      # "relation_model", "pairwise", "table", "fan_out", ...

    # Discovery-specific
    verb_phrase: Optional[str] = None

    # Scoring
    fingerprint_similarity: float = 0.0

    # Arbitrary metadata (revenue amount, filing date, etc.)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Proper noun provenance flags ( Evidence Hook Rule)
    # True = named entity (e.g. "Merck"), False = generic noun (e.g. "competitors")
    subject_is_proper: bool = True
    object_is_proper: bool = True

    @property
    def normalized_key(self) -> str:
        """Dedup key: lowercased (subject, predicate, object)."""
        return (
            f"{self.subject_text.lower().strip()}|"
            f"{self.predicate.lower().strip()}|"
            f"{self.object_text.lower().strip()}"
        )


@dataclass
class SieveResult:
    """Output of the cleaning sieve."""

    accepted: List[SieveCandidate]
    rejected: List[Dict[str, Any]]
    stats: Dict[str, int]
    #  Quarantine — soft rejects from precision sieve filters.
    # These are candidates that could potentially be restored by a user.
    # Separate from 'rejected' which are hard rejects from structural filters.
    quarantined: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def dlq(self) -> List[Dict[str, Any]]:
        """ Dead-letter queue — structured rejection records.

        Returns rejected items as a list of dicts with standardized fields
        for audit and debugging. Each entry has:
        - subject_text, object_text, predicate
        - subject_type, object_type
        - reason_code (enumerable: entity_stoplist, type_saw_constraint,
          type_saw_descriptor, entropy_saw, temporal_saw, nli, tuple_constraint)
        - reason_detail (human-readable explanation)
        - confidence
        """
        dlq_entries = []
        for r in self.rejected:
            dlq_entries.append({
                "subject_text": r.get("subject", ""),
                "object_text": r.get("object", ""),
                "predicate": r.get("predicate", ""),
                "subject_type": r.get("subject_type", ""),
                "object_type": r.get("object_type", ""),
                "reason_code": r.get("reason_code", r.get("filter", "unknown")),
                "reason_detail": r.get("reason", ""),
                "confidence": r.get("confidence", 0.0),
            })
        return dlq_entries

    @property
    def type_violation_log(self) -> List[Dict[str, Any]]:
        """ Structured type violation log for audit.

        Returns only type_saw_constraint rejections — relationships where the
        subject/object type didn't match the bundle's declared constraints.
        """
        return [
            entry for entry in self.dlq
            if entry["reason_code"] == "type_saw_constraint"
        ]
