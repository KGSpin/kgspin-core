"""
 Dead Letter Queue (DLQ) Store for rejected extraction candidates.

Accumulates rejected and quarantined candidates from the CleaningSieve and
EntityTypeSieve, serializing them as a .dlq.json file alongside extraction output.

Capped at 5,000 entries per extraction, prioritized by
highest confidence score. Logs a WARNING if the cap is hit.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

DLQ_CAPACITY_CAP = 5_000


@dataclass
class DLQStore:
    """Accumulates rejection records from sieve passes.

    Usage:
        store = DLQStore()
        store.add_relationship_rejections(sieve_result.rejected, source="cleaning_sieve")
        store.add_relationship_rejections(sieve_result.quarantined, source="cleaning_sieve_quarantine")
        store.add_entity_rejections(entity_sieve_result.removed, source="entity_type_sieve")
        store.save("/path/to/output/AAPL.dlq.json")
    """

    entries: List[Dict[str, Any]] = field(default_factory=list)
    cap_hit: bool = False

    def add_relationship_rejections(
        self,
        rejected: List[Dict[str, Any]],
        source: str = "cleaning_sieve",
    ) -> None:
        """Add relationship-level rejections from CleaningSieve."""
        for r in rejected:
            entry = {
                "type": "relationship",
                "source": source,
                "subject_text": r.get("subject", ""),
                "object_text": r.get("object", ""),
                "predicate": r.get("predicate", ""),
                "subject_type": r.get("subject_type", ""),
                "object_type": r.get("object_type", ""),
                "reason_code": r.get("reason_code", r.get("filter", "unknown")),
                "reason_detail": r.get("reason", ""),
                "confidence": r.get("confidence", 0.0),
                "recall_tier": "CORE",
            }
            self.entries.append(entry)

    def add_entity_rejections(
        self,
        removed: List,
        source: str = "entity_type_sieve",
    ) -> None:
        """Add entity-level rejections from EntityTypeSieve."""
        for ent in removed:
            text = getattr(ent, "text", str(ent))
            entity_type = getattr(ent, "entity_type", "UNKNOWN")
            confidence = getattr(ent, "confidence", 0.0)
            entry = {
                "type": "entity",
                "source": source,
                "entity_text": text,
                "entity_type": entity_type,
                "reason_code": "entity_type_sieve",
                "reason_detail": f"Removed by {source}",
                "confidence": confidence,
                "recall_tier": getattr(ent, "recall_tier", "CORE"),
            }
            self.entries.append(entry)

    def enforce_cap(self) -> None:
        """Enforce the 5,000 entry capacity cap. Keep highest-confidence entries."""
        if len(self.entries) > DLQ_CAPACITY_CAP:
            self.cap_hit = True
            logger.warning(
                "[DLQ] Capacity cap hit: %d entries exceed %d limit. "
                "Truncating to highest-confidence entries.",
                len(self.entries),
                DLQ_CAPACITY_CAP,
            )
            # Sort by confidence descending, keep top entries
            self.entries.sort(key=lambda e: e.get("confidence", 0.0), reverse=True)
            from kgspin_core.surface.refusal import record_cap
            record_cap('execution.dlq.enforce_cap', limit=DLQ_CAPACITY_CAP, observed=len(self.entries),
                       unit='entries')
            self.entries = self.entries[:DLQ_CAPACITY_CAP]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize DLQ to a dict."""
        self.enforce_cap()
        return {
            "version": "1.0",
            "total_entries": len(self.entries),
            "cap_hit": self.cap_hit,
            "entries": self.entries,
        }

    def save(self, output_path: str) -> str:
        """Save DLQ as JSON file. Returns the path written."""
        data = self.to_dict()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info("[DLQ] Saved %d entries to %s", len(self.entries), path)
        return str(path)
