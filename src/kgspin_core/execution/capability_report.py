"""Per-run EXECUTED-capability report (WS-B-beta-1 B6).

## What it replaces, and why the banner was worse than nothing

The 17-line init banner logged one ``[ENABLED]``/``[DISABLED]`` line per head at
CONSTRUCTION, from the bundle flags, pipeline-blind. WS-A pinned what that cost
(register item M3): it reports what the bundle SAYS, not what the run DID, and
those differ in both directions —

* ``fan_out_deep`` ran GLiREL with ``glirel_head_enabled=False``, and the banner
  said DISABLED (register item H1);
* the entity-anchor head was reported by its flag while three further silent
  layers decided the real outcome (H6, M7);
* every fan-out head was reported on a discovery run and vice versa, because a
  constructor cannot know which pipeline is about to execute.

The Wave-1C head audit consumed those banner lines as evidence. That is how the
anchor head was mis-attributed to discovery-rapid.

## The contract (VP-Eng B6 condition: schema, serialization, consumer)

**Schema:** ``artifact``, ``schema_version``, ``pipeline``, ``source_document``,
``heads`` (list), ``failures`` (list), ``counts``. Each head entry carries
``head``, ``declared`` (what the bundle says), ``executed`` (what the run did),
``reason`` when the two differ, and ``detail`` for per-head structure such as the
anchor gate's layer map.

**Serialization:** a plain dict, attached to the extraction result's metadata by
the caller and written as JSON by demo/gate harnesses. No new file is written
from inside the engine — an engine that writes files to fixed paths is a
different problem.

**Consumer:** the tuning validation matrix and the A1 gate-read parity artifact
— this is that artifact's runtime twin. ``declared`` is comparable to the parity
matrix's static verdict; ``executed`` is the fact the matrix cannot know.

**Failure roster (VP-DS condition 5):** ``failures`` lists heads that were
declared-and-expected but did NOT execute, with the reason. A report of executed
heads alone would be a survivorship-biased success list — the exact bias the M2
fail-loud work exists to remove.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

ARTIFACT = "kgspin-core-executed-capability-report"
SCHEMA_VERSION = "1.0.0"


class CapabilityReport:
    """Accumulates per-head EXECUTED facts for one extraction run."""

    def __init__(self, pipeline: str = "", source_document: str = "") -> None:
        self.pipeline = pipeline
        self.source_document = source_document
        self._heads: List[Dict[str, Any]] = []

    def record(
        self,
        head: str,
        *,
        declared: Optional[bool],
        executed: bool,
        reason: str = "",
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record one head's declared-vs-executed pair.

        ``declared`` is what the bundle flag says; ``executed`` is what happened.
        Recording both is the point: a head where they disagree is exactly the
        class the banner could not express.
        """
        self._heads.append({
            "head": head,
            "declared": declared,
            "executed": bool(executed),
            "agrees_with_declaration": (
                None if declared is None else bool(declared) == bool(executed)
            ),
            "reason": reason or ("executed" if executed else "not executed"),
            "detail": detail or {},
        })

    def to_dict(self) -> Dict[str, Any]:
        failures = [
            h for h in self._heads
            if h["declared"] is True and not h["executed"]
        ]
        surprises = [
            h for h in self._heads
            if h["declared"] is False and h["executed"]
        ]
        return {
            "artifact": ARTIFACT,
            "schema_version": SCHEMA_VERSION,
            "pipeline": self.pipeline,
            "source_document": self.source_document,
            "heads": list(self._heads),
            # VP-DS condition 5 — the roster, not only the success list.
            "failures": failures,
            # The H1 class: executed while declared OFF. Named separately
            # because "the run did more than the bundle asked for" is a
            # different defect from "the run did less".
            "executed_while_declared_off": surprises,
            "counts": {
                "heads": len(self._heads),
                "executed": sum(1 for h in self._heads if h["executed"]),
                "declared_but_not_executed": len(failures),
                "executed_while_declared_off": len(surprises),
            },
        }


__all__ = ["ARTIFACT", "SCHEMA_VERSION", "CapabilityReport"]
