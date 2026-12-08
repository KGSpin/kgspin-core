"""The DEGRADED guard, keyed to what a family emits.

The failure this closes: GLiNER failed on 60–87% of chunks from
2026-09-18 to 2026-09-22 and every run exited 0, because (1) the per-chunk failure was
swallowed by an ``except Exception`` and (2) the earlier DEGRADED guard keyed on a ``degraded``
input the per-chunk refusal never set. Batch 2 bolted a ``degraded`` key onto that refusal;
this module replaces the key altogether (the old key and every reader of it
are REMOVED, not left beside the new path).

THE CONTRACT, per evidence family:

* every refused unit of work (a chunk, a hit, a swallowed backend call) is one ledger event
  carrying the family, the unit, the exception CLASS and its message (MAJOR-4: counting never
  replaces the cause), reason ``family_chunk_refused`` / the unit's own code;
* a family with any refused unit ends the step with ONE summary event whose inputs carry
  ``family_state: "DEGRADED"`` and the counts, and whose text is the line an operator reads::

      family=gliner state=DEGRADED refused_chunks=6/10 reason=RuntimeError

* the runner (``scripts/spec/run_v63_extract.py``) and the scorecard read ONLY
  ``family_state``; a DEGRADED run is not a measurement.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping

__all__ = [
    "DEGRADED",
    "FAMILY_CHUNK_REFUSED",
    "FAMILY_DEGRADED",
    "FAMILY_STATE_KEY",
    "degraded_events",
    "dominant_reason",
    "state_line",
]

#: The input key every consumer reads, and its one value.
FAMILY_STATE_KEY = "family_state"
DEGRADED = "DEGRADED"
#: Reason codes: one refused chunk; the family's end-of-step summary.
FAMILY_CHUNK_REFUSED = "family_chunk_refused"
FAMILY_DEGRADED = "family_degraded"


def dominant_reason(classes: Mapping[str, int]) -> str:
    """The most frequent exception class (ties: alphabetical), or ``none``."""
    if not classes:
        return "none"
    return sorted(classes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def state_line(family: str, refused: int, total: int, classes: Mapping[str, int],
               unit: str = "chunks") -> str:
    """``family=<f> state=DEGRADED refused_<unit>=<n>/<total> reason=<class>``."""
    return (f"family={family} state={DEGRADED} refused_{unit}={refused}/{total} "
            f"reason={dominant_reason(classes)}")


def count_classes(errors: Iterable[BaseException]) -> Dict[str, int]:
    return dict(Counter(type(e).__name__ for e in errors))


def degraded_events(events: Iterable[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """The DEGRADED family summaries among ledger events (dicts or MechanismEvents)."""
    out = []
    for e in events:
        inputs = e.get("inputs") if isinstance(e, Mapping) else getattr(e, "inputs", None)
        if (inputs or {}).get(FAMILY_STATE_KEY) == DEGRADED:
            out.append(e)
    return out
