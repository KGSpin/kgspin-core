"""Drop-reason ledger (S0).

A machine-readable record of every relationship / entity candidate that the
pipeline SUPPRESSES, INVERTS, or DROPS, tagged with the *mechanism* that
caused it. This is "S0" — the measurement bridge that makes every later
structural fix provable. A fix sprint runs the measurement harness
``--before <sha> --after <sha>`` and reads ``2A-inversion: 480 -> N`` straight
off the ledger instead of arguing from narration.

INSTRUMENTATION ONLY
--------------------
Every helper here is a no-op when the gate ``KGSPIN_DIAG_DROP_LEDGER`` is
unset, and **no helper mutates production data**. The ledger *observes* the
decision the pipeline already made; it never changes control flow or output.
Extraction output is byte-for-byte identical whether the ledger is on or off
(proven by ``tests/execution/test_drop_ledger_no_mutation.py``).

Gate
----
``KGSPIN_DIAG_DROP_LEDGER=1`` (same enable-value vocabulary as the sibling
``_diagnostic_log`` module). OFF by default → the only production cost is a
single ``os.environ`` read at each instrumented call site (the same per-call
budget the existing ``KGSPIN_DIAG_*`` gates already accept). Hot inner loops
capture the boolean once and guard the call, so an off ledger costs one read
per *function*, not per *candidate*.

Sinks (active only when the gate is on)
---------------------------------------
- The process-global **capture buffer**, when a capture is open
  (:func:`start_capture` / :func:`drain`, or the :func:`capture` context
  manager). The measurement harness opens a capture, runs one extraction,
  then drains the per-mechanism records. A per-extraction buffer is the right
  grain for the dockerized per-document worker fleet — each worker drains its
  own buffer; nothing crosses process boundaries.
- The module **logger**, as ``[DIAG:LEDGER] {json}`` lines, so records are
  grep-collectable even with no in-process capture wired (mirrors the
  ``[DIAG:REL]`` / ``[DIAG:SEG]`` / ``[DIAG:FUNNEL]`` convention).

Mechanism tags
--------------
Stable strings that map 1:1 onto the Phase-1 decision-context rubric
scenarios (the decision-context rubric). The wiring sites:

==================  ====================================================
tag                 decision site
==================  ====================================================
``2A-inversion``    ``cross_chunk_adjacency.resolve_cross_chunk_adjacency``
                    — main entity forced into the object slot; the inverted
                    permutation did NOT fire because ``source_types !=
                    target_types``.
``2A-xchunk-drop``  ``cross_chunk_adjacency`` — the string-keyed
                    ``(subj.lower, rel, obj.lower)`` dedup dropping a
                    cross-chunk re-surfacing.
``2B-type-gate``    ``RelationshipRule.evaluate`` empty-pool early return —
                    object not pre-typed (e.g. COMMERCIAL_OFFERING).
``3-alias-dup``     ``GlobalAnchorTable.build`` — two surface variants left
                    UNMERGED (near-miss Jaccard below threshold).
``7-truncation``    ``triple_scorer._score_triples`` circuit breaker —
                    candidate pools truncated by proximity.
``2C-pronoun``      ``resolution_engine.find_subject_entity`` — a pronoun
                    subject collapsed onto the main entity.
``4-self-ref``      ``triple_scorer._score_triples`` — self-loop pruning
                    (subject == object).
``6-seed-gate``     ``seed_resolver.apply_seed_lock`` — admission-gate
                    rejection (no birth certificate).
==================  ====================================================

Record schema (all fields optional except ``mechanism``)::

    {
      "mechanism":          one of the tags above,
      "pipeline":           extractor key, e.g. "discovery_deep" (best-effort),
      "doc_id":             source document / main entity (best-effort),
      "subject":            would-be subject surface,
      "predicate":          relationship predicate,
      "object":             would-be object surface,
      "evidence_sentence":  the firing sentence / snippet,
      "state":              the decision state that caused it
                            (types, main_entity_role, chunk_nums, ...),
      "provenance_triple":  optional (subj, pred, obj) provenance tuple,
    }
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger("kgspin_core.diagnostic")


_ENV_VAR = "KGSPIN_DIAG_DROP_LEDGER"

# Sentinel env-var values that count as "enabled". Anything else (including
# "0" / "false" / missing) is disabled. Kept narrow on purpose, matching the
# sibling ``_diagnostic_log`` module: a typoed value leaves the ledger OFF
# rather than half-on.
_ENABLED_VALUES = frozenset({"1", "true", "yes", "on"})


# --- Mechanism tags (the rubric mechanism -> ledger tag mapping) -----------
MECH_2A_INVERSION = "2A-inversion"
MECH_2A_XCHUNK_DROP = "2A-xchunk-drop"
MECH_2B_TYPE_GATE = "2B-type-gate"
MECH_3_ALIAS_DUP = "3-alias-dup"
MECH_7_TRUNCATION = "7-truncation"
MECH_2C_PRONOUN = "2C-pronoun"
MECH_4_SELF_REF = "4-self-ref"
MECH_6_SEED_GATE = "6-seed-gate"

#: The full, stable mechanism set. The harness uses this to seed a
#: zero-filled per-mechanism count table so a baseline always reports every
#: mechanism (a mechanism with 0 drops is a finding, not an omission).
MECHANISMS: Tuple[str, ...] = (
    MECH_2A_INVERSION,
    MECH_2A_XCHUNK_DROP,
    MECH_2B_TYPE_GATE,
    MECH_3_ALIAS_DUP,
    MECH_7_TRUNCATION,
    MECH_2C_PRONOUN,
    MECH_4_SELF_REF,
    MECH_6_SEED_GATE,
)


# --- Process-global capture buffer -----------------------------------------
# ``None`` when no capture is open. A capture is a plain list of record dicts;
# the harness owns its lifetime via start_capture()/drain() (or the capture()
# context manager). Scoped to one extraction in the worker-per-document model.
_CAPTURE: Optional[List[Dict[str, Any]]] = None


def drop_ledger_enabled() -> bool:
    """True iff ``KGSPIN_DIAG_DROP_LEDGER`` is set to an enable value.

    Cheap: one ``os.environ`` read + frozenset membership. This is the only
    cost an OFF ledger imposes on the production path. Hot loops should
    capture the result once and guard their call site with it rather than
    re-reading per candidate.
    """
    val = os.environ.get(_ENV_VAR)
    if val is None:
        return False
    return val.strip().lower() in _ENABLED_VALUES


def start_capture() -> List[Dict[str, Any]]:
    """Open a fresh capture buffer and return it.

    Records emitted while the buffer is open are appended to it (in addition
    to the ``[DIAG:LEDGER]`` log line). Idempotent in spirit: opening a new
    capture replaces any previous one. The returned list is the live buffer —
    callers normally use :func:`drain` rather than reading it directly.
    """
    global _CAPTURE
    _CAPTURE = []
    return _CAPTURE


def stop_capture() -> None:
    """Close the current capture buffer (subsequent records only log)."""
    global _CAPTURE
    _CAPTURE = None


def drain() -> List[Dict[str, Any]]:
    """Return the captured records and close the buffer.

    Returns an empty list if no capture is open. The harness calls this once
    after an extraction to collect that run's ledger.
    """
    global _CAPTURE
    records = _CAPTURE if _CAPTURE is not None else []
    _CAPTURE = None
    return records


@contextmanager
def capture() -> Iterator[List[Dict[str, Any]]]:
    """Context manager wrapping :func:`start_capture` / :func:`drain`.

    Yields the live buffer; on exit the buffer is closed. Example::

        with capture() as buf:
            extractor.extract(...)
        records = list(buf)
    """
    buf = start_capture()
    try:
        yield buf
    finally:
        stop_capture()


def record_drop(
    mechanism: str,
    *,
    pipeline: Optional[str] = None,
    doc_id: Optional[str] = None,
    subject: Optional[str] = None,
    predicate: Optional[str] = None,
    object: Optional[str] = None,  # noqa: A002 - schema field name is "object"
    evidence_sentence: Optional[str] = None,
    state: Optional[Dict[str, Any]] = None,
    provenance_triple: Optional[Any] = None,
) -> None:
    """Record one suppressed / inverted / dropped candidate.

    No-op when the gate is unset. Call sites in hot loops SHOULD additionally
    guard with a once-captured :func:`drop_ledger_enabled` boolean so the
    per-candidate cost is a single boolean test, not an ``os.environ`` read.

    Never raises: a serialization failure logs a recognizable tag and returns,
    so a logging helper can never crash extraction (matches the
    ``_diagnostic_log`` contract).
    """
    if not drop_ledger_enabled():
        return

    record: Dict[str, Any] = {"mechanism": mechanism}
    if pipeline is not None:
        record["pipeline"] = pipeline
    if doc_id is not None:
        record["doc_id"] = doc_id
    if subject is not None:
        record["subject"] = subject
    if predicate is not None:
        record["predicate"] = str(predicate)
    if object is not None:
        record["object"] = object
    if evidence_sentence is not None:
        record["evidence_sentence"] = evidence_sentence
    if state is not None:
        record["state"] = state
    if provenance_triple is not None:
        record["provenance_triple"] = provenance_triple

    if _CAPTURE is not None:
        _CAPTURE.append(record)

    try:
        body = json.dumps(record, default=_json_safe, sort_keys=True)
    except (TypeError, ValueError) as exc:
        logger.info(
            "[DIAG:LEDGER] serialization_failed mechanism=%s type=%s msg=%s",
            mechanism, type(exc).__name__, exc,
        )
        return
    logger.info("[DIAG:LEDGER] %s", body)


def _json_safe(obj: Any) -> Any:
    """Best-effort JSON fallback (enum-like -> ``.value``, else ``repr``)."""
    if hasattr(obj, "value"):
        return obj.value
    if isinstance(obj, (set, frozenset)):
        return sorted(repr(x) for x in obj)
    return repr(obj)


__all__ = [
    "drop_ledger_enabled",
    "start_capture",
    "stop_capture",
    "drain",
    "capture",
    "record_drop",
    "MECHANISMS",
    "MECH_2A_INVERSION",
    "MECH_2A_XCHUNK_DROP",
    "MECH_2B_TYPE_GATE",
    "MECH_3_ALIAS_DUP",
    "MECH_7_TRUNCATION",
    "MECH_2C_PRONOUN",
    "MECH_4_SELF_REF",
    "MECH_6_SEED_GATE",
]
