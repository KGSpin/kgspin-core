"""Fail-loud detection errors.

## The defect

Extraction's detection stage is full of blocks shaped like this::

    try:
        ...load a model / chunk the text / build a record...
    except Exception as exc:
        logger.info("... degraded"); return result

Each one is individually defensible — a model that will not load should not take
the whole document down. Together they are a **silent partial extraction**: the
run returns a well-formed ``ExtractionResult`` with fewer records than the
document contains, and nothing in the payload says why. Downstream, that is
indistinguishable from a document that genuinely had less in it. A recall
regression caused by a missing wheel and one caused by a bad rule look
identical from the outside, which is the property that makes this a MAJOR.

## The fix, in two halves

**Always account.** Every swallowed detection failure is recorded on a
:class:`DetectionErrorLedger` carried for the duration of one extraction. The
ledger's ``exception_counts`` summary rides out on the ``ExtractionResult`` so
the count is visible in the payload, not only in a log stream nobody reads.

**Never raise from a bundle flag**. Fail-loud is ENGINE
policy, not a domain lever: a declared registrant that never becomes a candidate
exits 4 (`registrant_absent`, the run harness); every other detection failure is
recorded here with its kind and stage and is never silently defaulted. The
legacy ``detection_fail_loud_enabled`` bundle read is removed (intent record:
``docs/refactor/unserved-keys/detection_fail_loud_enabled.md``).

With no failures, the
ledger is empty and the ``ExtractionResult`` field stays ``None``, so
``to_dict()`` omits it and the payload is byte-identical to the ledger-less
payload. Absent and empty are different states here — the same contract
``unattached_mentions`` follows.

## The taxonomy is STRUCTURAL, not domain-specific

Kinds name *what stage of machinery broke*, never what the document was about.
That keeps the taxonomy usable by a consumer whose domain the authors never met
(the binding domain-agnostic rule) and keeps the counts comparable across
corpora.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class DetectionErrorKind:
    """Structural failure kinds. Values are stable payload strings.

    Deliberately a namespace of ``str`` constants rather than an ``Enum``: these
    values are serialized into the extraction payload and read by consumers in
    other repos, so a plain string is the contract and an enum member would only
    add a conversion step at every boundary.
    """

    MODEL_LOAD = "model_load"
    """A detection model / backend could not be constructed or loaded."""

    MODEL_PREDICT = "model_predict"
    """A loaded model raised while scoring a span, sentence or pair."""

    TEXT_SEGMENTATION = "text_segmentation"
    """Chunking / sentence splitting failed, so a stage saw no text to work on."""

    PARSER = "parser"
    """Document parsing or preparation failed (e.g. the table-to-sentence pass)."""

    RECORD_CONSTRUCTION = "record_construction"
    """A detected candidate could not be turned into an entity/relationship."""

    RULE_EVALUATION = "rule_evaluation"
    """A deterministic rule or matcher raised while evaluating a candidate."""

    UNKNOWN = "unknown"
    """Nothing more specific is known. Recorded, never guessed at."""

    ALL = (
        MODEL_LOAD,
        MODEL_PREDICT,
        TEXT_SEGMENTATION,
        PARSER,
        RECORD_CONSTRUCTION,
        RULE_EVALUATION,
        UNKNOWN,
    )


class DetectionErrorLedger:
    """Per-extraction accounting of swallowed detection failures.

    One ledger per document. It is deliberately *not* global: a fleet worker
    processes documents back to back, and a ledger that outlived a document
    would attribute document N's failures to document N+1.
    """

    __slots__ = ("_entries",)

    def __init__(self) -> None:
        self._entries: List[Dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    @property
    def entries(self) -> List[Dict[str, Any]]:
        return list(self._entries)

    def record(
        self,
        *,
        kind: str,
        stage: str,
        exc: BaseException,
        detail: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Account for one swallowed failure. Never raises.

        ``context`` carries a caller's STRUCTURED fields onto the entry — the
        detector-placement vocabulary's ``component`` / ``declared`` /
        ``placement`` / ``effective_backend``
        (:mod:`kgspin_core.execution.detector_placement`). Merged, never
        overwriting the taxonomy keys above, and absent when not supplied, so
        every entry written before this sprint is byte-identical.

        Returns the entry it appended, so a caller that must also carry the
        finding somewhere else (the run-level placement check stamps it onto
        the ``ExtractionResult``) reports the SAME record rather than building
        a second one that can drift from this.
        """
        if kind not in DetectionErrorKind.ALL:
            kind = DetectionErrorKind.UNKNOWN
        entry: Dict[str, Any] = {
            "kind": kind,
            "stage": str(stage),
            "exception_type": type(exc).__name__,
            "message": str(exc),
        }
        if detail:
            entry["detail"] = str(detail)
        if context:
            for key, value in context.items():
                entry.setdefault(str(key), value)
        self._entries.append(entry)

        return entry

    def exception_counts(self) -> Dict[str, Any]:
        """The payload summary: total plus per-kind and per-stage breakdowns.

        ``total == 0`` is the healthy state and is what the smoke acceptance
        criterion asserts. The breakdowns exist so a non-zero total is
        actionable without re-running with logging turned up.
        """
        from .detector_placement import is_placement_record

        by_kind: Dict[str, int] = {}
        by_stage: Dict[str, int] = {}
        for entry in self._entries:
            by_kind[entry["kind"]] = by_kind.get(entry["kind"], 0) + 1
            by_stage[entry["stage"]] = by_stage.get(entry["stage"], 0) + 1
        return {
            "total": len(self._entries),
            "by_kind": by_kind,
            "by_stage": by_stage,
            # DECLARED DETECTORS THAT DID NOT RUN — the count a reader needs
            # without grepping.
            #
            # Deliberately NOT ``total``. ``total`` counts every swallowed
            # failure, and one unplaced model raises once per sentence, so a
            # single lost detector can read as hundreds. ``degradations``
            # answers the different, smaller question the operator actually
            # asks — "how many of the detectors I declared never ran?" — and
            # its definition lives in ONE place
            # (``detector_placement.is_placement_record``) so it cannot mean
            # two things to two readers.
            "degradations": sum(1 for e in self._entries if is_placement_record(e)),
        }

    def to_payload(self) -> Optional[Dict[str, Any]]:
        """The ``ExtractionResult.detection_errors`` value, or ``None`` if clean.

        ``None`` — not ``{}`` and not a zeroed summary — so ``to_dict()`` omits
        the section entirely on a healthy run and the baseline payload does not
        move. A consumer that sees the key at all knows something was swallowed.
        """
        if not self._entries:
            return None
        return {
            "exception_counts": self.exception_counts(),
            "entries": self.entries,
        }


# ---------------------------------------------------------------------------
# WS-B-beta-1 B5 — the context-bound ledger
# ---------------------------------------------------------------------------
#
# The ledger was first wired only at the sites that happened to have it in
# scope. WS-A measured the result: the heaviest degrade sites — the spaCy
# producer, the GLiNER seam, the NLI sieve — never reached it, because they sit
# in adapters and helpers that are handed a ``bundle`` and no ledger. Threading
# a ledger parameter through every one of those signatures is what nobody did
# for a year, and the silence is the consequence.
#
# A ContextVar bound for the duration of one extraction removes the reason not
# to record. It is per-extraction and per-context, so the fleet-worker property
# the ledger was built for still holds: a ledger cannot outlive its document, and
# concurrent extractions in one process do not share one.

_CURRENT_LEDGER: "contextvars.ContextVar[Optional[DetectionErrorLedger]]" = (
    contextvars.ContextVar("kgspin_detection_ledger", default=None)
)


@contextlib.contextmanager
def bind_ledger(ledger: "DetectionErrorLedger"):
    """Bind ``ledger`` as the current extraction's ledger for this context."""
    token = _CURRENT_LEDGER.set(ledger)
    try:
        yield ledger
    finally:
        _CURRENT_LEDGER.reset(token)


def set_current_ledger(ledger: "DetectionErrorLedger") -> None:
    """Bind ``ledger`` at the moment the per-document ledger is created.

    Deliberately mirrors ``self._detection_errors = DetectionErrorLedger()``:
    same lifecycle, same reset discipline, so the binding inherits the ledger's
    "one ledger per document, reset not appended" property rather than
    inventing a second lifetime for the same object to live under.
    """
    _CURRENT_LEDGER.set(ledger)


def current_ledger() -> Optional["DetectionErrorLedger"]:
    return _CURRENT_LEDGER.get()


def record_degradation(
    *,
    kind: str,
    stage: str,
    exc: Optional[BaseException] = None,
    detail: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Record a silent-degrade site from anywhere, ledger in scope or not.

    Falls back to a throwaway ledger when nothing is bound, exactly as
    ``_detection_ledger`` already does — accounting is unconditional.
    """
    ledger = _CURRENT_LEDGER.get()
    if ledger is None:
        ledger = DetectionErrorLedger()
    return ledger.record(
        kind=kind,
        stage=stage,
        exc=exc if exc is not None else RuntimeError(detail or stage),
        detail=detail,
        context=context,
    )


def merged_payload(
    existing: Optional[Dict[str, Any]],
    entries: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Fold run-level entries into a document's ``detection_errors`` payload.

    A run's BIND-time findings and a document's mid-flight ones are recorded on
    DIFFERENT ledgers, because they genuinely have different lifetimes: the
    orchestrator's ledger exists for the run, and each extractor constructs its
    own per-document one (a ledger that outlived a document would attribute its
    failures to the next). The RESULT is the run's report to the operator,
    though, so a finding made before the first document must still arrive on it
    — otherwise the check fires, logs, and the payload the reader actually
    parses says nothing, which is the silence this sprint is closing.

    Run-level entries come FIRST: they were found first, and a preflight
    finding read after 3,000 per-sentence ones is a finding nobody reaches.

    ``None`` in and no entries out stays ``None`` — the ABSENT-not-empty
    contract the ledger established, so a healthy document's payload does not move.
    """
    if not entries:
        return existing
    ledger = DetectionErrorLedger()
    ledger._entries.extend(entries)
    ledger._entries.extend((existing or {}).get("entries") or [])
    return ledger.to_payload()


__all__ = [
    "merged_payload",
    "bind_ledger",
    "current_ledger",
    "record_degradation",
    "set_current_ledger",
    "DetectionErrorKind",
    "DetectionErrorLedger",
]
