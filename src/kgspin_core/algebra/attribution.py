"""ENTRY ATTRIBUTION -- the verbose logging level, and the record it writes.

THE QUESTION THIS ANSWERS.  A relationship edge in ``-output.json`` says WHAT
was concluded and nothing about HOW.  Two wrong ``acquired`` edges out of one
sentence look exactly like two right ones, so the only way to find out which
producer seated which candidate on what evidence was to re-derive it by hand
from a 4MB ledger of aggregates.  At verbose level every relationship producer
writes ONE record per edge DECISION -- bound and refused alike -- carrying the
trigger token, the sentence, the seat resolution, the candidates that lost and
why, the producing module and its score.

THREE PROPERTIES THIS MODULE EXISTS TO KEEP:

1. **OUTPUT INVARIANCE.**  Verbose on and verbose off must produce a
   byte-identical ``-output.json``.  Nothing here is reachable from a verdict:
   the records live in their own stream on the ledger, never in
   ``mechanism_events`` (whose COUNT is an output field) and never in the
   run trace (whose ``elapsed_ms`` rows are the step budget).  A logging flag
   that moves a verdict is the defect family this sprint is chasing, wearing a
   new coat.

2. **NO RE-DERIVATION** (VP-Eng MAJOR-4).  A record is written from the
   seat-resolution intermediates the default path ALREADY holds.  Callers build
   nothing for logging: every site guards on :attr:`FlowState.verbose` first, so
   at default level not even the record dict is allocated.  Independently
   re-scanning a document to describe a decision would make the log its own
   second implementation of the binder -- and a second implementation that
   disagrees is worse than no log at all.

3. **A BOUNDED STREAM** (VP-Eng MINOR-1).  Every variable-length field is
   capped (:data:`SENTENCE_CHARS`, :data:`SURFACE_CHARS`,
   :data:`CANDIDATE_WHY_CHARS`, :data:`MAX_CANDIDATES_PER_SEAT`) and the
   document as a whole is capped TWICE -- at :data:`DEFAULT_RECORD_CAP` records
   and at :data:`DEFAULT_BYTE_BUDGET` bytes, because the field caps multiply and
   a record count alone does not bound bytes.  Both caps are HARD and both are
   ANNOUNCED: on reaching one the log writes a final ``truncated`` record naming
   which cap fired, and then counts what it dropped, because a verbose stream
   that quietly stopped is a log that lies by omission about the tail of a
   document.

WHY NOT A MECHANISM EVENT.  R10's mechanism roster is a CLOSED contract whose
consumer is the T2 probe suite, and ``mechanism_events`` is a counted
field of ``-output.json``.  Adding per-edge mechanisms would have moved that
count -- failing the invariance pin -- and put a logging level inside a
cross-repo contract.  The attribution stream is a non-contract side channel by
construction: no probe reads it, and the invariance comparison excludes the ledger
file for exactly this reason.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = [
    "LOG_LEVELS",
    "DEFAULT_LOG_LEVEL",
    "VERBOSE",
    "DEFAULT_RECORD_CAP",
    "DEFAULT_BYTE_BUDGET",
    "normalize_log_level",
    "AttributionRecord",
    "AttributionLog",
    "seat",
    "candidate",
]

#: The closed level vocabulary.  Two levels, not a numeric scale: the sprint
#: buys ONE new level and a scale invites a third that nobody defined.
LOG_LEVELS = ("default", "verbose")
DEFAULT_LOG_LEVEL = "default"
VERBOSE = "verbose"

#: HARD per-document caps (VP-Eng MINOR-1, "report the cap chosen and why").
#: There are TWO, because a record cap alone does not bound a stream: the
#: variable-length fields multiply, and 5,000 records of worst-case width is
#: ~110 MB, which would breach the ratified "verbose <= 10x default" bound on
#: any document whose default ledger is under ~11 MB.  A bound that the field
#: caps can arithmetically exceed is not a bound.  So:
#:
#: * :data:`DEFAULT_RECORD_CAP` bounds HOW MANY decisions are described.  5,000
#:   is far above what any document in the acceptance set produces -- a 10-K's
#:   relationship producers reach the low thousands of edge DECISIONS at most,
#:   counting refusals, and the low hundreds of bound edges -- so it is a
#:   backstop against a pathological document, not a routine truncation.
#: * :data:`DEFAULT_BYTE_BUDGET` bounds HOW BIG the stream gets, and it is the
#:   one that actually holds the growth bound.  Measured 2026-09-04 over core's
#:   pinned manifest, the default-level ledger runs 6.3 MB (a 10-Q) to 16.7 MB
#:   (the largest 10-K); a stream that spent the entire 8 MiB budget would
#:   therefore reach 2.3x on the smallest of them -- the ratified 10x bound holds
#:   by a factor of four in the worst case these caps arithmetically allow.  The
#:   worst OBSERVED case is 1.108x, on a 4,000-character window.
#:
#:   IT IS AN ABSOLUTE PROXY FOR A RELATIVE BOUND, and the gap is named here
#:   rather than papered over (VP-Eng Phase-3 AI-2).  The ratified bound is
#:   "verbose <= 10x default", but the default-level size for THIS document is
#:   not known while the run is still producing it, so nothing in this process
#:   can enforce a ratio.  THE CONDITION UNDER WHICH THE PROXY WOULD FAIL: a
#:   document whose default-level ledger is under ~0.93 MB (8 MiB / 9) AND whose
#:   producers emit enough edge decisions to spend the whole budget -- about
#:   8,000 records at the measured ~1.1 KB each, which :data:`DEFAULT_RECORD_CAP`
#:   makes unreachable, so in practice the two caps bracket each other.  A SHORT
#:   document with a PATHOLOGICAL producer is the only shape that could
#:   approach it.  It would not pass silently: the pin harness computes the real
#:   per-document ratio and FAILS on it (``within_bound``), and any expansion of
#:   the acceptance set must re-read that ratio rather than inherit this one.
#:   The budget is the guarantee; the measurement is the check on the guarantee.
#:
#: Whichever binds first fires, and firing is ANNOUNCED: the log writes one
#: final ``truncated`` record naming which cap it was, and counts what it
#: dropped.  A verbose stream that quietly stopped is a log that lies by
#: omission about the tail of a document.
DEFAULT_RECORD_CAP = 5000
DEFAULT_BYTE_BUDGET = 8 * 1024 * 1024

#: Variable-length field bounds.  ``SENTENCE_CHARS`` matches the 300 the
#: relationship record's own ``evidence`` field already uses, so a reader
#: comparing the two is comparing like with like.
SENTENCE_CHARS = 300
SURFACE_CHARS = 80
#: The RECORD-level reason: one per record, so it can afford to be a sentence.
REASON_CHARS = 400
#: The CANDIDATE-level reason: one per losing candidate, and there are up to
#: three groups of :data:`MAX_CANDIDATES_PER_SEAT` of them on a single record.
#: At ``REASON_CHARS`` this one field would be 70% of a worst-case record's
#: bytes; the engine's actual losing phrases ("not the rightmost typed candidate
#: before the trigger") are well inside 160.
CANDIDATE_WHY_CHARS = 160
#: Candidates carried per seat.  The pools are sorted best-mass-first, so the
#: truncation drops the tail that lost by the widest margin; ``candidates_total``
#: on the record says how many there were.
MAX_CANDIDATES_PER_SEAT = 12
#: Candidate GROUPS a single record may carry.  Three: the subject pool, the
#: object pool, and the candidates BARRED as participants because they overlap
#: the anchor that fired the binding.  The record-level truncation is sized to
#: three full groups, because the groups are concatenated in that order and a
#: two-group cap would silently delete the barred population -- which is the
#: exact population the D-6 hub finding was about, and the one a reader of this
#: log is most likely to be hunting.
MAX_CANDIDATE_GROUPS = 3


def normalize_log_level(value: Any) -> str:
    """Coerce a caller's level to the closed vocabulary, or refuse.

    ``None`` and ``""`` mean "unset" and resolve to the default, so an entry
    point can thread an absent CLI flag through without a special case.  An
    unrecognised string RAISES rather than falling back: a run asked for
    ``--log-level verbse`` that silently produced a default-level ledger would
    report "the trace is empty" for a document whose trace was never requested.
    """
    if value is None or value == "":
        return DEFAULT_LOG_LEVEL
    level = str(value).strip().lower()
    if level not in LOG_LEVELS:
        raise ValueError(
            f"unknown log level {value!r}; this engine declares {list(LOG_LEVELS)}"
        )
    return level


def _clip(text: Any, limit: int) -> str:
    s = "" if text is None else str(text)
    if len(s) > limit:
        from kgspin_core.surface.refusal import record_cap
        record_cap('algebra.attribution._clip', limit=limit, observed=len(s), unit='chars')
    return s if len(s) <= limit else s[:limit]


def _num(value: Any) -> Optional[float]:
    """A finite float, or None.

    ``allow_nan=False`` on the ledger writer makes a non-finite float a WRITE
    FAILURE for the whole document.  A logging stream may not be the thing that
    kills a run's ledger, so a non-finite score is recorded as absent.
    """
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return round(f, 6)


def seat(
    which: str,
    obj: Any = None,
    *,
    object_id: Optional[str] = None,
    surface: Optional[str] = None,
    type_name: Optional[str] = None,
    mass: Any = None,
    position: Any = None,
    rule: str = "",
) -> Dict[str, Any]:
    """One resolved seat, from values the caller already has.

    ``obj`` is read ONLY for its surface and id, both already in memory; nothing
    here consults the verdict machinery or re-runs eligibility.
    """
    attrs: Mapping[str, Any] = getattr(obj, "attributes", None) or {}
    return {
        "seat": which,
        "object_id": object_id if object_id is not None else getattr(obj, "object_id", None),
        "surface": _clip(surface if surface is not None else attrs.get("surface"), SURFACE_CHARS),
        "type": type_name or None,
        "mass": _num(mass),
        "position": int(position) if isinstance(position, int) else None,
        "rule": rule,
    }


def candidate(
    which: str,
    obj: Any = None,
    *,
    outcome: str,
    why: str,
    object_id: Optional[str] = None,
    surface: Optional[str] = None,
    mass: Any = None,
    position: Any = None,
) -> Dict[str, Any]:
    """One candidate that was considered for a seat, and how it fared.

    ``outcome`` is ``"seated"`` or ``"lost"``; ``why`` is the losing rule in the
    engine's own words.  "Considered and refused" is the whole point -- a
    candidate list with only the winner in it answers a question nobody asked.
    """
    attrs: Mapping[str, Any] = getattr(obj, "attributes", None) or {}
    return {
        "seat": which,
        "object_id": object_id if object_id is not None else getattr(obj, "object_id", None),
        "surface": _clip(surface if surface is not None else attrs.get("surface"), SURFACE_CHARS),
        "position": int(position) if isinstance(position, int) else None,
        "mass": _num(mass),
        "outcome": outcome,
        "why": _clip(why, CANDIDATE_WHY_CHARS),
    }


@dataclass(frozen=True)
class AttributionRecord:
    """One producer's decision about one candidate edge.

    ``decision`` is deliberately WIDER than bound/refused: an edge that was
    deduped onto an existing triple, corroborated by a second producer, or
    withdrawn in favour of its inverse each reached the output differently, and
    collapsing them would make the record answer "is this edge here" instead of
    "how did this edge get here".

    ABSENT IS NOT EMPTY -- read this before reading a record (VP-Eng Phase-3
    AI-3).  Several fields have a "the producer has no such thing" value that is
    distinct from a "there was one and it was empty" value, and confusing them
    inverts the finding:

    ============================  ==========================================
    ``trigger_token == ""`` and   the producer HAS NO TRIGGER.  GLiREL scores a
    ``trigger_span is None``      PAIR; no keyword fired the edge, so there is
                                  no token to name and no span to point at.
                                  This is a fact about the producer, not a
                                  field that failed to be filled in.
    ``candidates == []`` and      NO POOL WAS BUILT.  The producer does not
    ``candidates_total is None``  resolve seats from a candidate pool at all.
    ``candidates == []`` and      A POOL WAS BUILT AND IT WAS EMPTY -- which is
    ``candidates_total == 0``     usually the whole reason for a refusal.
    ``subject``/``object`` None   NO SEAT WAS RESOLVED (the refusal happened
                                  before, or instead of, seating).
    ``mass is None``              NO MASS WAS READ, because the seat declared
                                  no type.  It is NOT "carried zero mass" --
                                  that is a real and different finding
                                  elsewhere in this engine, and writing 0.0
                                  here would be the log inventing a
                                  measurement.
    ``score is None``             either the producer scores nothing, or the
                                  score was non-finite and was dropped rather
                                  than fail the ledger write (see :func:`_num`).
    ============================  ==========================================
    """

    step: str
    producer: str
    decision: str
    reason: str
    predicate: str = ""
    trigger_token: str = ""
    #: The DOCUMENT's spelling at the match, verbatim ("CEO", "ceo", "Ceo").
    #:
    #: ``trigger_token`` used to be written CASE-FOLDED — 'ceo'
    #: where the bundle declares 'CEO' — and, worse, its provenance depended on
    #: which branch of the anchor scan fired: the single-token branch put the
    #: DOCUMENT's token there, the phrase branch put the BUNDLE's keyword there.
    #: One field, two meanings, both folded, so a reader could not tell which
    #: they were holding and could not join either back to the vocabulary except
    #: by luck of case.
    #:
    #: The contract is now BOTH, because neither derives from the other:
    #:   * ``trigger_token``   — the BUNDLE's declared spelling. The ENTRY
    #:     IDENTITY: what joins to the vocabulary, what EA-1 aggregates by.
    #:   * ``trigger_surface`` — the DOCUMENT's spelling. The EVIDENCE: what was
    #:     actually on the page, casing included.
    #:
    #: ABSENT IS NOT EMPTY here too: ``""`` means the producer has no trigger
    #: (see the table above), not that the surface was blank.
    trigger_surface: str = ""
    trigger_span: Optional[Sequence[int]] = None
    sentence_index: Optional[int] = None
    sentence: str = ""
    subject: Optional[Mapping[str, Any]] = None
    object: Optional[Mapping[str, Any]] = None
    candidates: Sequence[Mapping[str, Any]] = ()
    candidates_total: Optional[int] = None
    score: Optional[float] = None
    module: str = ""
    #: Position in THIS DOCUMENT's stream, 1-based, assigned by the owning
    #: :class:`AttributionLog`.  Per-log rather than per-process on purpose: a
    #: module-global counter would make a document's ledger depend on how many
    #: documents ran before it in the same process, so the same document's
    #: verbose ledger would differ between a single-document run and a
    #: ``--scenario-dir`` batch. The stream is excluded from the invariance
    #: comparison, but a log that cannot be diffed against itself is a log
    #: nobody will diff.
    seq: int = 0

    def approx_bytes(self) -> int:
        """This record's serialized width, for the byte budget.

        Measured off the real ``to_ledger`` payload rather than estimated from
        the field caps: the caps give a worst case two orders of magnitude above
        the typical record, and budgeting against a worst case nothing reaches
        would truncate real documents that were never going to breach anything.
        """
        return len(json.dumps(self.to_ledger(), default=str))

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "step": self.step,
            "producer": self.producer,
            "decision": self.decision,
            "predicate": self.predicate,
            "trigger_token": self.trigger_token,
            "trigger_surface": self.trigger_surface,
            "trigger_span": list(self.trigger_span) if self.trigger_span else None,
            "sentence_index": self.sentence_index,
            "sentence": self.sentence,
            "subject": dict(self.subject) if self.subject else None,
            "object": dict(self.object) if self.object else None,
            "candidates": [dict(c) for c in self.candidates],
            "candidates_total": self.candidates_total,
            "score": self.score,
            "module": self.module,
            "reason": self.reason,
        }


@dataclass
class AttributionLog:
    """The per-document verbose stream.  Append-only, capped, self-declaring.

    Holds the level, so a caller with the ledger in hand can tell a document
    that produced no attributions at verbose (a real finding: no producer made a
    decision) from one that ran at default (no finding at all).
    """

    level: str = DEFAULT_LOG_LEVEL
    cap: int = DEFAULT_RECORD_CAP
    byte_budget: int = DEFAULT_BYTE_BUDGET
    records: List[AttributionRecord] = field(default_factory=list)
    dropped: int = 0
    #: Running estimate of the stream's serialized size, accumulated as records
    #: are written.  An ESTIMATE rather than the real thing: it is the length of
    #: the record's own JSON, and the ledger writer adds a ``_record`` key and a
    #: newline per row, so the true file is a little larger and the budget binds
    #: a little early.  Erring toward early is the right error for a bound.
    bytes_written: int = 0
    #: Which cap fired, if one did.  Reported in ``to_ledger`` so a reader of a
    #: truncated stream learns WHY it stopped from the summary and not only from
    #: the final record.
    truncated_by: str = ""

    @property
    def enabled(self) -> bool:
        return self.level == VERBOSE

    def set_level(self, level: Any) -> str:
        self.level = normalize_log_level(level)
        return self.level

    def record(
        self,
        step: str,
        producer: str,
        decision: str,
        reason: str,
        *,
        predicate: str = "",
        trigger_token: Any = "",
        trigger_surface: Any = "",
        trigger_span: Optional[Sequence[int]] = None,
        sentence_index: Any = None,
        sentence: Any = "",
        subject: Optional[Mapping[str, Any]] = None,
        object: Optional[Mapping[str, Any]] = None,  # noqa: A002 - the seat's name
        candidates: Sequence[Mapping[str, Any]] = (),
        candidates_total: Optional[int] = None,
        score: Any = None,
        module: str = "",
    ) -> Optional[AttributionRecord]:
        """Append one record, unless disabled or capped.  Returns what it wrote.

        Callers must ALSO guard on :attr:`enabled` before assembling their
        arguments -- the guard here is the backstop, not the budget.
        """
        if not self.enabled:
            return None
        if self.truncated_by:
            self.dropped += 1
            return None
        # WHICHEVER CAP BINDS FIRST.  Both are checked before the record is
        # built so the announcement costs one record, not two.
        if len(self.records) >= self.cap - 1:
            return self._truncate(
                step, "record_cap",
                f"per-document verbose record cap of {self.cap} reached")
        if self.bytes_written >= self.byte_budget:
            return self._truncate(
                step, "byte_budget",
                f"per-document verbose byte budget of {self.byte_budget} reached "
                f"after {len(self.records)} record(s)")
        rec = AttributionRecord(
            step=step,
            producer=producer,
            decision=decision,
            reason=_clip(reason, REASON_CHARS),
            predicate=str(predicate or ""),
            trigger_token=_clip(trigger_token, SURFACE_CHARS),
            trigger_surface=_clip(trigger_surface, SURFACE_CHARS),
            trigger_span=(list(trigger_span) if trigger_span else None),
            sentence_index=(int(sentence_index) if sentence_index is not None else None),
            sentence=_clip(sentence, SENTENCE_CHARS),
            subject=subject,
            object=object,
            # Sized to THREE full groups (subject pool, object pool, barred),
            # because the caller concatenates them in that order and a
            # two-group cap would delete the barred population entirely.
            candidates=tuple(candidates)[: MAX_CANDIDATES_PER_SEAT * MAX_CANDIDATE_GROUPS],
            candidates_total=(int(candidates_total) if candidates_total is not None
                              else (len(candidates) or None)),
            score=_num(score),
            module=module or producer,
            seq=len(self.records) + 1,
        )
        self.records.append(rec)
        self.bytes_written += rec.approx_bytes()
        return rec

    def _truncate(self, step: str, which: str, why: str) -> AttributionRecord:
        """Spend the last slot ANNOUNCING the stop instead of carrying an edge.

        A stream that simply ends at its cap is indistinguishable from a
        document that ended there, and the difference matters: one means "there
        was no more to say", the other means "there was more and you are not
        seeing it".
        """
        self.truncated_by = which
        rec = AttributionRecord(
            step=step, producer="attribution_log", decision="truncated",
            reason=f"{why}; further edge decisions are counted in 'dropped' and "
                   f"not recorded. This is a growth bound, not a verdict — "
                   f"nothing about the run changed when it fired.",
            module="attribution_log", seq=len(self.records) + 1,
        )
        self.records.append(rec)
        self.bytes_written += rec.approx_bytes()
        self.dropped += 1
        return rec

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "log_level": self.level,
            "cap": self.cap,
            "byte_budget": self.byte_budget,
            "recorded": len(self.records),
            "dropped": self.dropped,
            "approx_bytes": self.bytes_written,
            "truncated_by": self.truncated_by or None,
            "records": [r.to_ledger() for r in self.records],
        }
