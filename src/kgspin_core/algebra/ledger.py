"""The SIGNAL LEDGER -- the per-document evidence record, in three parts.

WORKS-DEFINITION-v1 Amendment 1 defines it:

    1. the retained MARKER ARRAYS (never pre-merged, never destroyed; raw
       survives calibration);
    2. the OBSERVATION-POINT VERDICTS with their policy inputs (quorum,
       dominance, protection, k);
    3. MECHANISM EVENTS -- gate evaluations and their outcomes, whether or not
       they changed the output.

Part 3 is R10's obligation on the engine, and the T2 probe suite is its
consumer contract.  Two of the mechanisms in the registry's roster produce
NOTHING observable in the output when they fire correctly -- a promotion refused
(P02) and an exclusion-only veto (P10) -- so for those, this record is the only
place correctness is visible at all.

WHY EVENTS CARRY A SEQUENCE NUMBER.  Probe P07 asserts an ORDERING: "resolve
evaluated BEFORE suppress for this surface.  Asserting only the outcome would
pass if the stoplist happened not to contain 'company'; the ordering is the
requirement."  An ordering read off list position in a serialised blob is not
something a probe can assert robustly, so the ledger stamps a monotonic ``seq``
and the ordering becomes a comparison between two numbers.

WHOSE SEQUENCE.  ``seq`` counts within ONE run: while the executor runs
a flow, events draw from the run's own counter (:meth:`SignalLedger.sequencing`),
seeded past the highest ``seq`` the ledger already holds, so a resumed export
continues its own numbering and a document's ledger does not depend on which
documents the process extracted before it. An event built outside any run carries
no number yet (``seq == UNSEQUENCED``); the ledger that records it numbers it then,
past its own highest ``seq``. There is no process-wide counter: a number never
depends on what an unrelated caller built before.
"""

from __future__ import annotations

import hashlib
import itertools
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from kgspin_core.capabilities.mechanisms import OUTCOMES, assert_mechanism
from kgspin_core.algebra.attribution import AttributionLog

__all__ = ["MechanismEvent", "SignalLedger", "SuppressionRecord", "event",
           "SUPPRESSION_RECORD", "SUPPRESSION_FORBIDDEN_KEYS", "chain_visible_keys"]

#: The ``seq`` of an event built outside a run: the recording ledger numbers it.
UNSEQUENCED = 0
#: The running flow's counter (per run, never per process).
_RUN_SEQ: ContextVar[Optional[Iterator[int]]] = ContextVar("kgspin_ledger_run_seq", default=None)


def _next_seq() -> int:
    counter = _RUN_SEQ.get()
    return next(counter) if counter is not None else UNSEQUENCED


@dataclass(frozen=True)
class MechanismEvent:
    """R10's minimal event shape: (step, mechanism, inputs, outcome, reason).

    ``outcome`` is drawn from a closed vocabulary whose load-bearing members are
    ``refused`` and ``no_op``: those are what make "the gate ran and declined"
    distinguishable from "the gate never ran", which R10 calls the difference
    between a mechanism and a defect.
    """

    step: str
    mechanism: str
    inputs: Mapping[str, Any]
    outcome: str
    reason: str
    #: The object the event is about, when it is about one.  Not in R10's
    #: minimal shape; carried because every probe that asserts on a mechanism
    #: also names a surface, and a ledger that could not be filtered per object
    #: would make those assertions read the whole document.
    object_id: Optional[str] = None
    seq: int = field(default_factory=_next_seq)

    def __post_init__(self) -> None:
        assert_mechanism(self.mechanism)
        if self.outcome not in OUTCOMES:
            raise ValueError(
                f"unknown outcome {self.outcome!r} for mechanism "
                f"{self.mechanism!r}; the registry declares {list(OUTCOMES)} (R10)"
            )
        if not self.reason:
            raise ValueError(
                f"mechanism event {self.mechanism!r} carries no reason.  R10's "
                f"shape includes one because a probe asserts 'right mechanism, "
                f"RIGHT REASON' -- an outcome with no reason cannot answer the "
                f"second half."
            )

    @property
    def reason_code(self) -> Optional[str]:
        """A STABLE code
        for the event, so attribution never joins on prose.

        The site's own ``inputs.reason_code`` whenever it declares one: a
        declared code is always written, whatever the reason text says. A site
        that declares none gets, for a reason that carries numbers, the reason's
        TEMPLATE — quoted spans, bracketed lists and numbers masked
        (:func:`reason_template`) — keyed as ``<mechanism>.<outcome>.<8 hex>``.
        Bounded by the number of emitting templates, not by the data: measured
        on one large discovery ledger, 7,454 distinct reason strings are 271
        templates. ``None`` for an undeclared site whose reason has no digit
        (its prose IS stable).
        """
        own = self.inputs.get("reason_code") if isinstance(self.inputs, Mapping) else None
        if isinstance(own, str) and own:
            return own
        if not _DIGIT.search(self.reason):
            return None
        digest = hashlib.sha1(reason_template(self.reason).encode("utf-8")).hexdigest()[:8]
        return f"{self.mechanism}.{self.outcome}.{digest}"

    def to_ledger(self) -> Dict[str, Any]:
        out = {
            "seq": self.seq,
            "step": self.step,
            "mechanism": self.mechanism,
            "inputs": dict(self.inputs),
            "outcome": self.outcome,
            "reason": self.reason,
            "object_id": self.object_id,
        }
        # ADDITIVE (no ledger version bump): consumers that read `mechanism`
        # keep reading it; the key is present when the site declares a code,
        # or when an undeclared site's reason carries a number.
        code = self.reason_code
        if code is not None:
            out["reason_code"] = code
        return out


_DIGIT = re.compile(r"\d")
_QUOTED = re.compile(r"(['\"\u2018\u201c])(?:(?!\1).){0,400}?(['\"\u2019\u201d])")
_BRACKETED = re.compile(r"\[[^\[\]]*\]|\{[^{}]*\}|\([^()]*\d[^()]*\)")
_NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)*(?:e[-+]?\d+)?")


def reason_template(reason: str) -> str:
    """A reason with its DATA masked: quoted spans -> ‹q›, bracketed lists and
    parentheticals carrying a number -> ‹l›, numbers -> #, whitespace folded.
    What stays is the emitting site's own prose — the stable part."""
    t = _QUOTED.sub("\u2039q\u203a", reason)
    t = _BRACKETED.sub("\u2039l\u203a", t)
    t = _NUMBER.sub("#", t)
    return " ".join(t.split())


def event(
    step: str,
    mechanism: str,
    outcome: str,
    reason: str,
    *,
    object_id: Optional[str] = None,
    **inputs: Any,
) -> MechanismEvent:
    """Construct an event.  Keyword arguments become ``inputs``."""
    return MechanismEvent(
        step=step,
        mechanism=mechanism,
        inputs=inputs,
        outcome=outcome,
        reason=reason,
        object_id=object_id,
    )


#: PART 5 of the ledger (R10 completion):
#: the ``-ledger.jsonl`` record kind of a SUPPRESSION RECORD.
#:
#: NAME COLLISION, two unrelated things:
#:   * THIS one is LEDGER PART 5: the ``_record`` value of a :class:`SuppressionRecord` line in
#:     ``-ledger.jsonl`` (what a silent / count-only mechanism withheld; no ``seq``, never in
#:     ``mechanism_events``, chain-invisible). It lives in ``SignalLedger.suppressions`` and is
#:     serialised under the ledger key ``suppression_records``.
#:   * The WIRE DATA KIND ``"suppression_record"`` (``capabilities/data_kinds.py``) is the
#:     end-of-flow (surface, type) suppression entry that the ``suppressed_entity_registry`` step
#:     emits on a flow port and puts in ``FlowState`` (``state.put("suppression_record", ...)``).
#:     It is flow data, not a ledger record, and it never passes through this class.
#: Same string, different layers. Do not join one to the other by name.
SUPPRESSION_RECORD = "suppression_record"

#: Top-level ``inputs`` keys a suppression record may NOT carry. They are exactly the keys
#: ``execution._rule_provenance.EventIndex`` indexes an event by (``object_id`` is not an
#: input, and a ``SuppressionRecord`` has no such field at all); the ``type_name`` +
#: ``family`` PAIR is the ``by_cell`` key and is checked as a pair. A record carrying any of
#: them would join some decision's dependency chain and move its ``chain_digest`` on an
#: unchanged graph -- the R88 lesson.
SUPPRESSION_FORBIDDEN_KEYS: Tuple[str, ...] = (
    "object_id", "subject", "object", "predicate", "sentence_index",
)


def chain_visible_keys(inputs: Any) -> List[str]:
    """The keys of ``inputs`` that would make a record chain-visible (empty = invisible)."""
    if not isinstance(inputs, Mapping):
        return []
    bad = [k for k in SUPPRESSION_FORBIDDEN_KEYS if k in inputs]
    if "type_name" in inputs and "family" in inputs:
        bad.append("type_name+family")
    return bad


@dataclass
class SuppressionRecord:
    """One mechanism's WITHHELD items in one step of one document.

    R10 says "no silent mechanisms"; the 2026-11-02 suppression census found 22 that were
    silent or count-only. Each now writes this record: the items it withheld (surface,
    span, stage, rule, reason_code -- whichever the site knows), uncapped, one record per
    (step, mechanism, document).

    WHY A FIFTH PART AND NOT A MECHANISM EVENT. A mechanism event draws a ``seq`` from the
    run counter, is counted in the step's ``mechanism_events`` trace and in the output's
    event count, and is indexed by ``EventIndex`` -- so a new event moves the outputs, every
    later ``seq``, and (if it names an object, a triple, a predicate or a cell) a decision's
    ``chain_digest``. A suppression record does none of those: it lives in its own list, has
    no ``seq`` and no ``object_id``, and refuses the chain-visible keys at construction.
    Recording a decision must not change one.
    """

    step: str
    mechanism: str
    outcome: str
    reason: str
    inputs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert_mechanism(self.mechanism)
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {self.outcome!r} for suppression record "
                             f"{self.mechanism!r}; the registry declares {list(OUTCOMES)}")
        if not self.reason:
            raise ValueError(f"suppression record {self.mechanism!r} carries no reason")
        bad = chain_visible_keys(self.inputs)
        if bad:
            raise ValueError(
                f"suppression record {self.mechanism!r} carries chain-visible input key(s) "
                f"{bad}; a suppression record stays outside every decision's dependency "
                f"chain (R88). Put the object, pair or sentence inside an item instead.")
        items = self.inputs.setdefault("items", [])
        if not isinstance(items, list):
            raise ValueError(f"suppression record {self.mechanism!r}: inputs.items must be a list")

    @property
    def items(self) -> List[Dict[str, Any]]:
        return self.inputs["items"]

    def to_ledger(self) -> Dict[str, Any]:
        return {"step": self.step, "mechanism": self.mechanism, "outcome": self.outcome,
                "reason": self.reason, "inputs": dict(self.inputs)}


@dataclass
class SignalLedger:
    """The per-document record.  Append-only, like the arrays it holds."""

    events: List[MechanismEvent] = field(default_factory=list)
    #: Free-form step records (timings, emission counts, decorator stamps).
    #: Kept separate from mechanism events so a probe reading part 3 never has
    #: to filter engine telemetry out of it.
    trace: List[Dict[str, Any]] = field(default_factory=list)
    #: PART 4, and a NON-CONTRACT one: the verbose entry-attribution stream.
    #: A THIRD list rather than rows in either of the
    #: two above, because both of those are load-bearing elsewhere -- the event
    #: count is a field of ``-output.json`` and the trace carries the step
    #: budget -- so writing attributions into either would make a logging level
    #: move an output the invariance pin compares.  Empty unless the run
    #: declared ``log_level: verbose``.
    attributions: AttributionLog = field(default_factory=AttributionLog)
    #: PART 5: suppression records, one per (step, mechanism). Its
    #: own list for the reasons :class:`SuppressionRecord` gives: no ``seq``, no event
    #: count, no ``EventIndex`` entry -- so recording what a mechanism withheld moves no
    #: output, no event and no decision chain.
    suppressions: List[SuppressionRecord] = field(default_factory=list)

    def suppress(self, step: str, mechanism: str, reason: str,
                 items: Iterable[Mapping[str, Any]] = (), *, outcome: str = "withheld",
                 dedupe: bool = False, **inputs: Any) -> SuppressionRecord:
        """Record ``items`` withheld by ``mechanism`` in ``step``.

        ONE record per (step, mechanism, outcome): a second call folds its items into the
        first (no item is dropped and nothing is capped). The first call's ``reason`` and
        constant ``inputs`` stand; a later call's NEW input keys are added, never
        overwritten. A call with no items still records -- a mechanism that evaluated and
        withheld nothing it can enumerate (a model-internal threshold) says so.
        ``dedupe`` skips an item equal to one already recorded: for a CONFIGURATION record
        (a threshold, a label plan) a site re-evaluates once per call, where a repeat is the
        same fact, not a second withheld item.
        """
        rows = [dict(i) for i in items]
        for rec in self.suppressions:
            if rec.step == step and rec.mechanism == mechanism and rec.outcome == outcome:
                if dedupe:
                    rows = [r for r in rows if r not in rec.items]
                rec.items.extend(rows)
                for k, v in inputs.items():
                    rec.inputs.setdefault(k, v)
                bad = chain_visible_keys(rec.inputs)
                if bad:
                    raise ValueError(f"suppression record {mechanism!r}: chain-visible "
                                     f"input key(s) {bad}")
                return rec
        rec = SuppressionRecord(step=step, mechanism=mechanism, outcome=outcome,
                                reason=reason, inputs={**inputs, "items": rows})
        self.suppressions.append(rec)
        return rec

    def set_log_level(self, level: Any) -> str:
        """Declare this run's level.  The ledger records that it was set."""
        return self.attributions.set_level(level)

    @property
    def log_level(self) -> str:
        return self.attributions.level

    def record(self, item: MechanismEvent) -> MechanismEvent:
        if not isinstance(item, MechanismEvent):
            raise TypeError(
                f"the mechanism-event stream takes MechanismEvent, got "
                f"{type(item).__name__}.  Untyped dicts here are how a "
                f"mechanism name drifts away from the probe watching it."
            )
        if item.seq == UNSEQUENCED:
            # built outside a run: numbered here, past this ledger's own top
            top = max((e.seq for e in self.events), default=0)
            object.__setattr__(item, "seq", top + 1)
        self.events.append(item)
        return item

    def extend(self, items: Iterable[MechanismEvent]) -> None:
        for item in items:
            self.record(item)

    def note(self, entry: Mapping[str, Any]) -> None:
        self.trace.append(dict(entry))

    @contextmanager
    def sequencing(self) -> Iterator[None]:
        """Number the events built inside the block from THIS ledger's run counter,
        starting past the highest ``seq`` it already holds (a resumed export's)."""
        top = max((e.seq for e in self.events), default=0)
        token = _RUN_SEQ.set(itertools.count(top + 1))
        try:
            yield
        finally:
            _RUN_SEQ.reset(token)

    # -- the queries probes are written in terms of ------------------------

    def for_mechanism(self, mechanism: str) -> Tuple[MechanismEvent, ...]:
        return tuple(e for e in self.events if e.mechanism == mechanism)

    def for_object(self, object_id: str) -> Tuple[MechanismEvent, ...]:
        return tuple(e for e in self.events if e.object_id == object_id)

    def fired(self, mechanism: str, *, object_id: Optional[str] = None) -> bool:
        """Did this mechanism EVALUATE?  True for a refusal, too.

        The distinction R10 exists to preserve: ``fired`` answers "was the gate
        evaluated", which is a different question from "did the gate change the
        output".
        """
        return any(
            e.mechanism == mechanism
            and (object_id is None or e.object_id == object_id)
            for e in self.events
        )

    def ordered_before(
        self, first: str, second: str, *, object_id: Optional[str] = None
    ) -> bool:
        """P07's shape: was ``first`` evaluated before ``second``?

        False when either never fired -- an ordering between a thing that
        happened and a thing that did not is not an ordering, and reporting True
        there would let P07 pass on a document where suppress was never reached.
        """
        firsts = [
            e.seq for e in self.events
            if e.mechanism == first and (object_id is None or e.object_id == object_id)
        ]
        seconds = [
            e.seq for e in self.events
            if e.mechanism == second and (object_id is None or e.object_id == object_id)
        ]
        if not firsts or not seconds:
            return False
        return min(firsts) < min(seconds)

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "mechanism_events": [e.to_ledger() for e in self.events],
            "trace": list(self.trace),
            "attributions": self.attributions.to_ledger(),
            "suppression_records": [r.to_ledger() for r in self.suppressions],
        }
