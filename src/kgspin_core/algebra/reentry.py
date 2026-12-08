"""Re-entry -- the declared second observation, on three leashes.

MODEL s4:

    Re-entry: declared bounded monotone passes; retraction of derivation-stale
    markers + rescore in one pass; abstention is the fixed point; never a
    fixpoint loop.

One pass does exactly two things, in this order:

  1. **Retract derivation-stale markers.**  A marker that was derived from
    another object's verdict, where that verdict has since moved, is retracted
    -- annotated, never deleted.
  2. **Rescore**, and admit the new verdict only if the leashes allow it.

THE LEASHES, and where each is enforced:

  * ``monotone: strictly_improving`` -- :func:`_may_move`.  A verdict may change
    at most once per pass (one observation per object per pass, structurally)
    and only to a type whose calibrated evidence STRICTLY exceeds the
    incumbent's.  Equality does not move a verdict; that is what kills
    oscillation without any type ordering.
  * ``retraction: derived_markers`` -- :func:`_retract_stale`.
  * ``min_independent_sources`` -- :func:`_reinforcement_bar`.  A marker that
    exists only because another object's verdict says so does not count until
    that verdict is backed by at least N distinct sources.
  * ``passes`` -- the loop bound.  There is no convergence test that could run
    longer than the declared count; "never a fixpoint loop" is structural.

-- ABSTENTION IS RESCUABLE (K-4, RULED) ------------------------------------
"abstention is the fixed point" admits two readings, absorbing and rescuable;
the rescuable one is adopted:

    "RESCUABLE, not absorbing.  'Abstention is the fixed point' means: absent
     new independent evidence it persists -- never that it cannot be lifted.
     ABSORBING would make ``re_observe`` dead code for abstained candidates and
     gut the re-entry design (rel-endpoint evidence feeding a second observation
     is the whole point; admission's min_rel_support presumes rel evidence
     matters).  Rescue runs under the full leashes: passes:1,
     strictly_improving (UNKNOWN->typed with quorum + dominance satisfied IS a
     strict improvement), min_independent_sources >= 2."

So a rescue is not an exemption from the leashes -- it is a move that satisfies
them.  A candidate reaches ``typed`` only by clearing quorum AND dominance in
the rescoring pool, and any cross-object evidence that carried it there had to
clear the A11 floor first.  "Absent new independent evidence it persists" falls
out: with no new markers the rescore reproduces the same abstention and nothing
moves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.dedupe import independent_sources
from kgspin_core.algebra.ledger import MechanismEvent, event
from kgspin_core.algebra.markers import CLAIM_TYPING, EvidenceMarker
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.algebra.observation import (
    STATE_AMBIGUOUS, STATE_TYPED, STATE_UNKNOWN, Verdict, observe,
)
from kgspin_core.capabilities.contracts import ObservationPolicy, ReEntryLeashes

__all__ = [
    "PassRecord",
    "ReEntryResult",
    "re_observe",
]

_BAR_REINFORCEMENT = "min_independent_sources_not_met"
_STALE = "derivation_stale"


@dataclass(frozen=True)
class PassRecord:
    """What one pass did to one object -- the re-entry half of the ledger."""

    pass_index: int
    object_id: str
    retracted: Tuple[int, ...]
    moved: bool
    blocked_reason: str
    before: Optional[str]
    after: Optional[str]
    verdict: Verdict
    events: Tuple[MechanismEvent, ...] = ()

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "pass": self.pass_index,
            "object_id": self.object_id,
            "retracted_markers": list(self.retracted),
            "moved": self.moved,
            "blocked_reason": self.blocked_reason or None,
            "before": self.before,
            "after": self.after,
            "verdict": self.verdict.to_ledger(),
            "mechanism_events": [e.to_ledger() for e in self.events],
        }


@dataclass
class ReEntryResult:
    passes_run: int
    records: List[PassRecord] = field(default_factory=list)
    #: Result-level mechanism events (the fixed-point record).  Per-object events
    #: live on their PassRecord.
    events: List[MechanismEvent] = field(default_factory=list)

    def all_events(self) -> List[MechanismEvent]:
        found = [e for record in self.records for e in record.events]
        found.extend(self.events)
        return sorted(found, key=lambda e: e.seq)

    @property
    def moves(self) -> int:
        return sum(1 for r in self.records if r.moved)

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "passes_run": self.passes_run,
            "moves": self.moves,
            "abstention": "rescuable under the full leashes (K-4)",
            "records": [r.to_ledger() for r in self.records],
            "mechanism_events": [e.to_ledger() for e in self.all_events()],
        }


def re_observe(
    objects: Sequence[TypedObject],
    policy: ObservationPolicy,
    leashes: ReEntryLeashes,
    calibrator: Calibrator,
    *,
    claim_class: str = CLAIM_TYPING,
    step: str = "re_observe",
    eligibility: Optional[OntologyEligibility] = None,
    type_confidence_floor: Optional[Mapping[str, float]] = None,
) -> ReEntryResult:
    """Run the declared re-entry passes over ``objects``.

    ``policy`` is the observation policy the flow declared at its observation
    step: re-entry is "the declared SECOND observation", so it rescoring under a
    different policy would make it a different observation wearing the same name.

    ``type_confidence_floor`` travels for the same reason (AMENDMENT-3): the mass
    half of the quorum is part of what the observation IS, so a second
    observation that did not apply it would settle types the first one refused
    and the re-entry would read as a way around the floor.
    """
    by_id = {obj.object_id: obj for obj in objects}
    result = ReEntryResult(passes_run=0)

    for pass_index in range(1, leashes.passes + 1):
        result.passes_run = pass_index
        moved_any = False
        generations = {oid: obj.generation for oid, obj in by_id.items()}

        for obj in objects:
            events: List[MechanismEvent] = []
            retracted = _retract_stale(obj, generations, pass_index, claim_class)
            events.append(
                event(
                    step, "marker_retraction",
                    "retracted" if retracted else "no_op",
                    f"{len(retracted)} derivation-stale marker(s) retracted in pass "
                    f"{pass_index}; retraction annotates, it never deletes",
                    object_id=obj.object_id,
                    pass_index=pass_index, marker_ids=list(retracted),
                )
            )
            bar = _reinforcement_bar(by_id, leashes.min_independent_sources)
            candidate = observe(
                obj.markers,
                policy,
                calibrator,
                claim_class=claim_class,
                generation=obj.generation,
                bar=bar,
                step=step,
                object_id=obj.object_id,
                eligibility=eligibility,
                type_confidence_floor=type_confidence_floor,
            )
            events.extend(candidate.events)
            moved, blocked = _may_move(obj.verdict, candidate, eligibility)
            events.append(_monotone_event(step, obj, candidate, moved, blocked,
                                          eligibility))
            before = None if obj.verdict is None else obj.verdict.state_label
            if moved:
                obj.verdict = _with_generation(candidate, obj.generation + 1)
                moved_any = True
            elif obj.verdict is None:
                # First observation of an object that re-entry met untyped: the
                # leash governs CHANGES, and there is nothing to change from.
                obj.verdict = candidate
            elif candidate.state_label != obj.verdict.state_label:
                # The refused
                # challenger's universe rides on the record it did not replace.
                obj.verdict = _with_refused_challenger(obj.verdict, candidate,
                                                       blocked, pass_index)
            elif _counted_ids(candidate) != _counted_ids(obj.verdict):
                # The same verdict re-settled on a different count.
                obj.verdict = _with_reobserved(obj.verdict, candidate, pass_index)
            after = obj.verdict.state_label
            result.records.append(
                PassRecord(
                    pass_index=pass_index,
                    object_id=obj.object_id,
                    retracted=retracted,
                    moved=moved,
                    blocked_reason=blocked,
                    before=before,
                    after=after,
                    verdict=obj.verdict,
                    events=tuple(events),
                )
            )

        if not moved_any:
            # P14 asserts "re-entry terminates at the abstention rather than
            # oscillating".  Settling is a mechanism outcome, so it is an event,
            # not merely the absence of further passes.
            result.events.append(
                event(
                    step, "re_entry_fixed_point", "applied",
                    f"settled after pass {pass_index} of {leashes.passes}: no "
                    f"verdict moved, so no derivation can have gone stale",
                    pass_index=pass_index, passes_declared=leashes.passes,
                    abstaining=[
                        o.object_id for o in objects
                        if o.verdict is not None and o.verdict.state != STATE_TYPED
                    ],
                )
            )
            # Settled.  Running the remaining declared passes could not change
            # anything: no verdict moved, so no derivation went stale.
            break
    else:
        result.events.append(
            event(
                step, "re_entry_fixed_point", "no_op",
                f"the declared pass bound ({leashes.passes}) was exhausted with "
                f"movement still occurring; re-entry is bounded, never a fixpoint loop",
                pass_index=result.passes_run, passes_declared=leashes.passes,
            )
        )

    return result


# ---------------------------------------------------------------------------


def _monotone_event(
    step: str, obj: TypedObject, candidate: Verdict, moved: bool, blocked: str,
    eligibility: Optional[OntologyEligibility] = None,
) -> MechanismEvent:
    """The monotone leash reports whether it held or let something through.

    R10's headline case is here: a challenger CONSIDERED and REFUSED is an
    event.  Without it, "the leash held" and "no challenger appeared" are the
    same silence.
    """
    incumbent = obj.verdict
    return event(
        step,
        "monotone_gate",
        "applied" if moved else ("refused" if blocked else "no_op"),
        blocked
        or (
            f"verdict moved to {candidate.state_label}"
            if moved
            else "no challenger exceeded the incumbent"
        ),
        object_id=obj.object_id,
        monotone="strictly_improving",
        incumbent=None if incumbent is None else incumbent.state_label,
        challenger=candidate.state_label,
        **({"reason_code": WITHIN_FAMILY_SPECIFICITY}
           if moved and _within_family_specific(incumbent, candidate, eligibility)
           else {}),
    )


def _retract_stale(
    obj: TypedObject,
    generations: Mapping[str, int],
    pass_index: int,
    claim_class: str,
) -> Tuple[int, ...]:
    """``retraction: derived_markers`` -- retract, never delete."""
    stale = [
        m
        for m in obj.markers.live(claim_class)
        if m.derivation.is_stale(generations)
    ]
    for marker in stale:
        obj.markers.retract(marker.marker_id, pass_index=pass_index, reason=_STALE)
    return tuple(m.marker_id for m in stale)


def _reinforcement_bar(
    by_id: Mapping[str, TypedObject], floor: int
) -> Callable[[EvidenceMarker], Optional[str]]:
    """A11: cross-object reinforcement requires >= ``floor`` independent sources.

    Applies only to markers that DEPEND on another object's verdict.  A direct
    marker is the pipeline observing the text, not one object leaning on
    another, and the anti-self-reinforcement floor has nothing to say about it.
    """

    def bar(marker: EvidenceMarker) -> Optional[str]:
        if not marker.derivation.depends_on:
            return None
        for object_id, _seen in marker.derivation.depends_on:
            source = by_id.get(object_id)
            verdict = None if source is None else source.verdict
            if verdict is None or verdict.state != STATE_TYPED:
                return f"{_BAR_REINFORCEMENT}: {object_id} has no typed verdict"
            backing = [m for m in verdict.counted if m.type_name == verdict.type_name]
            sources = independent_sources(backing)
            if len(sources) < floor:
                return (
                    f"{_BAR_REINFORCEMENT}: {object_id} is backed by "
                    f"{len(sources)} independent source(s), floor is {floor}"
                )
        return None

    return bar


#: Item 14 — the reason code of a within-family specificity move.
WITHIN_FAMILY_SPECIFICITY = "within_family_specificity"


def _within_family_specific(incumbent: Optional[Verdict], candidate: Verdict,
                            eligibility: Optional[OntologyEligibility]) -> bool:
    """Both typed, siblings in ONE `children_by_parent` family, and the
    challenger is the family's SPECIFIC member (not the child named like its
    parent) — the shape of the within-family specificity rule."""
    if incumbent is None or eligibility is None:
        return False
    if incumbent.state != STATE_TYPED or candidate.state != STATE_TYPED:
        return False
    parent_of = eligibility.parent_of
    family = parent_of.get(candidate.type_name)
    return (family is not None and candidate.type_name != incumbent.type_name
            and parent_of.get(incumbent.type_name) == family
            and candidate.type_name != family)


def _may_move(incumbent: Optional[Verdict], candidate: Verdict,
              eligibility: Optional[OntologyEligibility] = None) -> Tuple[bool, str]:
    """``monotone: strictly_improving``, plus the protection rules.

    Returns ``(moved, blocked_reason)``.  A blocked move is recorded, never
    silently dropped: the ledger has to be able to show the leash holding.
    """
    if incumbent is None:
        return False, ""
    if incumbent.locked:
        return False, "protected: identity_confirmed_entropy_lock"

    if incumbent.state == STATE_TYPED and candidate.state != STATE_TYPED:
        # Evidence was retracted out from under a verdict.  Falling to
        # abstention is honest, and it is the direction the abstention envelope
        # expects movement to go.
        return True, ""

    if incumbent.state != STATE_TYPED:
        # K-4: RESCUABLE.  A typed candidate here has already cleared quorum and
        # dominance in the rescoring pool, which is what makes lifting an
        # abstention a strict improvement rather than an exemption from the
        # leash.  With no new evidence the rescore reproduces the abstention and
        # this returns False on its own -- "absent new independent evidence it
        # persists".
        if candidate.state == STATE_TYPED:
            return True, ""
        # MONOTONE MEANS A VERDICT NEVER GOES DOWN, and
        # the gate freezes TYPED verdicts only. A first-pass UNKNOWN was computed
        # before any relationship existed; a later pass that reads AMBIGUOUS has
        # MORE evidence and is up, not sideways. It moves.
        if incumbent.state == STATE_UNKNOWN and candidate.state == STATE_AMBIGUOUS:
            return True, ""
        return False, ""

    if candidate.type_name == incumbent.type_name:
        return False, ""

    # WITHIN ONE FAMILY THE MORE SPECIFIC DECLARED TYPE IS THE VERDICT. A move
    # from the family's generic member to a specific sibling (PERSON ->
    # CORPORATE_LEADER) is a specificity resolution, never a monotone question,
    # so the strictly-improving MASS test below applies only to cross-family
    # moves (UNKNOWN -> typed is decided above). Measured on the JPM 10-K: the
    # per-TYPE dedupe key typed a director PERSON on the first pass, and the
    # mass test then froze the generic sibling.
    if _within_family_specific(incumbent, candidate, eligibility):
        return True, ""

    # strictly_improving: the new type's calibrated evidence must STRICTLY
    # exceed the incumbent's, measured in the SAME (post-retraction) pool --
    # comparing across pools would compare two different questions.
    incumbent_mass = candidate.mass_for(incumbent.type_name)
    # The CHALLENGER's own mass, not the top of the pool. The two were
    # the same number while the verdict was always the top type; a verdict can
    # now settle below a type whose quorum refused, and comparing that type's
    # mass would let a refused type's weight move a verdict it could not take.
    challenger_mass = candidate.mass_for(candidate.type_name)
    if challenger_mass > incumbent_mass:
        return True, ""
    return False, (
        f"strictly_improving: {candidate.type_name} mass "
        f"{challenger_mass:.6f} does not strictly exceed incumbent "
        f"{incumbent.type_name} mass {incumbent_mass:.6f}"
    )


def _with_refused_challenger(incumbent: Verdict, challenger: Verdict,
                             blocked: str, pass_index: int) -> Verdict:
    """The incumbent, carrying the challenger the monotone gate refused."""
    from dataclasses import replace

    return replace(incumbent, refused_challenger={
        "state": challenger.state,
        "resolved_type": challenger.type_name,
        "decision": challenger.reason,
        "candidates": [{"type": t, "pooled_mass": round(m, 6)}
                       for t, m in challenger.distribution],
        "universe": [{"type": t, "pooled_mass": round(m, 6)}
                     for t, m in challenger.universe],
        "blocked_reason": blocked or "no challenger exceeded the incumbent",
        "pass_index": pass_index,
    })


def _counted_ids(verdict: Verdict) -> Tuple[int, ...]:
    return tuple(sorted(int(m.marker.marker_id) for m in verdict.counted))


def _with_reobserved(incumbent: Verdict, same: Verdict, pass_index: int) -> Verdict:
    """The incumbent, carrying what a same-verdict re-settle COUNTED."""
    from dataclasses import replace

    return replace(incumbent, reobserved={
        "pass_index": pass_index,
        "state": same.state,
        "resolved_type": same.type_name,
        "counted_markers": [m.to_ledger() for m in same.counted],
        "candidates": [{"type": t, "pooled_mass": round(m, 6)}
                       for t, m in same.distribution],
        "reason_code": "same_verdict_reobserved",
    })


def _with_generation(verdict: Verdict, generation: int) -> Verdict:
    from dataclasses import replace

    return replace(verdict, generation=generation)
