"""Element T — the TYPE distribution read AT THE SEAT.

A candidate's global verdict pools every seat-cast marker it carries: a ``seat_prior`` cast by
ANY predicate's seat (including a model proposal that admission later refused) and every
``sibling`` vote. Reading that one verdict at every seat judges an ``offers`` object seat with a
COMPANY prior cast by an ``acquired`` object seat (REMICADE, JNJ) or by a refused
``competes_with`` proposal (two drug names and a filer's ticker).

A SEAT is (predicate, role). Its distribution is ``observe()`` — the SAME observation, policy,
calibrator, type floors, eligibility and reinforcement bar as ``re_observe`` — over the
candidate's markers restricted to:

* every INTRINSIC marker (any family that is not seat-cast), and
* the seat-cast markers THIS seat cast: ``seat_prior`` whose derivation names this predicate
  and role, ``sibling`` whose derivation names this predicate (siblings are cast for the unit
  predicate's OBJECT seat).

Nothing is added, no weight moves, no floor moves. A LOCKED global verdict (master data) is the
seat's verdict unchanged — declared identity outranks a re-read. The seat inherits the flow's
dominance threshold and each type's confidence floor (the value-neutral bootstrap). Per-seat
``dominance_ratio`` / ``confidence_floor`` are the declared TUNABLE levers of schema v6.3.19
(``relationships.<REL>.seats.<ROLE>.*``). :class:`SeatReads` passes them in where the artifact
declares them (``RelationshipView.seats``), never from a default of its own.
An absent lever inherits, so an artifact that declares none reads exactly as before.

This module decides nothing on its own; :func:`seat_decision` classifies a seat verdict and the
admission arms act on it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from kgspin_core.algebra.observation import (
    STATE_AMBIGUOUS, STATE_TYPED, Verdict, observe,
)

#: Families whose markers belong to ONE seat. Every other family is intrinsic.
SEAT_CAST_FAMILIES = frozenset({"seat_prior", "sibling"})

SEATED = "seated"
AMBIGUOUS_NOT_SEATED = "ambiguous_not_seated"
UNTYPED = "endpoint_untyped"
OUTSIDE_SEAT_FAMILY = "endpoint_outside_seat_family"


def reads_seat(marker: Any, predicate: str, seat: str, symmetric: bool = False) -> bool:
    """May the seat (predicate, seat) read ``marker``?

    On a SYMMETRIC (undirected) predicate the two seats are ONE role — the
    edge is written once in identity order, so which member lands in "subject" is an artefact of the spelling. A
    seat-cast marker of that predicate is read at either seat (a list's members pair with each other, and the one
    sorted first stands in the subject seat)."""
    if marker.family not in SEAT_CAST_FAMILIES:
        return True
    detail = getattr(marker.derivation, "detail", None) or {}
    if str(detail.get("predicate") or "") != predicate:
        return False
    if symmetric:
        return True
    if marker.family == "seat_prior":
        return str(detail.get("seat") or "") == seat
    return seat == "object"


@dataclass(frozen=True)
class SeatVerdict:
    predicate: str
    seat: str
    verdict: Verdict
    global_verdict: Optional[Verdict]
    excluded: Tuple[Tuple[int, str, str, str], ...]   # (marker_id, family, predicate, seat)
    threshold: float
    threshold_source: str
    locked: bool = False

    def universe(self, k: int = 3):
        return [[str(t), round(float(m), 6)] for t, m in
                (self.verdict.universe or self.verdict.distribution or ())][:k]

    def ledger(self) -> Dict[str, Any]:
        g = self.global_verdict
        return {
            "predicate": self.predicate, "seat": self.seat,
            "seat_state": self.verdict.state, "seat_type": self.verdict.type_name,
            "seat_reason": self.verdict.reason,
            "seat_rho": (None if self.verdict.dominance is None
                         or self.verdict.dominance == float("inf")
                         else round(float(self.verdict.dominance), 6)),
            "seat_universe": self.universe(),
            "global_state": None if g is None else g.state,
            "global_type": None if g is None else g.type_name,
            "global_universe": [] if g is None else
                [[str(t), round(float(m), 6)] for t, m in (g.universe or g.distribution or ())][:3],
            "excluded_markers": [list(x) for x in self.excluded],
            "threshold": self.threshold, "threshold_source": self.threshold_source,
            "locked": self.locked,
        }


def seat_verdict(obj: Any, predicate: str, seat: str, *, policy: Any, calibrator: Any,
                 eligibility: Any, floors: Mapping[str, float],
                 bar: Optional[Callable[[Any], Optional[str]]] = None,
                 seat_threshold: Optional[float] = None,
                 seat_floors: Optional[Mapping[str, float]] = None,
                 step: str = "admit", symmetric: bool = False) -> SeatVerdict:
    """The candidate's type distribution as the seat (predicate, seat) reads it."""
    g = getattr(obj, "verdict", None)
    threshold = float(seat_threshold) if seat_threshold is not None else float(policy.dominance_threshold)
    source = ("relationships.%s.seats.%s.dominance_ratio" % (predicate, seat)
              if seat_threshold is not None else "observe_type.policy.dominance.threshold")
    if g is not None and getattr(g, "locked", False):
        return SeatVerdict(predicate, seat, g, g, (), threshold, source, locked=True)
    excluded = tuple(
        (int(m.marker_id or 0), str(m.family),
         str((getattr(m.derivation, "detail", None) or {}).get("predicate") or ""),
         str((getattr(m.derivation, "detail", None) or {}).get("seat") or ""))
        for m in obj.markers.live() if not reads_seat(m, predicate, seat, symmetric))
    markers = obj.markers.subset(lambda m: reads_seat(m, predicate, seat, symmetric))
    pol = policy if seat_threshold is None else replace(policy, dominance_threshold=threshold)
    fl = dict(floors or {})
    fl.update(seat_floors or {})
    v = observe(markers, pol, calibrator, generation=getattr(obj, "generation", 0), bar=bar,
                step=step, object_id=obj.object_id, eligibility=eligibility,
                type_confidence_floor=fl)
    return SeatVerdict(predicate, seat, v, g, excluded, threshold, source)


def seat_decision(sv: SeatVerdict, seat_types: Iterable[str],
                  families: Mapping[str, set]) -> str:
    """SEATED / AMBIGUOUS_NOT_SEATED / UNTYPED / OUTSIDE_SEAT_FAMILY for one seat verdict.

    A typed seat verdict is seated when its type is a declared seat type or shares a
    ``children_by_parent`` family with one (the family reading)."""
    v = sv.verdict
    if v.state == STATE_AMBIGUOUS:
        return AMBIGUOUS_NOT_SEATED
    if v.state != STATE_TYPED or not v.type_name:
        return UNTYPED
    types = set(seat_types)
    if not types or v.type_name in types:
        return SEATED
    fam = families.get(v.type_name, {v.type_name})
    seat_fams = set().union(*(families.get(t, {t}) for t in types))
    return SEATED if fam & seat_fams else OUTSIDE_SEAT_FAMILY


# ---------------------------------------------------------------------------
# The admission view: seat verdicts per (identity, predicate, role), computed once.
# ---------------------------------------------------------------------------

class SeatReads:
    """Seat decisions for one admission, over the canonical candidates behind each identity.

    An identity is SEATED on (predicate, role) when any candidate behind it is seated there;
    otherwise AMBIGUOUS when any is AMBIGUOUS there; otherwise OUTSIDE when any is typed
    outside the seat; otherwise UNTYPED — the same precedence the identity-level arms used on
    the global verdict (typed_any beats ambiguous_any beats all-UNKNOWN).
    ``enabled`` is False only where the flow has no observation step to re-run (the agentic
    family: verdicts are settled claims); every seat then reads the GLOBAL verdict, ledgered."""

    def __init__(self, candidates_by_identity: Mapping[str, Sequence[Any]], *, enabled: bool,
                 policy: Any, calibrator: Any, eligibility: Any, floors: Mapping[str, float],
                 bar: Optional[Callable[[Any], Optional[str]]], families: Mapping[str, set],
                 seat_types_of: Callable[[str, str], Tuple[str, ...]],
                 seat_levers: Optional[Callable[[str, str], Mapping[str, Any]]] = None,
                 symmetric_of: Optional[Callable[[str], bool]] = None):
        self._by_id = candidates_by_identity
        #: predicate -> whether its two seats are one role (undirected)
        self._symmetric = symmetric_of or (lambda _p: False)
        self.enabled = enabled
        self._kw = dict(policy=policy, calibrator=calibrator, eligibility=eligibility,
                        floors=floors, bar=bar)
        self._families = families
        self._types = seat_types_of
        #: (predicate, role) -> the seed's declared `seats.<role>` levers
        #: (`dominance_ratio`, `confidence_floor`); an absent lever is None and the
        #: seat inherits the flow's threshold and the type floors.
        self._levers = seat_levers or (lambda _p, _r: {})
        self._cache: Dict[Tuple[str, str, str], Tuple[str, Tuple[SeatVerdict, ...]]] = {}

    def _global(self, obj: Any, predicate: str, seat: str) -> SeatVerdict:
        g = obj.verdict
        pol = self._kw["policy"]
        return SeatVerdict(predicate, seat, g, g, (),
                           float(pol.dominance_threshold) if pol is not None else float("nan"),
                           "global_verdict (no observation step in this flow)")

    def read(self, identity: str, predicate: str, seat: str) -> Tuple[str, Tuple[SeatVerdict, ...]]:
        key = (identity, predicate, seat)
        if key in self._cache:
            return self._cache[key]
        objs = [o for o in self._by_id.get(identity, ()) if getattr(o, "verdict", None) is not None]
        if not objs:
            self._cache[key] = ("no_verdict", ())
            return self._cache[key]
        levers = self._levers(predicate, seat) if self.enabled else {}
        svs = tuple(seat_verdict(o, predicate, seat, **self._kw,
                                 seat_threshold=levers.get("dominance_ratio"),
                                 seat_floors=levers.get("confidence_floor"),
                                 symmetric=bool(self._symmetric(predicate)))
                    if self.enabled else self._global(o, predicate, seat) for o in objs)
        decs = [seat_decision(sv, self._types(predicate, seat), self._families) for sv in svs]
        for want in (SEATED, AMBIGUOUS_NOT_SEATED, OUTSIDE_SEAT_FAMILY, UNTYPED):
            if want in decs:
                self._cache[key] = (want, svs)
                break
        return self._cache[key]

    def read_rel(self, rel: Mapping[str, Any], seat: str) -> Tuple[str, Tuple[SeatVerdict, ...]]:
        """The seat read of one edge's ``seat``.

        Typing is a property of the ENTITY, not of the seat. When both seats bind the same
        identity (a self-loop), the object seat takes the subject seat's typing verdict: the subject seat's
        verdicts, decided against the object seat's declared types. The object seat casts no second
        seat-prior vote ("one relationship, one vote") and so is not refused on a mass the entity's own
        subject seat already settled. Two different entities still read seat by seat."""
        identity = str(rel.get(seat))
        predicate = str(rel.get("predicate") or "")
        if seat != "object" or str(rel.get("subject")) != identity:
            return self.read(identity, predicate, seat)
        key = (identity, predicate, "object<-subject")
        if key in self._cache:
            return self._cache[key]
        _dec, svs = self.read(identity, predicate, "subject")
        if not svs:
            self._cache[key] = ("no_verdict", ())
            return self._cache[key]
        decs = [seat_decision(sv, self._types(predicate, "object"), self._families) for sv in svs]
        self._cache[key] = next((want, svs) for want in (SEATED, AMBIGUOUS_NOT_SEATED, OUTSIDE_SEAT_FAMILY,
                                                          UNTYPED, decs[0]) if want in decs)
        return self._cache[key]

    def seated_types_rel(self, rel: Mapping[str, Any], seat: str) -> set:
        """:meth:`seated_types` of one edge's seat, through :meth:`read_rel` (a self-loop's object seat reads
        its subject seat's typing)."""
        _dec, svs = self.read_rel(rel, seat)
        return {sv.verdict.type_name for sv in svs
                if sv.verdict.state == STATE_TYPED and sv.verdict.type_name}

    def seated_types(self, identity: str, predicate: str, seat: str) -> set:
        dec, svs = self.read(identity, predicate, seat)
        return {sv.verdict.type_name for sv in svs
                if sv.verdict.state == STATE_TYPED and sv.verdict.type_name}
