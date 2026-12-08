"""THE SEAT PRIOR — a relationship's declared seat types, as evidence about its members.

D1.  The rule (fixed points): *a triple is inferred from a fixed point; the rel's seat
types are the prior for its members; hints raise confidence; nothing collapses
to a refusal; every token and weight lives in the bundle.*

WHAT WAS WRONG, IN TWO LEDGER LINES
-------------------------------------
The prior existed and it was neither general nor reachable.

Its cue-path half was the ``span_claim`` family, and **no artifact ever declared
its weight cell**.  MSFT ``fan_out_deep`` sentence 168::

    offers_span_claim applied … cues ['offering','include'] sum 1.1 >= 1.0
    offers_span_claim refused  … 3 span member(s) were born and carry NO type
        evidence — the artifact declares no evidence_weights.COMMERCIAL_OFFERING.span_claim

261 claimed sentences across GOOGL/MSFT/AMZN/GS reached exactly that pair and
typed nothing.  The refusal is the correct posture (core holds no weight) and
the family was still dead, because nothing on either side of the repo boundary
listed the cell as one a bootstrap must emit.  T0's receipt
(``docs/contracts/core-evidence-families.json``) is the other half of this fix
and it is why the rename matters more than the name: **the family is
``seat_prior`` now, and ``span_claim`` is REFUSED at load with a pointer.**

Its model-proposal half did not exist at all.  GOOGL ``discovery_deep``
sentence 331::

    endpoint_type_binding refused … YouTube -> YouTube Music and Premium (0.377),
        but the object seat wants COMMERCIAL_OFFERING and the candidate carries
        no such mass in its universe

The seat SAID what it wanted and then refused the member for not already being
it.  That is the fixed point read backwards: a proposal is evidence that a
relationship holds, and a relationship that holds is evidence about what its
members ARE.

THE THREE FIXED POINTS, AND WHY ONE FAMILY COVERS ALL THREE
-------------------------------------------------------------
A rel fixed point for a sentence is any of:

  * ``BASIS_CUE_CLAIM``       — the declared cues reached their threshold
                                (``claim_spans``);
  * ``BASIS_MODEL_PROPOSAL``  — the H-module proposed the pair;
  * ``BASIS_DECLARED_ANCHOR`` — a declared trigger/anchor fired;
  * ``BASIS_POSSESSIVE``      — a third-party possessive or
                                attributive construction, armed per predicate
                                (``_possessive_fixed_point``).

They differ in what convinced us the relationship is there and NOT in what
follows from it, so they are ONE family with a ``basis`` in the derivation
rather than three families.  This is load-bearing: **quorum counts families**,
and three spellings of the same prior would let a member reach a two-family
quorum on the strength of one relationship observed twice.

IT IS NOT ``role`` AND IT IS NOT ``anchor``
---------------------------------------------
``anchor`` observes the SURFACE (a mark, a suffix, a keyword).  ``role``
observes a candidate's SYNTACTIC POSITION inside one construction.  This
observes THAT A RELATIONSHIP WAS INFERRED AT ALL, and what its declared seats
therefore expect.  All three can disagree, which is the test for an independent
family and the reason folding this into ``anchor`` — which is what
``object_typing_by_role`` did, at a hardcoded 0.5 — made the vote invisible to
the quorum in exactly the cases it exists for.

CORE HOLDS NO WEIGHT
----------------------
``evidence_weights.<T>.seat_prior`` or there is no vote, and the refusal names
the key.  The vote's raw score is 1.0 because **a prior is a constant, not an
observation**: the artifact's weight is its only calibration, and the receipt
reports the family ``scored: false`` so the pack knows not to normalise a
number it did not produce.  What convinced us (a cue sum, a model score) is
recorded in the derivation for the reader and is deliberately NOT the score —
a cue sum says a relationship is there, not how strongly a member is a product.

WHY THE SEAT TEST CONSULTS THE PRIOR DIRECTLY
-----------------------------------------------
On every ratified flow ``observe_type`` runs BEFORE the formation steps, so a
marker emitted here does not appear in the verdict ``_eligible`` reads — it
reaches ``re_observe``, one step too late to seat anything in this pass.
Testing the seat against the pre-prior verdict is the circularity the GOOGL
line above IS.  So ``seat_prior_mass`` exposes the prior as mass the seat test
adds, and the marker still travels to ``re_observe`` where it is adjudicated
with everything else.  The prior gets a member INTO the seat; it never admits
the edge — the confidence floor (D4), the quorum, the dominance test and
admission all still run.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Optional, Tuple

__all__ = [
    "BASIS_CUE_CLAIM",
    "BASIS_DECLARED_ANCHOR",
    "BASIS_DEPENDENCY",
    "BASIS_MODEL_PROPOSAL",
    "BASIS_POSSESSIVE",
    "RETIRED_SEAT_PRIOR_FAMILY",
    "SEAT_PRIOR_FAMILY",
    "SEAT_PRIOR_MECHANISM",
    "SEAT_PRIOR_RAW",
    "seat_prior_basis_of",
    "seat_prior_markers",
    "seat_prior_mass",
    "seat_prior_rule",
    "seat_prior_source_id",
    "seat_prior_weight",
    "seat_types",
]

#: The R4 evidence family.  Declared in ``capabilities/evidence_families.py``;
#: named here so the emitter and the roster cannot spell it differently.
SEAT_PRIOR_FAMILY = "seat_prior"

#: The R10 mechanism the decision is ledgered under.
SEAT_PRIOR_MECHANISM = "seat_prior"

#: The id this family carried until D1.  Cue-path-only, never declared by any
#: artifact.  ``assert_family`` refuses it with a pointer; ``NativeBundle``
#: refuses an artifact that declares its weight cell.
RETIRED_SEAT_PRIOR_FAMILY = "span_claim"

#: A PRIOR IS A CONSTANT.  See the module docstring: the artifact's weight is
#: the calibration, and what convinced us goes in the derivation.
SEAT_PRIOR_RAW = 1.0

#: What made the relationship a fixed point for this sentence.
BASIS_CUE_CLAIM = "cue_claim"
BASIS_MODEL_PROPOSAL = "model_proposal"
BASIS_DECLARED_ANCHOR = "declared_anchor"
#: The FOURTH fixed point: a possessive (``COMPANY's X``) or
#: attributive adjacency (``COMPANY X``) between a span typeable in the
#: predicate's coreference type set and the span after it, armed per predicate
#: by ``formation.subject_coreference: [<types>]`` with
#: ``possessive_is_rel_marker: true``. Same family as the other three, for the
#: reason the module docstring gives: quorum counts families.
BASIS_POSSESSIVE = "possessive"
#: D4 — a fired trigger whose member the DEPENDENCY PARSE seated (the
#: verb frame's subject / object role, ``execution/_dependency_seating``). The
#: same fixed point as ``declared_anchor``, with a stronger reason for the
#: member being the one in the seat; same family, same weight cell, so the
#: quorum still counts one vote.
BASIS_DEPENDENCY = "dependency"

_BASES = (BASIS_CUE_CLAIM, BASIS_MODEL_PROPOSAL, BASIS_DECLARED_ANCHOR,
          BASIS_POSSESSIVE, BASIS_DEPENDENCY)


def seat_prior_weight(bundle: Any, type_name: Optional[str]) -> Optional[float]:
    """``evidence_weights.<T>.seat_prior``, or ``None`` when undeclared.

    ``None`` and not a number, which is the ``role_vote`` posture and the one
    the placement rule requires: a default here would be a tuning constant with
    no home, invisible to the calibration that is supposed to move it.  The cell may
    be a bare number or a ``{value, lineage}`` mapping — the bootstrap emits the
    latter, and a bundle authored by hand often carries the former.
    """
    if not type_name:
        return None
    # DIRECT read: an absent accessor RAISES
    # (tests/architecture/test_no_defaulted_bundle_reads_20260908).  Every
    # `NativeBundle` has `ontology` — a type may declare no cells.
    spec = bundle.ontology.get(type_name)
    per_type = spec.evidence_weights if spec is not None else None
    if not isinstance(per_type, Mapping):
        return None
    cell = per_type.get(SEAT_PRIOR_FAMILY)
    if isinstance(cell, Mapping):
        cell = cell.get("value")
    if cell is None:
        return None
    try:
        return float(cell)
    except (TypeError, ValueError):
        return None


def seat_types(seats: Mapping[str, Any], seat: str) -> Tuple[str, ...]:
    """EVERY type this seat declares, in declaration order, deduplicated.

    WHAT STOOD HERE was ``sole_seat_type``: "the ONE
    type this seat declares, or None — a prior ASSERTS a type and cannot choose
    between two".  A seat declaring two types cast NO prior at all, and the
    lorem-v9 ledger shows what that cost: ``advises.subject_types`` went from
    ``[PERSON]`` to ``[PERSON, CORPORATE_LEADER]`` and the subject-seat prior
    vanished (``evidence_weights.PERSON.seat_prior.value`` read NOT-EXERCISED).

    RETRACTED under the parent-is-a-set rule: a seat that
    names several types admits ALL of them, and typing is a DISTRIBUTION, not a
    choice.  The prior does not choose between the types — it casts one vote
    for EACH, at that type's own ``evidence_weights.<T>.seat_prior``, and the
    observation weighs them against everything else exactly as it weighs any
    other family's votes (one family, strongest vote per type).
    """
    out: List[str] = []
    for declared in seats.get(f"{seat}_types") or ():
        name = str(declared)
        if name and name not in out:
            out.append(name)
    return tuple(out)


def seat_prior_source_id(predicate: str, seat: str, type_name: str,
                         per_type: bool) -> str:
    """The prior's A12 source id.

    ``seat_prior:<predicate>:<seat>`` names the claim of a seat that declares
    ONE type — the seat IS the claim.  A seat declaring several types makes one
    claim PER TYPE, and A12 keys dedupe on ``(source_id,
    claim_class)``: under one id the second type's vote would be suppressed as
    a "second claim" of the same source.  So the type joins the id exactly
    where the seat makes more than one claim, and every artifact whose seats
    declare one type keeps the id it has always had.
    """
    base = f"seat_prior:{predicate}:{seat}"
    return f"{base}:{type_name}" if per_type else base


def _predicate_of(source_id: str) -> Optional[str]:
    parts = str(source_id).split(":")
    return parts[1] if len(parts) >= 3 and parts[0] == SEAT_PRIOR_FAMILY else None


def seat_prior_rule(predicate: str, seat: str, type_name: str, basis: str) -> str:
    """The attribution's ``rule`` string.

    D1: *record the seat basis in the attribution, never a position.*  The
    string that used to stand here was "the first such candidate AFTER the
    trigger", which was the defect: a member seated for standing in the
    right place rather than for being the right thing.
    """
    return (f"seat_prior: {predicate} {seat} seat declares {type_name} "
            f"(fixed point: {basis})")


def seat_prior_markers(objects: Iterable[Any], *, predicate: str, seat: str,
                       type_name: str, weight: float, basis: str,  # noqa: ARG001 — keyword passed by 4 call sites + tests; weight applies at read (seat_prior_mass), a cast is a constant
                       detail: Optional[Mapping[str, Any]] = None,
                       per_type: bool = False) -> List[Any]:
    """Cast the prior over ``objects``.  Returns the markers actually appended.

    IDEMPOTENT PER (candidate, source_id, type), CHECKED HERE.  A member
    reached by two claims of the SAME predicate already carries the vote, and
    the second call returns ``[]``.  A12's dedupe on ``source_id`` runs at
    OBSERVATION, which is too late for this: the second marker would already
    be in the array that ``seat_prior_mass`` and the quorum read, and the
    prior would count twice on the strength of one relationship.  Two
    DIFFERENT predicates seating the same member is two fixed points and two
    votes — correctly, and still ONE family for the quorum.

    ONE RELATIONSHIP, ONE VOTE PER TYPE — ACROSS ITS SEATS.  A
    predicate whose two seats want the same type, seating one candidate in
    both (a proposal and its mirror, for a symmetric predicate), cast two
    votes: ``<product>``, ``competes_with`` subject COMPANY 0.5 and
    object COMPANY 0.5 — one relationship observed twice.  The idempotence
    test now asks whether THIS PREDICATE has already voted THIS TYPE on the
    member from either seat.  Seats wanting DIFFERENT types (``offers``:
    subject COMPANY, object COMMERCIAL_OFFERING) are two claims and both vote.
    """
    if basis not in _BASES:
        raise ValueError(
            f"seat_prior basis {basis!r} is not one of {list(_BASES)}; a basis "
            f"the roster does not declare would make the ledger unreadable to "
            f"the probe that watches it"
        )
    # Imported here: `algebra` is the layer below and importing it at module
    # scope would put a cycle between the producer and the marker it produces.
    from kgspin_core.algebra.markers import Derivation, EvidenceMarker

    payload = {"predicate": predicate, "seat": seat, "basis": basis}
    payload.update(dict(detail or {}))
    source_id = seat_prior_source_id(predicate, seat, type_name, per_type)
    out: List[Any] = []
    for obj in objects:
        if obj is None:
            continue
        if any(m.family == SEAT_PRIOR_FAMILY and m.type_name == type_name
               and _predicate_of(m.source_id) == predicate
               for m in obj.markers.live()):
            continue            # this relationship has already voted (see above)
        marker = obj.markers.append(EvidenceMarker(
            source_id=source_id,
            family=SEAT_PRIOR_FAMILY,
            type_name=type_name,
            raw_score=SEAT_PRIOR_RAW,
            derivation=Derivation(SEAT_PRIOR_MECHANISM, detail=payload)))
        if marker is not None:
            out.append(marker)
    return out


def seat_prior_mass(obj: Any, type_name: str, weight: Optional[float]) -> float:
    """The mass the PRIOR contributes for ``type_name``, for the seat test.

    Zero unless this candidate carries a live, unretracted ``seat_prior``
    marker for exactly this type.  See the module docstring for why the seat
    test has to ask: the verdict ``_eligible`` reads was computed before this
    step ran, so a prior cast here is invisible to it until ``re_observe``.

    It is the DECLARED WEIGHT and not a number of core's own — a prior that
    could seat a member without the artifact declaring anything would be the
    licence the whole no-weights posture exists to refuse.
    """
    if obj is None or weight is None:
        return 0.0
    markers = getattr(obj, "markers", None)
    if markers is None:
        return 0.0
    for marker in markers.live():
        if marker.family == SEAT_PRIOR_FAMILY and marker.type_name == type_name:
            return float(weight)
    return 0.0


def seat_prior_basis_of(obj: Any, type_name: str) -> Optional[str]:
    """The basis of the prior this candidate carries for ``type_name``.

    For the attribution: a reader asking why a member was seated gets the
    fixed point that put it there, not a character offset.
    """
    markers = getattr(obj, "markers", None)
    if markers is None:
        return None
    for marker in markers.live():
        if marker.family == SEAT_PRIOR_FAMILY and marker.type_name == type_name:
            detail = getattr(marker.derivation, "detail", None) or {}
            return str(detail.get("basis") or "") or None
    return None
