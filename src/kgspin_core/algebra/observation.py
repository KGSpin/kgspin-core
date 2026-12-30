"""The observation -- the point where marker arrays collapse into a verdict.

MODEL s4:

    Observation points: declared stages; policy = quorum_min_families, dominance
    test, abstention (UNKNOWN | AMBIGUOUS; NONE is dead -- entityhood verdicts
    belong to admission), protection rules (entropy-lock as policy property),
    k-truncation, keep_distribution: true.

CONVERGENCE NOTE.  The two legacy engines each had their own collapse: fan-out's
dominance gate in ``type_scorer`` and discovery's ``QuorumConsensusPolicy``
(WS-B-alpha).  This is the one algebra they converge to.  Two properties are
carried over deliberately rather than re-derived, because they were paid for:

  * Quorum counted families that are ACTIVE ANYWHERE, not families backing the
    top type -- ``QuorumConsensusPolicy``'s existing semantics, carried over so
    that the convergence did not smuggle in a behaviour change under the cover
    of a refactor.  **RETRACTED on
    measurement, and the replacement was itself retracted one measurement
    later.**  The quorum is now a MASS rule (AMENDMENT-3): a type settles where
    at least ``quorum_min_families`` families vote FOR IT and their summed
    calibrated mass is strictly greater than that type's declared
    ``confidence_floor``.  Both retractions, the filings that forced them and
    the reason a COUNT was the wrong quantity are at the gate itself, in
    ``observe``.
  * Admission is tested on UNNORMALIZED mass.  WS-A pinned why: a candidate
    vocabulary built from the signals themselves normalises a singleton to
    exactly 1.0, so a gate reading a normalized number is unreachable by
    construction.

THE INVARIANT.  ``observe`` takes a MarkerArray and does not mutate it.  It
returns the FULL distribution alongside the verdict; ``k_truncation`` bounds the
universe CARRIED FORWARD, never the distribution recorded.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, replace
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.algebra.calibration import CalibratedMarker, Calibrator
from kgspin_core.algebra.dedupe import DedupeResult, dedupe
from kgspin_core.algebra.ledger import MechanismEvent, event
from kgspin_core.algebra.markers import CLAIM_TYPING, EvidenceMarker, MarkerArray
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.capabilities.contracts import DOMINANCE_EPSILON, ObservationPolicy
from kgspin_core.capabilities.evidence_families import against_family_ids
from kgspin_core.capabilities.leashes import KEEP_DISTRIBUTION

__all__ = [
    "STATE_TYPED",
    "STATE_UNKNOWN",
    "STATE_AMBIGUOUS",
    "PROTECTION_ENTROPY_LOCK",
    "Verdict",
    "observe",
    "ObservationError",
]

STATE_TYPED = "typed"
STATE_UNKNOWN = "UNKNOWN"
STATE_AMBIGUOUS = "AMBIGUOUS"

PROTECTION_ENTROPY_LOCK = "identity_confirmed_entropy_lock"

#: The family whose presence means "identity confirmed" for the entropy lock.
#: identity_snap is the master-data step and the flows say it "emits evidence,
#: never retypes" -- so the lock is a POLICY property triggered by that family's
#: marker, not a privilege the master-data mechanism holds.
_IDENTITY_FAMILY = "master_data"

_REASON_QUORUM = "quorum_not_met"

#: Schema v6.3.15 ``evidence_family_defaults.sibling.applies_when.self_vote:
#: leave_one_out`` — "a vote so derived counts toward the quorum ONLY for members
#: that did not feed it; for a member whose verdict fed the majority it still
#: adds mass and never counts as a family agreeing". The producer says which on
#: the marker's derivation (``counts_toward_quorum: false``); the pool carries the
#: mass, the settling test does not count the family. Absent = counts (every
#: marker before 6.3.15).
QUORUM_EXCLUSION_KEY = "counts_toward_quorum"

#: The dropped-label vote: the families whose vote is AGAINST the type it names
#: (``SIGN_AGAINST``: `model_label_drop`). Each subtracts its ONE vote (its strongest
#: calibrated marker for the type, as every family counts once) from that type's pooled mass (`_pool`) AND from
#: its agreeing mass (`agreeing_votes`, entered as a negative family share so every reader that sums the shares
#: sees it). It is never an agreeing family and never an active one. A type whose pooled mass reaches <= 0 leaves
#: the distribution by the zero-mass rule below. No such marker exists unless an artifact declares the cell above
#: 0, so every run without one is unchanged.
AGAINST_FAMILIES = against_family_ids()

#: a RELATIONSHIP-DERIVED typing vote — the anchor's
#: birth vote on an untyped name in its stretch, the seat-scoped model's label over a seat's types — is cast BECAUSE
#: a relationship cue fired, so it is not independent of the edge it then helps admit (R3). It is filed in the
#: relationship typing group (family ``seat_prior``: one vote with the seat prior and the role vote, R1) and its
#: marker says so on its derivation (``relationship_derived: true``). It COUNTS — beside another family's vote it adds
#: its mass — and it never SETTLES a name ALONE: a type whose every agreeing family's strongest vote is such a vote
#: has no agreeing mass (:func:`agreeing_votes`), at every site that reads it (``type_evidence``). The pool and the
#: dominance test still carry it.
RELATIONSHIP_DERIVED_KEY = "relationship_derived"


def relationship_derived(entry: Any) -> bool:
    """Is ``entry`` (a calibrated marker) a relationship-derived typing vote?"""
    marker = getattr(entry, "marker", entry)
    detail = getattr(getattr(marker, "derivation", None), "detail", None) or {}
    return bool(detail.get(RELATIONSHIP_DERIVED_KEY))


#: Relationship typing is ONE vote, whether it comes from the positional seat prior or from the role vote.
#: For ONE name and ONE type, every relationship typing marker — the role vote
#: and the seat prior, from any hit of any relationship — is ONE vote: the strongest after its weight. The two
#: families form one GROUP: one agreeing family, one share of the mass. Decided HERE, at observation, under the
#: weights in force (never when a marker is cast): both markers stay cast and exported, so a replay with a changed
#: weight re-decides which one counts. An engine constant, not a bundle knob.
RELATIONSHIP_TYPING_FAMILIES = frozenset({"role", "seat_prior"})
#: the ledger mechanism and reason code of the vote the group did not count
REL_TYPING_VOTE = "rel_typing_vote"
WEAKER_VOTE_NOT_COUNTED = "weaker_vote_not_counted"


def one_relationship_vote(counted: Sequence[Any]) -> Tuple[List[Any], List[Any]]:
    """R1: ``counted`` with, per type, only the STRONGEST relationship-typing family's markers kept.

    Returns ``(kept, not_counted)``, order preserved. The strongest is the family whose best calibrated marker for
    the type is highest; a tie goes to the family that counts toward the quorum, then to the family name (sorted),
    so the choice never depends on marker order. Within the kept family every marker stays: the per-family maximum
    downstream (`agreeing_votes`, `_pool`) already counts that family once."""
    best: Dict[str, Tuple[float, int, str]] = {}
    for e in counted:
        if e.family not in RELATIONSHIP_TYPING_FAMILIES:
            continue
        key = (float(e.calibrated), 0 if _mass_only(e) else 1, e.family)
        cur = best.get(e.type_name)
        if cur is None or (key[0], key[1], _neg(key[2])) > (cur[0], cur[1], _neg(cur[2])):
            best[e.type_name] = key
    kept: List[Any] = []
    dropped: List[Any] = []
    for e in counted:
        if e.family in RELATIONSHIP_TYPING_FAMILIES and best.get(e.type_name, (0, 0, e.family))[2] != e.family:
            dropped.append(e)
        else:
            kept.append(e)
    return kept, dropped


def _neg(name: str) -> Tuple[int, ...]:
    """A key that sorts ``name`` DESCENDING inside a max(): the alphabetically first family wins a tie."""
    return tuple(-ord(c) for c in name)


def _mass_only(entry: Any) -> bool:
    marker = getattr(entry, "marker", None)
    detail = getattr(getattr(marker, "derivation", None), "detail", None) or {}
    return detail.get(QUORUM_EXCLUSION_KEY) is False


def agreeing_votes(counted: Any, type_name: str) -> Tuple[Dict[str, float], Dict[str, int]]:
    """The quorum's reading of ONE type's votes among ``counted``: each agreeing
    family's STRONGEST single calibrated vote, and how many votes it cast.
    Zero-mass and mass-only (``counts_toward_quorum: false``) votes are not
    agreement. ``sum(...[0].values())`` is the type's AGREEING MASS — the
    quantity the verdict settles on: one vote per family, never the
    pooled sum of every vote."""
    mass_by_family: Dict[str, float] = {}
    votes: Dict[str, int] = {}
    against: Dict[str, float] = {}
    #: per family, is its STRONGEST vote a relationship-derived one?
    derived_max: Dict[str, bool] = {}
    for entry in counted or ():
        if entry.type_name != type_name:
            continue
        m = float(entry.calibrated)
        if m <= 0.0:
            continue
        if entry.family in AGAINST_FAMILIES:
            # one vote AGAINST per family: its strongest, subtracted (never agreement)
            votes[entry.family] = votes.get(entry.family, 0) + 1
            against[entry.family] = max(against.get(entry.family, 0.0), m)
            continue
        if _mass_only(entry):
            continue
        votes[entry.family] = votes.get(entry.family, 0) + 1
        cur = mass_by_family.get(entry.family)
        derived = relationship_derived(entry)
        if cur is None or m > cur or (m == cur and not derived):
            derived_max[entry.family] = derived
        mass_by_family[entry.family] = max(cur or 0.0, m)
    if _all_derived(mass_by_family, derived_max):
        # only relationship-derived votes agree: they count, and never settle a name alone
        mass_by_family = {}
    for family, m in against.items():
        mass_by_family[family] = -m
    return mass_by_family, votes
#: AMENDMENT-3's second half, as its own abstention reason.  "Too few families
#: agreed" and "the families that agreed did not outweigh the type's floor" are
#: different findings about a candidate and calibration acts on them differently —
#: the first wants another observer, the second wants a weight or a floor moved.
#: Folding both into `quorum_not_met` would have made the distinction
#: unrecoverable downstream, which is the silent-absence class in miniature.
_REASON_MASS = "agreeing_mass_below_floor"


def _refusal_score(value: Any) -> Dict[str, Any]:
    """The raw number a refusing gate compared, as
    ``score``; nothing when it is not a finite number."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return {}
    return {"score": v} if math.isfinite(v) else {}


def _quorum_numbers(met: bool, candidate_type: Any, count_met: bool, mass_met: bool,
                    agreeing: int, min_families: int, mass: float,
                    floor: Any) -> Dict[str, Any]:
    """``score`` / ``threshold`` of the comparison that
    REFUSED a quorum — the agreeing mass against the type's confidence floor,
    else the agreeing family count against the declared minimum. Empty when the
    quorum was met or no type was there to compare."""
    if met or candidate_type is None:
        return {}
    if not mass_met and floor is not None:
        return {"score": round(float(mass), 6), "threshold": float(floor)}
    if not count_met:
        return {"score": agreeing, "threshold": min_families}
    return {}
_REASON_NO_EVIDENCE = "no_live_evidence"
_REASON_CONSENSUS = "consensus"
#: There is no `definitive_claim` reason: no verdict is settled by a
#: mark, so no verdict needs a reason saying it was. Every typed
#: verdict on this path now reads `consensus`, which is what actually happened.
_REASON_MARGIN = "ambiguous_margin"
_REASON_TIE = "ambiguous_tie"
#: Within DOMINANCE_EPSILON of the threshold: a near tie, AMBIGUOUS by contract.
_REASON_NEAR_TIE = "ambiguous_near_tie"

#: Builds a Verdict from the parts an observation has already computed.
#: A local closure rather than a **kwargs dict: the kwargs form typechecked as
#: ``dict[str, object]`` and silently accepted a wrong field.
VerdictBuilder = Callable[[str, str, str, Optional[float], bool], "Verdict"]


class ObservationError(RuntimeError):
    """An observation that cannot be completed as its policy declares."""


@dataclass(frozen=True)
class Verdict:
    """What one observation decided, and everything it decided it from."""

    state: str
    type_name: str
    reason: str
    dominance: Optional[float]
    dominance_test: str
    active_families: Tuple[str, ...]
    #: Every type with pooled mass, highest first.  The FULL distribution --
    #: keep_distribution is an invariant, so this is never truncated.
    distribution: Tuple[Tuple[str, float], ...]
    #: The top-k slice carried forward to rel binding.
    universe: Tuple[Tuple[str, float], ...]
    locked: bool
    #: Bumped every time an object's verdict changes.  Markers derived from this
    #: object record the generation they saw, which is what makes staleness
    #: decidable in re-entry without a dependency walk.
    generation: int = 0
    dedupe_result: Optional[DedupeResult] = None
    counted: Tuple[CalibratedMarker, ...] = ()
    #: (marker_id, reason) for markers withheld from this observation without
    #: being retracted -- the A11 floor's visible half.
    barred: Tuple[Tuple[int, str], ...] = ()
    #: R10 -- the mechanism events this observation emitted.  Carried on the
    #: verdict rather than written to a global sink so that ``observe`` stays
    #: pure: the caller decides what per-document ledger they land in.
    events: Tuple[MechanismEvent, ...] = ()
    #: When re-entry's monotone gate
    #: REFUSES a challenger that reads differently, the incumbent's record
    #: carries the challenger's universe, so a record never reads as a vanished
    #: vote. ``None`` (and absent from the ledger) when nothing was refused.
    refused_challenger: Optional[Dict[str, Any]] = None
    #: When a later
    #: pass RE-SETTLES the same verdict, the incumbent object is kept (the gate
    #: did not move it) but the record carries what that pass COUNTED, so a
    #: reader can see the later votes were counted. The distribution other
    #: seams read is the incumbent's, unchanged. ``None`` (absent) otherwise.
    reobserved: Optional[Dict[str, Any]] = None

    @property
    def typed(self) -> bool:
        return self.state == STATE_TYPED

    @property
    def state_label(self) -> str:
        """A one-token rendering for ledgers and diffs: ``typed:COMPANY`` / ``UNKNOWN``."""
        return f"{self.state}:{self.type_name}" if self.typed else self.state

    @property
    def top_mass(self) -> float:
        return self.distribution[0][1] if self.distribution else 0.0

    def mass_for(self, type_name: str) -> float:
        for name, mass in self.distribution:
            if name == type_name:
                return mass
        return 0.0

    def to_ledger(self) -> Dict[str, Any]:
        """The SIGNAL LEDGER entry.  Probes assert on this.

        Field names follow the WS-B-alpha ledger where the concept is the same
        (``state``, ``resolved_type``, ``abstention_reason``, ``rho``,
        ``active_families``, ``candidates``), so the probes and dashboards built
        against that ledger keep reading.
        """
        return {
            "state": self.state,
            "resolved_type": self.type_name,
            "decision": self.reason,
            "abstention_reason": None if self.typed else self.reason,
            # NEVER a non-finite float in a ledger record:
            # +inf is not JSON and broke cache replay downstream. The
            # uncontested case is null WITH ITS REASON; numeric semantics stay
            # numeric everywhere a runner-up exists.
            "rho": (None if self.dominance is None or not math.isfinite(self.dominance)
                    else round(self.dominance, 4)),
            "rho_reason": ("uncontested" if self.dominance is not None
                           and not math.isfinite(self.dominance) else None),
            "dominance_test": self.dominance_test,
            "active_family_count": len(self.active_families),
            "active_families": list(self.active_families),
            "candidates": [
                {"type": t, "pooled_mass": round(m, 6)} for t, m in self.distribution
            ],
            "universe": [
                {"type": t, "pooled_mass": round(m, 6)} for t, m in self.universe
            ],
            "keep_distribution": KEEP_DISTRIBUTION,
            "locked": self.locked,
            "generation": self.generation,
            "provenance_dedupe": (
                None if self.dedupe_result is None else self.dedupe_result.to_ledger()
            ),
            "counted_markers": [m.to_ledger() for m in self.counted],
            "mechanism_events": [e.to_ledger() for e in self.events],
            "barred_markers": [
                {"marker_id": mid, "reason": reason} for mid, reason in self.barred
            ],
            **({"refused_challenger": dict(self.refused_challenger)}
               if self.refused_challenger is not None else {}),
            **({"reobserved": dict(self.reobserved)}
               if self.reobserved is not None else {}),
        }


#: The per-object code for a claim the (source, TYPE, claim class) key kept that
#: the pre-2026-09-17 (source, claim class) key would have suppressed — so a set
#: diff can attribute a moved verdict to the dedupe rule by code, not prose.
DEDUPE_PER_TYPE = "dedupe_per_type"


def _per_type_keep(kept) -> Dict[str, Any]:
    """``{reason_code, kept_by_type}`` when one source kept claims on 2+ types."""
    by_source: Dict[Tuple[str, str], List[str]] = {}
    for m in kept:
        by_source.setdefault((m.source_id, m.marker.claim_class), []).append(m.type_name)
    split = {f"{src}/{cc}": sorted(types) for (src, cc), types in by_source.items()
             if len(types) > 1}
    if not split:
        return {}
    return {"reason_code": DEDUPE_PER_TYPE, "kept_by_type": split}


#: Cap on accumulated log-odds under `span_pooled_bounded`. sigmoid(4.0) ~ 0.982,
#: so a type can approach but never reach certainty from multiplicity alone.
LOG_ODDS_CAP = 4.0


def _pool(counted, aggregation: str) -> Dict[str, float]:
    """Pool calibrated mass per type, under the declared aggregation.

    `family_collapsed` SUMS, exactly as it always has -- with at most one marker
    per family surviving A12 there is nothing for multiplicity to inflate.

    `span_pooled_bounded` accumulates HARMONIC-DAMPED LOG-ODDS, capped: the
    i-th strongest observation of a type contributes ``logit(p)/i``.

    Chosen over both noisy-OR and plain capped log-odds because those two
    SATURATE -- measured while building this: at a cap of 4.0, plain log-odds
    puts 10 markers and 152 markers at exactly the same mass, so "more evidence
    means more mass" stops being true past about five observations and the
    dominance ratio between types collapses. Harmonic damping is the honest
    shape: repeated observations BY THE SAME SOURCE are correlated rather than
    independent, so the tenth sighting should count for less than the first,
    and the harmonic series grows slowly enough to keep the ordering while the
    cap still bounds it.

    The required property: 152 markers must not sum to ~100. At 0.7
    calibrated, 2 markers -> ~0.78, 10 -> ~0.92, 152 -> 0.982 (the cap).
    Summation over the same array gives 106.4.
    """
    if aggregation != "span_pooled_bounded":
        # === THE POOL WEIGHS WHAT THE QUORUM SETTLES ON ==========
        #
        # WHAT STOOD HERE: a plain sum over counted markers. The comment above
        # it said "at most one marker per family survives A12", which is
        # false for every producer that mints a source id per
        # predicate, seat or token (`seat_prior:<p>:<seat>`, `anchor:<T>:<tok>`,
        # `keyword:<T>:<kw>`). The SETTLING test was fixed to count each
        # family's strongest vote, leaving this sum in place for ORDERING, and
        # the gap between the two quantities showed on a product name:
        #
        #   gliner COMMERCIAL_OFFERING 0.587   (cleared its floor at observe_type)
        #   seat_prior COMPANY 0.5 + 0.5       (one competes_with proposal)
        #   pooled: COMPANY 1.0 leads -> quorum counts 0.5 -> refused -> UNKNOWN
        #
        # A prior no heavier than its floor settles nothing alone, and here it
        # won the ORDER alone.
        # Now the pool is the SAME quantity the quorum settles on: per type,
        # each family contributes its strongest single calibrated vote, summed
        # over families. For spaCy and GLiNER (one bare source id each) nothing
        # changes; for a family voting twice for one type the second vote is
        # still COUNTED (it is in `counted_markers` and in the quorum's
        # `same_family_votes_not_added`) and no longer ADDED.
        best: Dict[Tuple[str, str], float] = {}
        order: List[str] = []
        for entry in counted:
            key = (entry.type_name, entry.family)
            if entry.type_name not in order:
                order.append(entry.type_name)
            best[key] = max(best.get(key, float("-inf")), float(entry.calibrated))
        pooled: Dict[str, float] = {name: 0.0 for name in order}
        for (name, _family), mass in best.items():
            pooled[name] = pooled[name] + (-mass if _family in AGAINST_FAMILIES else mass)
        return pooled

    by_type: Dict[str, List[float]] = {}
    against_best: Dict[Tuple[str, str], float] = {}
    for entry in counted:
        if entry.family in AGAINST_FAMILIES:
            key = (entry.type_name, entry.family)
            against_best[key] = max(against_best.get(key, 0.0), float(entry.calibrated))
            continue
        p = min(max(float(entry.calibrated), 1e-6), 1.0 - 1e-6)
        by_type.setdefault(entry.type_name, []).append(math.log(p / (1.0 - p)))

    pooled_out: Dict[str, float] = {}
    for name, logits in by_type.items():
        # Strongest first, so the best observation counts in full and each
        # weaker repetition is damped by its rank.
        logits.sort(reverse=True)
        total = sum(l / (i + 1) for i, l in enumerate(logits))
        total = max(-LOG_ODDS_CAP, min(LOG_ODDS_CAP, total))
        pooled_out[name] = 1.0 / (1.0 + math.exp(-total))
    for (name, _family), mass in against_best.items():
        # an AGAINST vote subtracts from the bounded probability, once per family
        pooled_out[name] = pooled_out.get(name, 0.0) - mass
    return pooled_out


def _type_path(calibrator: Any, type_name: str) -> str:
    """``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>`` for one type, from the calibrator the
    run built (it carries the artifact's type paths).
    A calibrator that carries none keeps the tier as the schema's wildcard."""
    key_path = getattr(calibrator, "key_path", None)
    return key_path(type_name) if callable(key_path) else f"ontology.<SPACY_TYPE>.{type_name}"


def _all_derived(mass_by_family: Mapping[str, float], derived_max: Mapping[str, bool]) -> bool:
    return bool(mass_by_family) and all(derived_max.get(f) for f in mass_by_family)


def derived_votes_only(counted: Any, type_name: str) -> bool:
    """Is every agreeing family's strongest vote for ``type_name`` a relationship-derived one?"""
    best: Dict[str, Tuple[float, bool]] = {}
    for entry in counted or ():
        if entry.type_name != type_name or entry.family in AGAINST_FAMILIES or _mass_only(entry):
            continue
        m = float(entry.calibrated)
        if m <= 0.0:
            continue
        d = relationship_derived(entry)
        cur = best.get(entry.family)
        if cur is None or m > cur[0] or (m == cur[0] and not d):
            best[entry.family] = (m, d)
    return bool(best) and all(d for _m, d in best.values())


def type_evidence(counted: Any, type_name: str, *, include: Optional[Callable[[Any], bool]] = None) -> float:
    """THE EVIDENCE FOR A TYPE, in evidence units: its AGREEING MASS, the sum over agreeing families of each
    family's strongest calibrated vote, an against family's strongest vote subtracted (``agreeing_votes``).

    Every confidence floor of a TYPE is declared in these units and compared with this quantity,
    by :func:`evidence_clears`, at every site that reads one: the quorum's mass half (``observe``), the per-seat floor
    (``flow/_seat_verdict`` through ``observe``), a list member's settles-alone test, a possessive endpoint's
    independent type, the admit graduation gate and the embedded-master claim. ``include`` narrows the votes a site
    reads (the embedded-master claim reads its own source's vote; ``counted_votes`` withholds the families a site
    does not count). Before, the five sites read three different quantities on two comparison signs."""
    votes = counted if include is None else [cm for cm in (counted or ()) if include(cm)]
    return float(sum(agreeing_votes(votes, type_name)[0].values()))


def evidence_clears(evidence: float, floor: Optional[float]) -> bool:
    """THE ONE COMPARISON of a type's evidence with its floor: STRICTLY GREATER (AMENDMENT-3's mass half: a type
    settles only where its agreeing mass is strictly greater than its floor). No floor declared: judged by none."""
    return floor is None or float(evidence) > float(floor)


def counted_votes(markers: MarkerArray, policy: ObservationPolicy, calibrator: Calibrator, *,
                  exclude_families: Collection[str] = (), claim_class: str = CLAIM_TYPING) -> List[Any]:
    """The calibrated votes ``observe()`` would count over ``markers`` with the ``exclude_families`` markers withheld:
    the same calibration and the same provenance dedupe under the policy's aggregation. Pure."""
    excluded = frozenset(exclude_families)
    live = [m for m in markers.live(claim_class) if m.family not in excluded]
    aggregation = getattr(policy, "aggregation", "family_collapsed")
    return list(dedupe([calibrator.calibrate(m) for m in live], aggregation).kept)


def pooled_masses(
    markers: MarkerArray,
    policy: ObservationPolicy,
    calibrator: Calibrator,
    *,
    exclude_families: Collection[str] = (),
    claim_class: str = CLAIM_TYPING,
) -> Dict[str, float]:
    """The per-type POOLED MASS ``observe()`` would compute over ``markers`` with the
    ``exclude_families`` markers withheld: the same calibration, the same
    provenance dedupe under the policy's aggregation, the same ``_pool``, and the
    same drop of zero-mass types. Pure; reads nothing else.

    A list member's OWN
    evidence is this with ``seat_prior`` and ``sibling`` withheld. Equal, to the
    float, to the distribution of ``observe(..., bar=<withhold those families>)``."""
    excluded = frozenset(exclude_families)
    live = [m for m in markers.live(claim_class) if m.family not in excluded]
    aggregation = getattr(policy, "aggregation", "family_collapsed")
    counted = dedupe([calibrator.calibrate(m) for m in live], aggregation).kept
    return {t: float(m) for t, m in _pool(counted, aggregation).items() if float(m) > 0.0}


def observe(
    markers: MarkerArray,
    policy: ObservationPolicy,
    calibrator: Calibrator,
    *,
    claim_class: str = CLAIM_TYPING,
    generation: int = 0,
    bar: Optional[Callable[[EvidenceMarker], Optional[str]]] = None,
    step: str = "observe_type",
    object_id: Optional[str] = None,
    eligibility: Optional[OntologyEligibility] = None,
    type_confidence_floor: Optional[Mapping[str, float]] = None,
) -> Verdict:
    """Collapse a marker array into a verdict under ``policy``.

    Does NOT mutate ``markers``.  Calibration happens here (MODEL s4: "applied
    at observation"); the raw scores in the array are untouched.

    ``eligibility`` is the K-9 input: the compiler-supplied two-tier ontology,
    from which the pool derives which child types were IN SCOPE for this
    candidate.  It changes no verdict -- it is what lets the pool report that a
    zero-evidence child was CONSIDERED rather than merely absent (probe P02).

    ``type_confidence_floor`` is the artifact's ``ontology.<T>.confidence_floor``
    map, threaded in by the binding (AMENDMENT-3).  It is the second half of the
    quorum: a type settles only where its agreeing families' summed calibrated
    mass is STRICTLY GREATER than its floor.  Core holds no floor, so a type the
    map omits is judged by none and the ledger says which case it was; passing
    nothing at all is the pre-AMENDMENT-3 behaviour on the count alone.

    ``bar`` lets a caller withhold a marker from THIS observation without
    retracting it -- re-entry uses it for the A11 cross-object reinforcement
    floor, where a marker is not wrong, it is merely not yet entitled to count.
    Returning a reason string bars the marker and records the reason; returning
    ``None`` admits it.
    """
    before = markers.fingerprint()

    live = list(markers.live(claim_class))
    barred: List[Tuple[EvidenceMarker, str]] = []
    if bar is not None:
        admitted = []
        for marker in live:
            reason = bar(marker)
            if reason:
                barred.append((marker, reason))
            else:
                admitted.append(marker)
        live = admitted
    calibrated = [calibrator.calibrate(m) for m in live]
    aggregation = getattr(policy, "aggregation", "family_collapsed")
    deduped = dedupe(calibrated, aggregation)
    # R1: the relationship's typing families are ONE vote per type, decided here
    counted, _rel_not_counted = one_relationship_vote(deduped.kept)

    # A family
    # weighted 0 contributes NO MASS, and a candidate must not settle on such a
    # family alone. Calibration already yields 0.0 (weight x raw_score, no
    # `weight or 1.0` clamp) — the defect was downstream: a type pooling to 0.0
    # stayed in the distribution, and with no runner-up the dominance test read
    # "uncontested" and TYPED the candidate on nothing. A type with no pooled
    # mass is not a claim: it leaves the distribution, and the family that
    # carried only zero-mass markers is not an active family (a quorum exists to
    # require independent SUPPORT, and nothing is not support). With every type
    # zero-massed the distribution is empty and the candidate abstains UNKNOWN
    # through the existing no-live-evidence path. Nothing here is silent: the
    # drop is ledgered under aggregation_policy.
    pooled_raw = _pool(counted, aggregation)
    zero_mass = sorted(t for t, m in pooled_raw.items() if float(m) <= 0.0)
    pooled = {t: m for t, m in pooled_raw.items() if float(m) > 0.0}
    families: Dict[str, None] = {}
    #: family -> the types it actually voted for.  The AGREEMENT QUORUM
    #: is counted off this, not off
    #: `families`: a family present on the candidate and voting for a DIFFERENT
    #: type is not support for the candidate type.
    families_by_type: Dict[str, Dict[str, None]] = {}
    for entry in counted:
        if entry.family in AGAINST_FAMILIES:
            # a vote AGAINST is neither support nor presence for the quorum's count
            continue
        if float(entry.calibrated) > 0.0:
            families.setdefault(entry.family, None)
            if _mass_only(entry):
                continue
            families_by_type.setdefault(entry.type_name, {}).setdefault(
                entry.family, None)

    distribution = tuple(sorted(pooled.items(), key=lambda kv: (-kv[1], kv[0])))
    universe = distribution[: policy.k_truncation]
    active_families = tuple(sorted(families))

    events: List[MechanismEvent] = []

    def emit(mechanism: str, outcome: str, reason: str, **inputs) -> None:
        events.append(
            event(step, mechanism, outcome, reason, object_id=object_id, **inputs)
        )

    if _rel_not_counted:
        # R1: the weaker relationship-typing vote(s), per type, named beside the one that counted
        for _t in sorted({e.type_name for e in _rel_not_counted}):
            _won = max((e for e in counted if e.type_name == _t and e.family in RELATIONSHIP_TYPING_FAMILIES),
                       key=lambda e: float(e.calibrated))
            emit(REL_TYPING_VOTE, "applied",
                 f"{_t}: relationship typing is ONE vote — {_won.family} {round(float(_won.calibrated), 6)} counts; "
                 f"the weaker relationship-typing marker(s) are kept on the array and not counted",
                 candidate=object_id, type=_t,
                 counted={"source_id": _won.source_id, "family": _won.family,
                          "calibrated": round(float(_won.calibrated), 6)},
                 not_counted=[{"source_id": e.source_id, "family": e.family,
                               "calibrated": round(float(e.calibrated), 6)}
                              for e in _rel_not_counted if e.type_name == _t],
                 reason_code=WEAKER_VOTE_NOT_COUNTED)

    # R10: every gate reports, whether or not it changed anything.  The dedupe
    # leash reports even when it suppressed nothing -- "a considered-and-refused
    # promotion is an event; silent absence is a defect".
    # PREREG COMPARABILITY: the ledger must say WHICH aggregation ran, or two
    # runs of the same document are not comparable and a variant study cannot
    # be read back.
    emit(
        "aggregation_policy",
        "applied",
        f"observation aggregated under {aggregation!r}: "
        f"{len(calibrated)} calibrated marker(s) -> {len(counted)} counted, "
        f"pooling is "
        + ("capped log-odds (bounded, diminishing returns on multiplicity)"
           if aggregation == "span_pooled_bounded" else "summation"),
        aggregation=aggregation, markers=len(calibrated), counted=len(counted),
        claim_class=claim_class,
    )
    if zero_mass:
        emit(
            "aggregation_policy",
            "refused",
            f"{len(zero_mass)} type(s) carried NO pooled mass and are not claims: "
            f"{zero_mass} — every marker for them calibrated to 0.0 (a family "
            f"weighted 0 contributes nothing). Dropped from the distribution; the "
            f"candidate cannot settle on them, and a family that carried only "
            f"zero-mass markers is not active",
            aggregation=aggregation, zero_mass_types=zero_mass,
            claim_class=claim_class,
        )
    emit(
        "provenance_dedupe",
        "applied" if deduped.suppressed else "no_op",
        f"{len(deduped.suppressed)} second claim(s) suppressed within claim class "
        f"{claim_class!r} on the "
        + ("(source_id, observation_context, type, claim_class)" if aggregation
           != "family_collapsed" else "(source_id, type, claim_class)")
        + " key",
        aggregation=aggregation,
        claim_class=claim_class,
        markers_seen=len(live) + len(barred),
        suppressed=[m.marker.marker_id for m in deduped.suppressed],
        **_per_type_keep(deduped.kept),
    )
    if barred:
        emit(
            "reinforcement_floor", "barred",
            f"{len(barred)} cross-object marker(s) withheld pending independent support",
            barred=[m.marker_id for m, _why in barred],
        )

    def build(
        state: str,
        type_name: str,
        reason: str,
        dominance: Optional[float],
        locked: bool,
    ) -> Verdict:
        return Verdict(
            state=state,
            type_name=type_name,
            reason=reason,
            dominance=dominance,
            dominance_test=policy.dominance_test,
            active_families=active_families,
            distribution=distribution,
            universe=universe,
            locked=locked,
            generation=generation,
            dedupe_result=deduped,
            counted=tuple(counted),
            barred=tuple((m.marker_id, why) for m, why in barred),
            events=tuple(events),
        )

    # === THE AGREEMENT QUORUM IS A MASS RULE ============================
    #
    # A type SETTLES when BOTH hold:
    #   (a) the number of families voting FOR IT >= `quorum_min_families`, and
    #   (b) the SUM of those families' calibrated masses is STRICTLY GREATER
    #       than the type's `ontology.<T>.confidence_floor`.
    #
    # WHAT STOOD HERE FIRST: `len(active_families) >= quorum_min_families` —
    # families active ANYWHERE on the candidate, whatever type each voted for.
    # AAPL `discovery_deep` on the artifact of record (financial-v6.3.11,
    # 59ed234b), candidate `default:covid19`: spaCy voting COMPANY (normalised
    # 0.35) and the seat prior voting COMMERCIAL_OFFERING at 0.5. Quorum of 2:
    # MET — by counting a family that had voted for a DIFFERENT type. The prior
    # won alone and `the Company --offers--> COVID-19` followed.
    #
    # WHAT STOOD HERE SECOND, and lasted one measurement: the same count, over
    # AGREEING families. It is the right question asked with the wrong
    # instrument, and the filings said so. Measured before/after on AAPL and
    # JPM `discovery_deep`: the agreeing COUNT removed eleven real Apple
    # products (`iPad ®`, `Mac ®`, `macOS ®`, `Apple Pay ®` …) and kept every
    # junk object it was aimed at. A ® mark is ONE family and spaCy disagrees
    # with it, so the product scored `agreeing=1` and abstained; `services`
    # draws two generic model votes that AGREE, so it scored `agreeing=2` and
    # typed. On this bed agreement between observers is anti-correlated with
    # correctness — the distinctive real name is what one model gets wrong, and
    # the generic noun is what both get right.
    #
    # WHY MASS IS THE RIGHT QUANTITY. Whether a family settles a type alone is a
    # statement about its WEIGHT against the type's floor, not about cardinality:
    # a prior alone settles a type only when `evidence_weights.<T>.<family>` is
    # above `ontology.<T>.confidence_floor`. Both are the artifact's, and at equal
    # numbers "not strictly greater" means it does not. So the gate weighs evidence
    # instead of counting voters, and the artifact's own numbers decide (a floor
    # of 0.5 and a prior of 0.5 here):
    #
    #   iPad ®     anchor 0.85 alone            0.85 >  0.5  -> TYPED
    #   COVID-19   seat_prior 0.5 alone         0.50 !> 0.5  -> UNTYPED
    #   services   gliner 0.56 + prior 0.5      1.06 >  0.5  -> TYPED
    #
    # The third is a CONTENT result, not an engine one, and it is stated rather
    # than engineered around: a generic noun that GLiNER really does vote for
    # is a common-noun sieve's to remove, in the bundle, where domain
    # vocabulary lives.
    #
    # `quorum_min_families` KEEPS ITS NAME and its type; blueprint sets it to 1
    # in v6.3.12. Its semantics are now "minimum AGREEING families", and with
    # the mass test beside it the count is a floor on breadth rather than the
    # whole gate.
    #
    # THE SUM IS OF CALIBRATED MASSES, not of the pooled distribution value.
    # Under `family_collapsed` (summation) the two are identical, which is
    # every shipped flow. Under `span_pooled_bounded` the pooled value is a
    # bounded logistic and is NOT a sum, so reading the rule literally is
    # what keeps the rule meaning the same thing under both aggregations. The
    # dominance test below is untouched and still reads the pooled
    # distribution: AMENDMENT-3 changes what SETTLES, not what OUTRANKS.
    #
    # CORE HOLDS NO FLOOR. `type_confidence_floor` is the artifact's
    # `ontology.<T>.confidence_floor`, threaded in by the binding. A type the
    # artifact declares no floor for is judged by NO floor — condition (b) is
    # satisfied by anything, exactly as before this rule existed — and the
    # ledger says so rather than inventing a number.
    #
    # The candidate is the TOP of the distribution — the type that would settle
    # — so the gate is asked about the verdict actually on offer. With no
    # distribution there is no candidate and the no-evidence path below owns
    # the abstention; the gate reports that as its own case rather than
    # counting zero against a type that does not exist.
    #
    # === ONE FAMILY WEIGHS ONE VOTE IN THE SETTLING TEST ==========
    #
    # WHAT STOOD HERE: the sum over every counted MARKER for the candidate type.
    # A family whose producer mints a source id per predicate or per token
    # (`seat_prior:<p>:<seat>`, `keyword:<T>:<kw>`, `anchor:<T>:<tok>`) survives
    # dedupe once per id, so one family could be added to itself. NVDA
    # `fan_out_deep`, financial-v6.3.12, candidate `default:if`:
    #
    #   seat_prior:acquired:object  COMPANY 0.5
    #   seat_prior:offers:subject   COMPANY 0.5
    #   quorum_gate applied  agreeing=['seat_prior'] mass=1.0 floor=0.5
    #
    # The COUNT said one family; the MASS let that one family weigh twice, so a
    # prior no heavier than the floor settled a function word seated by two
    # relationships. Neither the strict comparison nor the count was at fault.
    #
    # THE RULE, GENERAL BY CONSTRUCTION: each agreeing family contributes its
    # STRONGEST single calibrated vote. For spaCy and GLiNER, whose producers use
    # one bare source id, dedupe already made this true; it now holds for every
    # family, with no family treated as a kind apart (the design rejects both a
    # seat-prior special case and a scored/scoreless split). The pooled
    # distribution — and so the dominance test — still carries every vote:
    # AMENDMENT-3 changes what SETTLES, not what OUTRANKS.
    floors = type_confidence_floor or {}

    def _settling(type_name: str):
        """The quorum's reading of ONE type: its agreeing families, each
        family's strongest vote, the votes not added, and whether both halves
        of the quorum are met."""
        _agreeing = tuple(sorted(families_by_type.get(type_name, {})))
        _mass_by_family, _votes = agreeing_votes(counted, type_name)
        _mass = sum(_mass_by_family.values())          # == type_evidence(counted, type_name)
        _floor = floors.get(type_name)
        # agreement made only of relationship-derived votes is no agreement (even with no floor)
        _count_met = (len(_agreeing) >= policy.quorum_min_families
                      and not derived_votes_only(counted, type_name))
        _mass_met = evidence_clears(_mass, _floor)
        return (_agreeing, _mass_by_family, _votes, _mass, _floor, _count_met,
                _mass_met)

    # === A TYPE WHOSE QUORUM REFUSES NEVER DISPLACES ONE THAT CLEARS
    #
    # WHAT STOOD HERE: the candidate was the TOP of the distribution, full
    # stop. When the top type's quorum refused, the candidate abstained — even
    # where a type BELOW it cleared its own floor (App Store: COMPANY on a
    # prior alone refused, COMMERCIAL_OFFERING at 0.587 cleared, verdict
    # UNKNOWN). The candidate is now the FIRST type, in distribution order,
    # whose quorum is met; with none, the top type stays the candidate and the
    # refusal reads exactly as before. Every type passed over is ledgered.
    candidate_type = distribution[0][0] if distribution else None
    passed_over: List[Tuple[str, float, str]] = []
    for _name, _pooled in distribution:
        _read = _settling(_name)
        if _read[5] and _read[6]:
            candidate_type = _name
            break
        passed_over.append((_name, _pooled, _REASON_QUORUM if not _read[5] else _REASON_MASS,
                            _quorum_numbers(False, _name, _read[5], _read[6], len(_read[0]),
                                            policy.quorum_min_families, _read[3], _read[4])))
    else:
        passed_over = []
    cleared_types = {_name for _name, _pooled in distribution
                     if all(_settling(_name)[5:7])}
    # === WITHIN-FAMILY SPECIFICITY ====
    #
    # Types that share one `ontology.children_by_parent` family are SIBLINGS,
    # and siblings do not contest each other: re-typing within a family is
    # typing arithmetic, never a refusal (the family gate's reading, applied
    # to dominance). Measured on the JPM 10-K with `holds_position_at` seating
    # [CORPORATE_LEADER, PERSON]: both seat priors were cast, CORPORATE_LEADER
    # pooled 0.904 and PERSON 0.85, the ratio 1.064 held the more specific type
    # AMBIGUOUS, and the director's edge was refused as untyped.
    #
    # So: when the candidate and a sibling BOTH clear their quorum, the MORE
    # SPECIFIC one is the candidate. Specificity is the artifact's own shape: the
    # child named like its parent (PERSON under PERSON) is the family's generic
    # member; every other child is specific. The dominance test below is then
    # asked against the types OUTSIDE the candidate's family only.
    _parent_of = (eligibility or OntologyEligibility.empty()).parent_of
    _family = _parent_of.get(candidate_type) if candidate_type else None
    _siblings: set = set()
    # MASTER DATA WINS. A master-data
    # type vote in this family is a declared fact, not evidence, and it is never
    # promoted to (or contested away by) a sibling that cleared a quorum. With
    # one present, within-family specificity does not apply at all and the
    # verdict is decided exactly as without this rule (lorem A08: a master-data
    # PERSON beside a cleared CORPORATE_LEADER stays PERSON).
    _master_data_in_family = _family is not None and any(
        _entry.family == _IDENTITY_FAMILY and _parent_of.get(_entry.type_name) == _family
        and float(_entry.calibrated) > 0.0
        for _entry in counted)
    if _family is not None and candidate_type in cleared_types \
            and not _master_data_in_family:
        _siblings = {t for t, _m in distribution
                     if t != candidate_type and _parent_of.get(t) == _family}
        _cleared_specific = [t for t in cleared_types
                             if _parent_of.get(t) == _family and t != _family]
        if candidate_type == _family and _cleared_specific:
            _mass_of = dict(distribution)
            _top_mass = max(_mass_of[t] for t in _cleared_specific)
            _tops = sorted(t for t in _cleared_specific if _top_mass - _mass_of[t] <= DOMINANCE_EPSILON)
            if len(_tops) == 1:
                _specific = _tops[0]
                emit(
                    "type_promotion", "applied",
                    f"{candidate_type} and {_specific} are siblings in family "
                    f"{_family} and both clear their quorum; siblings do not contest "
                    f"each other, and the more specific type is the candidate "
                    f"(within-family specificity)",
                    considered=candidate_type, selected=_specific, family=_family,
                    evidence="within_family_specificity",
                    reason_code="within_family_specificity",
                )
                _siblings = {t for t, _m in distribution
                             if t != _specific and _parent_of.get(t) == _family}
                candidate_type = _specific
            else:
                emit(
                    "type_promotion", "refused",
                    f"{_tops} are specific types of family {_family}, clear their quorum and carry the same mass: "
                    f"nothing chooses between them, and {candidate_type} stays the candidate",
                    considered=candidate_type, tied=_tops, family=_family,
                    evidence="within_family_specificity", reason_code="within_family_tie",
                )
        elif candidate_type != _family:
            # Two specific siblings with the same mass: neither is preferred, so the tied one stays a contender
            # and the dominance test reads the tie.
            _mass_of = dict(distribution)
            _siblings -= {t for t in _cleared_specific if t != candidate_type
                          and abs(_mass_of[candidate_type] - _mass_of[t]) <= DOMINANCE_EPSILON}
    (agreeing_families, mass_by_family, votes_by_family, agreeing_mass, floor,
     count_met, mass_met) = (_settling(candidate_type) if candidate_type else
                             ((), {}, {}, 0.0, None,
                              0 >= policy.quorum_min_families, True))
    not_added = {f: n - 1 for f, n in sorted(votes_by_family.items()) if n > 1}
    quorum_met = count_met and mass_met
    for _name, _pooled, _why, _numbers in passed_over:
        emit(
            "type_promotion", "refused",
            f"{_name} leads the pool at {_pooled:.6f} but its quorum REFUSES "
            f"({_why}), and {candidate_type} below it CLEARS — a type whose "
            f"quorum refuses never displaces a type whose quorum cleared"
            f"; it is considered, and it does not settle",
            considered=_name, selected=candidate_type, evidence="quorum_refused",
            reason_code=_why, **_numbers,
        )
    _mass_clause = (
        f"and no floor is declared for it "
        f"(ontology.{candidate_type}.confidence_floor is absent, so the mass "
        f"test admits anything — core holds no floor of its own)"
        if floor is None else
        f"and their summed calibrated mass {round(agreeing_mass, 6)} "
        + (f"(each family's strongest single vote; {not_added} further "
           f"same-family vote(s) not added) " if not_added else "")
        + "is "
        + ("STRICTLY GREATER than" if mass_met else "NOT strictly greater than")
        + f" ontology.{candidate_type}.confidence_floor {floor}"
        + ("" if mass_met else
           " — evidence settles a type only above its floor, and this is where "
           "that is enforced"))
    emit(
        "quorum_gate",
        "applied" if quorum_met else "refused",
        (f"agreeing={len(agreeing_families)} present={len(active_families)} "
         f"mass={round(agreeing_mass, 6)} floor={floor} — "
         f"{len(agreeing_families)} famil(ies) VOTE FOR the candidate type "
         f"{candidate_type!r} ({list(agreeing_families)}), out of "
         f"{len(active_families)} active on the candidate "
         f"({list(active_families)}); {policy.quorum_min_families} agreeing "
         f"required, {_mass_clause}"
         if candidate_type is not None else
         f"agreeing=0 present={len(active_families)} mass=0.0 floor=None — no "
         f"type carries pooled mass, so there is no candidate type to agree "
         f"on; {policy.quorum_min_families} agreeing required"),
        active_families=list(active_families),
        agreeing_families=list(agreeing_families),
        agreeing=len(agreeing_families),
        present=len(active_families),
        agreeing_mass=round(agreeing_mass, 6),
        agreeing_mass_by_family={f: round(m, 6) for f, m in sorted(mass_by_family.items())},
        same_family_votes_not_added=not_added,
        candidate_type=candidate_type,
        quorum_min_families=policy.quorum_min_families,
        count_met=count_met,
        mass_met=mass_met,
        # Contract 1.3: the artifact cell this gate read, and what it read.
        bundle_key=(None if candidate_type is None else
                    f"{_type_path(calibrator, candidate_type)}.confidence_floor"),
        value_used=floor,
        **_quorum_numbers(quorum_met, candidate_type, count_met, mass_met,
                          len(agreeing_families), policy.quorum_min_families,
                          agreeing_mass, floor),
    )
    dropped = distribution[policy.k_truncation:]
    emit(
        "k_truncation",
        "applied" if dropped else "no_op",
        f"{len(dropped)} type(s) dropped from the carried universe; the full "
        f"distribution survives (keep_distribution)",
        k=policy.k_truncation,
        dropped=[t for t, _m in dropped],
    )

    if not distribution:
        result = _abstain(policy, STATE_UNKNOWN, _REASON_NO_EVIDENCE, None, build)
        emit("abstention", "applied", _REASON_NO_EVIDENCE, verdict=STATE_UNKNOWN)
    elif not quorum_met:
        _why = _REASON_QUORUM if not count_met else _REASON_MASS
        result = _abstain(policy, STATE_UNKNOWN, _why, None, build)
        emit("abstention", "applied", _why, verdict=STATE_UNKNOWN)
    else:
        # === THE RETIRED DEFINITIVE-CLAIM ROUTE ========
        #
        # A ``role: delimiter`` anchor MARKS a type; it does not vote on one.
        # The ratio test is the right instrument for weighing two opinions and
        # the wrong one for weighing an opinion against a mark, and on a real
        # filing the wrong instrument loses: on the AAPL 10-K at ``81b4231``
        # the brand-symbol anchor fired 26 times and was refused 51 more at
        # ``ratio = 1.214`` against threshold 1.25, because a short product
        # name carries enough model mass on the competing type to pull the
        # ratio under the line. Not a tuning problem — the same mark is
        # decisive on the probe (1.88) and outvoted on the filing, so no
        # threshold makes it read the same way twice.
        #
        # === THE BYPASS IS RETRACTED ===
        #
        # WHAT STOOD HERE: a marker carrying `definitive=True` — emitted by
        # `evidence_anchors` for an anchor entry declaring `role: delimiter` —
        # SETTLED the type without the dominance ratio. It was
        # careful about it: quorum still had to be met, suppression still
        # vetoed, two conflicting definitive types settled neither, and the
        # type had to carry pooled mass. None of that is the objection.
        #
        # THE OBJECTION IS THE ROUTE ITSELF. The rule: no privileged routes.
        # A trailing ® is a
        # HINT — a strong one, worth whatever weight the artifact gives the
        # `anchor` family — and a hint raises confidence rather than replacing
        # the test that weighs it. R1 retracted the same privilege at the
        # relationship seat one layer up; leaving it standing here would have
        # meant the mark was un-privileged in the seat and privileged in the
        # observation, which is not a position anyone chose.
        #
        # The mark's assert is now an ordinary anchor-family vote at
        # `evidence_weights.<T>.anchor`, adjudicated by the dominance test like
        # everything else, and `Calibrator.calibrate` REFUSES any marker that
        # still arrives carrying `definitive` — so a future producer cannot
        # reintroduce the route quietly.
        # The settling candidate is weighed against the pool from its
        # own position down — a type ranked above it whose quorum refused has
        # already been passed over and is not the runner-up it must beat.
        _from_candidate = tuple(
            (t, m) for t, m in distribution
            if t not in {p[0] for p in passed_over})
        if _siblings:
            # Within-family specificity: the candidate is weighed against the
            # types OUTSIDE its family only, and it leads its own list.
            _outside = tuple((t, m) for t, m in _from_candidate
                             if t != candidate_type and t not in _siblings)
            _from_candidate = ((candidate_type, dict(distribution).get(candidate_type, 0.0)),) \
                + tuple(sorted(_outside, key=lambda tm: -tm[1]))
            emit(
                "dominance_test", "no_op",
                f"{sorted(_siblings)} share family {_family} with {candidate_type} "
                f"and are not its runners-up: siblings do not contest dominance",
                test=policy.dominance_test, siblings=sorted(_siblings),
                family=_family, reason_code="within_family_siblings_excluded",
            )
        dominance = _dominance(policy.dominance_test, _from_candidate)
        uncontested = not math.isfinite(dominance)
        # Determinism: the comparison carries a
        # declared epsilon. Within it the test is a NEAR TIE and the verdict
        # is AMBIGUOUS by contract; a 6e-8 payload drift can no longer flip a
        # seat, because nothing within 1e-6 of the threshold is decided at all.
        near_tie = (not uncontested) and abs(dominance - policy.dominance_threshold) <= DOMINANCE_EPSILON
        decisive = uncontested or (dominance > policy.dominance_threshold and not near_tie)
        # === A REFUSED RUNNER-UP DOES NOT MAKE A CLEARED TYPE AMBIGUOUS
        #
        # Asked ONLY when the test against the whole pool is not decisive, so
        # every verdict it already typed reads byte-identically. The same
        # candidate is then weighed against the types that could settle — a
        # runner-up whose own quorum refuses (App Store's COMPANY, a prior
        # alone, no heavier than its floor) counts in the pool and cannot, on its
        # own, turn a type that cleared into an abstention. A runner-up that
        # CLEARS still contests exactly as before.
        _contenders = tuple((t, m) for t, m in _from_candidate
                            if t == candidate_type or t in cleared_types)
        refused_runner_up = False
        if not decisive and len(_contenders) < len(_from_candidate):
            _against_contenders = _dominance(policy.dominance_test, _contenders)
            _unc2 = not math.isfinite(_against_contenders)
            _near2 = (not _unc2) and abs(_against_contenders - policy.dominance_threshold) <= DOMINANCE_EPSILON
            if _unc2 or (_against_contenders > policy.dominance_threshold and not _near2):
                refused_runner_up = True
                emit(
                    "dominance_test", "refused",
                    f"{policy.dominance_test} = {dominance} against threshold "
                    f"{policy.dominance_threshold} over the whole pool — but "
                    f"the type(s) holding the margin "
                    f"{[t for t, _m in _from_candidate if t not in dict(_contenders)]} "
                    f"do not clear their own quorum, and a type whose quorum "
                    f"refuses never displaces one that cleared",
                    test=policy.dominance_test, value=dominance,
                    threshold=policy.dominance_threshold, epsilon=DOMINANCE_EPSILON,
                    reason_code="runner_up_quorum_refused",
                    **_refusal_score(dominance),
                    top=[t for t, _m in _from_candidate[:2]],
                )
                dominance, uncontested, near_tie, decisive = (
                    _against_contenders, _unc2, _near2, True)
        emit(
            "dominance_test",
            "applied" if decisive else "refused",
            (f"{policy.dominance_test} = uncontested (no runner-up) against "
             f"threshold {policy.dominance_threshold}" if uncontested else
             f"{policy.dominance_test} = {dominance} against threshold "
             f"{policy.dominance_threshold}"
             + (f" — within epsilon {DOMINANCE_EPSILON}: a near tie, AMBIGUOUS by contract" if near_tie else "")),
            test=policy.dominance_test,
            # the event carries no non-finite float either: null + reason
            value=None if uncontested else dominance,
            value_reason="uncontested" if uncontested else None,
            threshold=policy.dominance_threshold,
            epsilon=DOMINANCE_EPSILON,
            near_tie=near_tie,
            **({} if decisive or uncontested else _refusal_score(dominance)),
            top=[t for t, _m in (_contenders if refused_runner_up else _from_candidate)[:2]],
        )
        if decisive:
            winner = candidate_type
            locked = _entropy_locked(policy, counted, winner)
            emit(
                "protection_lock",
                "applied" if locked else "no_op",
                f"identity_confirmed_entropy_lock "
                f"{'engaged' if locked else 'not engaged'} on {winner}"
                if PROTECTION_ENTROPY_LOCK in policy.protection
                else "no protection rule declared at this step",
                rules=list(policy.protection),
                verdict=winner,
            )
            # R10 / P01-P02: every type the pool WEIGHED and did not select was
            # considered and refused.  See the divergence ledger K-9 for the
            # case this cannot cover -- a type with no evidence at all was never
            # a candidate here, and reporting it as refused would need the
            # eligible-family type set, which the observation contract does not
            # carry.
            _winning_mass = next((m for t, m in distribution if t == winner),
                                 distribution[0][1])
            _passed = {p[0] for p in passed_over}
            for losing, mass in distribution[: policy.k_truncation]:
                if losing == winner or losing in _passed:
                    continue
                emit(
                    "type_promotion", "refused",
                    f"{losing} weighed {mass:.6f} against {winner} "
                    f"{_winning_mass:.6f} and did not win the dominance test",
                    considered=losing, selected=winner, evidence="weighed",
                )
            result = build(STATE_TYPED, winner, _REASON_CONSENSUS,
                           dominance, locked)
        else:
            reason = (_REASON_NEAR_TIE if near_tie
                      else _REASON_TIE if abs(dominance - 1.0) <= DOMINANCE_EPSILON
                      else _REASON_MARGIN)
            result = _abstain(policy, STATE_AMBIGUOUS, reason, dominance, build)
            emit("abstention", "applied", reason, verdict=STATE_AMBIGUOUS)

    # K-9: every ELIGIBLE child the document offered no evidence for was still
    # considered.  Emitted for every outcome, not only for typed verdicts:
    # P02's candidate does not end up typed either, and "considered and refused"
    # is exactly as true there.
    weighed = {name for name, _mass in distribution}
    for child in (eligibility or OntologyEligibility.empty()).eligible_children(
        m.type_name for m in counted
    ):
        if child in weighed:
            continue
        emit(
            "type_promotion", "refused",
            f"{child} is an eligible child of this candidate's asserted family "
            f"and the document offers it no evidence",
            considered=child, selected=result.type_name, evidence="none",
        )

    # ``build`` snapshots ``events`` when it runs, so any event emitted after the
    # verdict was constructed (the abstention record) is re-attached here.  One
    # place, rather than every branch remembering to.
    result = replace(result, events=tuple(events))

    after = markers.fingerprint()
    if before != after:
        raise ObservationError(
            "an observation mutated its marker array.  keep_distribution is an "
            "INVARIANT (A10): the verdict selects, the array always survives."
        )
    return result


def _abstain(
    policy: ObservationPolicy,
    state: str,
    reason: str,
    dominance: Optional[float],
    build: "VerdictBuilder",
) -> Verdict:
    if state not in policy.abstention:
        raise ObservationError(
            f"the observation needs to abstain as {state} ({reason}), but this "
            f"step's policy declares abstention {list(policy.abstention)}.  "
            f"Typing anyway would convert an honest abstention into a verdict, "
            f"which is the failure the abstention envelope (T3) exists to catch."
        )
    return build(state, state, reason, dominance, False)


def _dominance(test: str, distribution: Sequence[Tuple[str, float]]) -> float:
    top = distribution[0][1]
    if test == "ratio":
        runner_up = distribution[1][1] if len(distribution) > 1 else 0.0
        if runner_up <= 0.0:
            # Uncontested: no runner-up to be dominated by.  Reported as
            # infinity rather than as a large finite number so the ledger cannot
            # be misread as a measured margin.
            return float("inf")
        return top / runner_up
    if test == "share":
        total = sum(mass for _, mass in distribution)
        if total <= 0.0:
            return 0.0
        return top / total
    raise ObservationError(f"unknown dominance test {test!r}")


def _entropy_locked(
    policy: ObservationPolicy,
    counted: Sequence[CalibratedMarker],
    winning_type: str,
) -> bool:
    if PROTECTION_ENTROPY_LOCK not in policy.protection:
        return False
    return any(
        m.family == _IDENTITY_FAMILY and m.type_name == winning_type for m in counted
    )
