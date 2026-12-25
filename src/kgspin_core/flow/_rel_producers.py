"""Relationship evidence collapse (schema 6.3.35).

WHAT. Relationships adopt the entity collapse model. Every producer that formed an edge is recorded ON THE EDGE with
the confidence it formed it with; a producer's MASS is the artifact's weight for it times that confidence; the
masses of every producer that formed the edge SUM; the edge is admitted when the sum is ABOVE the one floor
``relationships.<p>.confidence_floor.mass``. The admitted edge carries the record (``producers``), so tuning can
read which producers formed it and with what confidence when it measures the weights.

THE PRODUCERS (``evidence_weights`` keys): ``agentic_proposal`` (an LLM's assertion), ``anchor``, ``bind``,
``construction`` (a possessive, a name written as another's modifier, a compound), ``cue_claim``, ``embedded_master``,
``model_proposal`` (the relation model). ``bind`` (an anchor whose seats a declared ``bind`` resolved) and
``embedded_master`` (an embedded-master claim) carry the rel-evidence source ``anchor`` for the per-source floors, but
under the collapse each is weighed as itself: labelled ``anchor``, the swept ``bind`` / ``embedded_master`` weight
would never be read.

ONE PRODUCER, ONE VOTE. A producer that formed the same edge twice (two anchor occurrences) contributes its
STRONGEST confidence once, as an entity family contributes its strongest single vote; support still
counts every occurrence.

EXACT ARITHMETIC (c36 (2)). Every lorem anchor sits exactly on the 0.3 floor, so the sum must not drift: it is
taken in the fixed order of :data:`PRODUCERS`, with no epsilon. The comparison is :func:`admitted`, strictly greater
(evidence units: one sign at every floor); before, c36 (2) admitted at the floor (``>=``).

AN UNDECLARED STRENGTH. An anchor-type producer (anchor, bind, construction, embedded_master) on a predicate that
declares no ``signal_strength`` counts confidence 1.0; so does any reading that states no confidence at all (the row
of an officer table, an LLM's assertion). The edge says so (``confidence`` null, ``confidence_basis: undeclared``) and
never carries the 1.0 as if someone had measured it.

NEVER BELOW 0. A term that speaks against an edge lowers what it is worth to 0 at most, and an edge a term took to 0
adds nothing, whatever the floor (:func:`worth`).

THE HEADLINE (:func:`headline`). An edge judged on the summed mass carries, beside all its ``formations``, the whole
record of the one that is worth most: its producer, its confidence as carried, what it read and where.

THE SENTENCE DISTANCE. An edge formed across sentences (a declared ``seat_choice.sentence_window`` above 0) carries
``sentences_apart`` (max - min of the sentence indexes of its seats and its anchor or cue). The CLOSEST formation
counts: a formation inside one sentence (every producer that takes no window) sets it to 0, and an edge that never
carried it was formed inside one sentence. Under the collapse the distance enters as one negative contributor after
the producers (``sentence_distance``, weight ``w``, raw ``-d``, part ``-w*d``), so the sum still faces one floor; the
mass written is never below 0.

Absent (no ``evidence_weights`` / no mass floor on the predicate) = today's behaviour: the per-source floor of the
first producer. Core holds no number: every weight and floor is the artifact's.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Tuple

from kgspin_core.flow import _formations as _FM

#: The producer ids, in the FIXED order the mass is summed in (c36 (2)).
PRODUCER_AGENTIC_PROPOSAL = "agentic_proposal"
PRODUCER_ANCHOR = "anchor"
PRODUCER_BIND = "bind"
PRODUCER_CONSTRUCTION = "construction"
PRODUCER_CUE_CLAIM = "cue_claim"
PRODUCER_EMBEDDED_MASTER = "embedded_master"
PRODUCER_MODEL_PROPOSAL = "model_proposal"
PRODUCERS: Tuple[str, ...] = (PRODUCER_AGENTIC_PROPOSAL, PRODUCER_ANCHOR, PRODUCER_BIND, PRODUCER_CONSTRUCTION,
                              PRODUCER_CUE_CLAIM, PRODUCER_EMBEDDED_MASTER, PRODUCER_MODEL_PROPOSAL)
#: Producers whose confidence is a declared ``signal_strength`` (c36 (1): 1.0 when none is declared).
STRENGTH_PRODUCERS = frozenset({PRODUCER_ANCHOR, PRODUCER_BIND, PRODUCER_CONSTRUCTION, PRODUCER_EMBEDDED_MASTER})

#: The edge key the record rides on, written to the output with the admitted edge.
PRODUCERS_KEY = "producers"
#: Set at the producer when the edge is not what its ``evidence_source`` alone says (bind / embedded_master).
PRODUCER_KEY = "producer"
#: What an edge's ``confidence`` is (:data:`~kgspin_core.flow._formations.BASES`): written by a producer that has no
#: confidence to state (``undeclared``, beside ``confidence: None``) and by the headline.
BASIS_KEY = "confidence_basis"
#: What a floor per source compares for an edge that states no confidence, by its source: an officer-table row stands on
#: a floor of 0 only; an LLM's assertion passed the vocabulary filter and stands on any.
UNDECLARED_ON_A_SOURCE_FLOOR = {PRODUCER_ANCHOR: 0.0, PRODUCER_AGENTIC_PROPOSAL: 1.0}

#: The collapse's verdict on one edge: ``{mass, floor, admitted, contributors: [{producer, confidence, weight,
#: mass, confidence_basis}]}``, in :data:`PRODUCERS` order.
COLLAPSE_KEY = "evidence_collapse"

MECHANISM = "rel_evidence_collapse"

#: The sentences an edge's seats and its anchor or cue lie apart, stamped only where it is above 0 (closest
#: formation); and the sentence indexes of that formation (``{subject, object, anchor}``).
SENTENCES_APART_KEY = "sentences_apart"
SENTENCE_INDEXES_KEY = "sentence_indexes"
#: The pair signal that prices the distance (``seat_choice.weights.sentence_distance``).
DISTANCE_SIGNAL = "sentence_distance"


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def lowered(value: float, by: float) -> float:
    """``value`` less what speaks against it, never below 0."""
    return round(max(0.0, value - by), 6)


def worth(confidence: float, weight: float, terms: Mapping[str, float]) -> Tuple[float, bool]:
    """``(worth, cut)``: ``weight * confidence`` less every term, never below 0; ``cut`` when a term took it to 0, and
    then it adds nothing, whatever the floor."""
    against = sum(terms.values())
    value = lowered(weight * confidence, against)
    return value, against > 0 and value <= 0


def weighed_as(producer: str, confidence: Optional[float], strength_declared: bool) -> Tuple[float, str]:
    """``(the confidence a producer's reading is weighed at on a summed floor, its basis)``."""
    if confidence is None or (producer in STRENGTH_PRODUCERS and not strength_declared):
        return 1.0, "no_signal_strength_declared"
    return confidence, "carried"


def undeclared(rel: Mapping[str, Any]) -> bool:
    """Does the producer that put ``rel`` on the wire state no confidence?"""
    return rel.get(BASIS_KEY) == _FM.UNDECLARED


def on_a_source_floor(rel: Mapping[str, Any]) -> Optional[float]:
    """The confidence a floor per source compares ``rel`` at; None where the edge carries none at all."""
    if undeclared(rel):
        return UNDECLARED_ON_A_SOURCE_FLOOR[str(rel["evidence_source"])]
    return _float(rel.get("confidence"))


def carry_stronger(rel: MutableMapping[str, Any], confidence: Any) -> None:
    """``rel`` carries the stronger of its own confidence and ``confidence``. An undeclared one is no number, so any
    number is stronger; the producer record keeps who stated none."""
    value, have = _float(confidence), _float(rel.get("confidence"))
    if value is None or (have is not None and have >= value):
        return
    if undeclared(rel):
        _record(rel)
        rel.pop(BASIS_KEY)
    rel["confidence"] = value


def initial_producer(rel: Mapping[str, Any]) -> Optional[str]:
    """The producer that formed ``rel`` when it was first put on the wire: its explicit ``producer`` stamp, else
    its rel-evidence source."""
    stamped = rel.get(PRODUCER_KEY)
    if stamped in PRODUCERS:
        return str(stamped)
    source = rel.get("evidence_source")
    return str(source) if source in PRODUCERS else None


def same_kind(one: Optional[str], other: Optional[str]) -> bool:
    """Do two producers read the same kind of evidence (:data:`~.relationship_sources.KIND_OF_SOURCE`)?"""
    from kgspin_core.capabilities.relationship_sources import KIND_OF_SOURCE
    return KIND_OF_SOURCE.get(one, one) == KIND_OF_SOURCE.get(other, other)


def _record(rel: MutableMapping[str, Any]) -> Dict[str, Optional[float]]:
    rec = rel.get(PRODUCERS_KEY)
    if isinstance(rec, dict):
        return rec
    rec = {}
    first = initial_producer(rel)
    if first is not None:
        rec[first] = _float(rel.get("confidence"))
    rel[PRODUCERS_KEY] = rec
    return rec


def ensure(rel: MutableMapping[str, Any]) -> Dict[str, Optional[float]]:
    """The edge's producer record, seeded from the producer that put it on the wire."""
    return _record(rel)


def nearest(existing: MutableMapping[str, Any], sentences_apart: Optional[int],
            indexes: Optional[Mapping[str, Any]] = None) -> None:
    """Another formation of ``existing`` ``sentences_apart`` sentences apart (None: a producer with no sentence,
    which says nothing about distance). The closest formation counts; an edge with no stamp was formed inside one
    sentence and stays so."""
    if sentences_apart is None:
        return
    have = existing.get(SENTENCES_APART_KEY)
    if have is None or int(sentences_apart) >= int(have):
        return
    if int(sentences_apart) <= 0:
        # formed inside one sentence too: the edge is a one-sentence edge again, with no stamp
        existing.pop(SENTENCES_APART_KEY, None)
        existing.pop(SENTENCE_INDEXES_KEY, None)
        return
    existing[SENTENCES_APART_KEY] = int(sentences_apart)
    if indexes is not None:
        existing[SENTENCE_INDEXES_KEY] = dict(indexes)


def corroborate(existing: MutableMapping[str, Any], producer: Optional[str], confidence: Any,
                sentences_apart: Optional[int] = 0, indexes: Optional[Mapping[str, Any]] = None) -> None:
    """A second producer met ``existing`` (one edge per fact): record it beside the first. The same producer
    again keeps its strongest confidence (one producer, one vote). ``sentences_apart``: how far apart this
    formation's sentences lie (0, the default: inside one sentence; None: a producer with no sentence)."""
    nearest(existing, sentences_apart, indexes)
    rec = _record(existing)
    if producer not in PRODUCERS:
        return
    value = _float(confidence)
    have = rec.get(producer)
    if producer not in rec:
        rec[producer] = value
    elif have is None or value is None:
        rec[producer] = None          # an undeclared confidence reads 1.0, the strongest there is
    elif value > have:
        rec[producer] = value


def merge(kept: MutableMapping[str, Any], other: Mapping[str, Any]) -> None:
    """Two edges folded into one (the undirected canonical write): every producer and every formation of ``other``
    joins ``kept``."""
    nearest(kept, int(other.get(SENTENCES_APART_KEY) or 0), other.get(SENTENCE_INDEXES_KEY))
    other_rec = other.get(PRODUCERS_KEY)
    if not isinstance(other_rec, dict):
        first = initial_producer(other)
        other_rec = {first: _float(other.get("confidence"))} if first else {}
    for producer, value in other_rec.items():
        corroborate(kept, producer, value)
    _FM.join(kept, other)


def collapse(rel: MutableMapping[str, Any], weights: Mapping[str, float], *,
             strength_declared: bool, distance_weight: Optional[float] = None) -> Tuple[float, List[Dict[str, Any]]]:
    """``(mass, contributors)`` of one edge: each recorded producer's weight x confidence, summed in
    :data:`PRODUCERS` order. ``contributors`` is the per-producer record written to the ledger and the output.
    ``distance_weight``: the declared ``sentence_distance`` weight; where it is given and the edge carries
    ``sentences_apart`` above 0, one negative contributor follows the producers (``-w*d``)."""
    rec = _record(rel)
    mass = 0.0
    contributors: List[Dict[str, Any]] = []
    for producer in PRODUCERS:
        if producer not in rec:
            continue
        confidence, basis = weighed_as(producer, rec[producer], strength_declared)
        weight = float(weights.get(producer, 0.0))
        part = weight * confidence
        mass += part
        contributors.append({"producer": producer, "confidence": confidence, "weight": weight, "mass": part,
                             "confidence_basis": basis})
    d = int(rel.get(SENTENCES_APART_KEY) or 0)
    if distance_weight is not None and d > 0:
        w = float(distance_weight)
        part = -w * d
        mass = lowered(mass, w * d)
        contributors.append({"signal": DISTANCE_SIGNAL, "weight": w, "raw": -float(d), "part": round(part, 6),
                             "mass": round(part, 6)})
    return mass, contributors


def headline(rel: Mapping[str, Any], weights: Mapping[str, float], *, strength_declared: bool,
             distance_weight: Optional[float] = None) -> Optional[int]:
    """Which formation of an edge judged on the summed mass is worth most: the producer's weight x the confidence it is
    weighed at, less the sentence distance. On a tie the earlier producer in :data:`PRODUCERS`, then the earlier
    reading. None for an edge with no records."""
    def rank(at: int) -> Tuple[float, int, int]:
        f = formations[at]
        producer = str(f["producer"])
        value, _cut = worth(weighed_as(producer, f["confidence"], strength_declared)[0], weights.get(producer, 0.0),
                            {DISTANCE_SIGNAL: (distance_weight or 0.0) * _FM.sentences_apart(f)})
        return value, -PRODUCERS.index(producer), -at
    formations = rel.get(_FM.FORMATIONS_KEY) or ()
    return max(range(len(formations)), key=rank, default=None)


def with_headline(rel: Mapping[str, Any], at: Optional[int]) -> Dict[str, Any]:
    """The edge carrying the whole record of its formation ``at`` (a copy; the edge as it is where None). Its
    ``evidence`` stays the first reading's quote; the headline's own place is its ``support_span``."""
    if at is None:
        return dict(rel)
    head = rel[_FM.FORMATIONS_KEY][at]
    return {**rel, **head, "evidence_source": source_for(str(head["producer"]))}


def source_for(producer: str) -> str:
    """The rel-evidence source of a producer's edge: its own id where it is one, else ``anchor`` (a bind and an
    embedded master's claim are read off a declared anchor)."""
    from kgspin_core.capabilities.relationship_sources import is_source
    return producer if is_source(producer) else PRODUCER_ANCHOR


def admitted(mass: float, floor: float) -> bool:
    """The admission comparison.: the summed producer mass is the edge's EVIDENCE, its floor
    is declared in the same summed unit, and the comparison is the ONE rule every confidence floor uses
    (``algebra.observation.evidence_clears``: strictly greater). Before, c36 (2): at or above the floor."""
    from kgspin_core.algebra.observation import evidence_clears
    return evidence_clears(mass, floor)
