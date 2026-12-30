"""the typing cluster (census 2026-10-13).

* TYP-4 — an identical-seat predicate whose type-eligible candidates all stand on ONE
  side of the anchor binds instead of refusing: symmetric on the two nearest the anchor,
  directed on reading order (r3: ``relationships.<REL>.reading_order_first_seat``).
* TYP-3 — ``relationships.<REL>.seat_prior_seeding_floor: {subject, object}``: the
  minimum seat-type mass a candidate must carry to take the seat and receive its prior.
* TYP-1 — the ``endpoint_untyped`` record reports the AGREEING mass the verdict decided on.
* TYP-2 — a spaCy parent row the label projection drops is named, with its children.

Model-free, on lorem-shaped fixtures; generic type classes only.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.capabilities.mechanisms import RETIRED_REASON_CODES
from tests._step import compiled_step
from kgspin_core.flow.spine_bindings import (
    DIRECTION_UNDETERMINED_ONE_SIDE,
    SEEDING_FLOOR_REFUSED,
    SEEDING_FLOOR_SEATED,
    _cast_under_seeding_floor,
    _deciding_mass,
    _dropped_label_rows,
    _dropped_text,
    _seat_endpoints,
)
from kgspin_core.flow.state import FlowState
from tests._native_bundle_double import native_bundle

POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
#: seat_prior at 0.5 — the declared prior weight; the cast is raw 1.0 (SEAT_PRIOR_RAW)
WEIGHTS = {"COMPANY": {"gliner": 1.0, "spacy": 1.0, "seat_prior": 0.5}}
FLOORS = {"COMPANY": 0.5}
SEATS_DIRECTED = {"subject_types": ["COMPANY"], "object_types": ["COMPANY"],
                  "symmetric": False, "protagonist_role": None}
SEATS_SYMMETRIC = dict(SEATS_DIRECTED, symmetric=True)


def _cand(name: str, pos: int, mass: float = 0.6) -> TypedObject:
    """A candidate at document offset ``pos`` carrying ``mass`` COMPANY (gliner)."""
    markers = MarkerArray()
    if mass > 0:
        markers.append(EvidenceMarker(source_id="gliner", family="gliner",
                                      type_name="COMPANY", raw_score=mass))
    obj = TypedObject(object_id=f"default:{name.lower()}", markers=markers,
                      attributes={"surface": name, "all_spans": [(pos, pos + len(name))]})
    obj.verdict = observe(markers, POLICY, Calibrator(WEIGHTS), type_confidence_floor=FLOORS)
    return obj


def _artifact(**rel_fields):
    rel = {"subject_types": ["COMPANY"], "object_types": ["COMPANY"],
           "anchors": ["merged"], "signal_strength": 0.3, **rel_fields}
    return native_bundle(
        ontology={"COMPANY": {"evidence_weights": {"seat_prior": 0.5}}},
        tiers={"ORG": ["COMPANY"]},
        relationships={"merged_with": rel})


def _seat(cands, anchor_at, seats=SEATS_DIRECTED, bundle=None):
    state = FlowState()
    step = compiled_step(0, CAPABILITIES["bind_relationships"], (), {})
    hit = SimpleNamespace(predicate="merged_with", sentence_index=0)
    scope = [(o.attributes["all_spans"][0][0], o) for o in cands]
    canonical = {o.object_id: o for o in cands}
    trace: dict = {}
    out = _seat_endpoints(state, step, hit, scope, anchor_at, seats, None, canonical,
                          [], None, [], trace=trace, bundle=bundle)
    events = state.signal_ledger()["mechanism_events"]
    return out, events, trace


def _names(pair):
    return tuple(o.attributes["surface"] if o is not None else None for o in pair)


def _first_is_subject():
    return _artifact(reading_order_first_seat="subject")


# --- TYP-4 ------------------------------------------------------------------

def test_directed_pair_on_one_side_binds_on_reading_order():
    """"Lorem and Ipsum merged": both before the anchor, and the first is declared the subject."""
    pair, events, trace = _seat([_cand("Lorem", 0), _cand("Ipsum", 10)], anchor_at=20, bundle=_first_is_subject())
    assert _names(pair) == ("Lorem", "Ipsum")
    ev = [e for e in events if e["mechanism"] == "endpoint_direction"]
    assert len(ev) == 1 and ev[0]["outcome"] == "no_op"
    inp = ev[0]["inputs"]
    assert inp["basis"] == "reading_order" and inp["determined"] is False
    assert inp["first_seat"] == "subject"
    assert inp["reason_code"] == DIRECTION_UNDETERMINED_ONE_SIDE
    assert (inp["subject"], inp["object"]) == ("default:lorem", "default:ipsum")
    assert trace["determined"] is False and "refusal" not in trace


def test_directed_pair_after_the_anchor_binds_too():
    pair, _e, _t = _seat([_cand("Lorem", 30), _cand("Ipsum", 40)], anchor_at=10, bundle=_first_is_subject())
    assert _names(pair) == ("Lorem", "Ipsum")


@pytest.mark.parametrize("declared, expected", [
    ("subject", ("Lorem", "Ipsum")),
    ("object", ("Ipsum", "Lorem")),
])
def test_the_first_name_in_reading_order_takes_the_declared_seat(declared, expected):
    bundle = _artifact(reading_order_first_seat=declared)
    pair, events, _t = _seat([_cand("Lorem", 0), _cand("Ipsum", 10)], anchor_at=20,
                             bundle=bundle)
    assert _names(pair) == expected
    ev = next(e for e in events if e["mechanism"] == "endpoint_direction")
    assert ev["inputs"]["first_seat"] == declared
    assert ev["inputs"]["bundle_key"] == "relationships.merged_with.reading_order_first_seat"
    assert ev["inputs"]["value_used"] == declared


@pytest.mark.parametrize("anchor_at", [20, 5])
def test_two_names_on_one_side_form_no_edge_where_no_first_seat_is_declared(anchor_at):
    """Nothing in the text and nothing in the bundle says which of the two is the subject."""
    cands = [_cand("Lorem", 6), _cand("Ipsum", 12)]
    pair, events, trace = _seat(cands, anchor_at=anchor_at, bundle=_artifact())
    assert _names(pair) == (None, None)
    [ev] = [e for e in events if e["mechanism"] == "endpoint_direction"]
    assert ev["outcome"] == "refused" and ev["inputs"]["reason_code"] == DIRECTION_UNDETERMINED_ONE_SIDE


def test_symmetric_binds_the_two_nearest_the_anchor_and_ignores_first_seat():
    bundle = _artifact(reading_order_first_seat="object", symmetric=True)
    cands = [_cand("Lorem", 0), _cand("Ipsum", 10), _cand("Dolor", 20)]
    pair, events, _t = _seat(cands, anchor_at=40, seats=SEATS_SYMMETRIC, bundle=bundle)
    assert _names(pair) == ("Ipsum", "Dolor"), "the two nearest the anchor, in reading order"
    ev = next(e for e in events if e["mechanism"] == "endpoint_direction")
    assert ev["inputs"]["selection"] == "nearest_to_anchor"
    assert ev["inputs"]["symmetric"] is True and "first_seat" not in ev["inputs"]


def test_n0_n1_n2_n3():
    # N = 0: no candidate carries the seat type's mass — the unchanged no-mass refusal
    pair, events, _t = _seat([_cand("Lorem", 0, mass=0.0)], anchor_at=20)
    assert pair == (None, None)
    assert any("carries any" in e["reason"] for e in events)
    # N = 1: one participant — the existing "second participant" refusal
    pair, events, _t = _seat([_cand("Lorem", 0)], anchor_at=20)
    assert pair == (None, None)
    assert any(e["outcome"] == "refused" and "second participant" in e["reason"] for e in events)
    # N = 1 by IDENTITY: two mentions of one name are one participant
    a, b = _cand("Lorem", 0), _cand("Lorem", 10)
    pair, events, _t = _seat([a, b], anchor_at=20)
    assert pair == (None, None)
    # N = 2 on one side: bound on the declared first seat
    pair, _e, _t = _seat([_cand("Lorem", 0), _cand("Ipsum", 10)], anchor_at=20, bundle=_first_is_subject())
    assert _names(pair) == ("Lorem", "Ipsum")
    # N = 3 on one side, directed: the FIRST two in reading order
    pair, _e, _t = _seat([_cand("Lorem", 0), _cand("Ipsum", 10), _cand("Dolor", 20)],
                         anchor_at=40, bundle=_first_is_subject())
    assert _names(pair) == ("Lorem", "Ipsum")


def test_the_retired_refusal_is_never_emitted_and_is_marked_retired():
    _p, events, _t = _seat([_cand("Lorem", 0), _cand("Ipsum", 10)], anchor_at=20)
    assert not any("both sides of its anchor" in e["reason"] for e in events)
    assert "identical_seats_one_side" in RETIRED_REASON_CODES


def test_ordering_is_independent_of_the_scope_order():
    """VP Eng m3: candidate order = (start, end, identity), whatever the collection order."""
    base = [_cand("Lorem", 0, 0.6), _cand("Ipsum", 10, 0.9), _cand("Dolor", 20, 0.7)]
    want = _names(_seat(base, anchor_at=40, bundle=_first_is_subject())[0])
    rng = random.Random(20261013)
    for _ in range(10):
        shuffled = base[:]
        rng.shuffle(shuffled)
        assert _names(_seat(shuffled, anchor_at=40, bundle=_first_is_subject())[0]) == want == ("Lorem", "Ipsum")


def test_both_sides_case_is_unchanged():
    """Where the pre-TYP-4 binder bound, it still binds the same pair, the same way."""
    pair, events, _t = _seat([_cand("Lorem", 0), _cand("Ipsum", 30)], anchor_at=20)
    assert _names(pair) == ("Lorem", "Ipsum")
    ev = next(e for e in events if e["mechanism"] == "endpoint_direction")
    assert "determined" not in ev["inputs"] and "reason_code" not in ev["inputs"]


# --- TYP-3 ------------------------------------------------------------------

def _floor(**seats):
    return _artifact(seat_prior_seeding_floor=seats)


def test_floor_absent_is_todays_guard():
    """A zero-mass candidate cannot take the seat; no new event, no read."""
    cands = [_cand("Lorem", 0), _cand("Ipsum", 30, mass=0.0)]
    pair, events, _t = _seat(cands, anchor_at=20, bundle=_artifact())
    assert pair == (None, None)
    # only Lorem carries COMPANY mass: one participant, today's refusal
    assert any("second participant" in e["reason"] for e in events)
    assert not any("seat_prior_seeding_floor" in str(e["inputs"].get("bundle_key")) for e in events)


def test_floor_zero_seats_every_candidate_in_scope():
    cands = [_cand("Lorem", 0), _cand("Ipsum", 30, mass=0.0)]
    pair, _e, _t = _seat(cands, anchor_at=20, bundle=_floor(subject=0.0, object=0.0))
    assert _names(pair) == ("Lorem", "Ipsum")


@pytest.mark.parametrize("mass, seated", [(0.3, False), (0.4, True), (0.5, True)])
def test_floor_is_a_minimum_inclusive(mass, seated):
    """0.4: below refuses (named, keyed), AT the floor seats (>=), above seats."""
    cands = [_cand("Lorem", 0), _cand("Ipsum", 30, mass=mass)]
    pair, events, _t = _seat(cands, anchor_at=20, bundle=_floor(object=0.4))
    if seated:
        assert _names(pair) == ("Lorem", "Ipsum")
    else:
        assert pair == (None, None)
        ref = next(e for e in events if e["inputs"].get("reason_code") == SEEDING_FLOOR_REFUSED)
        assert ref["inputs"]["bundle_key"] == "relationships.merged_with.seat_prior_seeding_floor.object"
        assert ref["inputs"]["value_used"] == 0.4 and ref["inputs"]["seat"] == "object"


def _voted(name: str, pos: int, votes) -> TypedObject:
    """A candidate carrying ``votes`` = [(source_id, family, raw, mass_only), ...] COMPANY."""
    markers = MarkerArray()
    for source_id, family, raw, mass_only in votes:
        derivation = (Derivation(family, detail={"counts_toward_quorum": False})
                      if mass_only else None)
        markers.append(EvidenceMarker(source_id=source_id, family=family, type_name="COMPANY",
                                      raw_score=raw, **({"derivation": derivation}
                                                        if derivation else {})))
    obj = TypedObject(object_id=f"default:{name.lower()}", markers=markers,
                      attributes={"surface": name, "all_spans": [(pos, pos + len(name))]})
    obj.verdict = observe(markers, POLICY, Calibrator(WEIGHTS), type_confidence_floor=FLOORS)
    return obj


@pytest.mark.parametrize("votes, seated", [
    # a mass-only vote is not agreement: pooled 0.3 + 0.5 = 0.8 clears 0.4, agreeing 0.3 does not
    ([("gliner", "gliner", 0.3, False), ("prior", "seat_prior", 1.0, True)], False),
    # two families agreeing: 0.3 + 0.2 = 0.5 agreeing, at or above the floor
    ([("gliner", "gliner", 0.3, False), ("spacy", "spacy", 0.2, False)], True),
])
def test_the_floor_compares_the_agreeing_mass_not_the_pooled_mass(votes, seated):
    """Decision of 2026-10-13 (FLOORSCALE): the floor's scale is the agreeing mass for the
    seat type — each family's strongest vote, mass-only votes excluded — never the pooled
    mass, which sums every vote."""
    obj = _voted("Ipsum", 30, votes)
    assert obj.verdict.mass_for("COMPANY") >= 0.5 > 0.4, "pooled mass clears the floor in every row"
    pair, events, _t = _seat([_cand("Lorem", 0), obj], anchor_at=20, bundle=_floor(object=0.4))
    if seated:
        assert _names(pair) == ("Lorem", "Ipsum")
    else:
        assert pair == (None, None)
        ref = next(e for e in events if e["inputs"].get("reason_code") == SEEDING_FLOOR_REFUSED)
        assert ref["inputs"]["value_used"] == 0.4


def test_the_seated_event_reports_the_agreeing_mass():
    bundle = _floor(object=0.4)
    subj = _cand("Lorem", 0)
    obj = _voted("Ipsum", 30, [("gliner", "gliner", 0.3, False), ("spacy", "spacy", 0.2, False)])
    state = FlowState()
    step = compiled_step(0, CAPABILITIES["bind_relationships"], (), {})
    hit = SimpleNamespace(predicate="merged_with", sentence_index=0)
    canonical = {o.object_id: o for o in (subj, obj)}
    _cast_under_seeding_floor(state, step, bundle, hit, SEATS_DIRECTED, subj, obj, canonical, [])
    ev = next(e for e in state.signal_ledger()["mechanism_events"]
              if e["inputs"].get("reason_code") == SEEDING_FLOOR_SEATED)
    assert ev["inputs"]["seat_agreeing_mass"] == 0.5
    assert ev["inputs"]["seat_mass_basis"] == "pooled"


def test_a_missing_seat_key_is_todays_guard_for_that_seat():
    cands = [_cand("Lorem", 0, mass=0.0), _cand("Ipsum", 30)]
    pair, events, _t = _seat(cands, anchor_at=20, bundle=_floor(object=0.0))
    # the object seat's 0.0 floor admits Lorem, but reading order puts Lorem in the
    # SUBJECT seat, which declares no floor and keeps today's guard: refused, named
    assert pair == (None, None)
    assert any("declares no seeding floor" in e["reason"] for e in events)


def test_the_cast_under_a_declared_floor_never_settles_alone():
    """the COVID-19 shape: a zero-mass candidate seated at floor 0.0 receives the
    seat prior (0.5) — one vote, not strictly above the type's 0.5 floor: UNKNOWN."""
    bundle = _floor(object=0.0)
    subj, obj = _cand("Lorem", 0), _cand("Covid", 30, mass=0.0)
    state = FlowState()
    # the cast is the pre-collapse step's (the binder only seats)
    step = compiled_step(0, CAPABILITIES["discover_relationship_candidates"], (), {})
    hit = SimpleNamespace(predicate="merged_with", sentence_index=0)
    markers: list = []
    _cast_under_seeding_floor(state, step, bundle, hit, SEATS_DIRECTED, subj, obj,
                              {o.object_id: o for o in (subj, obj)}, markers)
    assert [m.family for m in obj.markers.live()] == ["seat_prior"], "cast at 0.0"
    assert not [m for m in subj.markers.live() if m.family == "seat_prior"], (
        "the subject seat declares no floor and casts nothing")
    verdict = observe(obj.markers, POLICY, Calibrator(WEIGHTS), type_confidence_floor=FLOORS)
    assert verdict.state == "UNKNOWN", "a prior counts and never wins alone"
    seated = [e for e in state.signal_ledger()["mechanism_events"]
              if e["inputs"].get("reason_code") == SEEDING_FLOOR_SEATED]
    assert seated and seated[0]["inputs"]["bundle_key"].endswith("seat_prior_seeding_floor.object")


def test_the_cast_is_nothing_when_no_floor_is_declared():
    subj, obj = _cand("Lorem", 0), _cand("Ipsum", 30)
    state = FlowState()
    step = compiled_step(0, CAPABILITIES["bind_relationships"], (), {})
    _cast_under_seeding_floor(state, step, _artifact(), SimpleNamespace(
        predicate="merged_with", sentence_index=0), SEATS_DIRECTED, subj, obj, {}, [])
    assert state.signal_ledger()["mechanism_events"] == []
    assert not [m for o in (subj, obj) for m in o.markers.live() if m.family == "seat_prior"]


@pytest.mark.parametrize("raw", [0.4, {"subject": -0.1}, {"subject": True}, {"seat": 0.1}])
def test_a_malformed_floor_is_refused(raw):
    with pytest.raises(Exception):
        _ = _artifact(seat_prior_seeding_floor=raw).relationships.get(
            "merged_with").seat_prior_seeding_floor


def test_a_malformed_first_seat_is_refused():
    with pytest.raises(Exception):
        _ = _artifact(reading_order_first_seat="left").relationships.get(
            "merged_with").reading_order_first_seat


# --- TYP-1 ------------------------------------------------------------------

def test_the_refusal_reports_the_agreeing_mass_not_the_pooled_mass():
    """`default:these`: gliner 0.366 agreeing, plus two seat-prior votes of ONE family
    (the family weighs its strongest vote once). Pooled mass 1.366 is above
    the floor; the agreeing mass the verdict settled on is 0.866 ... and with the
    second prior mass-only it is 0.366. The record reports what decided."""
    from kgspin_core.flow._seat_verdict import seat_verdict

    markers = MarkerArray()
    markers.append(EvidenceMarker(source_id="gliner", family="gliner",
                                  type_name="COMPANY", raw_score=0.366))
    markers.append(EvidenceMarker(
        source_id="seat_prior:merged_with:object", family="seat_prior",
        type_name="COMPANY", raw_score=1.0,
        derivation=Derivation("seat_prior", detail={
            "predicate": "merged_with", "seat": "object", "counts_toward_quorum": False})))
    obj = TypedObject(object_id="default:these", markers=markers,
                      attributes={"surface": "these"})
    sv = seat_verdict(obj, "merged_with", "object", policy=POLICY,
                      calibrator=Calibrator(WEIGHTS), eligibility=None, floors=FLOORS)
    assert sv.verdict.state == "UNKNOWN"
    got = _deciding_mass([sv])
    assert got["type"] == "COMPANY"
    assert got["agreeing_mass"] == 0.366, got
    assert got["pooled_mass"] > FLOORS["COMPANY"] >= got["agreeing_mass"], (
        "the pooled number cites a floor it cleared; the agreeing one is why it refused")
    assert got["by_family"] == {"gliner": 0.366}


def test_deciding_mass_is_none_without_a_quorum_event():
    assert _deciding_mass([]) is None


# --- TYP-2 ------------------------------------------------------------------

def test_a_dropped_spacy_parent_is_named_with_its_children():
    from kgspin_core.execution.spacy_label_aliases import build_spacy_label_plan

    prior = {"spacy": {"subtype_prior": {"value": 1.0, "lineage": "bootstrap"}}}
    bundle = native_bundle(ontology={"COMPANY": {"evidence_weights": prior}, "OFFERING": {}, "METHOD": {}},
                           tiers={"ORG": ["COMPANY"], "PRODUCT": ["OFFERING", "METHOD"]})
    label_map = build_spacy_label_plan(bundle).label_map()
    dropped = _dropped_label_rows(bundle, label_map)
    assert dropped == {"PRODUCT": ["OFFERING", "METHOD"]}
    text = _dropped_text(dropped)
    assert "parent PRODUCT (children OFFERING, METHOD)" in text


def test_a_row_with_a_declared_subtype_prior_is_not_dropped():
    from kgspin_core.execution.spacy_label_aliases import build_spacy_label_plan

    prior = {"spacy": {"subtype_prior": {"value": 0.6, "lineage": "bootstrap"}}}
    bundle = native_bundle(ontology={"COMPANY": {}, "OFFERING": {"evidence_weights": prior},
                                     "METHOD": {}},
                           tiers={"PRODUCT": ["OFFERING", "METHOD"]})
    assert _dropped_label_rows(bundle, build_spacy_label_plan(bundle).label_map()) == {}


def test_a_label_whose_types_declare_no_prior_casts_no_vote():
    """One type under the parent, or a type of the parent's own name, is no declaration of what the label is
    evidence for."""
    from kgspin_core.execution.spacy_label_aliases import build_spacy_label_plan

    bundle = native_bundle(ontology={"COMPANY": {}, "PERSON": {}, "LEADER": {}},
                           tiers={"ORG": ["COMPANY"], "PERSON": ["PERSON", "LEADER"]})
    label_map = build_spacy_label_plan(bundle).label_map()
    assert not label_map.get("ORG") and not label_map.get("PERSON")
    assert _dropped_label_rows(bundle, label_map) == {"ORG": ["COMPANY"], "PERSON": ["PERSON", "LEADER"]}


def test_a_bundle_with_no_parent_row_drops_nothing():
    assert _dropped_label_rows(native_bundle(ontology={"COMPANY": {}}), {}) == {}
