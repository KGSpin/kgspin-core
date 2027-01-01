"""`protagonist_role` seats the main entity where a sentence leaves a seat empty, by one rule on both flows.

* ``either`` fills the one empty seat, whichever it is; where both seats or neither are empty it adds nothing.
* The fan-out binder fills an empty seat as discovery's trigger does, also where the two seats take different types.
* A name settled in one type of a family takes no seat of another type of that family.

Every name is invented."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.state import FlowState
from tests._step import compiled_step
from tests.flow.test_fan_out_reads_seats_as_discovery import _artifact, run

MAIN = "Tarnwick Corporation"
TARNWICK, DUNMORE, CALLOWAY = (f"default:{n} corporation" for n in ("tarnwick", "dunmore", "calloway"))


def edges(flow, sentence, role, predicate="acquired"):
    art = _artifact()
    art["relationships"][predicate]["protagonist_role"] = role
    art["relationship_defaults"]["seat_choice"]["weights"]["filer_unwritten"] = {"value": 0.5}
    state = run(flow, f"{MAIN} published its ledger.\n\n{sentence}\n\n", main=MAIN, artifact=art)
    rels = state.get("admitted_relationship") if state.has("admitted_relationship") else []
    return {(r["subject"], r["object"]) for r in rels if r["predicate"] == predicate}


@pytest.mark.parametrize("declared, empty, seat", [
    ("subject", ("subject",), "subject"), ("subject", ("object",), None), ("subject", ("subject", "object"), "subject"),
    ("object", ("object",), "object"), ("either", ("subject",), "subject"), ("either", ("object",), "object"),
    ("either", ("subject", "object"), None), ("either", (), None), (None, ("subject",), None), ("none", ("object",), None)])
def test_the_seat_the_role_gives_the_main_entity(declared, empty, seat):
    assert sb._protagonist_seat(declared, empty) == seat


@pytest.mark.parametrize("flow", ["d", "f"])
@pytest.mark.parametrize("role, sentence, made", [
    ("subject", "Last week, acquired Dunmore Corporation.", {(TARNWICK, DUNMORE)}),
    ("either", "Last week, acquired Dunmore Corporation.", {(TARNWICK, DUNMORE)}),
    ("none", "Last week, acquired Dunmore Corporation.", set()),
    ("object", "Last week, Dunmore Corporation acquired.", {(DUNMORE, TARNWICK)}),
    ("either", "Last week, Dunmore Corporation acquired.", {(DUNMORE, TARNWICK)}),
    ("subject", "Last week, Dunmore Corporation acquired.", set()),
    ("either", "Last week, Calloway Corporation acquired Dunmore Corporation.", {(CALLOWAY, DUNMORE)}),
    ("either", "Last week, Dunmore Corporation was acquired.", set()),
    ("subject", "Last week, acquired Dunmore Corporation and Calloway Corporation.",
     {(TARNWICK, DUNMORE), (TARNWICK, CALLOWAY)}),
    ("either", "Last week, nobody acquired anything.", set())])
def test_seats_of_one_type(flow, role, sentence, made):
    assert edges(flow, sentence, role) == made


@pytest.mark.parametrize("flow", ["d", "f"])
@pytest.mark.parametrize("role", ["subject", "either", "none"])
def test_seats_of_different_types(flow, role):
    made = edges(flow, "Last week, licensed Quellor™.", role, predicate="licenses")
    assert made == (set() if role == "none" else {(TARNWICK, "default:quellor")})


@pytest.mark.parametrize("role", ["subject", "either", "none"])
def test_the_list_a_cue_heads(role):
    made = edges("d", "Last week, took over Dunmore Corporation, Calloway Corporation and Sorvel Corporation.", role)
    assert made == (set() if role == "none" else {
        (TARNWICK, DUNMORE), (TARNWICK, CALLOWAY), (TARNWICK, "default:sorvel corporation")})


@pytest.mark.parametrize("role, before, after, claims", [
    ("subject", (), ("other",), True), ("subject", ("other",), (), False), ("object", ("other",), (), True),
    ("either", (), ("other",), True), ("either", ("other",), (), True), ("either", ("other",), ("third",), False),
    ("either", (), (), False), ("either", ("other",), ("main",), True), ("subject", ("other",), ("main",), False)])
def test_a_clause_is_claimed_where_the_main_entity_takes_a_seat(role, before, after, claims):
    thing = {n: NS(object_id=n, attributes={}) for n in ("main", "other", "third")}
    seats = {"subject_types": ["COMPANY"], "object_types": ["COMPANY"]}
    found = sb._clause_claimed_by_other(
        hit=NS(predicate="acquired"), seats=seats, sent={"start": 0}, clause=(0, 50), protagonist=thing["main"],
        sent_hits=[NS(predicate="divested", anchor_start=20, anchor_end=28)],
        occurrences=lambda *_a: ([(5, thing[n]) for n in before], [(30, thing[n]) for n in after]),
        rel_seats=lambda _p: {**seats, "protagonist_role": role})
    assert found == ("divested" if claims else None)


FAMILIES = OntologyEligibility({"PERSON": ("PERSON", "CORPORATE_LEADER"), "NORP": ("ALPHA", "BETA")})


@pytest.mark.parametrize("settled, seat, reached", [
    ("PERSON", "CORPORATE_LEADER", True), ("CORPORATE_LEADER", "PERSON", True), ("NORP", "ALPHA", True),
    ("BETA", "ALPHA", False), ("ALPHA", "BETA", False), ("PERSON", "ALPHA", False), ("UNDECLARED", "ALPHA", True)])
def test_a_type_reaches_a_seat_through_the_head_of_its_family_only(settled, seat, reached):
    assert sb._promotable(FAMILIES, settled, [seat]) is reached


def test_a_name_settled_beside_the_seats_type_does_not_take_the_seat():
    def name(surface, at, *votes):
        markers = MarkerArray()
        for family, type_name in votes:
            markers.append(EvidenceMarker(source_id=family, family=family, type_name=type_name, raw_score=0.9))
        obj = TypedObject(object_id=f"default:{surface.lower()}", markers=markers, attributes={
            "surface": surface, "span": (at, at + len(surface)), "all_spans": [(at, at + len(surface))]})
        obj.verdict = observe(markers, ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1),
                              Calibrator({t: {"gliner": 1.0, "anchor": 1.0, "keyword": 0.4} for t in ("ALPHA", "BETA")}),
                              type_confidence_floor={"ALPHA": 0.5, "BETA": 0.5})
        return obj
    both = [name("Dunmore League", 20, ("gliner", "BETA"), ("anchor", "BETA"), ("keyword", "ALPHA")),
            name("Calloway League", 40, ("gliner", "BETA"), ("anchor", "BETA"))]
    assert all(o.verdict.type_name == "BETA" for o in both)
    pair = sb._seat_endpoints(
        FlowState(), compiled_step(0, CAPABILITIES["bind_relationships"], (), {}),
        NS(predicate="funds", sentence_index=0, anchor_start=10), [(o.attributes["span"][0], o) for o in both], 10,
        {"subject_types": ["ALPHA"], "object_types": ["BETA"]}, None, {o.object_id: o for o in both}, [], FAMILIES, [])
    assert pair == (None, None)
