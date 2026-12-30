"""The seat a possessor takes is the bundle's ``formation.possessor_seat``, read by every possessive the engine reads.

* ``subject``: the possessor is the subject ("Orvane's Quillo" -> Orvane -> Quillo), the possessive/attributive fixed
  point's behaviour before the setting was read there;
* ``object``: the possessor is the object ("Orvane's Quillo" -> Quillo -> Orvane), the direction reversed;
* absent: the possessive says nothing and the fixed point seats nothing;
* an armed ``formation.possessive_is_rel_marker`` with no seat is refused at load, naming both fields; a value outside
  ``subject | object`` is refused at load naming the legal values; the old ``seat_choice.possessive_seat`` is refused
  as retired;
* declaring the seat arms no weighted seat choice: with none declared, the construction seats its members directly;
* WHO MAY BE THE POSSESSOR is one rule on both seats: the declared ``subject_coreference`` type list (a subset of the
  types of the seat the possessor takes, else refused at load); with no list, the subject seat's types on the subject
  seat and the resolved self-reference (the registrant) only on the object seat; an empty set is refused at load, and
  the engine forms nothing on one (the left look included);
* THE GATE COMES BEFORE THE VOTES: a formation the gate refuses (the one gate admission runs again) casts no vote,
  asks the seat-scoped model nothing and makes no claim; the admission gate judges each seat against the declared
  direction;
* the verb frame's ``possessive`` signal reads the same declaration, unchanged.

Every name is invented; the bundle is the vendored public 2Wiki example (``manufactured_by``: an offering made by an
organisation)."""
from __future__ import annotations

import copy

import pytest

from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import STATE_TYPED, Verdict
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.execution._possessive_fixed_point import (
    CONSTRUCTION_POSSESSIVE, POSSESSIVE_FIXED_POINT_FORMATION, find_constructions,
)
from kgspin_core.flow import spine_bindings as SB
from tests._step import compiled_step
from kgspin_core.flow.native_bundle import MalformedArtifact
from kgspin_core.flow.state import FlowState
from tests._starting_values import complete_bundle

PRED = "manufactured_by"
TEXT = "Orvane's Quillo shipped."
WEIGHTS = {"possessive_clitic": {"value": 0.5}, "attributive": {"value": 0.25}}


def _data(seat=..., marker=True, pred=PRED, coref=None, weighted=True, retired=None):
    """The 2Wiki example with ``pred``'s possessive marker armed (or not) and its possessor seat ``seat`` beside it
    (``...`` = absent). ``weighted``: the relationship also declares a weighted seat choice (a ``seat_choice`` block),
    which the seat itself never arms. ``retired``: write the retired ``seat_choice.possessive_seat`` there
    (``"defaults"`` or ``"relationship"``)."""
    from tests._round import round_bundle
    data = copy.deepcopy(round_bundle("twowiki"))
    rel = data["relationships"][pred]
    rel["formation"] = {"possessive_is_rel_marker": "true" if marker else "false"}
    if seat is not ...:
        rel["formation"]["possessor_seat"] = seat
    if coref is not None:
        rel["formation"]["subject_coreference"] = list(coref)
    if weighted:
        rel["seat_choice"] = {"weights": copy.deepcopy(WEIGHTS)}
    else:
        rel.pop("seat_choice", None)
    if retired == "relationship":
        rel.setdefault("seat_choice", {"weights": copy.deepcopy(WEIGHTS)})["possessive_seat"] = "subject"
    elif retired == "defaults":
        data["relationship_defaults"].setdefault("seat_choice", {})["possessive_seat"] = "subject"
    return data


def _bundle(seat, marker=True, **kw):
    return complete_bundle(_data(seat, marker, **kw))


# -- the load check -------------------------------------------------------------------------------------------------

def test_an_armed_marker_with_no_seat_is_refused_naming_both_fields():
    with pytest.raises(MalformedArtifact) as caught:
        complete_bundle(_data("none"))
    msg = str(caught.value)
    assert f"relationships.{PRED}.formation.possessive_is_rel_marker is true and " in msg
    assert f"relationships.{PRED}.formation.possessor_seat names no seat" in msg


@pytest.mark.parametrize("seat", ["subject", "object"])
@pytest.mark.parametrize("weighted", [True, False])
def test_an_armed_marker_with_a_seat_loads(seat, weighted):
    assert SB._possessor_seat(complete_bundle(_data(seat, weighted=weighted)), PRED) == seat


@pytest.mark.parametrize("marker", [True, False])
@pytest.mark.parametrize("value", ["either", "both", "", 1, "Subject", " object ", "OBJECT"])
def test_a_value_outside_the_legal_values_is_refused_at_load_naming_them(marker, value):
    with pytest.raises(MalformedArtifact) as caught:
        complete_bundle(_data(value, marker=marker))
    msg = str(caught.value)
    assert f"relationships.{PRED}.formation.possessor_seat is {value!r}, not a legal value" in msg
    assert "subject, object" in msg


@pytest.mark.parametrize("where", ["relationship", "defaults"])
def test_the_seat_choice_spelling_is_retired_and_refused(where):
    with pytest.raises(MalformedArtifact) as caught:
        complete_bundle(_data("subject", retired=where))
    msg = str(caught.value)
    assert "1 key(s) the schema does not declare" in msg and "seat_choice.possessive_seat" in msg


def test_declaring_the_seat_arms_no_weighted_seat_choice():
    # the seat is the possessive's; whether the relationship's seats are chosen by weight stays the seat_choice
    # block's, so the same bundle with and without the seat has the same seat choice
    with_seat, without = _bundle("subject", marker=False, weighted=False), _bundle(..., marker=False, weighted=False)
    assert SB._seat_spec_of(with_seat, PRED) == SB._seat_spec_of(without, PRED)
    assert SB._possessor_seat(with_seat, PRED) == "subject" and SB._possessor_seat(without, PRED) is None


def test_no_seat_with_the_marker_off_loads_and_seats_nothing():
    b = _bundle(..., marker=False)
    assert SB._possessor_seat(b, PRED) is None


# -- the fixed point's seats -----------------------------------------------------------------------------------------

def _seat(bundle, monkeypatch):
    """Seat one "Orvane's Quillo" construction; returns the pairs handed to the relationship collapse (best first),
    what was handed to it, the state and the edges written directly."""
    state, step = FlowState(), compiled_step(0, CAPABILITIES["admit"], (), {})
    possessor = TypedObject(object_id="d:orvane", attributes={"surface": "Orvane"})
    possessed = TypedObject(object_id="d:quillo", attributes={"surface": "Quillo"})
    for o in (possessor, possessed):
        state.objects[o.object_id] = o
    rec = {"predicate": PRED, "sentence_index": 0, "construction": CONSTRUCTION_POSSESSIVE,
           "possessor_seat": SB._possessor_seat(bundle, PRED),
           "possessor_object_id": possessor.object_id, "possessed_object_id": possessed.object_id,
           "possessor_span": [0, 6], "possessed_span": [9, 15], "possessed_born": False}
    seen, rels = [], []

    def _emit(state_, step_, **kw):
        seen.append(kw)
        return 1

    monkeypatch.setattr(SB, "_emit_seat_pairs", _emit)
    made = SB._seat_possessive_claims(
        state, step, bundle, records=[rec], sent_of={0: {"index": 0, "start": 0, "end": len(TEXT), "text": TEXT}},
        canonical={possessor.object_id: possessor, possessed.object_id: possessed}, by_triple={}, rels=rels,
        module="test")
    pairs = sorted(seen[0]["pairs"], key=lambda p: -p.confidence) if seen else []
    return made, pairs, seen, state, rels


def test_subject_seats_the_possessor_as_subject(monkeypatch):
    made, pairs, seen, _, _ = _seat(_bundle("subject"), monkeypatch)
    assert made == 1 and seen[0]["formation"] == POSSESSIVE_FIXED_POINT_FORMATION
    assert (pairs[0].subject.key, pairs[0].object.key) == ("d:orvane", "d:quillo")
    assert pairs[0].confidence > pairs[-1].confidence
    assert seen[0]["extra"]["fixed_point"]["possessor_seat"] == "subject"


def test_object_reverses_the_direction(monkeypatch):
    made, pairs, seen, _, _ = _seat(_bundle("object"), monkeypatch)
    assert made == 1
    assert (pairs[0].subject.key, pairs[0].object.key) == ("d:quillo", "d:orvane")
    assert pairs[0].confidence > pairs[-1].confidence
    assert seen[0]["extra"]["fixed_point"]["possessor_seat"] == "object"


@pytest.mark.parametrize("seat,edge", [("subject", ("d:orvane", "d:quillo")), ("object", ("d:quillo", "d:orvane"))])
def test_with_no_weighted_seat_choice_the_construction_seats_its_members_directly(monkeypatch, seat, edge):
    data = _data(seat, weighted=False)
    data["relationship_defaults"].pop("seat_choice", None)
    b = complete_bundle(data)
    assert SB._seat_spec_of(b, PRED) is None
    made, _, seen, _, rels = _seat(b, monkeypatch)
    assert made == 1 and seen == []
    assert [(r["subject"], r["object"]) for r in rels] == [edge]
    assert rels[0]["formation"] == POSSESSIVE_FIXED_POINT_FORMATION and rels[0]["fixed_point"]["possessor_seat"] == seat


def test_no_seat_seats_nothing(monkeypatch):
    made, pairs, seen, state, rels = _seat(_bundle(..., marker=False), monkeypatch)
    assert made == 0 and seen == [] and rels == []
    assert "possessor_seat_not_declared" in repr(state.signals)


# -- the fixed point at discovery: who may possess, which seat each member's votes are for --------------------------

_STEP = compiled_step(0, CAPABILITIES["admit"], (), {})


def _cand(oid, surface, settled=None, label=None):
    """A candidate; ``settled`` gives it a typed verdict, ``label`` one independent detector label (unsettled)."""
    obj = TypedObject(object_id=oid, markers=MarkerArray(), attributes={"surface": surface})
    if label:
        obj.markers.append(EvidenceMarker(source_id="gliner", family="gliner", type_name=label, raw_score=0.9))
    if settled:
        obj.verdict = Verdict(state=STATE_TYPED, type_name=settled, reason="test", dominance=None,
                              dominance_test="none", active_families=("gliner",), distribution=((settled, 1.0),),
                              universe=((settled, 1.0),), locked=False)
    return obj


def _discover(bundle, text, cands, monkeypatch, *, pred=PRED, protagonist=None, independent=None, asked=None):
    """Run the fixed point's find/judge/cast pass over one sentence; returns (records, area votes as (seat, object
    id), state). ``independent`` (identity -> (type, mass)) is what each candidate's own evidence settles, read through
    an independent view; None runs with no view (independence not judged). ``asked`` collects the seat-scoped model's
    calls as (seat, object id); the model answers nothing."""
    votes = []

    def _area(state_, step_, bundle_, *, seat, member, **kw):
        votes.append((seat, member.object_id))

    def _asked(obj, *a, seat, **kw):
        if asked is not None:
            asked.append((seat, obj.object_id))
        return []

    monkeypatch.setattr(SB, "_cast_area_votes", _area)
    monkeypatch.setattr(SB, "_seat_scoped_gliner", lambda *a, **k: {})
    monkeypatch.setattr(SB, "_seat_scoped_votes", _asked)
    view = None
    if independent is not None:
        from types import SimpleNamespace
        view = SimpleNamespace(policy=object(), calibrator=object())
        monkeypatch.setattr(SB, "_independent_types_by_identity", lambda state_, policy, calibrator, floors, only=None, born=():
                            {k: v for k, v in independent.items() if only is None or k == only})
    state = FlowState()
    here = []
    for obj in cands:
        state.objects[obj.object_id] = obj
        here.append((text.index(obj.attributes["surface"]), obj))
    records = SB._possessive_fixed_points(
        state, _STEP, bundle, sentences=[{"index": 0, "start": 0, "end": len(text), "text": text}],
        in_sentence={0: here}, canonical={o.object_id: o for o in cands}, protagonist=protagonist, self_re=None,
        main_entity="", born_out=[], markers_out=[], module="test", view=view)
    return records, votes, state


def test_object_seat_votes_the_possessor_object_and_the_possessed_subject(monkeypatch):
    # "Orvane's Quillo": Quillo -manufactured_by-> Orvane; the registrant Orvane is the possessor
    orvane = _cand("d:orvane", "Orvane", settled="ORG")
    quillo = _cand("d:quillo", "Quillo", settled="COMMERCIAL_OFFERING")
    records, votes, _ = _discover(_bundle("object"), TEXT, [orvane, quillo], monkeypatch, protagonist=orvane)
    assert [(r["possessor_seat"], r["possessor_object_id"], r["possessed_object_id"]) for r in records] == [
        ("object", "d:orvane", "d:quillo")]
    assert votes == [("object", "d:orvane"), ("subject", "d:quillo")]


def test_subject_seat_votes_the_possessor_subject_and_the_possessed_object(monkeypatch):
    text = "Quillo's Orvane shipped."
    quillo = _cand("d:quillo", "Quillo", settled="COMMERCIAL_OFFERING")
    orvane = _cand("d:orvane", "Orvane", settled="ORG")
    records, votes, _ = _discover(_bundle("subject"), text, [quillo, orvane], monkeypatch)
    assert [(r["possessor_seat"], r["possessor_object_id"]) for r in records] == [("subject", "d:quillo")]
    assert votes == [("subject", "d:quillo"), ("object", "d:orvane")]


def test_object_seat_with_no_list_admits_the_registrant_only(monkeypatch):
    # a third-party name never takes the object seat on its possessive alone
    orvane = _cand("d:orvane", "Orvane", settled="ORG")
    quillo = _cand("d:quillo", "Quillo", settled="COMMERCIAL_OFFERING")
    for protagonist in (None, _cand("d:larkspan", "Larkspan", settled="ORG")):
        records, votes, _ = _discover(_bundle("object"), TEXT, [orvane, quillo], monkeypatch, protagonist=protagonist)
        assert records == [] and votes == []


@pytest.mark.parametrize("text, possessor, possessed", [
    ("Darvale Corporation's Orrin Arland spoke at the meeting.", "Darvale Corporation", "Orrin Arland"),
    ("Darvale Corporation's Vera Lisk joined the board.", "Darvale Corporation", "Vera Lisk"),
])
def test_object_seat_forms_only_where_the_declared_list_admits_the_possessor(monkeypatch, text, possessor, possessed):
    # a person-to-organisation relationship on the object seat: the list limits the possessor, so it lives inside
    # the OBJECT seat's types; a listed organisation possesses, registrant or not
    org = _cand("d:org", possessor, settled="ORG")
    person = _cand("d:person", possessed, settled="INDIVIDUAL_PERSON")
    b = _bundle("object", pred="employed_by", coref=["ORG"])
    for protagonist in (None, org):
        records, votes, _ = _discover(b, text, [org, person], monkeypatch, pred="employed_by",
                                      protagonist=protagonist)
        assert [(r["possessor_object_id"], r["possessed_object_id"]) for r in records] == [("d:org", "d:person")]
        assert votes == [("object", "d:org"), ("subject", "d:person")]
    # with no list the registrant may possess (and only the registrant)
    b = _bundle("object", pred="employed_by")
    records, votes, _ = _discover(b, text, [org, person], monkeypatch, pred="employed_by", protagonist=None)
    assert records == [] and votes == []
    records, votes, _ = _discover(b, text, [org, person], monkeypatch, pred="employed_by", protagonist=org)
    assert [(r["possessor_object_id"], r["possessed_object_id"]) for r in records] == [("d:org", "d:person")]
    assert votes == [("object", "d:org"), ("subject", "d:person")]


@pytest.mark.parametrize("seat, coref, key", [
    ("object", ["INDIVIDUAL_PERSON"], "object_types"),     # a list inside the subject seat only: refused on object
    ("subject", ["ORG"], "subject_types"),
])
def test_a_list_outside_the_possessor_seat_is_refused_at_load(seat, coref, key):
    with pytest.raises(MalformedArtifact) as caught:
        _bundle(seat, pred="employed_by", coref=coref)
    msg = str(caught.value)
    assert "relationships.employed_by.formation.subject_coreference" in msg
    assert f"relationships.employed_by.{key}" in msg
    assert "relationships.employed_by.formation.possessor_seat" in msg


def test_an_armed_marker_whose_possessor_set_is_empty_is_refused_at_load_naming_the_fields():
    data = _data("object", pred="employed_by")
    data["relationships"]["employed_by"]["object_types"] = []
    data["relationships"]["employed_by"].pop("object_types__origins", None)
    with pytest.raises(MalformedArtifact) as caught:
        complete_bundle(data)
    msg = str(caught.value)
    assert "no type may possess" in msg
    for field in ("formation.possessive_is_rel_marker", "formation.possessor_seat", "object_types",
                  "formation.subject_coreference"):
        assert f"relationships.employed_by.{field}" in msg


def _no_type_may_possess(monkeypatch):
    # a bundle that reached the engine without the load check: the one rule says no type may possess
    monkeypatch.setattr(SB, "_possessor_rule", lambda bundle, predicate, pseat: (set(), pseat == "object"))


def test_an_empty_possessor_set_forms_nothing_not_even_by_the_left_look(monkeypatch):
    # "Halbrook Vera Lisk": Vera Lisk carries the possessed (subject) seat's label and opens the look; Halbrook is
    # an unlabelled name the left look would otherwise admit
    b = _bundle("object", pred="employed_by")
    _no_type_may_possess(monkeypatch)
    halbrook = _cand("d:halbrook", "Halbrook")
    vera = _cand("d:vera", "Vera Lisk", label="INDIVIDUAL_PERSON")
    for protagonist in (None, halbrook):
        records, votes, _ = _discover(b, "Halbrook Vera Lisk retired.", [halbrook, vera], monkeypatch,
                                      pred="employed_by", protagonist=protagonist)
        assert records == [] and votes == []


def test_an_empty_possessor_set_is_refused_by_the_gate(monkeypatch):
    b = _bundle("object", pred="employed_by")
    _no_type_may_possess(monkeypatch)
    rel = _edge("d:vera", "d:org", "object")
    rel["predicate"] = "employed_by"
    kept, state = _gate(b, rel, {"d:vera": "INDIVIDUAL_PERSON", "d:org": "ORG"},
                        {"d:vera": ("INDIVIDUAL_PERSON", 0.9)}, monkeypatch)
    assert kept == [] and "possessive_not_settled_in_seat" in repr(state.signals)


def test_a_list_on_the_object_seat_admits_a_listed_possessor_without_the_registrant(monkeypatch):
    data = _data("object", coref=["ORG"])
    data["relationships"][PRED]["subject_types"] = ["COMMERCIAL_OFFERING", "ORG"]
    orvane = _cand("d:orvane", "Orvane", settled="ORG")
    quillo = _cand("d:quillo", "Quillo", settled="COMMERCIAL_OFFERING")
    records, votes, _ = _discover(complete_bundle(data), TEXT, [orvane, quillo], monkeypatch)
    assert [(r["possessor_object_id"], r["possessed_object_id"]) for r in records] == [("d:orvane", "d:quillo")]


def test_a_listed_type_the_possessor_seat_does_not_admit_is_refused_at_load():
    # the list limits the possessor: every listed type must be one the possessor's (object) seat admits
    data = _data("object", coref=["COMMERCIAL_OFFERING", "ORG"])
    data["relationships"][PRED]["subject_types"] = ["COMMERCIAL_OFFERING", "ORG"]
    with pytest.raises(MalformedArtifact) as caught:
        complete_bundle(data)
    assert f"names ['COMMERCIAL_OFFERING'], outside relationships.{PRED}.object_types" in str(caught.value)


@pytest.mark.parametrize("quillo, independent", [
    (_cand("d:quillo", "Quillo", settled="COMMERCIAL_OFFERING"), None),      # settled outside the possessed seat
    (_cand("d:quillo", "Quillo", label="COMMERCIAL_OFFERING"),               # its own evidence settles outside it
     {"d:quillo": ("COMMERCIAL_OFFERING", 0.9)}),
    (_cand("d:quillo", "Quillo", label="COMMERCIAL_OFFERING"), {}),          # its own evidence settles nothing
])
def test_a_formation_the_gate_refuses_casts_nothing(monkeypatch, quillo, independent):
    # "Orvane's Quillo" for a person-to-organisation relationship on the object seat: Quillo would take the person
    # seat's votes and the edge would be refused at admission; the gate runs first, so no vote, no model call, no
    # claim (a wrong value is worse than none)
    orvane = _cand("d:orvane", "Orvane", settled="ORG")
    asked = []
    records, votes, state = _discover(_bundle("object", pred="employed_by"), TEXT, [orvane, quillo], monkeypatch,
                                      pred="employed_by", protagonist=orvane, independent=independent, asked=asked)
    assert records == [] and votes == [] and asked == []
    assert "possessive_not_settled_in_seat" in repr(state.signals)


def test_a_possessed_whose_own_evidence_settles_in_its_seat_takes_the_votes(monkeypatch):
    orvane = _cand("d:orvane", "Orvane", settled="ORG")
    quillo = _cand("d:quillo", "Quillo", label="INDIVIDUAL_PERSON")
    records, votes, _ = _discover(_bundle("object", pred="employed_by"), TEXT, [orvane, quillo], monkeypatch,
                                  pred="employed_by", protagonist=orvane,
                                  independent={"d:quillo": ("INDIVIDUAL_PERSON", 0.9)})
    assert len(records) == 1 and votes == [("object", "d:orvane"), ("subject", "d:quillo")]


_ORVIK_TEXT = "Orvik Corporation's Quenby Suite ships in March."


@pytest.mark.parametrize("pred, seat, main, formed", [
    # a person-to-organisation relationship: an offering is never the person seat, whoever possesses it
    ("employed_by", "object", True, False),
    ("employed_by", "object", False, False),
    ("employed_by", "subject", True, False),
    ("employed_by", "subject", False, False),
    # an offering-to-organisation relationship on the object seat: the registrant possesses its offering
    ("manufactured_by", "object", True, True),
    ("manufactured_by", "object", False, False),
])
def test_the_registrant_possessing_an_offering_votes_only_where_the_gate_admits(monkeypatch, pred, seat, main,
                                                                                formed):
    # the possessed's own evidence says COMMERCIAL_OFFERING; the possessor is the main entity or a third party
    orvik = _cand("d:orvik", "Orvik Corporation", settled="ORG")
    quenby = _cand("d:quenby", "Quenby Suite", label="COMMERCIAL_OFFERING")
    asked = []
    records, votes, _ = _discover(_bundle(seat, pred=pred), _ORVIK_TEXT, [orvik, quenby], monkeypatch, pred=pred,
                                  protagonist=orvik if main else None,
                                  independent={"d:quenby": ("COMMERCIAL_OFFERING", 0.9), "d:orvik": ("ORG", 0.9)},
                                  asked=asked)
    if formed:
        assert [(r["possessor_object_id"], r["possessed_object_id"]) for r in records] == [("d:orvik", "d:quenby")]
        assert votes == [("object", "d:orvik"), ("subject", "d:quenby")]
    else:
        assert records == [] and votes == [] and asked == []


@pytest.mark.parametrize("seat", ["subject", "object"])
def test_the_seat_scoped_model_is_asked_for_the_seat_of_the_name_the_look_found(monkeypatch, seat):
    # opened from the possessor side the name asked about is the possessed (the other seat)
    orvane = _cand("d:orvane", "Orvane", settled="ORG" if seat == "object" else "COMMERCIAL_OFFERING")
    quillo = _cand("d:quillo", "Quillo")
    data = _data(seat)
    if seat == "subject":
        data["relationships"][PRED]["subject_types"], data["relationships"][PRED]["object_types"] = (
            ["COMMERCIAL_OFFERING"], ["ORG"])
    asked = []
    records, _, _ = _discover(complete_bundle(data), TEXT, [orvane, quillo], monkeypatch, protagonist=orvane,
                              asked=asked)
    assert len(records) == 1 and records[0]["opened_from"] != "possessed"
    assert asked == [(SB._other_seat(seat), "d:quillo")]


def test_the_seat_scoped_model_is_asked_for_the_possessor_seat_when_the_look_opened_from_the_possessed(monkeypatch):
    # "Orvane Quillo" on the object seat: Quillo opens the look and FINDS Orvane, the possessor (object seat)
    orvane = _cand("d:orvane", "Orvane")
    quillo = _cand("d:quillo", "Quillo", label="COMMERCIAL_OFFERING")
    asked = []
    records, _, _ = _discover(_bundle("object"), "Orvane Quillo shipped.", [orvane, quillo], monkeypatch,
                              protagonist=orvane, asked=asked)
    assert [r["opened_from"] for r in records] == ["possessed"]
    assert asked == [("object", "d:orvane")]


def test_the_left_look_admits_the_registrant_only_on_the_object_seat_with_no_list(monkeypatch):
    # the self-reference-only rule holds whichever side found the possessor: an unlabelled third-party name found
    # by the look from the possessed side never takes the object seat
    text = "Orvane Quillo shipped."
    for protagonist in (None, _cand("d:larkspan", "Larkspan", settled="ORG")):
        orvane = _cand("d:orvane", "Orvane")
        quillo = _cand("d:quillo", "Quillo", label="COMMERCIAL_OFFERING")
        records, votes, state = _discover(_bundle("object"), text, [orvane, quillo], monkeypatch,
                                          protagonist=protagonist)
        assert records == [] and votes == []
        assert "left_look_possessor_outside_seat" in repr(state.signals)


def test_the_object_seat_opens_the_look_from_the_possessed_side_on_the_subject_types(monkeypatch):
    # "Orvane Quillo": Quillo's independent label is the POSSESSED seat's (the subject's, on the object seat)
    # the registrant's name carries no label yet, so only the possessed side's look can find it
    text = "Orvane Quillo shipped."
    orvane = _cand("d:orvane", "Orvane")
    quillo = _cand("d:quillo", "Quillo", label="COMMERCIAL_OFFERING")
    records, _, _ = _discover(_bundle("object"), text, [orvane, quillo], monkeypatch, protagonist=orvane)
    assert [(r["opened_from"], r["possessor_object_id"]) for r in records] == [("possessed", "d:orvane")]


# -- the admission gate reads the declared direction -------------------------------------------------------------------

def _gate(bundle, rel, settled, independent, monkeypatch):
    state = FlowState()
    state.put("entity_candidate", [_cand(oid, oid, settled=t) for oid, t in settled.items()])
    monkeypatch.setattr(SB, "_possessive_independent_types", lambda *a, **k: dict(independent))
    return SB._possessive_seat_gate(state, _STEP, bundle, [rel], ctx=object()), state


def _edge(subject, obj, seat):
    return {"predicate": PRED, "subject": subject, "object": obj, "formation": POSSESSIVE_FIXED_POINT_FORMATION,
            "fixed_point": {"possessor_seat": seat}}


def test_the_gate_admits_an_object_seat_edge_settled_in_its_seats(monkeypatch):
    kept, _ = _gate(_bundle("object"), _edge("d:quillo", "d:orvane", "object"),
                    {"d:quillo": "COMMERCIAL_OFFERING", "d:orvane": "ORG"},
                    {"d:quillo": ("COMMERCIAL_OFFERING", 0.9)}, monkeypatch)
    assert len(kept) == 1


def test_the_gate_judges_the_possessed_independence_on_the_subject_seat_when_the_possessor_is_the_object(monkeypatch):
    # the possessed is the SUBJECT here: its independent evidence must be the subject seat's type
    kept, state = _gate(_bundle("object"), _edge("d:quillo", "d:orvane", "object"),
                        {"d:quillo": "COMMERCIAL_OFFERING", "d:orvane": "ORG"},
                        {"d:quillo": ("ORG", 0.9), "d:orvane": ("ORG", 0.9)}, monkeypatch)
    assert kept == []
    assert "subject_independent" in repr(state.signals)


def test_the_gate_refuses_an_object_seat_possessor_outside_the_declared_list(monkeypatch):
    data = _data("object", coref=["COMMERCIAL_OFFERING"])
    data["relationships"][PRED]["subject_types"] = ["COMMERCIAL_OFFERING", "ORG"]
    data["relationships"][PRED]["object_types"] = ["COMMERCIAL_OFFERING", "ORG"]
    kept, _ = _gate(complete_bundle(data), _edge("d:quillo", "d:orvane", "object"),
                    {"d:quillo": "COMMERCIAL_OFFERING", "d:orvane": "ORG"},
                    {"d:quillo": ("COMMERCIAL_OFFERING", 0.9)}, monkeypatch)
    assert kept == []


def test_the_gate_reads_the_seat_the_bundle_declares(monkeypatch):
    # the bundle's seat is the one reader: endpoints written the other way round put the offering in the object
    # (possessor) seat, refused there
    kept, _ = _gate(_bundle("object"), _edge("d:orvane", "d:quillo", "subject"),
                    {"d:quillo": "COMMERCIAL_OFFERING", "d:orvane": "ORG"},
                    {"d:quillo": ("COMMERCIAL_OFFERING", 0.9)}, monkeypatch)
    assert kept == []

# -- the verb frame reads the same declaration -------------------------------------------------------------------------

@pytest.mark.parametrize("seat, flag", [("subject", "subject"), ("object", "object"), (..., None)])
def test_the_verb_frame_signal_reads_the_declared_seat(seat, flag):
    b = _bundle(seat, marker=seat is not ...)
    assert SB._seat_decl(b, PRED)["possessor"] == flag


# -- no possessive, no construction ------------------------------------------------------------------------------------

def test_a_sentence_with_no_possessive_opens_no_construction():
    text = "Orvane shipped Quillo."
    assert find_constructions(text, [(0, 6)], [(0, 6), (15, 21)]) == []
    # and the possessive one does, whatever seat the bundle declares (the seat is read when it is seated)
    assert [c.construction for c in find_constructions(TEXT, [(0, 6)], [(0, 6), (9, 15)])] == [
        CONSTRUCTION_POSSESSIVE]


# -- the one gate, read directly ---------------------------------------------------------------------------------------

def test_the_gate_refuses_a_possessed_settled_outside_its_seat_whatever_its_own_evidence_says(monkeypatch):
    kept, _ = _gate(_bundle("object"), _edge("d:quillo", "d:orvane", "object"),
                    {"d:quillo": "ORG", "d:orvane": "ORG"},
                    {"d:quillo": ("COMMERCIAL_OFFERING", 0.9)}, monkeypatch)
    assert kept == []


def test_no_reader_admits_a_possessor_when_no_type_may_possess(monkeypatch):
    # the left look's test and the gate both read the one (empty) set: nothing stands, settled or not
    b = _bundle("object")
    unlabelled = _cand("d:x", "Halbrook")
    assert not SB._found_possessor_stands(unlabelled, set(), True, b, clitic=False)
    assert not SB._found_possessor_stands(unlabelled, set(), True, b, clitic=True)
    assert SB._found_possessor_stands(unlabelled, {"ORG"}, True, b, clitic=False)
    _no_type_may_possess(monkeypatch)
    for possessor_settled in (None, {"ORG"}):
        bad, judged = SB._possessive_refusal(b, PRED, "object", possessor_settled=possessor_settled,
                                             possessed_settled=None, possessed_independent=None)
        assert "object" in bad and judged["object"] == set()


# -- the two passes the steps run: births, then votes ---------------------------------------------------------------

def _two_pass(bundle, text, cands, monkeypatch, *, protagonist=None, independent=None):
    """The births pass, then the votes pass, over one sentence, as `claim_spans` and the discover step run them.
    Returns {phase: (records, area votes cast so far)}, the births, the state, the canonical view and the markers."""
    votes, born, markers = [], [], []

    def _area(state_, step_, bundle_, *, seat, member, markers_out, **kw):
        votes.append((seat, member.object_id))
        markers_out.append(member.markers.append(EvidenceMarker(
            source_id="seat_prior:test", family="seat_prior", type_name="X", raw_score=0.5)))

    monkeypatch.setattr(SB, "_cast_area_votes", _area)
    monkeypatch.setattr(SB, "_seat_scoped_gliner", lambda *a, **k: {})
    monkeypatch.setattr(SB, "_seat_scoped_votes", lambda *a, **k: [])
    view = None
    if independent is not None:
        from types import SimpleNamespace
        view = SimpleNamespace(policy=object(), calibrator=object())
        monkeypatch.setattr(SB, "_independent_types_by_identity", lambda s, p, c, f, only=None, born=():
                            {k: v for k, v in independent.items() if only is None or k == only})
    state, here = FlowState(), []
    for o in cands:
        state.objects[o.object_id] = o
        here.append((text.index(o.attributes["surface"]), o))
    canonical = {o.object_id: o for o in cands}
    kw = dict(sentences=[{"index": 0, "start": 0, "end": len(text), "text": text}], in_sentence={0: here},
              canonical=canonical, protagonist=protagonist, self_re=None, main_entity="", born_out=born,
              markers_out=markers, module="test", view=view)
    out = {}
    for phase in ("births", "votes"):
        token = SB._DISCOVER_PHASE.set(phase)
        try:
            if phase == "votes":
                for b in born:     # the evidence a member takes at birth, between the passes
                    markers.append(b.markers.append(EvidenceMarker(
                        source_id="keyword:test", family="keyword", type_name="COMMERCIAL_OFFERING", raw_score=0.9)))
            out[phase] = (SB._possessive_fixed_points(state, _STEP, bundle, **kw), list(votes))
        finally:
            SB._DISCOVER_PHASE.reset(token)
    return out, born, state, canonical, markers


def test_the_births_pass_casts_nothing_and_the_votes_pass_casts(monkeypatch):
    # kills the votes pass's own guard: without it the births pass casts, and every vote is cast twice
    orvane = _cand("d:orvane", "Orvane", settled="ORG")
    quillo = _cand("d:quillo", "Quillo", settled="COMMERCIAL_OFFERING")
    out, _, _, _, _ = _two_pass(_bundle("object"), TEXT, [orvane, quillo], monkeypatch, protagonist=orvane)
    assert out["births"] == ([], [])
    assert out["votes"][1] == [("object", "d:orvane"), ("subject", "d:quillo")]
    assert [(r["possessor_object_id"], r["possessed_object_id"]) for r in out["votes"][0]] == [
        ("d:orvane", "d:quillo")]


def test_a_member_born_in_the_births_pass_is_recorded_born(monkeypatch):
    # "Orvane's Quillo", Quillo not a candidate: the births pass bears it, the votes pass makes the record
    orvane = _cand("d:orvane", "Orvane", settled="ORG")
    out, born, state, _, _ = _two_pass(_bundle("object"), TEXT, [orvane], monkeypatch, protagonist=orvane)
    recs = out["votes"][0]
    assert [b.attributes["surface"] for b in born] == ["Quillo"] and len(recs) == 1
    assert recs[0]["possessed_born"] is True
    assert born[0].object_id in state.objects                  # admitted: the birth stays


def test_a_refused_formation_withdraws_the_member_it_bore(monkeypatch):
    # employed_by, possessor on the object seat: Quillo is born, its own evidence settles nothing in the subject
    # seat, the gate refuses, and the birth goes with every marker it took (no entity, mention, support or edge)
    orvane = _cand("d:orvane", "Orvane", settled="ORG")
    out, born, state, canonical, markers = _two_pass(
        _bundle("object", pred="employed_by"), TEXT, [orvane], monkeypatch, protagonist=orvane, independent={})
    assert out["votes"][0] == [] and out["votes"][1] == []
    assert born == []
    assert set(state.objects) == {"d:orvane"} and set(canonical) == {"d:orvane"}
    assert markers == []
    withdrawn = [e for e in state.signals.events if e.inputs.get("reason_code") == "possessive_birth_withdrawn"]
    assert [e.object_id for e in withdrawn] == [f"default:{SB._normalize('Quillo')}"]


def test_a_birth_an_admitted_construction_holds_is_not_withdrawn(monkeypatch):
    # the same birth, its own evidence settling the possessed seat: admitted, so it stays with its markers
    orvane = _cand("d:orvane", "Orvane", settled="ORG")
    quillo_id = f"default:{SB._normalize('Quillo')}"
    out, born, state, _, markers = _two_pass(
        _bundle("object"), TEXT, [orvane], monkeypatch, protagonist=orvane,
        independent={quillo_id: ("COMMERCIAL_OFFERING", 0.9)})
    assert [b.object_id for b in born] == [quillo_id] and quillo_id in state.objects
    assert len(out["votes"][0]) == 1 and markers


def test_a_born_possessor_an_admitted_construction_holds_is_not_withdrawn(monkeypatch):
    # "Orvane Quillo": the look from the possessed side finds no candidate at Orvane and bears the possessor; the
    # construction is admitted, so the possessor's birth stays with the possessed
    quillo = _cand("d:quillo", "Quillo", label="ORG")
    out, born, state, canonical, _ = _two_pass(_bundle("subject"), "Orvane Quillo shipped.", [quillo], monkeypatch)
    assert [b.object_id for b in born] == ["default:orvane"]
    assert [(r["possessor_object_id"], r["possessed_object_id"]) for r in out["votes"][0]] == [
        ("default:orvane", "d:quillo")]
    assert "default:orvane" in state.objects and "default:orvane" in canonical
    assert not [e for e in state.signals.events if e.inputs.get("reason_code") == "possessive_birth_withdrawn"]


# -- master data before the votes pass, on both flows --------------------------------------------------------------

def _master_marker():
    return EvidenceMarker(source_id="master_data:probe", family="master_data", type_name="ORG", raw_score=1.0,
                          derivation=SB.Derivation("master_data_match", detail={"record": "P"}))


def _fan_out_snap(monkeypatch, master_typed, offered):
    """`claim_spans`' snap with no master-data step before it: the one master-data function marks every object in
    ``master_typed`` it is given; ``offered`` collects what it is given."""
    from types import SimpleNamespace

    def _markers(state_, step_, ctx_, objects=None):
        offered.extend(o.object_id for o in objects)
        return [o.markers.append(_master_marker()) for o in objects if o.object_id in master_typed]
    monkeypatch.setattr(SB, "_master_data_markers", _markers)
    monkeypatch.setattr(SB, "_ran_before", lambda ctx_, step_, capability: False)
    return SimpleNamespace(services={})


def _flow_passes(monkeypatch, sentences, cands, bundle, *, master_typed=(), fan_out):
    """The fixed point's two passes over ``sentences``. Discovery: master data is on its members before the step
    (the flow's master-data step ran first). Fan-out: `claim_spans` snaps the wire and the births between the passes.
    Returns the formed (possessor, possessed) pairs and what the snap was given."""
    monkeypatch.setattr(SB, "_cast_area_votes", lambda *a, **k: None)
    monkeypatch.setattr(SB, "_seat_scoped_gliner", lambda *a, **k: {})
    monkeypatch.setattr(SB, "_seat_scoped_votes", lambda *a, **k: [])
    offered: list = []
    ctx = _fan_out_snap(monkeypatch, set(master_typed), offered) if fan_out else None
    if not fan_out:
        for o in cands:
            if o.object_id in master_typed:
                o.markers.append(_master_marker())
    sents, in_s, pos, state = [], {}, 0, FlowState()
    for i, t in enumerate(sentences):
        sents.append({"index": i, "start": pos, "end": pos + len(t), "text": t})
        for o in cands:
            k = t.find(o.attributes["surface"])
            if k >= 0:
                in_s.setdefault(i, []).append((pos + k, o))
        pos += len(t) + 1
    for o in cands:
        state.objects[o.object_id] = o
    born, markers = [], []
    kw = dict(sentences=sents, in_sentence=in_s, canonical={o.object_id: o for o in cands}, protagonist=None,
              self_re=None, main_entity="", born_out=born, markers_out=markers, module="test")
    recs = []
    for phase in ("births", "votes"):
        if phase == "votes" and fan_out:
            markers.extend(SB._possessive_master_snap(state, _STEP, ctx, bundle, list(cands) + born))
        token = SB._DISCOVER_PHASE.set(phase)
        try:
            recs = SB._possessive_fixed_points(state, _STEP, bundle, **kw)
        finally:
            SB._DISCOVER_PHASE.reset(token)
    return sorted((r["possessor_object_id"], r["possessed_object_id"]) for r in recs), offered


def test_a_possessor_typed_only_by_master_data_forms_on_both_flows(monkeypatch):
    # "Orvane's Quillo", founded_by on the subject seat: Orvane's only type is its master record
    def cands():
        return [_cand("d:orvane", "Orvane"),
                _cand("d:quillo", "Quillo", settled="INDIVIDUAL_PERSON", label="INDIVIDUAL_PERSON")]
    b = _bundle("subject", pred="founded_by")
    disc, _ = _flow_passes(monkeypatch, [TEXT], cands(), b, master_typed={"d:orvane"}, fan_out=False)
    fan, _ = _flow_passes(monkeypatch, [TEXT], cands(), b, master_typed={"d:orvane"}, fan_out=True)
    assert disc == fan == [("d:orvane", "d:quillo")]


@pytest.mark.parametrize("fan_out", [False, True])
def test_the_master_typed_members_are_the_same_in_any_sentence_order(monkeypatch, fan_out):
    # Orvane is typed only by master data; one sentence judges it as a possessed member, the other needs it as the
    # possessor: the formations do not depend on which sentence comes first
    s_a, s_b = "Pellwater's Orvane shipped.", "Orvane's Quillo shipped."

    def cands():
        return [_cand("d:pellwater", "Pellwater", settled="ORG", label="ORG"), _cand("d:orvane", "Orvane"),
                _cand("d:quillo", "Quillo", settled="INDIVIDUAL_PERSON", label="INDIVIDUAL_PERSON")]
    b = _bundle("subject", pred="founded_by")
    ab, _ = _flow_passes(monkeypatch, [s_a, s_b], cands(), b, master_typed={"d:orvane"}, fan_out=fan_out)
    ba, _ = _flow_passes(monkeypatch, [s_b, s_a], cands(), b, master_typed={"d:orvane"}, fan_out=fan_out)
    assert ab == ba and ("d:orvane", "d:quillo") in ab


def test_the_fan_out_snap_offers_each_member_once_and_never_a_snapped_one(monkeypatch):
    # a member in two constructions (and on the wire) is offered once; one the snap already marked is not offered
    b = _bundle("subject", pred="founded_by")
    orvane, quillo, pell = _cand("d:orvane", "Orvane"), _cand("d:quillo", "Quillo"), _cand("d:pellwater", "Pellwater")
    pell.markers.append(_master_marker())
    offered: list = []
    ctx = _fan_out_snap(monkeypatch, {"d:orvane"}, offered)
    SB._possessive_master_snap(FlowState(), _STEP, ctx, b, [orvane, quillo, orvane, pell, None, orvane])
    assert offered == ["d:orvane", "d:quillo"]
    assert [m.family for m in orvane.markers if m.family == "master_data"] == ["master_data"]


def test_the_fan_out_snap_needs_the_armed_marker_and_no_master_step_before_it(monkeypatch):
    orvane = _cand("d:orvane", "Orvane")
    offered: list = []
    ctx = _fan_out_snap(monkeypatch, {"d:orvane"}, offered)
    assert SB._possessive_master_snap(FlowState(), _STEP, ctx, _bundle("subject", marker=False), [orvane]) == []
    monkeypatch.setattr(SB, "_ran_before", lambda ctx_, step_, capability: capability == "master_data_evidence")
    assert SB._possessive_master_snap(FlowState(), _STEP, ctx, _bundle("subject"), [orvane]) == []
    assert offered == []


def test_only_the_snaps_own_marker_counts_as_snapped():
    # the protagonist declaration also writes a `master_data` marker; it is not a snap, so the snap still runs
    obj = _cand("d:orvane", "Orvane")
    obj.markers.append(EvidenceMarker(source_id="master_data:declared", family="master_data", type_name="ORG",
                                      raw_score=1.0, derivation=SB.Derivation("protagonist_declaration", detail={})))
    assert not SB._master_snapped(obj)
    obj.markers.append(_master_marker())
    assert SB._master_snapped(obj)


def test_the_master_data_step_does_not_offer_again_what_the_fan_out_snap_offered():
    # the fan-out snap offered Orvane (its decision recorded under `claim_spans`, here a refusal); the master-data
    # step offers only the rest
    from types import SimpleNamespace
    rec = {"id": "M-1", "type": "ORG", "surface": "", "source": "probe", "confidence": 1.0, "common": False}
    ctx = SimpleNamespace(services={"master_data": {"orvane": dict(rec, surface="Orvane"),
                                                    "quillo": dict(rec, id="M-2", surface="Quillo")}}, flow=None)
    state = FlowState()
    orvane, quillo = _cand("default:orvane", "Orvane"), _cand("default:quillo", "Quillo")
    state.put("entity_candidate", [orvane, quillo])
    fan_out = compiled_step(0, CAPABILITIES["claim_spans"], (), {})
    SB._mark(state, fan_out, "master_data_match", "refused", "test", object_id="default:orvane")
    SB._master_data_markers(state, compiled_step(1, CAPABILITIES["master_data_evidence"], (), {}), ctx)
    assert [m.family for m in orvane.markers] == [] and [m.family for m in quillo.markers] == ["master_data"]
