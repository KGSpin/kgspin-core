"""Every reading that forms or meets a relationship records what it read (``formations``).

One test per producer: who formed the edge, the kind of thing in the text that linked the two endpoints and where it
stands, both endpoints' spans, the text that supports the edge, its sentence, and what the confidence is. The record
decides nothing. Every name is invented; no model is loaded but the parser.
"""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any, Dict

import pytest

from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.flow import _formations as FM
from kgspin_core.flow import _rel_producers as RP
from kgspin_core.flow import agentic_bindings
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.compiler import CompiledStep
from tests._step import compiled_step
from tests.fixtures.unread_levers.synthetic import _predicate, build_artifact
from tests.flow import test_a_repeated_model_proposal_keeps_its_best_evidence as model_step
from tests.flow import test_fan_out_reads_seats_as_discovery as seats
from tests.flow import test_prd139_embedded_master_flow as embedded
from tests.flow.test_prd139_embedded_master_flow import run
from tests.unit import test_bug1070_agentic_subject_seat_20261204 as agentic
from tests._starting_values import complete_bundle

LEAD = "Pellwater Corporation reported results.\n\n"


def read(rel: Dict[str, Any], text: str):
    """The edge's records with every span replaced by the words it covers."""
    def words(span):
        return None if span is None else text[span[0]:span[1]]
    return [{**f, "support_span": words(f["support_span"]),
             "endpoint_spans": tuple(words(f["endpoint_spans"][s]) for s in ("subject", "object")),
             "element": f["element"] and [words(s) for s in f["element"]["spans"]]} for f in rel["formations"]]


def edge(state, subject: str, predicate: str, obj: str) -> Dict[str, Any]:
    (rel,) = [r for r in state.get("admitted_relationship")
              if (r["subject"], r["predicate"], r["object"]) == (f"default:{subject}", predicate, f"default:{obj}")]
    return rel


def one(rec, *, producer, element, reason, words, ends, support, sentence, basis, confidence=None):
    assert rec["producer"] == producer
    assert rec["formation_reason"] == {"element": element, "reason": reason}
    assert rec["element"] == words
    assert rec["endpoint_spans"] == ends
    assert rec["support_span"] == support
    assert rec["sentence_index"] == sentence
    assert rec["confidence_basis"] == basis
    assert (rec["confidence"] is None) is (basis == FM.UNDECLARED)
    if confidence is not None:
        assert rec["confidence"] == confidence


def _step(name: str) -> CompiledStep:
    return compiled_step(0, CAPABILITIES[name], (), {})


COORDINATED = LEAD + ("Orvik Corporation and Brisk Corporation acquired Castrel Corporation, Darvale Corporation and "
                      "Ferrow Corporation in March.\n\n")


@pytest.fixture(scope="module")
def coordinated():
    art = build_artifact()
    art["relationships"]["acquired"]["formation"]["enumeration"] = "enabled"
    return run("d", art, text=COORDINATED)


@pytest.mark.parametrize("subject, obj, reason, support", [
    ("Brisk", "Castrel", "trigger", "Brisk Corporation acquired Castrel Corporation"),
    ("Orvik", "Castrel", "coordinated_subject",
     "Orvik Corporation and Brisk Corporation acquired Castrel Corporation"),
    ("Brisk", "Darvale", "enumeration", "Brisk Corporation acquired Castrel Corporation, Darvale Corporation"),
    ("Orvik", "Darvale", "enumeration",
     "Orvik Corporation and Brisk Corporation acquired Castrel Corporation, Darvale Corporation"),
])
def test_an_anchor_names_its_word_and_supports_from_end_to_end(coordinated, subject, obj, reason, support):
    subject, obj = f"{subject} Corporation", f"{obj} Corporation"
    rel = edge(coordinated, subject.lower(), "acquired", obj.lower())
    (rec,) = read(rel, COORDINATED)
    one(rec, producer=RP.PRODUCER_ANCHOR, element=FM.ANCHOR_TOKEN, reason=reason, words=["acquired"],
        ends=(subject, obj), support=support, sentence=1, basis=FM.DECLARED_STRENGTH, confidence=0.3)
    assert rel["formations"][0]["element"]["tokens"] == ["acquired"]


def test_a_reading_names_the_votes_it_cast(coordinated):
    rel = edge(coordinated, "brisk corporation", "acquired", "castrel corporation")
    votes = rel["formations"][0]["votes"]
    assert {(v["seat"], v["family"], v["type"]) for v in votes} == {
        ("subject", "seat_prior", "COMPANY"), ("object", "seat_prior", "COMPANY")}
    assert rel["formations"][0]["births"] == []


def _voter(*details, family="seat_prior", **attributes):
    """An endpoint object holding one live marker per ``details``, each its vote's own record."""
    return NS(attributes=attributes, markers=NS(live=lambda: [
        NS(family=family, type_name="COMPANY", source_id=str(i), derivation=NS(detail=d)) for i, d in enumerate(details)]))


def _votes_of(formation, *objects, seat="subject"):
    rel = {"predicate": "acquired", "formations": [formation]}
    FM.stamp_votes(rel, {seat: objects}, {"seat_prior"})
    return rel["formations"][0]


VOTE = {"predicate": "acquired", "seat": "subject", "sentence_index": 0}


@pytest.mark.parametrize("producer, own", [
    ("anchor", {"declared_anchor", "dependency"}), ("bind", {"declared_anchor", "dependency"}),
    ("construction", {"possessive"}), ("agentic_proposal", set()),
    ("cue_claim", {"cue_claim"}), ("model_proposal", {"model_proposal"}), ("embedded_master", set())])
def test_a_reading_names_only_votes_cast_the_way_it_reads(producer, own):
    bases = ("declared_anchor", "dependency", "possessive", "cue_claim", "model_proposal", "another")
    got = _votes_of(_rec(producer=producer), _voter(*({**VOTE, "basis": b} for b in bases)))["votes"]
    assert {bases[int(v["source"])] for v in got} == own


@pytest.mark.parametrize("at, detail, named", [
    (0, {"sentence_index": 0}, True), (0, {"sentence_index": 1}, False), ([1, 3], {"sentence_index": 3}, True),
    ([1, 3], {"sentence_index": 4}, False), (None, {"sentence_index": 0}, False),
    # a list's vote names its unit, which opens with the header's sentence
    (2, {"sentence_index": None, "list_unit": "2:40"}, True), (2, {"sentence_index": None, "list_unit": "12:40"}, False),
    # a vote whose record names no sentence is the relationship's own
    (2, {"sentence_index": None}, True), (None, {"sentence_index": None}, True),
    (0, {"predicate": "offers"}, False), (0, {"seat": "object"}, False)])
def test_a_reading_names_only_votes_of_its_own_sentence_seat_and_relationship(at, detail, named):
    vote = {**VOTE, "basis": "declared_anchor", **detail}
    assert bool(_votes_of(_rec(sentence_index=at), _voter(vote))["votes"]) is named


def test_a_vote_no_reading_cast_or_of_another_family_is_not_named():
    assert not _votes_of(_rec(), _voter(VOTE))["votes"]                      # no basis: asked for ahead of any reading
    assert not _votes_of(_rec(), _voter({**VOTE, "basis": "declared_anchor"}, family="gliner"))["votes"]
    (vote,) = _votes_of(_rec(), _voter({**VOTE, "bind_kind": "nsubj"}))["votes"]
    assert vote == {"seat": "subject", "family": "seat_prior", "type": "COMPANY", "source": "0"}


@pytest.mark.parametrize("attributes, seat, born", [
    ({"birth": "list_member", "span": (0, 2)}, "subject", True), ({"birth": "list_member", "span": (6, 9)}, "object", True),
    ({"birth": "list_member", "span": (4, 5)}, "subject", False), ({"span": (0, 2)}, "subject", False)])
def test_a_birth_is_named_by_the_reading_at_its_own_span(attributes, seat, born):
    got = _votes_of(_rec(), _voter(None, **attributes), seat=seat)["births"]       # a marker with no record is no vote
    assert got == ([{"seat": seat, "birth": "list_member"}] if born else [])
    assert _votes_of(_rec(subject=None), _voter(birth="list_member"))["births"] == []       # neither has a place


def test_a_statement_made_twice_names_its_votes_where_they_were_cast():
    said = "Orvik Corporation acquired Castrel Corporation in {}.\n\n"
    text = LEAD + said.format("March") + said.format("June")
    first, second = edge(run("d", build_artifact(), text=text), "orvik corporation", "acquired",
                         "castrel corporation")["formations"]
    assert {v["seat"] for v in first["votes"]} == {"subject", "object"} and second["votes"] == []


def test_records_turned_to_the_other_order_take_everything_said_of_a_seat_along():
    vote, birth = {"seat": "subject", "family": "seat_prior"}, {"seat": "object", "birth": "list_member"}
    (rec,) = FM.flipped([{**_rec(), "votes": [vote], "births": [birth]}])
    assert rec["endpoint_spans"] == {"subject": [6, 9], "object": [0, 2]}
    assert (rec["votes"], rec["births"]) == ([{**vote, "seat": "object"}], [{**birth, "seat": "subject"}])
    assert "votes" not in FM.flipped([_rec()])[0]


@pytest.mark.parametrize("flow, reason", [("d", "trigger"), ("f", "anchor_binder")])
def test_a_self_reference_is_recorded_as_it_is_written(flow, reason):
    text = LEAD + "We acquired Castrel Corporation in March.\n\n"
    rel = edge(run(flow, build_artifact(), text=text), "pellwater corporation", "acquired", "castrel corporation")
    (rec,) = [r for r in read(rel, text) if r["formation_reason"]["reason"] == reason]
    assert rec["endpoint_spans"] == ("We", "Castrel Corporation")
    assert rec["support_span"] == "We acquired Castrel Corporation"


def test_the_fan_out_binder_carries_the_pairs_own_confidence():
    text = seats.NOUN_ANCHOR
    rel = edge(seats.run("f", text), "castrel corporation", "is_subsidiary_of", "orvik corporation")
    (rec,) = read(rel, text)
    one(rec, producer=RP.PRODUCER_ANCHOR, element=FM.ANCHOR_TOKEN, reason="anchor_binder", words=["subsidiary"],
        ends=("Castrel Corporation", "Orvik Corporation"),
        support="Orvik Corporation's wholly owned subsidiary is Castrel Corporation", sentence=1,
        basis=FM.MEASURED, confidence=rel["confidence"])


def test_the_fan_out_binder_without_a_seat_choice_carries_the_declared_strength():
    text = LEAD + "Orvik Corporation acquired Castrel Corporation in March.\n\n"
    rel = edge(run("f", build_artifact(), text=text), "orvik corporation", "acquired", "castrel corporation")
    (rec,) = read(rel, text)
    one(rec, producer=RP.PRODUCER_ANCHOR, element=FM.ANCHOR_TOKEN, reason="anchor_binder", words=["acquired"],
        ends=("Orvik Corporation", "Castrel Corporation"), support="Orvik Corporation acquired Castrel Corporation",
        sentence=1, basis=FM.DECLARED_STRENGTH, confidence=0.3)


@pytest.mark.parametrize("obj, enumerated", [("Castrel", False), ("Ferrow", True)])
def test_the_fan_out_binder_reads_each_list_member_at_its_own_words(obj, enumerated):
    text = seats.LISTED
    rel = edge(seats.run("f", text, artifact=seats._listing(0.0)), "orvik corporation", "acquired",
               f"{obj.lower()} corporation")
    (rec,) = read(rel, text)
    assert rec["formation_reason"]["reason"] == ("enumeration" if enumerated else "anchor_binder")
    assert rec["endpoint_spans"] == ("Orvik Corporation", f"{obj} Corporation")
    assert rec["support_span"].endswith(f"{obj} Corporation") and rec["confidence"] == rel["confidence"]


def test_a_bound_anchor():
    art = _bound()
    text = LEAD + "Orvik Corporation's subsidiaries include Castrel Corporation and Darvale Corporation.\n\n"
    rel = edge(run("f", art, text=text), "orvik corporation", "is_subsidiary_of", "castrel corporation")
    (rec,) = read(rel, text)
    one(rec, producer=RP.PRODUCER_BIND, element=FM.ANCHOR_TOKEN, reason="anchor_bind", words=["subsidiaries"],
        ends=("Orvik Corporation", "Castrel Corporation"),
        support="Orvik Corporation's subsidiaries include Castrel Corporation", sentence=1,
        basis=FM.DECLARED_STRENGTH, confidence=0.3)


def test_two_members_of_a_list():
    art = _members()
    text = LEAD + ("Pellwater Corporation competitors include Castrel Corporation, Darvale Corporation and Ferrow "
                   "Corporation.\n\n")
    state = run("d", art, text=text)
    (rec,) = read(edge(state, "castrel corporation", "competes_with", "ferrow corporation"), text)
    one(rec, producer=RP.PRODUCER_ANCHOR, element=FM.ANCHOR_TOKEN, reason="co_member_list",
        words=["competitors include"], ends=("Castrel Corporation", "Ferrow Corporation"),
        support="competitors include Castrel Corporation, Darvale Corporation and Ferrow Corporation", sentence=1,
        basis=FM.DECLARED_STRENGTH, confidence=0.3)
    # an undirected edge is written in one order; each endpoint's span goes with the endpoint
    (rec,) = read(edge(state, "castrel corporation", "competes_with", "pellwater corporation"), text)
    assert rec["endpoint_spans"] == ("Castrel Corporation", "Pellwater Corporation")


OWNED = LEAD + "Pellwater Corporation's Quill sells well.\n\n"
MASTER = {"quill": {"id": "M-Q", "type": "COMMERCIAL_OFFERING", "surface": "Quill", "source": "probe",
                    "confidence": 1.0, "common": False}}


@pytest.mark.parametrize("name", ("f", "d"))
@pytest.mark.parametrize("weighted", (True, False))
def test_a_possessive_names_its_clitic(name, weighted):
    art = seats._artifact() if weighted else build_artifact()
    art["ontology"]["effective_lists"]["COMMERCIAL_OFFERING"]["master_data"] = "master/probe@test"
    rel = edge(run(name, art, master=MASTER, text=OWNED), "pellwater corporation", "offers", "quill")
    rec = next(r for r in read(rel, OWNED) if r["formation_reason"]["element"] == FM.CLITIC)
    one(rec, producer=RP.PRODUCER_CONSTRUCTION, element=FM.CLITIC, reason="possessive_fixed_point", words=["'s"],
        ends=("Pellwater Corporation", "Quill"), support="Pellwater Corporation's Quill", sentence=1,
        basis=FM.MEASURED if weighted else FM.DECLARED_STRENGTH)


@pytest.mark.parametrize("name", ("f", "d"))
def test_a_possessive_alone_forms_an_edge_with_its_one_record(name):
    art = build_artifact()
    art["ontology"]["effective_lists"]["COMMERCIAL_OFFERING"]["master_data"] = "master/probe@test"
    art["relationships"]["offers"].pop("cues")
    art["relationships"]["offers"]["formation"].update(type_signature=False, object_seat="first_typed_after_trigger")
    rel = edge(run(name, art, master=MASTER, text=OWNED), "pellwater corporation", "offers", "quill")
    (rec,) = read(rel, OWNED)
    assert rel["formation"] == rec["formation_reason"]["reason"] == "possessive_fixed_point"
    assert rel["evidence_source"] == rec["producer"] == "construction"


def test_a_possessive_states_the_strength_its_relationship_declares():
    art = build_artifact()
    art["ontology"]["effective_lists"]["COMMERCIAL_OFFERING"]["master_data"] = "master/probe@test"
    art["relationships"]["offers"]["signal_strength"] = 0.45
    rel = edge(run("f", art, master=MASTER, text=OWNED), "pellwater corporation", "offers", "quill")
    rec = next(r for r in rel["formations"] if r["formation_reason"]["element"] == FM.CLITIC)
    assert (rec["confidence"], rec["confidence_basis"]) == (0.45, FM.DECLARED_STRENGTH)


COMPOUND = LEAD + "Larkspan Corporation grew. Larkspan Opal Engine™ serves banks. Opal Engine™ grew.\n\n"


def test_a_compound_and_the_name_that_modifies_the_other(monkeypatch):
    # the detector reads the two names and nothing longer, so the attributive construction meets both as well
    text = LEAD + "Banks use Larkspan Corporation Opal Engine daily. Opal Engine grew.\n\n"
    seats._reads(monkeypatch, "Larkspan Corporation", ("Opal Engine", "COMMERCIAL_OFFERING"))
    state = run("d", seats._compounds("core"), text=text)
    recs = {r["formation_reason"]["element"]: r for r in read(edge(state, "larkspan corporation", "offers", "opal engine"),
                                                              text)}
    one(recs[FM.COMPOUND], producer=RP.PRODUCER_CONSTRUCTION, element=FM.COMPOUND, reason="compound_formation",
        words=["Larkspan Corporation"], ends=("Larkspan Corporation", "Larkspan Corporation Opal Engine"),
        support="Larkspan Corporation Opal Engine", sentence=1,
        basis=FM.DECLARED_STRENGTH, confidence=0.3)
    one(recs[FM.ATTRIBUTIVE], producer=RP.PRODUCER_CONSTRUCTION, element=FM.ATTRIBUTIVE, reason="possessive_fixed_point",
        words=["Larkspan Corporation"], ends=("Larkspan Corporation", "Opal Engine"),
        support="Larkspan Corporation Opal Engine", sentence=1,
        basis=FM.MEASURED)


@pytest.mark.parametrize("name", embedded.FLOWS)
def test_a_master_name_inside_a_longer_name(name):
    state = run(name, embedded.artifact(cell=1.0))
    rel = edge(state, "orlith corporation", "offers", "orlith corporation quill 7 pro")
    rec = next(r for r in read(rel, embedded.TEXT) if r["producer"] == RP.PRODUCER_EMBEDDED_MASTER)
    one(rec, producer=RP.PRODUCER_EMBEDDED_MASTER, element=FM.MASTER_CLAIM, reason="embedded_master",
        words=["Orlith Corporation"], ends=("Orlith Corporation", embedded.HOST), support=embedded.HOST, sentence=2,
        basis=FM.DECLARED_STRENGTH, confidence=0.3)
    assert rec["births"] == [{"seat": "object", "birth": "embedded_master"}]


SOLD = LEAD + "Orvik Corporation sells Quill 7 Pro™ and Vessal Kit™ to banks.\n\n"


@pytest.mark.parametrize("weighted", (True, False))
def test_a_span_its_cues_claimed(weighted):
    state = run("f", seats._artifact() if weighted else build_artifact(), text=SOLD)
    (rec,) = read(edge(state, "orvik corporation", "offers", "vessal kit"), SOLD)
    one(rec, producer=RP.PRODUCER_CUE_CLAIM, element=FM.CUE_TOKENS, reason="typed_offerings_in_span",
        words=["sells"], ends=("Orvik Corporation", "Vessal Kit"),
        support="Orvik Corporation sells Quill 7 Pro™ and Vessal Kit", sentence=1,
        basis=FM.MEASURED if weighted else FM.DECLARED_STRENGTH)


@pytest.mark.parametrize("weighted", (True, False))
def test_two_types_beside_a_cue_and_the_list_the_cue_heads(weighted):
    state = run("d", seats._artifact() if weighted else build_artifact(), text=SOLD)
    recs = {r["formation_reason"]["reason"]: r
            for r in read(edge(state, "orvik corporation", "offers", "vessal kit"), SOLD)}
    basis = FM.MEASURED if weighted else FM.DECLARED_STRENGTH
    ends, support = ("Orvik Corporation", "Vessal Kit™"), "Orvik Corporation sells Quill 7 Pro™ and Vessal Kit™"
    one(recs["type_signature"], producer=RP.PRODUCER_CUE_CLAIM, element=FM.CUE_TOKENS, reason="type_signature",
        words=["sells"], ends=ends, support=support, sentence=1, basis=basis)
    one(recs["list_unit"], producer=RP.PRODUCER_CUE_CLAIM, element=FM.LIST_HEADER, reason="list_unit",
        words=["sells"], ends=ends, support=support, sentence=1, basis=basis)
    assert recs["list_unit"]["births"] == [{"seat": "object", "birth": "list_member"}]


@pytest.mark.parametrize("weighted", (True, False))
def test_two_types_and_no_cue_name_no_element(weighted):
    art = seats._artifact() if weighted else build_artifact()
    art["relationships"]["offers"].pop("cues")
    art["relationships"]["offers"]["formation"].update(object_seat="first_typed_after_trigger")
    art["relationships"]["offers"]["confidence_floor"]["cue_claim"] = 0.0
    text = LEAD + "Orvik Corporation showed Quill 7 Pro™ to banks.\n\n"
    (rec,) = read(edge(run("d", art, text=text), "orvik corporation", "offers", "quill 7 pro"), text)
    one(rec, producer=RP.PRODUCER_CUE_CLAIM, element=FM.NO_ELEMENT, reason="type_signature", words=None,
        ends=("Orvik Corporation", "Quill 7 Pro™"), support=text[len(LEAD):].strip(), sentence=1,
        basis=FM.MEASURED if weighted else FM.DECLARED_STRENGTH)


def test_a_list_below_its_header_is_supported_across_sentences():
    text = LEAD + "The group sells the following:\n\n• Quill 7 Pro™\n• Vessal Kit™\n• Tessaly Kit™\n\n"
    (rec,) = read(edge(run("d", build_artifact(), text=text), "pellwater corporation", "offers", "vessal kit"), text)
    # the registrant took the subject seat; no word of the list names it
    one(rec, producer=RP.PRODUCER_CUE_CLAIM, element=FM.LIST_HEADER, reason="list_unit", words=["sells"],
        ends=(None, "Vessal Kit™"), support="sells the following:\n\n• Quill 7 Pro™\n• Vessal Kit™",
        sentence=[1, 3], basis=FM.DECLARED_STRENGTH)


@pytest.mark.parametrize("weighted", [False, True])
def test_a_registrant_the_header_names_before_its_cue_is_recorded_there(weighted):
    text = (LEAD + "Pellwater Corporation said that Pellwater Corporation sells the following:\n\n• Quill 7 Pro™\n"
            "• Vessal Kit™\n• Tessaly Kit™\n\n")
    art = seats._artifact() if weighted else build_artifact()
    if weighted:                                    # the registrant is seated by its own weight, with no place
        art["relationship_defaults"]["seat_choice"]["weights"]["filer_unwritten"] = {"value": 1.0}
    rel = edge(run("d", art, text=text), "pellwater corporation", "offers", "vessal kit")
    (rec,) = [r for r in read(rel, text) if r["formation_reason"]["element"] == FM.LIST_HEADER]
    assert rec["endpoint_spans"] == ("Pellwater Corporation", "Vessal Kit™")
    assert rec["support_span"].startswith("Pellwater Corporation sells the following:")


def _bound():
    art = seats._artifact()
    art["relationships"]["is_subsidiary_of"]["anchors"] = [{
        "tokens": ["subsidiaries"], "source": "literal",
        "bind": {"subject": ["nsubj_via_head_verb"], "object": ["enumeration"]}}]
    return art


def _members():
    art = build_artifact()
    rel = art["relationships"]["competes_with"]
    rel["anchors"] = [{"tokens": ["competitors include"], "source": "literal"}]
    rel["formation"].update(enumeration="enabled", co_member_pairs={"COMPANY": "cross"})
    return art


def _enumerated():
    art = build_artifact()
    art["relationships"]["acquired"]["formation"]["enumeration"] = "enabled"
    return art


TWO_BUYERS = "Orvik Corporation and Brisk Corporation acquired Castrel Corporation and Darvale Corporation in {}."


@pytest.mark.parametrize("flow, art, sentence, edge_of, reason", [
    ("d", build_artifact, "Orvik Corporation acquired Castrel Corporation in {}.", ("orvik", "acquired", "castrel"),
     "trigger"),
    ("f", build_artifact, "Orvik Corporation acquired Castrel Corporation in {}.", ("orvik", "acquired", "castrel"),
     "anchor_binder"),
    ("d", _enumerated, TWO_BUYERS, ("orvik", "acquired", "castrel"), "coordinated_subject"),
    ("d", _enumerated, TWO_BUYERS, ("brisk", "acquired", "darvale"), "enumeration"),
    ("d", _members, "Pellwater Corporation competitors include Castrel Corporation, Darvale Corporation and Ferrow "
     "Corporation in {}.", ("castrel", "competes_with", "ferrow"), "co_member_list"),
    ("f", _bound, "Orvik Corporation's subsidiaries include Castrel Corporation and Darvale Corporation in {}.",
     ("orvik", "is_subsidiary_of", "castrel"), "anchor_bind"),
])
def test_a_statement_made_twice_is_recorded_twice(flow, art, sentence, edge_of, reason):
    text = LEAD + sentence.format("March") + "\n\n" + sentence.format("June") + "\n\n"
    subject, predicate, obj = edge_of
    rel = edge(run(flow, art(), text=text), f"{subject} corporation", predicate, f"{obj} corporation")
    recs = [r for r in read(rel, text) if r["formation_reason"]["reason"] == reason]
    assert [r["sentence_index"] for r in recs] == [1, 2]
    assert recs[0]["endpoint_spans"] == recs[1]["endpoint_spans"] and recs[0]["support_span"] == recs[1]["support_span"]


def test_a_list_pair_that_meets_an_edge_written_the_other_way_turns_to_it():
    text = (LEAD + "Ferrow Corporation competes with Castrel Corporation in March.\n\nPellwater Corporation competitors "
            "include Castrel Corporation, Darvale Corporation and Ferrow Corporation in June.\n\n")
    art = _members()
    art["relationships"]["competes_with"]["anchors"].append({"tokens": ["competes with"], "source": "literal"})
    rel = edge(run("d", art, text=text), "castrel corporation", "competes_with", "ferrow corporation")
    assert [(r["formation_reason"]["reason"], r["endpoint_spans"]) for r in read(rel, text)] == [
        (reason, ("Castrel Corporation", "Ferrow Corporation")) for reason in ("trigger", "co_member_list")]


@pytest.mark.parametrize("flow, reason", [("d", "type_signature"), ("f", "typed_offerings_in_span")])
def test_a_cue_met_twice_is_recorded_twice(flow, reason):
    text = SOLD + "Orvik Corporation sells Vessal Kit™ to schools.\n\n"
    rel = edge(run(flow, build_artifact(), text=text), "orvik corporation", "offers", "vessal kit")
    assert [r["sentence_index"] for r in read(rel, text) if r["formation_reason"]["reason"] == reason] == [1, 2]


def test_a_possessive_and_a_compound_met_twice_are_recorded_twice():
    text = OWNED + "Pellwater Corporation's Quill grew.\n\n"
    art = build_artifact()
    art["ontology"]["effective_lists"]["COMMERCIAL_OFFERING"]["master_data"] = "master/probe@test"
    rel = edge(run("d", art, master=MASTER, text=text), "pellwater corporation", "offers", "quill")
    assert [r["sentence_index"] for r in read(rel, text)
            if r["formation_reason"]["element"] == FM.CLITIC] == [1, 2]
    text = COMPOUND + "Larkspan Opal Engine™ sold well.\n\n"
    rel = edge(run("f", seats._compounds("core"), master=seats.MAKER, text=text), "larkspan corporation", "offers", "opal engine")
    assert len([r for r in rel["formations"] if r["formation_reason"]["element"] == FM.COMPOUND]) == 2


# ------------------------------------------------------------------ the relation model

def _propose(monkeypatch, text, scores):
    made = []
    keep = sb._model_formation
    monkeypatch.setattr(sb, "_model_formation", lambda *a, **k: made.append(keep(*a, **k)) or made[-1])
    states = []
    put = sb._emit

    def emitted(**ports):
        states.append(ports)
        return put(**ports)
    monkeypatch.setattr(sb, "_emit", emitted)
    model_step._propose(monkeypatch, text, scores)
    (rel,) = states[-1]["relationship_candidate"]
    return rel, made


def test_a_relation_model_reads_the_sentence_and_names_no_element(monkeypatch):
    text = ["Orvane Corp met Tellmark Inc on Monday.", "Orvane Corp now owns all of Tellmark Inc."]
    rel, made = _propose(monkeypatch, text, {"met": 0.35, "owns": 0.9})
    recs = read(rel, " ".join(text))
    assert rel["formations"] == made and len(recs) == 2
    for rec, sentence, score in zip(recs, (1, 0), (0.9, 0.35)):
        one(rec, producer=RP.PRODUCER_MODEL_PROPOSAL, element=FM.NO_ELEMENT, reason="model_probability", words=None,
            ends=("Orvane Corp", "Tellmark Inc"), support=text[sentence], sentence=sentence, basis=FM.MEASURED,
            confidence=score)


def test_a_model_pair_is_recorded_at_its_mentions_nearest_each_other():
    text = "Orvane Corp said that Orvane Corp met Tellmark Inc before Tellmark Inc closed."
    sent = {"index": 0, "start": 0, "end": len(text), "text": text}

    def obj(name):
        ats = [i for i in range(len(text)) if text.startswith(name, i)]
        return NS(object_id=name, attributes={"surface": name, "all_spans": [(i, i + len(name)) for i in ats]})
    state = NS(has=lambda _p: True, one=lambda _p: {"sentences": [sent]})
    ends = [sb._model_formation(state, sent, obj(a), obj(b), 0.7)["endpoint_spans"]
            for a, b in (("Orvane Corp", "Tellmark Inc"), ("Tellmark Inc", "Orvane Corp"))]
    assert ends == [{"subject": [22, 33], "object": [38, 50]}, {"subject": [38, 50], "object": [22, 33]}]


def test_the_same_reading_again_is_recorded_and_adds_no_support(monkeypatch):
    rel, made = _propose(monkeypatch, ["Orvane Corp met Tellmark Inc on Monday."], {"met": (0.48, 0.73)})
    assert [f["confidence"] for f in rel["formations"]] == [0.48, 0.73] and rel["support"] == 1


def test_the_other_order_of_an_undirected_pair_joins_the_edge_with_its_seats_turned(monkeypatch):
    def hit(_label, score):
        ends = ("Orvane Corp", "Tellmark Inc") if score > 0.5 else ("Tellmark Inc", "Orvane Corp")
        return {"label": "competes with", "score": score, "head_text": ends[0], "tail_text": ends[1]}
    monkeypatch.setattr(model_step, "_hit", hit)
    text = ["Orvane Corp met Tellmark Inc on Monday."]
    rel, made = _propose(monkeypatch, text, {"met": (0.8, 0.45)})
    assert (rel["subject"], rel["predicate"], len(made)) == ("default:orvane corp", "competes_with", 2)
    assert [(r["confidence"], r["endpoint_spans"]) for r in read(rel, text[0])] == [
        (0.8, ("Orvane Corp", "Tellmark Inc")), (0.45, ("Orvane Corp", "Tellmark Inc"))]


def test_a_pair_two_windows_hold_is_recorded_from_each(monkeypatch):
    keep = sb._window_decision
    monkeypatch.setattr(sb, "_window_decision", lambda *a, **k: (1, {}) if a[4] == "model_proposal" else keep(*a, **k))
    rel, made = _propose(monkeypatch, ["Orvane Corp met Tellmark Inc on Monday.", "Tellmark Inc grew."], {"met": 0.8})
    assert rel["formations"] == made and len(made) == 2 and rel["support"] == 1


def test_a_model_pair_across_sentences_is_supported_by_the_stretch_it_read():
    first, second = "Orvane Corp grew.", "It owns Tellmark Inc."
    sents = [{"index": 0, "start": 0, "end": 17, "text": first}, {"index": 1, "start": 18, "end": 39, "text": second}]

    def obj(name, at):
        return NS(object_id=name, attributes={"surface": name, "all_spans": [(at, at + len(name))]})
    state = NS(has=lambda _p: True, one=lambda _p: {"sentences": sents})
    rec = sb._model_formation(state, sents[0], obj("Orvane Corp", 0), obj("Tellmark Inc", 26), 0.7, sents,
                              (1, {"subject": 0, "object": 1}))
    assert rec["support_span"] == [0, 39] and rec["sentence_index"] == [0, 1]
    assert rec["endpoint_spans"] == {"subject": [0, 11], "object": [26, 38]}


def test_a_model_pair_of_two_list_members():
    text = "Rivals are Castrel Corp, Darvale Corp and Ferrow Corp."
    state = sb.FlowState()
    sent = {"index": 0, "start": 0, "end": len(text), "text": text}
    state.put("layout_document", [{"text": text, "sentences": [sent]}])
    objs = [sb.TypedObject(object_id=f"default:{n.lower()}", markers=sb.MarkerArray(), attributes={
        "surface": n, "span": (text.index(n), text.index(n) + len(n)),
        "all_spans": [(text.index(n), text.index(n) + len(n))]}) for n in ("Castrel Corp", "Darvale Corp", "Ferrow Corp")]
    rel = sb._tag_co_member(state, _step("enrich_relation_model"),
                            complete_bundle(build_artifact()), sent=sent, head=objs[0], tail=objs[1],
                            subject_id=objs[0].object_id, object_id=objs[1].object_id, predicate="competes_with",
                            score=0.8, source="relation_model", gap=", ", offered=objs)
    (rec,) = read(rel, text)
    one(rec, producer=RP.PRODUCER_MODEL_PROPOSAL, element=FM.NO_ELEMENT, reason="co_member_pair", words=None,
        ends=("Castrel Corp", "Darvale Corp"), support=text, sentence=0, basis=FM.MEASURED, confidence=0.8)


# ------------------------------------------------------------------ rows and assertions

@pytest.mark.parametrize("strength", [0.3, 0.7])
def test_an_officer_table_row_states_its_relationships_strength(strength):
    art = build_artifact()
    art["relationships"]["leads"] = _predicate("A company leads another.", "COMPANY", "leads", kind="standard",
                                               anchors=("chair",), role="object")
    art["relationships"]["leads"]["signal_strength"] = strength
    text = "Name Title\nOrla Venn\nChair and Director\nend."
    at = text.index("Orla")
    span = [at, text.index("\nend")]
    layout = {"text": text, "sentences": [{"index": 0, "start": 0, "end": len(text), "text": text}],
              "officer_table_claims": [{"name": "Orla Venn", "token": "chair", "span": span}]}
    state = sb.FlowState()
    state.put("layout_document", [layout])
    venn, filer = (sb.TypedObject(object_id=f"default:{n}", markers=sb.MarkerArray(), attributes={"surface": n})
                   for n in ("orla venn", "pellwater"))
    rels = []
    for _ in range(2):                                   # the second time the row meets the edge it formed
        sb._seat_officer_table_rows(state, _step("extract_relationships_trigger"),
                                    complete_bundle(art), layout=layout, canonical={venn.object_id: venn},
                                    protagonist=filer, by_triple={(r["subject"], r["predicate"], r["object"]): r
                                                                  for r in rels}, rels=rels)
    (rel,) = rels
    assert rel["support"] == 2 and len(rel["formations"]) == 2 and rel["confidence"] == strength
    for rec in read(rel, text):
        one(rec, producer=RP.PRODUCER_ANCHOR, element=FM.TABLE_CELL, reason="officer_table",
            words=["Chair"], ends=("Orla Venn", None),
            support="Orla Venn\nChair and Director", sentence=0, basis=FM.DECLARED_STRENGTH, confidence=strength)
    assert rel["formations"][0]["element"]["tokens"] == ["chair"]


def test_an_asserted_relationship_quotes_its_support_and_has_no_confidence(tmp_path):
    state = agentic._run(tmp_path, agentic.FULLER_TEXT, agentic._Backend(
        [agentic.FULLER, agentic.TARGET], agentic.FULLER, agentic.WE_SENTENCE))
    (rel,) = state.get("admitted_relationship")
    (rec,) = read(rel, agentic.FULLER_TEXT)
    one(rec, producer=RP.PRODUCER_AGENTIC_PROPOSAL, element=FM.NO_ELEMENT, reason="agentic_assertion", words=None,
        ends=(None, agentic.TARGET), support=agentic.WE_SENTENCE, sentence=1, basis=FM.UNDECLARED)


@pytest.mark.parametrize("quote", [agentic.WE_SENTENCE, "nothing the text says"])
def test_a_relationship_asserted_twice_is_recorded_twice(tmp_path, monkeypatch, quote):
    import json

    class Twice(agentic._Backend):
        def complete(self, prompt, **kw):
            body = json.loads(super().complete(prompt, **kw).text)
            body["relationships"] *= 2
            return agentic._Result(json.dumps(body))
    seen = []
    keep = agentic_bindings._assertion_formation
    monkeypatch.setattr(agentic_bindings, "_assertion_formation", lambda *a, **k: seen.append(keep(*a, **k)) or seen[-1])
    state = agentic._run(tmp_path, agentic.FULLER_TEXT, Twice([agentic.FULLER, agentic.TARGET], agentic.FULLER, quote))
    rels = state.get("relationship_candidate")
    assert len(seen) == 2 and [f["support_span"] for r in rels for f in r["formations"]] == [
        f["support_span"] for f in seen]


# ------------------------------------------------------------------ the record itself

def _rec(**over):
    return FM.record(**{**dict(producer="anchor", element=FM.ANCHOR_TOKEN, reason="trigger", confidence=0.3,
                               basis=FM.DECLARED_STRENGTH, support_span=(0, 9), sentence_index=0, subject=(0, 2),
                               object=(6, 9), spans=((3, 5),), tokens=("met",)), **over})


def test_an_unknown_element_or_basis_is_refused():
    for bad in ({"element": "verb"}, {"basis": "guessed"}):
        with pytest.raises(ValueError):
            _rec(**bad)


def test_a_record_keeps_no_number_nobody_measured_and_no_empty_place():
    assert _rec(basis=FM.UNDECLARED)["confidence"] is None and _rec(confidence=None)["confidence"] is None
    assert _rec(spans=[None, (3, 5)], tokens=["", "met"])["element"] == {"spans": [[3, 5]], "tokens": ["met"]}
    unplaced = _rec(subject=None, spans=((3, 5), (6, 9)))
    (rec,) = FM.moved([unplaced], lambda s: None if s[0] == 6 else s, tuple)
    assert rec["endpoint_spans"] == {"subject": None, "object": None} and rec["element"]["spans"] == [[3, 5]]


def test_two_edges_that_become_one_keep_every_record():
    kept, other = {"confidence": 0.9}, {"confidence": 0.3}
    FM.add(kept, _rec(reason="a"))
    FM.add(other, _rec(reason="b"))
    RP.merge(kept, other)
    assert [f["formation_reason"]["reason"] for f in kept["formations"]] == ["a", "b"]


def test_spans_move_to_document_offsets_with_the_edge():
    (rec,) = FM.moved([_rec()], lambda s: None if s[0] == 6 else (s[0] + 10, s[1] + 10), lambda s: (s[0], s[1] + 1))
    assert rec["support_span"] == [0, 10] and rec["element"]["spans"] == [[13, 15]]
    assert rec["endpoint_spans"] == {"subject": [10, 12], "object": None}


def test_every_shipped_span_is_in_document_offsets():
    """The layout step writes clauses into its copy of the text; the records are mapped back as the edge's span is."""
    state = NS(has=lambda _p: True, one=lambda _p: {"inserted_blocks": [(0, 5)]})
    rel = {"formations": [_rec(support_span=(5, 9), subject=(5, 6), object=(2, 4), spans=((6, 7),))]}
    (out,) = sb._stamp_document_spans(state, entities=(), rels=[rel])
    (rec,) = out["formations"]
    assert rec["support_span"] == [0, 4] and rec["element"]["spans"] == [[1, 2]]
    assert rec["endpoint_spans"] == {"subject": [0, 1], "object": None}     # text the engine wrote has no place
    assert rel["formations"][0]["support_span"] == [5, 9]                   # the candidate's own record stands


def _row_layout(row, clause, **sentence):
    """A document of one table row, and the layout step's copy of it with ``clause`` written after the name line."""
    record = "Orvik Corporation reported.\n" + row + "\nEnd."
    at = record.index("\n", record.index(row)) + 1
    text = record[:at] + clause + "\n" + record[at:]
    source = (record.index(row), record.index(row) + len(row))
    written = {"index": 2, "start": at, "end": at + len(clause), "text": clause, "synthetic": "signature_block",
               "source_span": source, **sentence}
    return record, text, source, {"text": text, "record": record, "sentences": [written],
                                  "inserted_blocks": [(at, at + len(clause) + 1)]}


def _placed(layout, **spans):
    state = NS(has=lambda _p: True, one=lambda _p: layout)
    (out,) = sb._stamp_document_spans(state, entities=(), rels=[{"formations": [_rec(**spans)]}])
    return out["formations"][0]


def test_a_reading_of_a_written_sentence_is_placed_in_the_row_it_was_written_from():
    """The layout step writes "Dana Quillon holds a position at Orvik Corporation." for a row; the row is the evidence."""
    row, clause = "Dana Quillon\n51\nChairman", "Dana Quillon holds a position at Orvik Corporation."
    record, text, source, layout = _row_layout(row, clause)
    at = text.index(clause)

    def said(words):
        return (at + clause.index(words), at + clause.index(words) + len(words))
    rec = _placed(layout, support_span=(at, at + len(clause)), subject=said("Dana Quillon"),
                  object=said("Orvik Corporation"), spans=(said("position"),), tokens=("position",))
    assert record[slice(*rec["support_span"])] == row
    assert record[slice(*rec["endpoint_spans"]["subject"])] == "Dana Quillon"
    # the row does not write the company or the word: neither has a place, though the document names the company above
    assert rec["endpoint_spans"]["object"] is None and rec["element"] == {"spans": [], "tokens": ["position"]}
    # the row as the layout copy holds it, with the written sentence inside it, is the row
    start = text.index(row.split("\n")[0])
    rec = _placed(layout, support_span=(start, text.index("Chairman") + len("Chairman")), subject=None, spans=())
    assert tuple(rec["support_span"]) == source and rec["endpoint_spans"]["subject"] is None
    # a support that starts before the row keeps the text before it, and still ends with the row
    assert _placed(layout, support_span=(0, at + len(clause)), subject=None, spans=())["support_span"] == [0, source[1]]


def test_a_name_the_row_writes_twice_and_a_written_sentence_with_no_row_have_no_place():
    clause = "Dana Quillon holds a position at Orvik Corporation."
    record, text, source, layout = _row_layout("/s/ Dana Quillon\nDana Quillon, Chairman", clause)
    at = text.index(clause)
    spans = dict(support_span=(at, at + len(clause)), subject=(at, at + len("Dana Quillon")), spans=())
    rec = _placed(layout, **spans)
    assert tuple(rec["support_span"]) == source and rec["endpoint_spans"]["subject"] is None
    layout["sentences"][0]["source_span"] = None
    rec = _placed(layout, **spans)
    assert rec["support_span"] is None and rec["endpoint_spans"]["subject"] is None


def test_a_reading_nothing_supports_has_no_sentence_and_an_edge_without_records_gets_none():
    sentences = [{"index": 0, "start": 0, "end": 9}, {"index": 1, "start": 10, "end": 20}]
    assert FM.sentence_range(None, sentences) is None and FM.sentence_range((30, 40), sentences) is None
    # a span that ends where a sentence starts is not in it
    assert FM.sentence_range((0, 10), sentences) == 0 and FM.sentence_range((9, 12), sentences) == 1
    assert FM.hull([None]) is None and FM.hull([(4, 5), None, (1, 2)]) == [1, 5]
    bare, kept = {"predicate": "acquired"}, {"predicate": "acquired"}
    FM.join(kept, bare)
    FM.stamp_votes(bare, {}, ())
    assert bare == kept == {"predicate": "acquired"}
