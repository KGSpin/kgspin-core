"""What an edge says of its own evidence: never below 0, the strongest formation in front, no confidence nobody stated,
and what a hierarchy's parent rests on. Every name is invented; no model is loaded but the parser.
"""

from __future__ import annotations

import pytest

from kgspin_core.capabilities.relationship_sources import is_proposal
from kgspin_core.flow import _formations as FM
from kgspin_core.flow import _reading_worth as RW
from kgspin_core.flow import _rel_producers as RP
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.native_bundle import MalformedArtifact, NativeBundle
from kgspin_core.flow.state import FlowState
from tests.flow import test_fan_out_reads_seats_as_discovery as seats
from tests.flow.test_every_formation_records_its_evidence import SOLD, edge
from tests.flow.test_prd139_embedded_master_flow import run
from tests.unit import test_bug1070_agentic_subject_seat_20261204 as agentic
from tests._starting_values import complete_bundle, with_starting_values

def _rec(producer="cue_claim", confidence=0.5, sentence=0, reason="type_signature", element=FM.CUE_TOKENS, **over):
    return FM.record(**{**dict(producer=producer, element=element, reason=reason, confidence=confidence,
                               basis=FM.UNDECLARED if confidence is None else FM.MEASURED, support_span=(0, 9),
                               sentence_index=sentence, subject=(0, 2), object=(6, 9)), **over})


# ------------------------------------------------------------------ never below 0


PRICED = {"confidence_floor": dict.fromkeys(("anchor", "construction", "cue_claim", "model_proposal",
                                              "agentic_proposal"), 0.0),
          "contradictors": [{"tokens": ["formerly"]}],
          "seat_choice": {"weights": {"contradictor": {"value": 0.5}, "sentence_distance": {"value": 0.5}}}}


def _rel(confidence, evidence="Lorem supplies Ipsum.", apart=0, **over):
    return {"subject": "d:lorem", "predicate": "acquired", "object": "d:ipsum", "confidence": confidence,
            "evidence": evidence, "evidence_source": "anchor", RP.SENTENCES_APART_KEY: apart, **over}


def _judged(rel, **fields):
    """An edge with no reading records, judged on its producers' confidences and its own quote."""
    art = seats._artifact()
    art["relationships"]["acquired"].update({**PRICED, **fields})
    if "mass" in art["relationships"]["acquired"]["confidence_floor"]:
        art["relationships"]["acquired"]["evidence_weights"] = {p: {"value": w} for p, w in WEIGHTS.items()}
    return RW.Judge(FlowState(), complete_bundle(art), {"acquired"}).judge(rel)


@pytest.mark.parametrize("confidence, evidence, apart, worth, stands", [
    (0.9, "Lorem supplies Ipsum.", 0, 0.9, True),
    (0.9, "Lorem formerly supplied Ipsum.", 0, 0.4, True),
    (0.3, "Lorem formerly supplied Ipsum.", 0, 0.0, False),
    (0.5, "Lorem formerly supplied Ipsum.", 0, 0.0, False),
    (0.9, "Lorem supplies Ipsum.", 2, 0.0, False),
    (0.6, "Lorem formerly supplied Ipsum.", 1, 0.0, False),
    (0.0, "Lorem supplies Ipsum.", 0, 0.0, True),           # 0 with nothing against it is compared as it is
    (0.0, "Lorem formerly supplied Ipsum.", 0, 0.0, False)])
def test_what_speaks_against_a_reading_stops_at_zero_and_a_spent_reading_clears_no_floor(confidence, evidence, apart,
                                                                                         worth, stands):
    (j,) = _judged(_rel(confidence, evidence, apart))
    assert (j.worth, j.stands, j.confidence) == (worth, stands, confidence)


def test_the_summed_mass_stops_at_zero():
    (j,) = judged = _judged(_rel(0.4, apart=3, producers={"anchor": 0.4}), confidence_floor={"mass": 0.0})
    mass, (row,) = RP.collapse(judged)
    assert mass == row["mass"] == 0.0 and row["against"] == {"sentence_distance": 1.5}      # what it says is recorded whole
    assert not RP.admitted(mass, 0.0) and not j.stands


# ------------------------------------------------------------------ the headline


WEIGHTS = {"anchor": 1.0, "bind": 1.0, "cue_claim": 1.0, "embedded_master": 1.0, "model_proposal": 0.6,
           "construction": 1.0, "agentic_proposal": 0.6}


def _front(records, signal_strength):
    rel = _rel(0.5, formations=records)
    RW.stamp(rel, _judged(rel, confidence_floor={"mass": 0.0}, signal_strength=signal_strength))
    return RP.headline(rel)


@pytest.mark.parametrize("records, head", [
    # a model sure of itself weighs less than a cue at half strength
    ([_rec("model_proposal", 0.7), _rec("cue_claim", 0.5)], 1),
    ([_rec("model_proposal", 0.9), _rec("cue_claim", 0.5)], 0),
    ([_rec("cue_claim", 0.5), _rec("cue_claim", 0.8)], 1),
    ([_rec("cue_claim", 0.5), _rec("cue_claim", 0.5)], 0),                # a tie: the earlier reading
    ([_rec("cue_claim", 0.5), _rec("anchor", 0.5)], 1),                   # a tie: the earlier producer
    ([_rec("cue_claim", 0.5), _rec("agentic_proposal", None)], 1),        # an assertion states none: judged in full
    ([_rec("cue_claim", 0.9, sentence=[0, 1]), _rec("cue_claim", 0.7)], 1),        # two sentences cost 0.5
    ([], None)])
def test_the_headline_is_the_formation_worth_most(records, head):
    assert _front(records, signal_strength=1.0) == head


def test_only_an_assertion_may_state_no_confidence():
    assert RP.judged_at("anchor", 0.0) == (0.0, "carried")
    assert RP.judged_at("agentic_proposal", None) == (RP.UNSTATED, FM.UNDECLARED)
    with pytest.raises(ValueError, match="anchor"):
        RP.judged_at("anchor", None)


def test_the_headline_is_copied_whole_with_its_confidence_as_carried():
    cue = _rec("cue_claim", 0.5)
    rel = {"confidence": 0.7, "evidence_source": "model_proposal", "source": "hmodule", "evidence": "the first quote",
           "formations": [_rec("model_proposal", 0.7), cue]}
    got = RP.with_headline(rel, 1)
    assert {k: got[k] for k in cue} == cue and got["confidence"] == 0.5
    assert got["evidence_source"] == "cue_claim" and got["evidence"] == "the first quote"
    assert rel["confidence"] == 0.7                                       # a copy
    assert RP.with_headline(rel, None) == rel


@pytest.mark.parametrize("producer, source", [("bind", "anchor"), ("embedded_master", "anchor"),
                                              ("cue_claim", "cue_claim"), ("model_proposal", "model_proposal"),
                                              ("construction", "construction"),
                                              ("agentic_proposal", "agentic_proposal")])
def test_a_headline_names_its_own_evidence_source(producer, source):
    assert RP.with_headline({"formations": [_rec(producer)]}, 0)["evidence_source"] == source


def _summed(art, predicate):
    art["relationships"][predicate].update(evidence_weights={p: {"value": w} for p, w in WEIGHTS.items()},
                                           confidence_floor={"mass": 0.1})
    return art


@pytest.mark.parametrize("summed", [True, False])
def test_every_admitted_edge_carries_its_headline_whole(summed):
    art = _summed(seats._artifact(), "offers") if summed else seats._artifact()
    rel = edge(run("d", art, text=SOLD), "orvik corporation", "offers", "vessal kit")
    assert len(rel["formations"]) > 1
    best = max((f for f in rel["formations"] if f["stands"]), key=lambda f: f["worth"])
    # whole, in document offsets, with the votes it cast
    assert {k: rel[k] for k in best} == best
    assert SOLD[slice(*rel["support_span"])].startswith("Orvik Corporation sells")
    assert rel["decision"]["score"] == rel["confidence"]


# ------------------------------------------------------------------ a confidence nobody stated


def test_an_llms_assertion_states_no_confidence(tmp_path):
    state = agentic._run(tmp_path, agentic.FULLER_TEXT, agentic._Backend(
        [agentic.FULLER, agentic.TARGET], agentic.FULLER, agentic.WE_SENTENCE))
    (rel,) = state.get("admitted_relationship")
    assert rel["confidence"] is None and rel["confidence_basis"] == FM.UNDECLARED
    assert rel["evidence_source"] == rel["formations"][0]["producer"] == "agentic_proposal"
    assert "score" not in {k for k, v in rel["decision"].items() if v is not None}


def test_a_floor_per_source_judges_an_assertion_in_full():
    rel = _rel(None, confidence_basis=FM.UNDECLARED, evidence_source="agentic_proposal")
    assert RP.on_a_source_floor(rel) == 1.0
    assert RP.on_a_source_floor(_rel(None)) is None and RP.on_a_source_floor(_rel(0.4)) == 0.4


def test_a_summed_floor_weighs_an_undeclared_confidence_in_full():
    producer = "agentic_proposal"
    rel = _rel(None, confidence_basis=FM.UNDECLARED, evidence_source=producer)
    RP.corroborate(rel, producer, 0.4)                                    # the same producer again, now with a number
    mass, (only,) = RP.collapse(_judged(rel, confidence_floor={"mass": 0.1}))
    assert mass == WEIGHTS[producer] and only["confidence"] == 1.0


def test_an_undeclared_edge_a_contradictor_reduces_still_states_none():
    rel = _rel(None, "Lorem formerly supplied Ipsum.", confidence_basis=FM.UNDECLARED,
               evidence_source="agentic_proposal")
    (j,) = _judged(rel)
    assert (j.confidence, j.worth, j.stands) == (1.0, 0.5, True)
    assert rel["confidence"] is None


def test_a_number_that_joins_an_undeclared_edge_is_carried_and_the_record_keeps_who_stated_none():
    rel = _rel(None, confidence_basis=FM.UNDECLARED)
    RP.carry_stronger(rel, None)
    assert rel["confidence"] is None and RP.undeclared(rel)
    RP.carry_stronger(rel, 0.4)
    assert rel["confidence"] == 0.4 and not RP.undeclared(rel) and rel["producers"] == {"anchor": None}
    RP.carry_stronger(rel, 0.3)
    assert rel["confidence"] == 0.4


def test_a_trigger_word_that_repeats_a_table_rows_edge_gives_it_its_number(monkeypatch):
    text = "Pellwater Limited reported results.\n\n" + OTHER
    found = edge(seats.run("f", text), "castrel corporation", "is_subsidiary_of", "orvik corporation")
    row = {k: found[k] for k in ("subject", "predicate", "object", "evidence")}
    row.update(evidence_source="anchor", confidence=None, confidence_basis=FM.UNDECLARED, support=1, sentence_index=1)
    monkeypatch.setattr(sb, "_wire_by_triple",
                        lambda state: {(row["subject"], row["predicate"], row["object"]): row})
    seats.run("f", text)
    assert row["support"] == 2 and row["confidence"] == found["confidence"] and not RP.undeclared(row)


# ------------------------------------------------------------------ what a hierarchy's parent rests on


def _own(span):
    return tuple(span) == (6, 9)


@pytest.mark.parametrize("records, parent, kinds", [
    ([_rec("anchor", 0.3)], "object", ["self_reference"]),
    ([_rec("anchor", 0.3)], "subject", []),
    ([_rec("anchor", 0.3, object=None)], "object", []),                   # nothing wrote the parent there
    ([_rec("anchor", None, element=FM.TABLE_CELL, object=None)], "object", ["structured_field"]),
    ([_rec("anchor", 0.3, object=(3, 5)), _rec("anchor", None, element=FM.TABLE_CELL)], "object",
     ["self_reference", "structured_field"]),
    ([], "object", [])])
def test_the_kinds_of_evidence_a_parent_rests_on(records, parent, kinds):
    assert FM.hierarchy_evidence(records, parent, _own) == kinds


OWN = "Our wholly owned subsidiary is Castrel Corporation.\n\n"
OTHER = "Orvik Corporation's wholly owned subsidiary is Castrel Corporation.\n\n"


@pytest.mark.parametrize("flow, sentence, declared, parent, kinds", [
    ("d", OWN, True, "pellwater limited", ["self_reference"]),
    ("f", OWN, True, "pellwater limited", ["self_reference"]),
    ("f", OWN, False, "pellwater limited", None),
    ("f", OTHER, True, "orvik corporation", None)])
def test_an_edge_names_what_its_parent_rests_on(flow, sentence, declared, parent, kinds):
    art = seats._artifact()
    if declared:
        art["relationships"]["is_subsidiary_of"]["hierarchy"] = {"parent_seat": "object"}
    rel = edge(seats.run(flow, "Pellwater Limited reported results.\n\n" + sentence, artifact=art),
               "castrel corporation", "is_subsidiary_of", parent)
    assert rel.get("hierarchy_evidence") == kinds


# ------------------------------------------------------------------ a construction and an assertion by their own names


@pytest.mark.parametrize("source, proposal", [("model_proposal", True), ("agentic_proposal", True), ("anchor", False),
                                              ("construction", False), ("cue_claim", False), (None, False)])
def test_only_a_model_and_an_llm_propose_an_edge_no_word_states(source, proposal):
    assert is_proposal({"evidence_source": source}) is proposal


@pytest.mark.parametrize("slot, cell", [("confidence_floor", "construction"), ("confidence_floor", "agentic_proposal"),
                                        ("evidence_weights", "construction"), ("evidence_weights", "agentic_proposal")])
def test_a_bundle_that_leaves_a_producer_out_is_refused_by_its_name(slot, cell):
    art = _summed(seats._artifact(), "offers")
    if slot == "confidence_floor":
        art["relationships"]["offers"].pop("evidence_weights")
        art["relationships"]["offers"]["confidence_floor"] = dict.fromkeys(
            ("anchor", "construction", "cue_claim", "model_proposal", "agentic_proposal"), 0.3)
    art = with_starting_values(art)
    art["relationships"]["offers"][slot].pop(cell)
    with pytest.raises(MalformedArtifact, match=rf"relationships\.offers\.{slot}\b.*{cell}"):
        NativeBundle(art)


@pytest.mark.parametrize("settings, sentence, admitted", [
    ({}, "Orvik Corporation shrank; Harvell Corporation grew and acquired it.", False),
    ({"refuse_cross_clause": False}, "Orvik Corporation shrank; Harvell Corporation grew and acquired it.", True),
    ({}, "Orvik Corporation joined Harvell Corporation.", False),
    ({"require_cue_in_clause": False}, "Orvik Corporation joined Harvell Corporation.", True),
    ({}, "Orvik Corporation shrank whereas Harvell Corporation acquired a plant.", True),
    ({"clause_separators": ["whereas"]},
     "Orvik Corporation shrank whereas Harvell Corporation acquired a plant.", False),
    ({"clause_separators": ["and"]}, "Orvik Corporation shrank and Harvell Corporation acquired a plant.", True),
    ({"clause_separators": ["and"], "bare_and_is_a_boundary": True},
     "Orvik Corporation shrank and Harvell Corporation acquired a plant.", False)])
def test_the_licensing_window_reads_its_declared_settings(settings, sentence, admitted):
    from kgspin_core.execution import _licensing_clause_window as LW
    art = seats._artifact()
    art["relationships"]["acquired"]["precision"] = {"licensing_cue": {
        "enabled": "enabled", "cue_window_tokens": 4, "inversion_cues": [], **settings}}
    policy = LW.policy_from_bundle(complete_bundle(art), "acquired")
    word = "acquired" if "acquired" in sentence else "elsewhere"
    at = sentence.find(word) if word in sentence else len(sentence) + 5
    names = [[sentence.index(n), sentence.index(n) + len(n)] for n in ("Orvik Corporation", "Harvell Corporation")]
    reading = _rec("anchor", element=FM.ANCHOR_TOKEN, spans=[[at, at + len(word)]], subject=names[0], object=names[1])
    assert (RW.licence(reading, sentence, 0, policy) is None) is admitted
