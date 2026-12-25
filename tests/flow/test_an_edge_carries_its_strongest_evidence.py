"""What an edge says of its own evidence: never below 0, the strongest formation in front, no confidence nobody stated,
and what a hierarchy's parent rests on. Every name is invented; no model is loaded but the parser.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.flow import _formations as FM
from kgspin_core.flow import _rel_producers as RP
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.state import FlowState
from tests.flow import test_fan_out_reads_seats_as_discovery as seats
from tests.flow.test_every_formation_records_its_evidence import SOLD, edge
from tests.flow.test_prd139_embedded_master_flow import run
from tests.unit import test_bug1070_agentic_subject_seat_20261204 as agentic

ADMIT = CompiledStep(0, CAPABILITIES["admit"], (), {})


def _rec(producer="cue_claim", confidence=0.5, sentence=0, reason="type_signature", element=FM.CUE_TOKENS, **over):
    return FM.record(**{**dict(producer=producer, element=element, reason=reason, confidence=confidence,
                               basis=FM.UNDECLARED if confidence is None else FM.MEASURED, support_span=(0, 9),
                               sentence_index=sentence, subject=(0, 2), object=(6, 9)), **over})


# ------------------------------------------------------------------ never below 0


@pytest.fixture
def priced(monkeypatch):
    """A relationship whose contradictor ("formerly") and sentence distance each weigh 0.5."""
    monkeypatch.setattr(sb, "_seat_spec_of", lambda bundle, predicate: NS(
        weights={"contradictor": 0.5, "sentence_distance": 0.5}))
    monkeypatch.setattr(sb, "_seat_decl", lambda bundle, predicate: {"contradictors": ["formerly"]})


def _rel(confidence, evidence="Lorem supplies Ipsum.", apart=0, **over):
    return {"subject": "d:lorem", "predicate": "supplies", "object": "d:ipsum", "confidence": confidence,
            "evidence": evidence, "evidence_source": "anchor", RP.SENTENCES_APART_KEY: apart, **over}


@pytest.mark.parametrize("confidence, evidence, apart, judged, spent", [
    (0.9, "Lorem supplies Ipsum.", 0, 0.9, False),
    (0.9, "Lorem formerly supplied Ipsum.", 0, 0.4, False),
    (0.3, "Lorem formerly supplied Ipsum.", 0, 0.0, True),
    (0.5, "Lorem formerly supplied Ipsum.", 0, 0.0, True),
    (0.9, "Lorem supplies Ipsum.", 2, 0.0, True),
    (0.6, "Lorem formerly supplied Ipsum.", 1, 0.0, True),
    (0.0, "Lorem supplies Ipsum.", 0, 0.0, False),          # 0 with nothing against it is compared as it is
    (0.0, "Lorem formerly supplied Ipsum.", 0, 0.0, True)])
def test_a_reduction_stops_at_zero_and_says_that_it_spent_the_edge(priced, confidence, evidence, apart, judged, spent):
    rel = _rel(confidence, evidence, apart)
    assert sb._judged_confidence(None, rel) == (judged, spent)
    value = sb._contradicted_confidence(FlowState(), ADMIT, None, rel, confidence)
    assert sb._distanced_confidence(FlowState(), ADMIT, None, rel, value) == judged


@pytest.mark.parametrize("evidence, floor, admitted", [
    ("Lorem supplies Ipsum.", 0.0, True), ("Lorem formerly supplied Ipsum.", 0.0, False),
    ("Lorem formerly supplied Ipsum.", 0.4, False)])
def test_an_edge_a_reduction_spent_clears_no_floor(priced, monkeypatch, evidence, floor, admitted):
    monkeypatch.setattr(sb, "_rel_confidence_floors", lambda bundle: {"supplies": {"anchor": floor}})
    from tests._native_bundle_double import minimal_native_bundle
    from kgspin_core.algebra.calibration import Calibrator
    from kgspin_core.capabilities.contracts import Graduation
    state = FlowState()
    state.put("entity_candidate", [])
    rel = _rel(0.3 if "formerly" in evidence else 0.0, evidence)
    state.put("relationship_candidate", [rel])
    step = CompiledStep(0, CAPABILITIES["admit"], (), {}, graduation=Graduation(min_rel_support=0))
    monkeypatch.setattr(sb, "_seat_family_gate", lambda *a, **k: [rel])
    sb.admit(state, step, NS(services={"bundle": minimal_native_bundle(), "calibrator": Calibrator({})}))
    refused = [e for e in state.signals.events if e.mechanism == "rel_confidence_floor" and e.outcome == "refused"
               and e.inputs.get("subject") == "d:lorem"]
    assert bool(refused) is not admitted
    assert not refused or refused[0].inputs["score"] == 0.0


def test_the_summed_mass_stops_at_zero():
    rel = {**_rel(0.4, apart=3), "producers": {"anchor": 0.4}}
    mass, contributors = RP.collapse(rel, {"anchor": 1.0}, strength_declared=True, distance_weight=0.5)
    assert mass == 0.0 and contributors[-1]["part"] == -1.5       # what the distance says is recorded whole
    assert not RP.admitted(mass, 0.0)


# ------------------------------------------------------------------ the headline


WEIGHTS = {"anchor": 1.0, "bind": 1.0, "cue_claim": 1.0, "embedded_master": 1.0, "model_proposal": 0.6,
           "construction": 1.0, "agentic_proposal": 0.6}


@pytest.mark.parametrize("records, head", [
    # a model sure of itself weighs less than a cue at half strength
    ([_rec("model_proposal", 0.7), _rec("cue_claim", 0.5)], 1),
    ([_rec("model_proposal", 0.9), _rec("cue_claim", 0.5)], 0),
    ([_rec("cue_claim", 0.5), _rec("cue_claim", 0.8)], 1),
    ([_rec("cue_claim", 0.5), _rec("cue_claim", 0.5)], 0),                # a tie: the earlier reading
    ([_rec("cue_claim", 0.5), _rec("anchor", 0.5)], 1),                   # a tie: the earlier producer
    ([_rec("cue_claim", 0.9), _rec("anchor", None)], 1),                  # nobody stated a confidence: full strength
    ([_rec("cue_claim", 0.9, sentence=[0, 1]), _rec("cue_claim", 0.7)], 1),        # two sentences cost 0.3
    ([], None)])
def test_the_headline_is_the_formation_worth_most(records, head):
    assert RP.headline({"formations": records}, WEIGHTS, strength_declared=True, distance_weight=0.3) == head


def test_a_strength_no_bundle_declared_is_weighed_in_full():
    records = [_rec("cue_claim", 0.9), _rec("anchor", 0.0)]
    assert RP.headline({"formations": records}, WEIGHTS, strength_declared=False) == 1
    assert RP.headline({"formations": records}, WEIGHTS, strength_declared=True) == 0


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
def test_only_an_edge_judged_on_its_summed_mass_carries_a_headline(summed):
    art = _summed(seats._artifact(), "offers") if summed else seats._artifact()
    rel = edge(run("d", art, text=SOLD), "orvik corporation", "offers", "vessal kit")
    assert len(rel["formations"]) > 1
    if not summed:
        assert "formation_reason" not in rel and "support_span" not in rel
        return
    best = max(rel["formations"], key=lambda f: f["confidence"])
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


@pytest.mark.parametrize("source, stands_at", [("anchor", 0.0), ("agentic_proposal", 1.0)])
def test_a_floor_per_source_reads_an_undeclared_confidence_by_its_source(source, stands_at):
    rel = _rel(None, confidence_basis=FM.UNDECLARED, evidence_source=source)
    assert RP.on_a_source_floor(rel) == stands_at
    assert RP.on_a_source_floor(_rel(None)) is None and RP.on_a_source_floor(_rel(0.4)) == 0.4


@pytest.mark.parametrize("producer", ["anchor", "agentic_proposal"])
def test_a_summed_floor_weighs_an_undeclared_confidence_in_full(producer):
    rel = _rel(None, confidence_basis=FM.UNDECLARED, evidence_source=producer)
    RP.corroborate(rel, producer, 0.4)                                    # the same producer again, now with a number
    mass, (only,) = RP.collapse(rel, {producer: 0.5}, strength_declared=True)
    assert mass == 0.5 and only["confidence"] == 1.0


def test_an_undeclared_edge_a_contradictor_reduces_still_states_none(priced):
    rel = _rel(None, "Lorem formerly supplied Ipsum.", confidence_basis=FM.UNDECLARED,
               evidence_source="agentic_proposal")
    assert sb._judged_confidence(None, rel) == (0.5, False)
    assert sb._contradicted_confidence(FlowState(), ADMIT, None, rel, 1.0) == 0.5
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


@pytest.mark.parametrize("source, kind", [("construction", "anchor"), ("agentic_proposal", "model_proposal"),
                                          ("anchor", "anchor"), ("cue_claim", "cue_claim"), (None, None)])
def test_a_finer_source_keeps_the_rules_of_its_kind(source, kind):
    assert sb.kind_of({"evidence_source": source}) == kind


@pytest.mark.parametrize("slot, cell", [("confidence_floor", "construction"), ("confidence_floor", "agentic_proposal"),
                                        ("evidence_weights", "construction"), ("evidence_weights", "agentic_proposal")])
def test_a_bundle_that_leaves_a_producer_out_is_refused_by_its_name(slot, cell):
    art = _summed(seats._artifact(), "offers")
    if slot == "confidence_floor":
        art["relationships"]["offers"].pop("evidence_weights")
        art["relationships"]["offers"]["confidence_floor"] = dict.fromkeys(
            ("anchor", "construction", "cue_claim", "model_proposal", "agentic_proposal"), 0.3)
    art["relationships"]["offers"][slot].pop(cell)
    with pytest.raises(Exception, match=cell):
        run("d", art, text=SOLD)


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
    from kgspin_core.flow.native_bundle import NativeBundle
    art = seats._artifact()
    art["relationships"]["acquired"]["precision"] = {"licensing_cue": {
        "enabled": "enabled", "cue_window_tokens": 4, "inversion_cues": [], **settings}}
    policy = LW.policy_from_bundle(NativeBundle(art), "acquired")
    got = LW.admit_relationship(sentence=sentence, subject_text="Orvik Corporation", object_text="Harvell Corporation",
                                cues=["acquired"], policy=policy)
    assert bool(got) is admitted, got
