"""How a model's reply becomes a graph: the JSON object wherever prose stands around it, one type per name, the
evidence that stands in the text, and each name at its own words. Scripted replies only."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from kgspin_core.algebra import Calibrator
from kgspin_core.execution._agentic_helpers import parse_entities_and_rels, parse_entities_rels_map, reply_object
from kgspin_core.flow.agentic_bindings import LLM_BACKEND
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.compiler import compile_flow_file
from kgspin_core.flow.executor import Executor
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS
from tests.unit.test_bug1068_agentic_type_floor_20261204 import FLOWS, _floored_bundle, _Result

DOC = {"entities": [{"text": "Orvane Corp", "entity_type": "COMPANY"}], "relationships": []}


# --------------------------------------------------------------------------- the reply's one object

@pytest.mark.parametrize("reply", [
    "{}", "```json\n{}\n```", "Here it is: {}", "{}\nNote: {{none}} omitted.", "Read {{text}} first. {}",
    "{}\n{{\"a second\": 1}}"])
def test_the_object_is_read_whatever_stands_around_it(reply):
    text = reply.replace("{}", json.dumps(DOC)).replace("{{", "{").replace("}}", "}")
    assert reply_object(text) == DOC
    assert parse_entities_and_rels(text) == DOC and parse_entities_rels_map(text) == DOC


@pytest.mark.parametrize("reply", ["", "I cannot help with that.", json.dumps(DOC)[:-20], json.dumps([DOC]), "{none}"])
def test_a_reply_with_no_whole_object_has_none(reply):
    assert reply_object(reply) is None
    assert parse_entities_and_rels(reply) == {"entities": [], "relationships": []}


def test_the_schema_check_and_the_grader_read_the_same_object():
    from kgspin_core.flow.consensus import parse_verdict
    from kgspin_core.prompting.compliance import check_reply
    assert check_reply(json.dumps(DOC) + "\n{none} omitted", ("entities", "relationships")) is None
    assert parse_verdict('{"truth": "stated", "reason": "r"} {ok}', ("stated",)) == ("stated", "r")


# --------------------------------------------------------------------------- the graph

TEXT = "Orvane Corp acquired Tellmark Inc. Armonk Labs hired staff. Arm hired Orvane Corp."


def _run(entities, relationships, policy=None, text=TEXT):
    reply = json.dumps({"entities": entities, "relationships": relationships})
    bundle = _floored_bundle()
    weights = {n: {"agentic": 1.0} for n in bundle.ontology}                  # the claim weighs what the model said
    services = {"bundle": bundle, "calibrator": Calibrator(weights), "main_entity": "", "genre": None,
                "master_data": {}, "doc_id": "d", LLM_BACKEND: NS(model="scripted", complete=lambda *_a, **_k: _Result(reply))}
    if policy:
        services["evidence_policy"] = policy
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        compile_flow_file(FLOWS / "agentic_flash.FLOW.yaml"), text, ontology=bundle.ontology.eligibility,
        services=services)


def _ent(text, kind="COMPANY", **k):
    return {"text": text, "entity_type": kind, **k}


def _rel(quote, subject="Orvane Corp", obj="Tellmark Inc"):
    return {"subject": _ent(subject), "predicate": "acquired", "object": _ent(obj), "evidence": {"quote": quote}}


GOOD, BAD = _rel("Orvane Corp acquired Tellmark Inc."), _rel("Orvane Corp bought all of Tellmark Inc in May.")


def _types(state):
    return {o.attributes["surface"]: o.verdict.type_name for o in state.get("entity_candidate")}


def test_a_type_given_in_a_relationship_breaks_a_tie_and_the_edge_stands():
    for listed in (["COMMERCIAL_OFFERING"], ["COMPANY"], ["COMPANY", "COMMERCIAL_OFFERING"]):
        st = _run([_ent("Orvane Corp")] + [_ent("Tellmark Inc", t) for t in listed], [GOOD])
        assert _types(st)["Tellmark Inc"] == "COMPANY", listed
        assert len(st.get("admitted_relationship")) == 1, listed


def test_the_type_claimed_most_often_wins_with_its_own_confidence():
    st = _run([_ent("Tellmark Inc", "COMMERCIAL_OFFERING", confidence=0.9), _ent("Tellmark Inc", confidence=0.7),
               _ent("Tellmark Inc")], [])
    (obj,) = st.get("entity_candidate")
    assert obj.verdict.type_name == "COMPANY" and obj.verdict.distribution == (("COMPANY", 0.7),)


@pytest.mark.parametrize("policy", (None, "drop"))
@pytest.mark.parametrize("order", ([GOOD, BAD], [BAD, GOOD]))
def test_a_repeated_edge_keeps_the_evidence_that_stands_in_the_text(policy, order):
    (edge,) = _run([], order, policy).get("admitted_relationship")
    assert edge["evidence"] == "Orvane Corp acquired Tellmark Inc." and edge["support"] == 2
    assert edge["metadata"]["evidence_validation"]["evidence_status"] == "verified"


def test_a_name_stands_at_its_own_words():
    st = _run([_ent("Arm")], [])
    (obj,) = st.get("entity_candidate")
    assert obj.attributes["all_spans"] == [(TEXT.index("Arm hired"), TEXT.index("Arm hired") + 3)]


def test_the_consensus_reads_a_quote_in_either_shape():
    from kgspin_core.flow.consensus import merge_shots
    for evidence in ("Orvane Corp acquired Tellmark Inc.", {"quote": "Orvane Corp acquired Tellmark Inc.", "sentence_index": 1}):
        merged = merge_shots([[{"chunk_text": TEXT, "relationships": [{**GOOD, "evidence": evidence}]}]], str.lower)
        (edge,) = merged.edges.values()
        assert edge.occurrences[0][3] == "Orvane Corp acquired Tellmark Inc."
