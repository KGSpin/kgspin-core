"""The engine does what the bundle, the flow and the language pack declare, and nothing where they declare nothing:
an undeclared mechanism is off, an undeclared word is no word, a name stands as written and a tie has no winner.
Every name is invented; no model is loaded but the parser."""

from __future__ import annotations

import ast
import copy
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

import kgspin_core
from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.observation import observe
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.execution import _seat_choice as SC
from kgspin_core.execution._deictic_match import SelfReferenceAnchorMatcher
from kgspin_core.execution._gliner_labels import LabelPlan
from kgspin_core.execution._mark_runs import declared_marks
from kgspin_core.flow import spine_bindings as SB
from kgspin_core.flow.list_fields import ListFieldsView
from kgspin_core.surface import parser_facts
from tests._native_bundle_double import native_bundle
from tests.algebra.test_within_family_specificity_and_monotone_up_20260917 import _vote
from tests.fixtures.unread_levers.synthetic import flow
from tests.flow.test_fan_out_reads_seats_as_discovery import _artifact, _reads, rels, run

LEAD = "Pellwater Limited reported results.\n\n"


# --------------------------------------------------------------------------- the formation switches

@pytest.mark.parametrize("reader, feature", [
    (SB._clause_licence_on, "acquirer_clause_licence"), (SB._possessor_parent_on, "possessor_parent"),
    (SB._structural_token_on, "structural_token_endpoint")])
@pytest.mark.parametrize("role", ["subject", "object"])
@pytest.mark.parametrize("declared, runs", [(True, True), (False, False), (None, False)])
def test_a_formation_switch_is_on_only_where_the_relationship_declares_it(reader, feature, role, declared, runs):
    rel = {"subject_types": ["COMPANY"], "object_types": ["COMPANY"], "protagonist_role": role, "anchors": ["joined"],
           "signal_strength": 0.3, "formation": {} if declared is None else {feature: declared}}
    bundle = native_bundle(ontology={"COMPANY": {}}, tiers={"ORG": ["COMPANY"]}, relationships={"joined": rel})
    assert reader(bundle, "joined") is runs


# --------------------------------------------------------------------------- seats

@pytest.mark.parametrize("name", ["d", "f"])
@pytest.mark.parametrize("typed", [True, False])
def test_a_relationship_that_declares_no_seat_type_forms_no_edge(name, typed):
    art = _artifact()
    if not typed:
        art["relationships"]["acquired"].update(subject_types=[], object_types=[], seats={})
    st = run(name, f"{LEAD}Orvik Corporation acquired Castrel Corporation.\n\n", artifact=art)
    assert rels(st, "acquired") == ([("default:orvik corporation", "default:castrel corporation")] if typed else [])


@pytest.mark.parametrize("word, withheld", [("enabled", False), ("bound_anchor", False), ("disabled", True)])
def test_a_bound_object_is_typed_by_its_seat_unless_the_relationship_disables_it(word, withheld):
    art = _artifact()
    rel = art["relationships"]["acquired"]
    rel["formation"]["object_typing_by_role"] = word
    rel.pop("cues", None)
    rel["anchors"] = [{"tokens": ["acquired"], "bind": {"subject": ["nsubj_via_head_verb"], "object": ["dobj"]}}]
    st = run("d", f"{LEAD}Orvik Corporation acquired Castrel Corporation.\n\n", artifact=art)
    events = [e for e in st.signal_ledger()["mechanism_events"] if e["inputs"].get("predicate") == "acquired"]
    assert any(e["inputs"].get("reason_code") == "anchor_bind" for e in events)
    assert any(e["inputs"].get("bundle_key", "").endswith("object_typing_by_role") for e in events) is withheld


@pytest.mark.parametrize("seat, votes", [("object", (-1.0, 1.0)), ("subject", (1.0, -1.0)), ("none", (None, None))])
def test_a_list_member_votes_for_the_declared_seat(seat, votes):
    member = SC.SeatCandidate("m", None, 20, 24)
    SC.mark_list_members([member], ["m"], seat)
    assert (member.raw[SC.SUBJECT].get("list_member"), member.raw[SC.OBJECT].get("list_member")) == votes


# --------------------------------------------------------------------------- a tie has no winner

LEADS = OntologyEligibility(children_by_parent={"PERSON": ("ADVISER", "LEADER", "PERSON")})
FLAT = Calibrator({t: {"gliner": 0.7, "anchor": 0.7} for t in ("ADVISER", "LEADER", "PERSON")})


@pytest.mark.parametrize("adviser, leader, typed", [(0.8, 0.8, None), (0.8, 0.5, "ADVISER"), (0.5, 0.8, "LEADER")])
def test_two_specific_types_with_the_same_evidence_settle_neither(adviser, leader, typed):
    votes = MarkerArray()
    _vote(votes, "gliner", "ADVISER", raw=adviser)
    _vote(votes, "gliner", "LEADER", raw=leader, source_id="other")
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
    floors = {t: 0.3 for t in ("ADVISER", "LEADER", "PERSON")}
    verdict = observe(votes, policy, FLAT, eligibility=LEADS, type_confidence_floor=floors)
    assert (verdict.type_name if verdict.typed else None) == typed
    settled = SB._independent_settled_type(SimpleNamespace(markers=votes), policy, FLAT, floors)
    assert (settled and settled[0]) == typed


# --------------------------------------------------------------------------- names and words

@pytest.mark.parametrize("name", ["d", "f"])
def test_a_name_in_capitals_stands_as_written(monkeypatch, name):
    _reads(monkeypatch, "ORVIK CORPORATION", "Castrel Corporation")
    st = run(name, f"{LEAD}ORVIK CORPORATION acquired Castrel Corporation.\n\n")
    (one,) = [o for o in st.get("entity_candidate") if o.object_id == "default:orvik corporation"]
    assert one.attributes["surface"] == "ORVIK CORPORATION" and "aliases" not in one.attributes


@pytest.mark.parametrize("line, connectives, name", [
    ("JANE Q. DOE", {"of"}, True), ("TABLE OF CONTENTS", {"of"}, False), ("TABLE OF CONTENTS", set(), True),
    ("SIGNATURES", {"of"}, False), ("Jane Q. Doe", {"of"}, False)])
def test_the_packs_connectives_tell_a_heading_from_a_name_in_capitals(line, connectives, name):
    assert SB._capitals_name_run(line, connectives) is name


@pytest.mark.parametrize("titles", [None, [], ["Chairman"]])
def test_the_titles_are_the_declared_office_titles(titles):
    assert SB._declared_role_titles(ListFieldsView.of({} if titles is None else {"office_titles": titles})) == (
        titles or [])


@pytest.mark.parametrize("determiners, terms", [
    (("the",), {"orvik acquisition", "lumen shares"}), ((), {"lumen shares"})])
def test_a_defined_term_opens_with_a_declared_determiner_or_none(determiners, terms):
    text = 'Brassvane bought Orvik Bank (the "Orvik acquisition") and more ("Lumen shares").'
    assert SB._defined_common_noun_terms(text, determiners) == terms


@pytest.mark.parametrize("definite, resolves", [((), False), (("the",), True)])
def test_a_self_reference_takes_only_a_declared_determiner_beside_it(definite, resolves):
    """The function words of the pack are no residue class: "the company" is read where "the" is declared."""
    match = SelfReferenceAnchorMatcher.build(("company",), ("the", "of"), definite)
    assert match.residue_class == frozenset(definite)
    assert match.match("company") and bool(match.match("the company")) is resolves


@pytest.mark.parametrize("entry, glyphs", [
    ({"position": "trailing"}, ("™",)), ({"position": "leading"}, ()), ({}, ())])
def test_a_mark_ends_a_name_only_where_it_is_declared_trailing(entry, glyphs):
    vocabulary = {"OFFERING": {"anchors": [{"tokens": ["™"], "role": "delimiter", **entry}]}}
    assert declared_marks(vocabulary).glyphs == glyphs


def test_a_label_the_plan_did_not_ask_for_names_no_type():
    plan = LabelPlan(labels=("company",), type_of={"company": "COMPANY"})
    assert [plan.resolve(x) for x in ("company", "Company", "vessel", "COMPANY")] == ["COMPANY", "", "", ""]


# --------------------------------------------------------------------------- what a model is asked

@pytest.mark.parametrize("label, asked", [("took control of", "Orvik took control of Castrel"), (None, None)])
def test_the_entailment_question_is_the_declared_model_label(label, asked):
    rel = {"subject_types": ["COMPANY"], "object_types": ["COMPANY"], "anchors": ["bought"], "signal_strength": 0.3,
           **({"model_label": label} if label else {})}
    bundle = native_bundle(ontology={"COMPANY": {}}, tiers={"ORG": ["COMPANY"]}, relationships={"acquired": rel})
    assert SB._hypothesis(bundle, "acquired", "Orvik", "Castrel") == asked


@pytest.mark.parametrize("block, prompts", [
    ({"pre_prompt": "Read only the text.", "post_prompt": "Answer in full."},
     ("Read only the text.", "Answer in full.")), (None, ("", ""))])
def test_the_agentic_prompts_are_the_declared_ones(block, prompts):
    bundle = native_bundle(ontology={"COMPANY": {}}, tiers={"ORG": ["COMPANY"]}, **({"agentic": block} if block else {}))
    assert (bundle.agentic.get("pre_prompt", ""), bundle.agentic.get("post_prompt", "")) == prompts


def test_a_bundle_with_no_domain_version_has_none():
    assert native_bundle(identity={"domain_version": None}).identity.domain_version == ""


# --------------------------------------------------------------------------- the flow decides

GENRE = {"identity": {"name": "report", "version": "1.0.0", "genre_schema_version": "6.3"},
         "layout_signals": {"signature_page": {"shape": "signature_block"}}}


@pytest.mark.parametrize("knob, written", [(None, False), ("off", False), ("sentences", True)])
def test_a_signature_is_rendered_only_where_the_flow_asks_for_it(knob, written):
    """A genre that names a signature page describes the document; it asks for nothing."""
    from kgspin_core.capabilities import CAPABILITIES
    from tests._step import compiled_step
    from kgspin_core.flow.native_genre import NativeGenre
    from kgspin_core.flow.state import FlowState

    knobs = {"signature_blocks": knob} if knob else {}
    st = FlowState()
    st.put("document", [f"{LEAD}Signatures\n\n/s/ Dana Quillon\n"])
    SB.preprocess_layout(st, compiled_step(0, CAPABILITIES["preprocess_layout"], (), knobs), SimpleNamespace(services={
        "bundle": native_bundle(), "genre": NativeGenre(GENRE), "main_entity": "Pellwater Limited"}))
    assert ("Dana Quillon holds a position at Pellwater Limited." in st.one("layout_document")["text"]) is written


@pytest.mark.parametrize("read", ["mass", "filter"])
def test_a_window_filters_its_seats_only_where_the_flow_says_so(monkeypatch, read):
    windowed = copy.deepcopy(flow("d"))
    step = next(s for s in windowed["flow"] if s["step"] == "scan_relationship_signals")
    step.update({"fan_window": 0, "endpoint_types_as": read})
    monkeypatch.setattr("tests.flow.test_fan_out_reads_seats_as_discovery.flow", lambda _name: windowed)
    state = run("d", f"{LEAD}Orvik Corporation acquired Halcrest Corporation.\n\n")
    windows = state.get("anchor_window")
    assert windows and {w["endpoint_types_as"] for w in windows} == {read}


@pytest.mark.parametrize("knob", ["subject_specificity_gate", "subject_synthesis_from_self_reference",
                                  "object_typing_by_role"])
def test_a_flow_that_writes_a_relationships_setting_is_refused(knob):
    from kgspin_core.flow.compiler import FlowCompileError, compile_flow

    probe = copy.deepcopy(flow("d"))
    next(s for s in probe["flow"] if s["step"] == "extract_relationships_trigger")[knob] = "enabled"
    with pytest.raises(FlowCompileError, match=knob):
        compile_flow(probe)


def test_a_sieve_whose_words_the_pack_leaves_empty_refuses_the_run():
    from kgspin_core.flow.executor import UnservedPolicy

    art = _artifact()
    art["list_fields"]["function_words"] = []
    with pytest.raises(UnservedPolicy, match="function_words"):
        run("d", f"{LEAD}Orvik Corporation grew.\n\n", artifact=art)


# --------------------------------------------------------------------------- the parser's labels are the pack's

def test_a_relative_clause_is_what_the_packs_labels_call_one(monkeypatch):
    noun = SimpleNamespace(i=0, idx=0, text="Orvik", dep_="nsubj")
    verb = SimpleNamespace(i=2, idx=12, text="grew", dep_="clause-x", head=noun)
    verb.subtree = [SimpleNamespace(i=1, idx=6, text="which", dep_="nsubj"), verb]
    noun.head = noun
    assert SB._relative_clauses([noun, verb]) == []
    facts = parser_facts.active(reader="test")
    renamed = dataclasses.replace(facts, dep={**facts.dep, "relative_clause": frozenset({"clause-x"})})
    monkeypatch.setattr(SB, "_parser_facts", lambda _reader: renamed)
    assert len(SB._relative_clauses([noun, verb])) == 1


#: parser labels with a group in the language pack, for each reader that takes them from it
LABELS = {"relcl", "attr", "acomp", "pobj", "dobj", "poss", "prep", "pcomp", "conj", "PRP$", "VERB", "AUX", "NOUN",
          "PROPN", "PRON", "ROOT", "nsubj", "nsubjpass", "agent", "appos"}


@pytest.mark.parametrize("module", ["execution/_clause_seating.py", "execution/_coordinated_pair.py",
                                    "execution/_nominal_seating.py", "execution/_anchor_bind.py",
                                    "execution/_dependency_seating.py", "surface/dispatch.py", "surface/index.py"])
def test_a_seating_reader_writes_no_parser_label_of_its_own(module):
    tree = ast.parse((Path(kgspin_core.__file__).parent / module).read_text())
    compared = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)
                and any(isinstance(a, ast.Attribute) and a.attr in ("dep_", "pos_", "tag_") for a in ast.walk(n))]
    assert not {c.value for n in compared for c in ast.walk(n) if isinstance(c, ast.Constant) and c.value in LABELS}
