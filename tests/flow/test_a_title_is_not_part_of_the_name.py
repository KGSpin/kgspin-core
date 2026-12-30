"""A title beside a name, on a flow without a name detector and on fan-out.

* THE TITLE-FRAGMENT LABEL needs a name detector's word: ``structural_token_title_fragment`` refuses a name beside a
  title because the detector that ran did not name it. A flow that runs none has no such word, and refuses nothing.
* ``surface_policy: core`` ON FAN-OUT: "Chairman <Given> <Surname>" is the name without its title, as on discovery. The
  written form is an alias, the title an attribute and a vote.

Probe flows on the unread-levers probe artifact, with a person family added. Every name is invented.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest

from tests.fixtures.unread_levers.synthetic import _formation, _predicate, _type, _weights, build_artifact
from tests.flow.test_fan_out_reads_seats_as_discovery import _reads, run
from tests._starting_values import complete_bundle

TITLES = ("Chairman", "President")
CEDAR = "default:cedar marlowe"


def _artifact(policy: str = "core") -> Dict[str, Any]:
    art = build_artifact()
    types = art["ontology"]["effective_lists"]
    types["PERSON"] = _type("A named person.", "person", [
        {"tokens": ["Dr", "Mr", "Mrs", "Ms"], "source": "literal", "position": "leading", "surface": "strip"}])
    types["CORPORATE_LEADER"] = _type("A person who leads a company.", "leader", [
        {"tokens": list(TITLES), "source": "literal", "position": "adjacent"}])
    for name in ("PERSON", "CORPORATE_LEADER"):
        types[name]["stoplist"] = {"whole_surface": [], "compositional": [], "last_word": []}
        types[name]["surface_policy"] = policy
        art["evidence_weights"][name] = _weights(1.0 if name == "PERSON" else 0.0)
    art["list_fields"]["office_titles"] = list(TITLES)
    art["ontology"]["children_by_parent"]["PERSON"] = ["CORPORATE_LEADER", "PERSON"]
    rel = _predicate("A person advises a company.", "COMPANY", "advises", kind="standard", anchors=("counsels",),
                     formation=_formation(possessive_is_rel_marker=True, possessor_seat="subject"))
    rel["subject_types"] = ["PERSON", "CORPORATE_LEADER"]
    rel["seats"]["subject"]["confidence_floor"] = {"PERSON": 0.5, "CORPORATE_LEADER": 0.5}
    art["relationships"]["advises"] = rel
    return art


def _named(st, key):
    return next(o for o in st.get("entity_candidate") if o.object_id == key)


def _title_votes(obj):
    return sorted((m.family, m.type_name, m.derivation.mechanism) for m in obj.markers.live()
                  if m.family in ("anchor", "keyword") and m.type_name in ("PERSON", "CORPORATE_LEADER"))


@pytest.mark.parametrize("components, runs", [(["spacy"], False), (["spacy", "gliner"], True), ([], False)])
def test_a_flow_runs_a_name_detector_where_a_step_names_it(components, runs):
    from types import SimpleNamespace as N
    from kgspin_core.capabilities import CAPABILITIES
    from kgspin_core.flow.spine_bindings import _name_family, _runs_name_detector
    from tests._step import compiled_step
    # a relationship step that asks the name detector about its own seats is not a detection step
    ctx = N(flow=N(steps=(compiled_step(0, CAPABILITIES["discover_relationship_candidates"], (), {}),
                          compiled_step(1, CAPABILITIES["detect_entities"], (), {
                              "models": {c: ["acme/detector@r1"] for c in components}}))))
    assert _runs_name_detector(ctx) is runs
    assert _name_family(ctx) == ("gliner" if runs else "spacy")


def test_a_name_beside_a_title_is_no_fragment_where_no_name_detector_ran():
    st = run("d", "Pellwater Limited reported results.\n\nChairman Cedar Marlowe's Orvik Corporation renewed its "
                  "engagement this spring.\n\n", artifact=_artifact())
    assert not [e for e in st.signals.events if e.inputs.get("reason_code") == "structural_token_title_fragment"]


def test_fan_out_takes_a_title_off_the_name_and_keeps_it_as_alias_and_evidence():
    st = run("f", "Pellwater Limited reported results.\n\nOrvik Corporation competes with Chairman Cedar Marlowe.\n\n",
             artifact=_artifact())
    obj = _named(st, CEDAR)
    assert obj.attributes["surface"] == "Cedar Marlowe"
    assert obj.attributes["aliases"] == ["Chairman Cedar Marlowe"]
    assert obj.attributes["role_title"] == "Chairman"
    assert _title_votes(obj) == [("anchor", "CORPORATE_LEADER", "anchor_assert")]     # once, by the anchor step
    text = st.one("layout_document")["text"]
    assert text[slice(*obj.attributes["span"])] == "Cedar Marlowe"


def test_the_name_with_and_without_its_honorific_is_one_candidate_on_fan_out():
    st = run("f", "Pellwater Limited reported results.\n\nDr. Cedar Marlowe counsels Orvik Corporation. Cedar Marlowe "
                  "signed the schedule.\n\n", artifact=_artifact())
    obj = _named(st, CEDAR)
    assert obj.attributes["mentions"] == 2 and obj.attributes["honorific"]
    assert not [o for o in st.get("entity_candidate") if o.object_id != CEDAR and "marlowe" in o.object_id]


def test_one_word_behind_a_title_keeps_its_title():
    st = run("f", "Pellwater Limited reported results.\n\nOrvik Corporation competes with Chairman Marlowe.\n\n",
             artifact=_artifact())
    assert "default:marlowe" not in {o.object_id for o in st.get("entity_candidate")}


@pytest.mark.parametrize("policy, name", [("core", "Cedar Marlowe"), ("maker_retaining", "Chairman Cedar Marlowe"),
                                          ("whole", "Chairman Cedar Marlowe")])
@pytest.mark.parametrize("flow", ["d", "f"])
def test_only_a_declared_core_takes_the_title_off(monkeypatch, flow, policy, name):
    """On discovery two readings of the name overlap, with its title and without; on fan-out the run holds both."""
    _reads(monkeypatch, "Orvik Corporation", ("Chairman Cedar Marlowe", "PERSON"), ("Cedar Marlowe", "PERSON"))
    st = run(flow, "Pellwater Limited reported results.\n\nOrvik Corporation competes with Chairman Cedar Marlowe."
                   "\n\n", artifact=_artifact(policy))
    assert [o.attributes["surface"] for o in st.get("entity_candidate") if "marlowe" in o.object_id] == [name]


def test_the_ledger_says_the_bundle_keeps_the_title(monkeypatch):
    _reads(monkeypatch, "Orvik Corporation", ("Chairman Cedar Marlowe", "PERSON"), ("Cedar Marlowe", "PERSON"))
    st = run("d", "Pellwater Limited reported results.\n\nOrvik Corporation competes with Chairman Cedar Marlowe."
                  "\n\n", artifact=_artifact("whole"))
    assert "declared whole" in {e.inputs.get("title_kept") for e in st.signals.events}


def test_a_title_comes_off_only_when_every_type_it_is_declared_at_takes_it_off():
    from kgspin_core.flow.spine_bindings import _title_policy
    at = {"anchor_types": {"prof": ["A", "B"]}, "keyword_types": {}, "form_types": set(), "legal_forms": frozenset()}
    for policies, governs in (({"A": "core", "B": "whole"}, "whole"), ({"A": "core", "B": "core"}, "core")):
        assert _title_policy(["prof"], {**at, "surface_policies": policies}) == governs


def test_a_run_of_several_names_is_cut_first_and_each_part_loses_its_title():
    st = run("f", "Pellwater Limited reported results.\n\nChairman Cedar Marlowe's Orvik Corporation renewed its "
                  "engagement this spring.\n\n", artifact=_artifact())
    obj = _named(st, CEDAR)
    assert obj.attributes["aliases"] == ["Chairman Cedar Marlowe"]
    assert ("anchor", "CORPORATE_LEADER") in {(m.family, m.type_name) for m in obj.markers.live()}


def test_a_run_that_is_no_title_and_name_stands_as_written():
    from kgspin_core.flow.spine_bindings import _legal_strip_tokens, _normalize, _title_context, _untitled
    bundle = complete_bundle(_artifact())
    dctx = _title_context(bundle, _legal_strip_tokens(bundle, _normalize), {})
    assert _untitled("Chairman Cedar Marlowe", dctx)[:2] == ("Cedar Marlowe", 9)
    for several in ("Chairman Cedar Marlowe and President Wren Adair", "Chairman Cedar Marlowe's Orvik Corporation",
                    "Chairman Cedar Marlowe of Orvik Corporation"):
        assert _untitled(several, dctx) is None
    assert _untitled("Regional Trade Chairman", dctx) is None                    # the end of a longer title
    # a title that is also a legal form names no company in front of a name
    legal = {**dctx, "anchor_types": {"chairman": ["COMPANY"]}, "keyword_types": {}, "form_types": {"COMPANY"}}
    assert _untitled("Chairman Cedar Marlowe", {**legal, "legal_forms": frozenset()})
    assert _untitled("Chairman Cedar Marlowe", {**legal, "legal_forms": frozenset({"chairman"})}) is None


def test_a_titled_name_behind_a_connector_is_no_piece_of_the_run_that_holds_it():
    st = run("f", "Pellwater Limited reported results.\n\nOrvik Corporation and Chairman Cedar Marlowe attended.\n\n",
             artifact=_artifact())
    assert not _named(st, CEDAR).attributes.get("resolves_to")


def test_each_title_of_a_sentence_seats_the_name_it_is_written_with():
    art = _artifact()
    art["relationships"]["advises"]["anchors"] = _predicate(
        "A person leads a company.", "COMPANY", "advises", kind="standard", anchors=TITLES,
        formation=_formation())["anchors"]
    st = run("f", "Pellwater Limited reported results.\n\nOrvik Corporation heard Chairman Cedar Marlowe, then "
                  "questioned President Wren Adair, and then thanked Chairman Hollis Tarn.\n\n", artifact=art)
    assert {(r["subject"], r["object"]) for r in st.get("relationship_candidate") if r["predicate"] == "advises"} == {
        (person, "default:orvik corporation") for person in (CEDAR, "default:wren adair", "default:hollis tarn")}


NAME_EVIDENCE = {"office_titles_adjacency_requires": "name_evidence"}


@pytest.mark.parametrize("requires, detector, anchor_votes", [
    ({}, False, [("anchor", "CORPORATE_LEADER", "anchor_assert")]),
    (NAME_EVIDENCE, False, [("anchor", "CORPORATE_LEADER", "anchor_assert")]),
    (NAME_EVIDENCE, True, [])])
def test_the_packs_condition_on_a_title_decides_its_anchor_vote(monkeypatch, requires, detector, anchor_votes):
    """spaCy alone reads the name as a person here. A pack that asks for name evidence takes that reading where no name
    detector runs, and refuses the title's anchor vote where one runs and did not name the person. The keyword vote is
    no matter of that condition, and it stays."""
    import kgspin_core.flow.spine_bindings as sb
    monkeypatch.setattr(sb, "_runs_name_detector", lambda _ctx: detector)
    art = _artifact()
    art["ontology"]["effective_lists"]["CORPORATE_LEADER"]["keywords"] = ["Chairman"]
    art["list_fields"].update(office_titles=list(TITLES), **requires)
    st = run("f", "Pellwater Limited reported results.\n\nOrvik Corporation competes with Chairman Cedar Marlowe.\n\n",
             artifact=art)
    obj = _named(st, CEDAR)
    assert ("spacy", "PERSON") in {(m.family, m.type_name) for m in obj.markers.live()}
    assert _title_votes(obj) == [*anchor_votes, ("keyword", "CORPORATE_LEADER", "name_decoration")]


def test_the_list_an_anchor_entry_came_from_is_told_once_for_all_names(monkeypatch):
    """Telling it compares whole lists, so a pass over the names does it once per entry, not per name and token."""
    import kgspin_core.flow.spine_bindings as sb
    passes, begin, tell = [], sb._adjacency_requirements, sb._adjacency_block
    monkeypatch.setattr(sb, "_adjacency_requirements", lambda bundle: passes.append([]) or begin(bundle))
    monkeypatch.setattr(sb, "_adjacency_block", lambda entry, *lists: passes[-1].append(id(entry)) or tell(entry, *lists))
    art = _artifact()
    art["list_fields"].update(office_titles=list(TITLES), **NAME_EVIDENCE)
    st = run("f", "Pellwater Limited reported results.\n\nChairman Cedar Marlowe counsels Orvik Corporation. President "
                  "Wren Adair counsels Pellwater Limited.\n\n", artifact=art)
    assert len(st.get("entity_candidate")) > 1 and any(passes)
    assert all(len(told) == len(set(told)) for told in passes)


def test_a_title_seats_a_name_only_spacy_reads_where_no_name_detector_runs():
    """The whole path: the title is no keyword, so its anchor vote alone makes the name a leader for the relationship."""
    art = _artifact()
    art["list_fields"].update(office_titles=list(TITLES), **NAME_EVIDENCE)
    art["relationships"]["advises"]["subject_types"] = ["CORPORATE_LEADER"]
    art["relationships"]["advises"]["seats"]["subject"]["confidence_floor"] = {"CORPORATE_LEADER": 0.5}
    st = run("f", "Pellwater Limited reported results.\n\nPresident Cedar Marlowe counsels Orvik Corporation.\n\n",
             artifact=art)
    assert ("default:cedar marlowe", "default:orvik corporation") in {
        (r["subject"], r["object"]) for r in st.get("admitted_relationship") if r["predicate"] == "advises"}


def test_an_honorific_the_anchor_step_does_not_read_beside_a_name_keeps_its_vote():
    st = run("f", "Pellwater Limited reported results.\n\nDr. Cedar Marlowe counsels Orvik Corporation.\n\n",
             artifact=_artifact())
    assert _title_votes(_named(st, CEDAR)) == [("anchor", "PERSON", "name_decoration")]
