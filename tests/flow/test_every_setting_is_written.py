"""Every setting the engine reads is written, in the bundle or in the flow. One that is not is refused at load, by name;
the engine supplies no value. A value that is written is obeyed. Every name is invented; no model is loaded."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from kgspin_core.capabilities import CAPABILITIES, required_settings
from kgspin_core.flow.compiler import FlowCompileError, compile_flow
from kgspin_core.flow.native_bundle import MalformedArtifact, NativeBundle
from tests._starting_values import with_starting_values
from tests.fixtures.unread_levers.synthetic import build_artifact

FLOWS = sorted((Path(__file__).resolve().parents[1] / "fixtures" / "flows").glob("*.FLOW.yaml"))
RELATIONSHIP = "relationships/acquired/"

NUMBERS = ("evidence_weights/COMPANY/sibling", "evidence_weights/COMPANY/spacy/subtype_prior",
           "ontology/effective_lists/COMPANY/confidence_floor", RELATIONSHIP + "signal_strength",
           RELATIONSHIP + "confidence_floor", RELATIONSHIP + "seat_choice/weights/position",
           RELATIONSHIP + "seat_choice/sentence_window/anchor", "protagonist/declared_name_min_chars",
           "list_vote/min_margin", "relation_model/entity_threshold", "relation_model/labels_per_pair",
           "relation_model/relation_threshold", "identity_resolution/null_prior/arm",
           "identity_resolution/null_prior/midpoint",
           *(f"entry_matching/{line}" for line in (
               "type_anchors/match", "type_anchors/case", "keywords/match", "keywords/case", "stoplist/case",
               "suppress/match", "suppress/case", "self_reference/case", "negation/position")),
           *(f"identity_resolution/null_prior/signal_weights/{signal}" for signal in (
               "type_evidence", "name_case", "document_corroboration", "embedded_master")),
           "evidence_weights/COMPANY/capitalization", "evidence_weights/COMPANY/sentence_opening")
RELATIONSHIPS = tuple(RELATIONSHIP + key for key in (
    "direction", "protagonist_role", "reading_order_first_seat", "relation_kind", "embedded_master", "self_loop",
    "seat_prior_seeding_floor/subject", "formation/possessor_seat", "formation/structural_token_endpoint",
    "precision/licensing_cue/enabled", "precision/assertion/enabled", "seat_choice/passive_voice"))
TYPES = ("ontology/effective_lists/COMPANY/span_completion",)
LISTS = tuple(RELATIONSHIP + key for key in ("subject_types", "object_types", "excludes", "anchors",
                                             "contradictors", "cue_fold")) + (
    "ontology/suppress", "protagonist/self_reference",
    *(f"ontology/effective_lists/COMPANY/{key}" for key in ("anchors", "keywords", "negation")),
    *(f"ontology/effective_lists/COMPANY/stoplist/{group}" for group in ("whole_surface", "compositional", "last_word")))


def _art():
    art = build_artifact()
    art["relationships"]["acquired"]["seat_choice"] = {}
    return with_starting_values(art)


def _without(art, path):
    *into, last = path.split("/")
    node = art
    for key in into:
        node = node[key]
    del node[last]
    return art


def _source(path):
    """The path as the bundle's source writes it."""
    keys = path.split("/")
    if keys[0] == "evidence_weights":
        return ".".join(["ontology", "ORG", keys[1], "evidence_weights", *keys[2:]])
    if keys[0] == "ontology":
        return ".".join(["ontology", "ORG", *keys[2:]])
    return ".".join(keys)


@pytest.mark.parametrize("path", NUMBERS + RELATIONSHIPS + TYPES)
def test_a_bundle_that_leaves_a_setting_out_is_refused_by_name(path):
    NativeBundle(_art())
    with pytest.raises(MalformedArtifact) as refused:
        NativeBundle(_without(_art(), path))
    assert "1 setting(s) are not written: " + _source(path) in str(refused.value)


@pytest.mark.parametrize("path", LISTS)
def test_a_list_may_be_empty_and_may_not_be_left_out(path):
    *into, last = path.split("/")
    art = _art()
    node = art
    for key in into:
        node = node[key]
    if not last.endswith("_types"):        # a relationship with seats names the types they take
        node[last] = []
        NativeBundle(art)
    with pytest.raises(MalformedArtifact) as refused:
        NativeBundle(_without(_art(), path))
    said = _source(path) if "effective_lists" in path else path.replace("/", ".")
    assert "1 setting(s) are not written: " + said in str(refused.value)


def test_every_vocabulary_list_is_written():
    from kgspin_core.flow import list_fields
    for name in _art()["list_fields"]:
        art = _art()
        del art["list_fields"][name]
        with pytest.raises(MalformedArtifact, match=list_fields.LIST_FIELDS[name].path.replace(".", r"\.")):
            NativeBundle(art)


@pytest.mark.parametrize("entry, needs", [
    ("negation", "window"), ("anchors", "birth_max_tokens")])
def test_a_number_of_an_entry_is_written_with_it(entry, needs):
    says = {"negation": {"tokens": ["defunct"], "window": 2},
            "anchors": {"tokens": ["Foundry"], "position": "trailing", "birth": True, "birth_max_tokens": 4}}[entry]
    art = _art()
    art["ontology"]["effective_lists"]["COMPANY"][entry] = [says]
    NativeBundle(art)
    cut = _art()
    cut["ontology"]["effective_lists"]["COMPANY"][entry] = [{k: v for k, v in says.items() if k != needs}]
    with pytest.raises(MalformedArtifact, match=needs):
        NativeBundle(cut)


@pytest.mark.parametrize("path", [
    "ghost", "protagonist/ghost", "list_fields/ghost", "ontology/effective_lists/COMPANY/ghost",
    "evidence_weights/COMPANY/ghost", RELATIONSHIP + "ghost", RELATIONSHIP + "formation/ghost",
    "relationship_defaults/precision/ghost", "ontology/effective_lists/COMPANY/stop_before_types"])
def test_a_key_the_schema_does_not_declare_is_refused_by_name(path):
    *into, last = path.split("/")
    art = _art()
    node = art
    for key in into:
        node = node.setdefault(key, {})
    node[last] = "x"
    with pytest.raises(MalformedArtifact, match=last):
        NativeBundle(art)


def test_every_missing_setting_is_named_at_once():
    art = _without(_without(_art(), "list_vote/min_margin"), RELATIONSHIP + "direction")
    with pytest.raises(MalformedArtifact) as refused:
        NativeBundle(art)
    said = str(refused.value)
    assert "2 setting(s) are not written" in said and "list_vote.min_margin" in said
    assert "relationships.acquired.direction" in said


def test_null_is_a_value_only_where_its_row_says_so():
    nullable = {path for path, condition in required_settings.ROWS if condition.get("null")}
    assert nullable == {"relation_model/relation_threshold"}
    art = _art()
    art["relationships"]["acquired"]["signal_strength"] = None
    with pytest.raises(MalformedArtifact, match="relationships.acquired.signal_strength"):
        NativeBundle(art)


def test_a_setting_that_says_off_is_read_as_no_setting():
    art = _art()
    spec = art["relationships"]["acquired"]
    spec["formation"].update(acquirer_clause_licence=True, subject_clause_gap_tokens=4, clause_licence_weight="refuse")
    spec.update(reading_order_first_seat="none", protagonist_role="none",
                seat_prior_seeding_floor={"subject": "any", "object": 0.0})
    acquired = NativeBundle(art).relationships["acquired"]
    assert acquired.reading_order_first_seat is None
    assert acquired.anchor_scan["protagonist_role"] is None
    assert acquired.seat_prior_seeding_floor == {"object": 0.0}
    assert not {"possessor_seat", "clause_licence_weight"} & set(acquired.formation)
    assert spec["protagonist_role"] == "none", "the artifact is not changed"


def _knobs(doc):
    for i, step in enumerate(doc["flow"]):
        for name, spec in CAPABILITIES[step["step"]].knobs.items():
            if name in step and (spec.required or spec.required_with in step):
                yield i, name


@pytest.mark.parametrize("path", FLOWS, ids=lambda p: p.name.split(".")[0])
def test_a_flow_that_leaves_a_setting_out_is_refused_by_name(path):
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    compile_flow(doc)
    written = list(_knobs(doc))
    assert written
    for i, name in written:
        cut = copy.deepcopy(doc)
        del cut["flow"][i][name]
        with pytest.raises(FlowCompileError, match=name):
            compile_flow(cut)


def test_the_five_behaviours_are_the_flows_to_write():
    five = {"span_attributed_votes", "seat_prior_on_bound_anchor", "dependency_first", "mention_index",
            "project_mentions"}
    hosts = {name: spec for cap in CAPABILITIES.values() for name, spec in cap.knobs.items() if name in five}
    assert set(hosts) == five and all(spec.required for spec in hosts.values())


def test_no_setting_of_a_step_has_a_value_in_the_engine():
    assert not [f"{cap.name}.{name}" for cap in CAPABILITIES.values() for name, spec in cap.knobs.items()
                if hasattr(spec, "default")]
