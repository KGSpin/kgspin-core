"""the fan-out levers and fan_out_deep's breach.

AC1  ``birth_slugs.policy.top_k_scope`` (document | window) and
     ``evidence_model_ner.birth_components``: absent = today's behaviour, and each
     declared value does what its registry text says.
AC2  ``fan_out_deep`` runs to its last step on a document whose GLiREL
     proposal reaches the shared proposer's ``rel_endpoint_binding`` branches.

The real-filing byte-identity proof (fan_out of record and the three discovery
tiers at e542ec59b vs this branch) is in the sprint's demo-output, not here.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Any, Dict

import pytest
import yaml

from kgspin_core.algebra import Calibrator
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.capabilities.registry import CAPABILITIES
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.compiler import compile_flow_file
from kgspin_core.flow.executor import ExecutionError, Executor
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS, _normalize

from tests._fixture_flows import served_fixture_dir
from .test_phaseb_discovery_wiring import _ArtifactDouble, _FakeGLiREL
from tests._ner_models_double import models
from tests._step import with_starting_knobs

FIXTURES = served_fixture_dir()


class _Bundle(_ArtifactDouble):
    MAIN_ENTITY = "Acme Holdings Inc."
    PROTAGONIST = {"self_reference": ["the company"]}
    entity_constraints: Dict[str, Any] = {"precision_pass": {"anchor_phrase_scan_enabled": True}}
    TIERS = {"ORG": ["COMPANY"], "PERSON": ["PERSON"], "PRODUCT": ["COMMERCIAL_OFFERING"]}
    ONTOLOGY: Dict[str, Dict[str, Any]] = {
        "COMPANY": {"model_label": "COMPANY", "keywords": ["corp", "inc"],
                    "anchors": [{"tokens": ["Inc.", "Corp"]}],
                    "stoplist": {}, "negation": []},
        "PERSON": {"model_label": "PERSON", "keywords": [], "anchors": [], "stoplist": {}, "negation": []},
        "COMMERCIAL_OFFERING": {"model_label": "COMMERCIAL_OFFERING", "keywords": [], "anchors": [], "stoplist": {}, "negation": []},
    }
    RELATIONSHIPS: Dict[str, Dict[str, Any]] = {
        "acquired": {"anchors": ["acquired"], "signal_strength": 0.3,
                     "subject_types": ["COMPANY"], "object_types": ["COMPANY"],
                     "symmetric": False, "protagonist_role": "subject"},
        "offers": {"anchors": ["sells"], "signal_strength": 0.3,
                   "subject_types": ["COMPANY"], "object_types": ["COMMERCIAL_OFFERING"],
                   "symmetric": False, "protagonist_role": "subject"},
    }


_ELIG = OntologyEligibility(children_by_parent={
    "ORG": ("COMPANY",), "PERSON": ("PERSON",), "PRODUCT": ("COMMERCIAL_OFFERING",)})


def _flow(tmp_path, name, base="fan_out_balanced", scan=None, birth_policy=None,
          ner=None, components=("spacy",)):
    raw = yaml.safe_load((FIXTURES / f"{base}.FLOW.yaml").read_text())
    raw["identity"]["name"] = name
    for st in raw["flow"]:
        if st["step"] == "scan_relationship_signals" and scan:
            st.update(scan)
        if st["step"] == "birth_slugs" and birth_policy is not None:
            st["policy"] = birth_policy
        if st["step"] == "evidence_model_ner":
            st["models"] = models(*components)
            if ner:
                st.update(ner)
    path = tmp_path / f"{name}.FLOW.yaml"
    path.write_text(yaml.safe_dump(with_starting_knobs(raw), sort_keys=False))
    return compile_flow_file(path)


def _run(flow, doc, name):
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor", "master_data")}
               for t in ("COMPANY", "PERSON", "COMMERCIAL_OFFERING")}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, doc, ontology=_ELIG,
        services={"bundle": _Bundle(), "calibrator": Calibrator(weights),
                  "main_entity": _Bundle.MAIN_ENTITY, "doc_id": name})


def _events(state, mechanism, outcome=None, step=None):
    return [e for e in state.signal_ledger()["mechanism_events"]
            if e["mechanism"] == mechanism and (outcome is None or e["outcome"] == outcome)
            and (step is None or e["step"] == step)]


def _slugs(state):
    return [_normalize(s["surface"]) for s in state.get("slug_candidate")]


# --- AC1 · top_k_scope --------------------------------------------------------------

# Boilerplate names repeated inside windows, an officer named once. Sentence 0 is the
# only anchor-free sentence; every other sentence carries an `acquired` anchor.
CAP_DOC = (
    "Form Report Form Report Form Report appears in the header. "
    "Acme Holdings Inc. acquired Form Report and Form Report Holdings last year. "
    "The company acquired Form Report Holdings again. "
    "Nothing of note happened here at all. "
    "Nothing of note happened here either. "
    "Acme Holdings Inc. acquired Jane Okonkwo Ventures."
)


def test_top_k_scope_is_declared_on_the_policy_table_with_two_members():
    spec = CAPABILITIES["birth_slugs"].policy["top_k_scope"]
    assert tuple(spec.members) == ("document", "window")


def test_top_k_scope_document_is_the_absent_scope_byte_for_byte(tmp_path):
    absent = _run(_flow(tmp_path, "scope_absent", scan={"fan_window": 0},
                        birth_policy={"top_k": 1}), CAP_DOC, "a")
    doc = _run(_flow(tmp_path, "scope_doc", scan={"fan_window": 0},
                     birth_policy={"top_k": 1, "top_k_scope": "document"}), CAP_DOC, "b")
    assert _slugs(absent) == _slugs(doc)
    strip = lambda evs: [(e["outcome"], e["reason"]) for e in evs]  # noqa: E731
    assert strip(_events(absent, "policy_cap", "applied"))[:1] == \
        strip(_events(doc, "policy_cap", "applied"))[:1]


def test_the_whole_document_cap_cuts_the_rare_name_and_the_window_cap_keeps_it(tmp_path):
    whole = _run(_flow(tmp_path, "cap_doc", scan={"fan_window": 0},
                       birth_policy={"top_k": 1}), CAP_DOC, "doc")
    per_w = _run(_flow(tmp_path, "cap_win", scan={"fan_window": 0},
                       birth_policy={"top_k": 1, "top_k_scope": "window"}), CAP_DOC, "win")
    assert "jane okonkwo ventures" not in _slugs(whole), "the document pool keeps only the frequent surface"
    assert "jane okonkwo ventures" in _slugs(per_w), "ranked in its own window, the rare name survives"
    ev = [e for e in _events(per_w, "policy_cap", step="birth_slugs")
          if e["inputs"].get("scope") == "window"]
    assert len(ev) == 1
    inp = ev[0]["inputs"]
    assert inp["policy_key"] == "birth_slugs.policy.top_k" and inp["top_k_scope"] == "window"
    assert inp["windows"] == 3 and inp["dropped"] >= 1
    # the protagonist is never cut, under either scope
    assert "acme holdings inc" in _slugs(per_w) and "acme holdings inc" in _slugs(whole)
    reads = {e["inputs"].get("policy_key") for e in _events(per_w, "declared_input", step="birth_slugs")}
    assert "birth_slugs.policy.top_k_scope" in reads, "the scope read is ledgered"


def test_without_top_k_every_name_is_born(tmp_path):
    whole = _run(_flow(tmp_path, "cap_none", birth_policy={"max_candidates_per_role": 50}), CAP_DOC, "none")
    assert {"form report holdings", "acme holdings inc", "jane okonkwo ventures"} <= set(_slugs(whole))
    assert not [e for e in _events(whole, "policy_cap", "applied", step="birth_slugs") if "dropped" in e["inputs"]]


def test_window_scope_without_windows_fails_the_run(tmp_path):
    with pytest.raises(ExecutionError, match="top_k_scope=window needs anchor"):
        _run(_flow(tmp_path, "cap_nowin", birth_policy={"top_k": 1, "top_k_scope": "window"}),
             CAP_DOC, "nowin")


def test_scope_without_top_k_cuts_nothing_and_says_so(tmp_path):
    base = _run(_flow(tmp_path, "nocap", scan={"fan_window": 0}, birth_policy={}), CAP_DOC, "n0")
    st = _run(_flow(tmp_path, "scope_only", scan={"fan_window": 0},
                    birth_policy={"top_k_scope": "window"}), CAP_DOC, "n1")
    assert _slugs(base) == _slugs(st)
    refused = _events(st, "policy_cap", "refused", step="birth_slugs")
    assert refused and refused[0]["inputs"]["reason_code"] == "scope_without_cap"


# --- AC1 · evidence_model_ner.birth_components --------------------------------------

# "iPhone 16 Pro" opens lower-case, so the proper-noun rule never births it; "cloud
# services" is a bare common noun; sentence 3 lies outside every window.
BIRTH_DOC = (
    "Acme Holdings Inc. sells the iPhone 16 Pro and cloud services worldwide. "
    "Nothing of note happened here at all. "
    "Nothing of note happened here either. "
    "Our rivals market the iPad Air in stores."
)


def _fake_spacy(text, _label_map):
    out = []
    for surface, t in (("iPhone 16 Pro", "COMMERCIAL_OFFERING"),
                       ("cloud services", "COMMERCIAL_OFFERING"),
                       ("iPad Air", "COMMERCIAL_OFFERING"), ("Acme Holdings Inc.", "COMPANY")):
        at = text.find(surface)
        if at >= 0:
            out.append({"text": surface, "start": at, "end": at + len(surface),
                        "spacy_type": t})
    return out


@pytest.fixture
def fake_spacy(monkeypatch):
    monkeypatch.setattr("kgspin_core.execution.ner.spacy._spacy_extract_entities", _fake_spacy)


def _cands(state):
    return {_normalize(o.attributes["surface"]): o for o in state.get("entity_candidate")}


def test_birth_components_absent_is_evidence_only(tmp_path, fake_spacy):
    st = _run(_flow(tmp_path, "mb_absent", scan={"fan_window": 0}), BIRTH_DOC, "mb0")
    assert "iphone 16 pro" not in _cands(st)
    assert not [e for e in _events(st, "model_detection")
                if e["inputs"].get("reason_code") == "model_birth"]


def test_birth_components_births_a_window_hit_and_gates_its_shape(tmp_path, fake_spacy):
    st = _run(_flow(tmp_path, "mb_on", scan={"fan_window": 0},
                    ner={"birth_components": ["spacy"]}), BIRTH_DOC, "mb1")
    cands = _cands(st)
    assert "iphone 16 pro" in cands, "a model hit inside the window births"
    born = cands["iphone 16 pro"]
    assert born.attributes["born_by"] == "spacy"
    assert BIRTH_DOC[slice(*born.attributes["span"])] == "iPhone 16 Pro"
    assert any(m.family == "spacy" for m in born.markers), "the birth hit is its first vote"
    assert "cloud services" not in cands, "a bare common noun births nothing"
    assert "ipad air" not in cands, "a hit outside every window is never read"
    ev = [e for e in _events(st, "model_detection", step="evidence_model_ner")
          if e["inputs"].get("reason_code") == "model_birth"]
    assert len(ev) == 1 and ev[0]["outcome"] == "applied"
    inp = ev[0]["inputs"]
    assert inp["born"] == 1 and inp["refused_shape"] == {"common_noun": 1}
    assert inp["birth_components"] == ["spacy"]
    reads = {e["inputs"].get("policy_key") for e in _events(st, "declared_input",
                                                            step="evidence_model_ner")}
    assert "evidence_model_ner.birth_components" in reads


def test_birth_components_outside_components_fails_loud(tmp_path, fake_spacy):
    with pytest.raises(ExecutionError, match="subset"):
        _run(_flow(tmp_path, "mb_bad", scan={"fan_window": 0},
                   ner={"birth_components": ["gliner"]}), BIRTH_DOC, "mb2")


def test_birth_components_without_windows_fails_loud(tmp_path, fake_spacy):
    with pytest.raises(ExecutionError, match="anchor windows only"):
        _run(_flow(tmp_path, "mb_nowin", ner={"birth_components": ["spacy"]}), BIRTH_DOC, "mb3")


def test_a_typer_vote_reaches_a_model_born_candidate_whatever_the_order(tmp_path, fake_spacy,
                                                                        monkeypatch):
    """spaCy runs before GLiNER; with GLiNER the birth component, spaCy's vote on the
    same surface is held and attached after the birth."""
    def fake_batch(texts, _plan):
        return [[{"text": "iPhone 16 Pro", "start": t.find("iPhone 16 Pro"),
                  "end": t.find("iPhone 16 Pro") + len("iPhone 16 Pro"),
                  "gliner_type": "COMMERCIAL_OFFERING", "gliner_confidence": 0.9}]
                if "iPhone 16 Pro" in t else [] for t in texts]
    monkeypatch.setattr("kgspin_core.execution._gliner_labels.gliner_hits_batch", fake_batch)
    monkeypatch.setattr(sb, "_assert_attempted_detectors_placed", lambda *a, **k: None)
    st = _run(_flow(tmp_path, "mb_order", scan={"fan_window": 0}, components=("spacy", "gliner"),
                    ner={"birth_components": ["gliner"]}), BIRTH_DOC, "mb4")
    born = _cands(st)["iphone 16 pro"]
    assert born.attributes["born_by"] == "gliner"
    assert {m.family for m in born.markers} >= {"gliner", "spacy"}
    ev = [e for e in _events(st, "model_detection", step="evidence_model_ner")
          if e["inputs"].get("reason_code") == "model_birth"][0]["inputs"]
    assert ev["typer_votes_attached"] == 1


# --- AC2 · fan_out_deep and the shared proposer ------------------------------

LIST_DOC = (
    "Acme Holdings Inc. is the registrant. "
    "Acme Holdings Inc. acquired Beta Corp, Gamma Corp, Delta Corp in 2024."
)


@pytest.mark.skip(reason="needs the GLiREL relation model, which is not in the public tree")
def test_fan_out_deep_runs_when_glirel_proposes_list_co_members(tmp_path, monkeypatch):
    """The breach, reproduced at executor level. Two members of one list proposed as
    each other's endpoints reach `_co_member_gap` — which refuses them (parser
    present) or reports the parser missing — under `rel_endpoint_binding` either way.
    Before the fix: ContractBreach at flow[8] enrich_relation_model."""
    from kgspin_core.tools import glirel_tool
    fake = _FakeGLiREL({"Beta Corp, Gamma Corp": [
        {"head_text": "Beta Corp", "tail_text": "Gamma Corp", "label": "acquired", "score": 0.9}]})
    monkeypatch.setattr(glirel_tool, "get_glirel_tool", lambda: fake)
    st = _run(_flow(tmp_path, "fod_list", base="fan_out_deep"), LIST_DOC, "fod")
    steps = [r.get("step") for r in st.signals.trace if "step" in r]
    assert "enrich_relation_model" in steps and steps[-1] == "suppressed_entity_registry", steps
    rel = _events(st, "rel_endpoint_binding", step="enrich_relation_model")
    assert rel, "the fixture must REACH the branch that breached, or it proves nothing"


def _marked_names(fn) -> set:
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_mark" \
                and len(node.args) >= 3 and isinstance(node.args[2], ast.Constant):
            out.add(node.args[2].value)
    return out


def test_every_mechanism_the_shared_proposer_marks_is_declared_by_both_callers():
    """The structural half: the two defects are one class — the shared helper
    learned a name one caller did not declare. `nli_entailment` is marked by
    `_nli_gate`, reached only where the step names `nli_model` (the H-module's arm)."""
    shared = set()
    for fn in (sb._relation_model_propose, sb._seat_universe, sb._co_member_gap):
        shared |= _marked_names(fn)
    assert shared >= {"rel_endpoint_binding", "relation_model_enrichment", "endpoint_type_binding"}
    for cap in ("enrich_relation_model", "extract_relationships_hmodule"):
        missing = shared - set(CAPABILITIES[cap].mechanisms)
        assert not missing, f"{cap} does not declare {sorted(missing)}"
