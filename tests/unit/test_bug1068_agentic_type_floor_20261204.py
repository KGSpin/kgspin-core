"""An agentic flow's candidates clear the bundle's per-type confidence floor on the
model's own claim. Scripted replies; no network, no model; invented names only.

Since the change to one definition of a type's evidence: the agreeing mass of the votes an observation COUNTED), the admit
per-type floor reads ``verdict.counted``. The agentic path types a candidate by the model's claim and runs no
observation, so its verdict counted nothing and EVERY agentic candidate was refused on any bundle that declares
``ontology.<T>.confidence_floor`` (both shipped twowiki examples declare 0.5): the graph was empty and the run reported
success. The fix: ``enforce_schema`` records the claim as the verdict's ONE counted vote, its mass the model's confidence
(1.0 when the model gave none) at the type's ``evidence_weights.<T>.agentic``. The floor compares that with itself.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from kgspin_core.algebra import Calibrator
from kgspin_core.algebra.observation import evidence_clears, type_evidence
from kgspin_core.flow.agentic_bindings import LLM_BACKEND
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.compiler import compile_flow_file
from kgspin_core.flow.executor import Executor
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS

from tests._native_bundle_double import native_bundle
from tests._round import round_bundle
from tests._starting_values import complete_bundle

FLOWS = Path(__file__).resolve().parents[1] / "fixtures" / "flows"
FLOOR = 0.5
REGISTRANT, TARGET, PRODUCT = "Northwind Holdings Corporation", "Brightwave Sensors Inc.", "Tideline Gauge"
TEXT = (f"{REGISTRANT} Annual Report\n"
        f"{REGISTRANT} completed the acquisition of {TARGET} in March.\n"
        f"{TARGET} makes the {PRODUCT}, an industrial sensor.\n")


class _Result:
    def __init__(self, text):
        self.text, self.model, self.tokens_used, self.finish_reason = text, "scripted", 0, "stop"
        self.prompt_tokens = self.completion_tokens = 0
        self.served_provider = self.served_model = None


def _floored_bundle():
    """A finance-shaped bundle with a per-type floor of 0.5 on every type (as the finance bundle of record and the
    shipped examples declare), definitions, and declared examples (the agentic flash flow shows them)."""
    return native_bundle(
        ontology={
            "COMPANY": {"definition": "A named business entity.", "confidence_floor": FLOOR,
                        "positive_examples": ["Example Widgets Ltd."], "negative_examples": ["the industry"]},
            "COMMERCIAL_OFFERING": {"definition": "A named product or service a company offers.",
                                    "confidence_floor": FLOOR, "positive_examples": ["Sample Meter"],
                                    "negative_examples": ["software"]},
        },
        tiers={"ORG": ["COMPANY"], "PRODUCT": ["COMMERCIAL_OFFERING"]},
        relationships={
            "acquired": {"subject_types": ["COMPANY"], "object_types": ["COMPANY"], "direction": "directed",
                         "definition": "When a Company obtains ownership of another Company.",
                         "positive_examples": [{"subject": "Example Widgets Ltd.", "object": "Sample Parts Co.",
                                                "note": "a completed purchase"}]},
            "offers": {"subject_types": ["COMPANY"], "object_types": ["COMMERCIAL_OFFERING"], "direction": "directed",
                       "definition": "When a Company makes or sells a named product.",
                       "positive_examples": [{"subject": "Example Widgets Ltd.", "object": "Sample Meter",
                                              "note": "a named product"}]},
        },
        identity={"analyst_persona": "a financial analyst of companies and the offerings they sell"},
        protagonist={"declaration_type": "COMPANY", "self_reference": ["we"]},
    )


class _FlashBackend:
    """A scripted agentic@3 extract reply: entities and edges with each edge's quote, sentence number and positions,
    read off the numbered sentences the prompt shows. ``confidence`` overrides an entity's stated confidence."""
    model = "scripted"

    def __init__(self, confidence=None):
        self.confidence = confidence or {}
        self.prompts = []

    def complete(self, prompt, **kw):
        self.prompts.append(prompt)
        body = prompt.rsplit("<<<UNTRUSTED_CONTENT", 1)[-1]
        sentences = {int(n): s for n, s in re.findall(r"^\[(\d+)\] (.*)$", body, flags=re.M)}

        def ev(quote, *names):
            for n, s in sentences.items():
                if quote in s and all(x in s for x in names):
                    i = s.index(quote)
                    return {"quote": quote, "sentence_index": n, "char_start": i, "char_end": i + len(quote)}
            return None

        ents = [(REGISTRANT, "COMPANY"), (TARGET, "COMPANY"), (PRODUCT, "COMMERCIAL_OFFERING")]
        entities = [{"text": t, "entity_type": ty, "confidence": self.confidence.get(t, 0.9), "evidence": ev(t)}
                    for t, ty in ents if ev(t)]
        s1 = f"{REGISTRANT} completed the acquisition of {TARGET} in March."
        s2 = f"{TARGET} makes the {PRODUCT}, an industrial sensor."
        rels = []
        if ev(s1):
            rels.append({"subject": {"text": REGISTRANT, "entity_type": "COMPANY"}, "predicate": "acquired",
                         "object": {"text": TARGET, "entity_type": "COMPANY"}, "confidence": 0.8, "evidence": ev(s1)})
        if ev(s2):
            rels.append({"subject": {"text": TARGET, "entity_type": "COMPANY"}, "predicate": "offers",
                         "object": {"text": PRODUCT, "entity_type": "COMMERCIAL_OFFERING"}, "confidence": 0.8,
                         "evidence": ev(s2)})
        return _Result(json.dumps({"entities": entities, "relationships": rels,
                                   "updated_entity_map": [[t, ty] for t, ty in ents]}))


def _weights(types):
    return {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor", "master_data", "agentic")}
            for t in types}


def _run(flow, bundle, backend, text, main_entity, types):
    services = {"bundle": bundle, "calibrator": Calibrator(_weights(types)), "main_entity": main_entity,
                "doc_id": "bug1068", LLM_BACKEND: backend}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        compile_flow_file(FLOWS / f"{flow}.FLOW.yaml"), text, ontology=bundle.ontology.eligibility,
        services=services)


def _flash(backend):
    return _run("agentic_flash", _floored_bundle(), backend, TEXT, REGISTRANT, ("COMPANY", "COMMERCIAL_OFFERING"))


def _events(state, mechanism, outcome=None):
    return [e for e in state.signal_ledger()["mechanism_events"]
            if e["mechanism"] == mechanism and (outcome is None or e["outcome"] == outcome)]


def test_the_double_declares_the_floor_the_test_is_about():
    b = _floored_bundle()
    assert b.ontology.get("COMPANY").confidence_floor == FLOOR == b.ontology.get("COMMERCIAL_OFFERING").confidence_floor


def test_the_models_claim_is_the_verdicts_one_counted_vote_at_its_confidence_and_weight():
    state = _flash(_FlashBackend())
    objs = list(state.objects.values())
    assert objs, [e["reason"] for e in _events(state, "agentic_call")]
    for o in objs:
        assert o.verdict.reason == "agentic_claim"
        assert len(o.verdict.counted) == 1, "one counted vote: the model's claim"
        vote = o.verdict.counted[0]
        assert vote.family == "agentic" and vote.type_name == o.verdict.type_name
        assert vote.calibrated == dict(o.verdict.distribution)[o.verdict.type_name] == 0.9 * 0.8
        assert vote.basis_ref.endswith("evidence_weights.agentic")
        assert type_evidence(o.verdict.counted, o.verdict.type_name) == 0.9 * 0.8


def test_agentic_flash_admits_on_a_bundle_with_per_type_floors():
    state = _flash(_FlashBackend())
    assert not _events(state, "confidence_floor_gate", "refused"), [
        e["reason"] for e in _events(state, "confidence_floor_gate", "refused")]
    admitted = {o.attributes["surface"] for o in state.get("admitted_entity")}
    assert {REGISTRANT, TARGET, PRODUCT} <= admitted
    preds = {r["predicate"] for r in state.get("admitted_relationship")}
    assert {"acquired", "offers"} <= preds


def test_a_claim_at_or_below_the_floor_is_refused_with_the_gates_reason():
    state = _flash(_FlashBackend(confidence={PRODUCT: 0.4}))
    refused = _events(state, "confidence_floor_gate", "refused")
    assert [e["inputs"]["score"] for e in refused] == [round(0.4 * 0.8, 6)] and PRODUCT in refused[0]["reason"]
    assert not evidence_clears(0.4, FLOOR) and evidence_clears(0.9, FLOOR)
    admitted = {o.attributes["surface"] for o in state.get("admitted_entity")}
    assert PRODUCT not in admitted and {REGISTRANT, TARGET} <= admitted


# --- the public path: agentic_analyst on the shipped twowiki example bundle, its floors as they are -------------------

PERSON, PLACE = "Ada Example", "Testville"
BIO = f"{PERSON} was a writer.\n{PERSON} was born in {PLACE}.\n"


class _AnalystBackend:
    """Scripted replies for the analyst's two passes (its inline prompts name the pass)."""
    model = "scripted"

    def complete(self, prompt, **kw):
        ents = [{"text": PERSON, "entity_type": "INDIVIDUAL_PERSON", "confidence": 0.9},
                {"text": PLACE, "entity_type": "GPE", "confidence": 0.9}]
        rels = []
        if "Relationship pass" in prompt:
            rels = [{"subject": {"text": PERSON, "entity_type": "INDIVIDUAL_PERSON"}, "predicate": "born_in",
                     "object": {"text": PLACE, "entity_type": "GPE"}, "confidence": 0.8,
                     "evidence": f"{PERSON} was born in {PLACE}."}]
        return _Result(json.dumps({"entities": ents, "relationships": rels}))


def test_agentic_analyst_admits_on_the_shipped_twowiki_bundle_with_its_floors():
    raw = round_bundle("twowiki")
    floors = {t: v.get("confidence_floor") for t, v in raw["ontology"]["effective_lists"].items()}
    assert floors["INDIVIDUAL_PERSON"] == 0.5 and floors["GPE"] == 0.5, "the shipped floors, untouched"
    bundle = complete_bundle(raw)
    state = _run("agentic_analyst", bundle, _AnalystBackend(), BIO, PERSON, tuple(floors))
    assert not _events(state, "confidence_floor_gate", "refused"), [
        e["reason"] for e in _events(state, "confidence_floor_gate", "refused")]
    admitted = {o.attributes["surface"] for o in state.get("admitted_entity")}
    assert {PERSON, PLACE} <= admitted
    assert any(r["predicate"] == "born_in" for r in state.get("admitted_relationship"))
