"""The agentic flows seat the run's declared subject. Scripted replies; no network, no
model; invented names only.

The agentic flows of record declared no ``resolve_self_reference``, so the declared main entity was never seated: no
admitted node was the subject, and the runner refused a run (``registrant_present_not_seated``) whenever the model
named the subject by a fuller form than the declared name. The step is core's agentic seat step (the shared
declared-name match and birth search, then self-reference resolution). This unit:

- **the fuller-form rule (agentic only):** when the model never wrote the declared name as a candidate of its own,
  its fuller forms of it ("Dr. ...", "... Partners LLC") are its names for the subject. The fewest-words one is the
  subject when nothing else is, and every other one binds to it. A lower-case added word ("... sensors") is
  something else.
- **the declaration's counted vote:** a subject typed by the declaration carries one counted vote, so the per-type
  floor reads it (the shape).
- **the self-reference check in the agentic validator:** an edge with the subject at an end is located through the
  subject's declared names, then through the bundle's self-reference tokens ("we").
- **a latent ``NameError``:** the step's resolution loop read an undefined name since ``7bad1ff71``. No flow
  of record declared the step, so nothing ran it.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import yaml

from kgspin_core.algebra import Calibrator
from kgspin_core.algebra.observation import type_evidence
from kgspin_core.flow import agentic_bindings as ab
from kgspin_core.flow.agentic_bindings import LLM_BACKEND
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.compiler import compile_flow_file
from kgspin_core.flow.executor import Executor
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS

from tests._native_bundle_double import native_bundle

ROOT = Path(__file__).resolve().parents[2]
FLOWS = ROOT / "tests" / "fixtures" / "flows"
RUNNER = ROOT / "scripts" / "spec" / "run_extract.py"

DECLARED = "Northwind Analytics"
FULLER = "Northwind Analytics Partners LLC"
TARGET = "Brightwave Sensors"
WE_SENTENCE = f"We acquired {TARGET} in March."


class _Result:
    def __init__(self, text):
        self.text, self.model, self.tokens_used, self.finish_reason = text, "scripted", 0, "stop"
        self.prompt_tokens = self.completion_tokens = 0
        self.served_provider = self.served_model = None


def _bundle():
    return native_bundle(
        ontology={"COMPANY": {"definition": "A named business entity.", "confidence_floor": 0.5,
                              "document_name_matching": {"key_steps": ["cut_form"], "naming": "longest_form"}}},
        tiers={"ORG": ["COMPANY"]},
        relationships={"acquired": {"subject_types": ["COMPANY"], "object_types": ["COMPANY"],
                                    "direction": "directed",
                                    "definition": "When a Company obtains ownership of another Company."}},
        identity={"analyst_persona": "an analyst of companies"},
        protagonist={"declaration_type": "COMPANY", "self_reference": ["we"]},
    )


class _Backend:
    """A scripted agentic@3 reply over the numbered sentences the prompt shows: ``entities`` are written as given,
    and one ``acquired`` edge from ``subject`` to TARGET quotes the sentence that holds ``quote``."""
    model = "scripted"

    def __init__(self, entities, subject, quote):
        self.entities, self.subject, self.quote = entities, subject, quote

    def complete(self, prompt, **kw):
        body = prompt.rsplit("<<<UNTRUSTED_CONTENT", 1)[-1]
        sentences = {int(n): s for n, s in re.findall(r"^\[(\d+)\] (.*)$", body, flags=re.M)}

        def ev(quote):
            for n, s in sentences.items():
                if quote in s:
                    i = s.index(quote)
                    return {"quote": quote, "sentence_index": n, "char_start": i, "char_end": i + len(quote)}
            return None

        ents = [{"text": t, "entity_type": "COMPANY", "confidence": 0.9, "evidence": ev(t)}
                for t in self.entities if ev(t)]
        rels = [{"subject": {"text": self.subject, "entity_type": "COMPANY"}, "predicate": "acquired",
                 "object": {"text": TARGET, "entity_type": "COMPANY"}, "confidence": 0.8,
                 "evidence": ev(self.quote)}]
        return _Result(json.dumps({"entities": ents, "relationships": rels,
                                   "updated_entity_map": [[t, "COMPANY"] for t in self.entities]}))


def _flow(tmp_path, seat=True):
    """The fixture agentic_flash, with ``resolve_self_reference`` after enforce_schema (blueprint's unit-14 step)."""
    raw = yaml.safe_load((FLOWS / "agentic_flash.FLOW.yaml").read_text())
    if seat and not any(s["step"] == "resolve_self_reference" for s in raw["flow"]):
        out = []
        for st in raw["flow"]:
            out.append(st)
            if st["step"] == "enforce_schema":
                out.append({"step": "resolve_self_reference"})
        raw["flow"] = out
    path = tmp_path / f"agentic_flash{'_seat' if seat else ''}.FLOW.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return compile_flow_file(path)


def _run(tmp_path, text, backend, main_entity=DECLARED, seat=True):
    bundle = _bundle()
    weights = {"COMPANY": {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor", "master_data", "agentic")}}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        _flow(tmp_path, seat), text, ontology=bundle.ontology.eligibility,
        services={"bundle": bundle, "calibrator": Calibrator(weights), "main_entity": main_entity,
                  "doc_id": "bug1070", LLM_BACKEND: backend})


def _events(state, mechanism, outcome=None):
    return [e for e in state.signal_ledger()["mechanism_events"]
            if e["mechanism"] == mechanism and (outcome is None or e["outcome"] == outcome)]


def _subject(state):
    return [o for o in state.get("admitted_entity") if o.attributes.get("is_protagonist")]


def _runner():
    spec = importlib.util.spec_from_file_location("_t_run_extract_subject_seat", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


#: the text writes the subject once, by its fuller form: the shared birth search finds the declared name only inside
#: the model's candidate, so it births nothing, and the fuller form is the subject
FULLER_TEXT = f"{FULLER} sells analytics.\n{WE_SENTENCE}\n"


def test_a_fuller_form_of_the_declared_name_is_the_seated_subject(tmp_path):
    state = _run(tmp_path, FULLER_TEXT, _Backend([FULLER, TARGET], FULLER, WE_SENTENCE))
    seated = _subject(state)
    assert [o.attributes["surface"] for o in seated] == [FULLER]
    res = _events(state, "protagonist_resolution")
    assert len(res) == 1 and res[0]["inputs"]["basis"] == ab.FULLER_FORM, res
    assert not seated[0].attributes.get("placeholder")


def test_the_runner_no_longer_refuses_the_run(tmp_path):
    state = _run(tmp_path, FULLER_TEXT, _Backend([FULLER, TARGET], FULLER, WE_SENTENCE))
    assert _runner().strong_core_metrics(state, DECLARED)["protagonist_found_as_candidate"] is True
    # the shipped flow (no seat step) is what the runner refused
    before = _run(tmp_path, FULLER_TEXT, _Backend([FULLER, TARGET], FULLER, WE_SENTENCE), seat=False)
    assert _runner().strong_core_metrics(before, DECLARED)["protagonist_found_as_candidate"] is False


def test_a_registrant_edge_is_verified_against_a_we_sentence(tmp_path):
    state = _run(tmp_path, FULLER_TEXT, _Backend([FULLER, TARGET], FULLER, WE_SENTENCE))
    rels = [r for r in state.get("admitted_relationship") if r["predicate"] == "acquired"]
    assert len(rels) == 1
    v = rels[0]["metadata"]["evidence_validation"]
    assert v["evidence_status"] == "verified", v
    assert v["detail"].startswith(ab.SUBJECT_VIA_SELF_REFERENCE) and "'we'" in v["detail"]


def test_a_we_sentence_does_not_verify_an_edge_of_another_subject(tmp_path):
    other = "Harbor Freight Lines"
    text = f"{FULLER} Annual Report\n{other} is a carrier.\n{WE_SENTENCE}\n"
    state = _run(tmp_path, text, _Backend([FULLER, other, TARGET], other, WE_SENTENCE))
    v = [r for r in state.get("relationship_candidate") if r["predicate"] == "acquired"][0]
    v = v["metadata"]["evidence_validation"]
    assert v["evidence_status"] == "unverified" and v["reason"] == "surface_missing", v


def test_a_lower_case_added_word_is_not_a_fuller_form():
    lead, trail = frozenset(), frozenset({"llc"})
    assert ab._fuller_form_extra(FULLER, DECLARED, lead, trail) == 2
    assert ab._fuller_form_extra("Dr. Ada Example", "Ada Example", lead, trail) == 1
    assert ab._fuller_form_extra(f"{DECLARED} sensors", DECLARED, lead, trail) is None
    assert ab._fuller_form_extra(DECLARED, DECLARED, lead, trail) is None
    assert ab._fuller_form_extra("Eastwind Analytics", DECLARED, lead, trail) is None


def test_when_the_model_wrote_the_name_itself_its_fuller_forms_stay_its_own_nodes(tmp_path):
    division = f"{DECLARED} Labs"
    text = f"{DECLARED} Annual Report\n{division} builds tools.\n{WE_SENTENCE}\n"
    state = _run(tmp_path, text, _Backend([DECLARED, division, TARGET], DECLARED, WE_SENTENCE))
    assert [o.attributes["surface"] for o in _subject(state)] == [DECLARED]
    assert not [e for e in _events(state, "self_reference_registration", "resolved")
                if e["inputs"].get("reason_code") == ab.FULLER_FORM]
    labs = [o for o in state.get("entity_candidate") if o.attributes.get("surface") == division]
    assert len(labs) == 1 and not labs[0].attributes.get("resolves_to")


def test_a_subject_typed_by_the_declaration_clears_the_per_type_floor(tmp_path):
    """The model names the subject only by a fuller form; the text also writes the declared name alone, so the shared
    search births the subject on it (typed by the declaration). The fuller form binds to it."""
    text = f"{FULLER} Annual Report\n{DECLARED} sells analytics.\n{WE_SENTENCE}\n"
    state = _run(tmp_path, text, _Backend([FULLER, TARGET], FULLER, WE_SENTENCE))
    seated = _subject(state)
    assert [o.attributes["surface"] for o in seated] == [DECLARED], [
        e["reason"] for e in _events(state, "confidence_floor_gate", "refused")]
    v = seated[0].verdict
    assert v.reason == "protagonist_declaration" and len(v.counted) == 1
    assert type_evidence(v.counted, "COMPANY") == 0.8          # the type's master_data weight
    bound = [e for e in _events(state, "self_reference_registration", "resolved")
             if e["inputs"].get("reason_code") == ab.FULLER_FORM]
    assert len(bound) == 1
    assert any(r["predicate"] == "acquired" and r["subject"] == seated[0].object_id
               for r in state.get("admitted_relationship"))


def test_self_reference_mentions_resolve_without_raising(tmp_path):
    """The resolution loop's undefined name (7bad1ff71): a candidate written as a self-reference resolves onto the
    subject."""
    text = f"{DECLARED} Annual Report\nWe sell analytics.\n{WE_SENTENCE}\n"
    state = _run(tmp_path, text, _Backend([DECLARED, "We", TARGET], DECLARED, WE_SENTENCE))
    assert [o.attributes["surface"] for o in _subject(state)] == [DECLARED]
    assert _events(state, "self_reference_registration", "resolved")
