"""Two engine defects found reading filing run records, fixed off the release.

- **``ixbrl_camelcase_residue`` vetoed a product name.** The sieve refused any surface of the CamelCase shape
  (a diagnostic test's brand name, written in prose), though its rule is about XBRL concept names that leaked into the candidate
  pool. It now refuses only a surface the document itself writes as a concept, with a taxonomy prefix.
- **the filer's own short name was refused as a heading word** (``structural_token_endpoint``, shape
  ``lower_single``) on the agentic spine: (i) the document's lower-case count read web and e-mail addresses
  ("www.<name>.com", "ir@<name>.com") as the word written in lower case; (ii) the agentic spine never bound the
  filing's defined term for its filer to the registrant, which the deterministic spines do in
  ``register_doc_aliases``.

Model-free: pure functions, and one scripted agentic run (no network, no model reply). Invented names only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from kgspin_core.algebra import Calibrator
from kgspin_core.execution._candidate_sieves import PASSED, REFUSED, run_sieve, xbrl_concepts_in
from kgspin_core.flow import agentic_bindings as ab
from kgspin_core.flow.agentic_bindings import LLM_BACKEND
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.compiler import compile_flow_file
from kgspin_core.flow.executor import Executor
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS, _lower_token_counts, _structural_shape

from tests._native_bundle_double import native_bundle

ROOT = Path(__file__).resolve().parents[2]
FLOWS = ROOT / "tests" / "fixtures" / "flows"


# --------------------------------------------------------------------------- the sieve needs iXBRL evidence

def test_a_camelcase_name_in_prose_is_not_refused_without_ixbrl_evidence():
    text = "Our tests include Genomic Profiling Testing (LumiScanFx), and other biomarker tests."
    concepts = xbrl_concepts_in(text)
    assert concepts == frozenset()
    v = run_sieve("ixbrl_camelcase_residue", surface="LumiScanFx", xbrl_concepts=concepts)
    assert v.state == PASSED and "never writes it as an XBRL concept" in v.reason


def test_a_concept_the_document_writes_with_a_taxonomy_prefix_is_refused():
    text = "0000001 2025-12-31 us-gaap:AccruedLiabilitiesCurrent xyz:SegmentReportingMember\nRevenue rose."
    concepts = xbrl_concepts_in(text)
    assert concepts == {"AccruedLiabilitiesCurrent", "SegmentReportingMember"}
    for surface in ("AccruedLiabilitiesCurrent", "SegmentReportingMember"):
        assert run_sieve("ixbrl_camelcase_residue", surface=surface, xbrl_concepts=concepts).state == REFUSED
    # the same shape the document never prefixes is a name
    assert run_sieve("ixbrl_camelcase_residue", surface="LumiScanFx", xbrl_concepts=concepts).state == PASSED


def test_a_concept_named_as_a_taxonomy_uris_fragment_is_refused():
    """A hidden extensible-list fact's value names a concept by its taxonomy URI, with no prefix in front of it."""
    text = "P3Y http://example.org/xyz/2024#AccruedLiabilitiesCurrent https://example.org/a/b#ShortName Revenue."
    concepts = xbrl_concepts_in(text)
    assert concepts == {"AccruedLiabilitiesCurrent", "ShortName"}
    assert run_sieve("ixbrl_camelcase_residue", surface="AccruedLiabilitiesCurrent",
                     xbrl_concepts=concepts).state == REFUSED


def test_no_evidence_at_all_refuses_nothing_and_a_short_shape_is_not_judged():
    assert run_sieve("ixbrl_camelcase_residue", surface="AccruedLiabilitiesCurrent").state == PASSED
    assert run_sieve("ixbrl_camelcase_residue", surface="LumiScan",
                     xbrl_concepts=frozenset({"LumiScan"})).state == PASSED      # two segments: not the shape


def test_a_url_or_a_ratio_is_not_a_taxonomy_prefix():
    assert xbrl_concepts_in("see https://Example.com/AboutUsPage and a 3:Two ratio") == frozenset()


# --------------------------------------------------------------------------- the lower-case count

def test_web_and_mail_addresses_are_not_lower_case_writing():
    text = ("Visit www.northwind.com, blogs.northwind.com and investor.northwind.com/news, or write to "
            "northwind.ir@example.com or https://northwind.io/about.")
    assert _lower_token_counts(text).get("northwind", 0) == 0


def test_ordinary_lower_case_words_are_still_counted():
    text = "the company sells; e.g. a company plan, i.e. the U.S. company. See www.company.com."
    counts = _lower_token_counts(text)
    assert counts["company"] == 3          # the address is not a fourth
    assert counts["e"] == 2 and counts["the"] == 2


def test_a_name_written_in_lower_case_only_in_addresses_is_not_a_heading_word():
    text = ("Northwind sells analytics. Contact northwind.ir@example.com, www.northwind.com, "
            "blogs.northwind.com or www.investor.northwind.com.")
    spans = [(m.start(), m.end()) for m in re.finditer("Northwind", text)]
    assert _structural_shape("Northwind", spans, text, _lower_token_counts(text), frozenset(), False, 3) is None
    # three real lower-case uses still make it a heading word, as before
    text2 = text + " The northwind blew; a northwind came; northwind season."
    assert _structural_shape("Northwind", spans, text2, _lower_token_counts(text2), frozenset(),
                             False, 3) == "lower_single"


# --------------------------------------------------------------------------- the filer's defined term

DECLARED = "Northwind Analytics, Inc."
SHORT = "Northwind"
TARGET = "Brightwave Sensors"


class _Result:
    def __init__(self, text):
        self.text, self.model, self.tokens_used, self.finish_reason = text, "scripted", 0, "stop"
        self.prompt_tokens = self.completion_tokens = 0
        self.served_provider = self.served_model = None


class _Backend:
    """A scripted agentic@3 reply: ``entities`` as written, and one ``acquired`` edge from ``subject`` to TARGET
    quoting the sentence that holds ``quote``."""
    model = "scripted"

    def __init__(self, entities, subject, quote):
        self.entities, self.subject, self.quote = entities, subject, quote

    def complete(self, prompt, **_kw):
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


def _bundle():
    return native_bundle(
        ontology={"COMPANY": {"definition": "A named business entity.", "confidence_floor": 0.5,
                              "document_name_matching": {"key_steps": ["defined_term"], "naming": "longest_form"}}},
        tiers={"ORG": ["COMPANY"]},
        relationships={"acquired": {"subject_types": ["COMPANY"], "object_types": ["COMPANY"],
                                    "direction": "directed",
                                    "definition": "When a Company obtains ownership of another Company."}},
        identity={"analyst_persona": "an analyst of companies"},
        protagonist={"declaration_type": "COMPANY", "self_reference": ["we"]},
    )


def _flow(tmp_path):
    raw = yaml.safe_load((FLOWS / "agentic_flash.FLOW.yaml").read_text())
    if not any(s["step"] == "resolve_self_reference" for s in raw["flow"]):
        out = []
        for st in raw["flow"]:
            out.append(st)
            if st["step"] == "enforce_schema":
                out.append({"step": "resolve_self_reference"})
        raw["flow"] = out
    path = tmp_path / "agentic_flash_seat.FLOW.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return compile_flow_file(path)


def _run(tmp_path, text, backend):
    bundle = _bundle()
    weights = {"COMPANY": {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor", "master_data", "agentic")}}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        _flow(tmp_path), text, ontology=bundle.ontology.eligibility,
        services={"bundle": bundle, "calibrator": Calibrator(weights), "main_entity": DECLARED,
                  "doc_id": "filer-term", LLM_BACKEND: backend})


def _bound(state):
    return [e for e in state.signal_ledger()["mechanism_events"]
            if e["mechanism"] == "self_reference_registration" and e["outcome"] == "resolved"
            and (e.get("inputs") or {}).get("reason_code") == ab.REGISTRANT_DEFINED_TERM]


def _short(state):
    return [o for o in state.get("entity_candidate") if o.attributes.get("surface") == SHORT]


def test_the_filers_parenthetical_short_name_binds_to_the_registrant(tmp_path):
    sentence = f"{SHORT} acquired {TARGET} in March."
    text = f"{DECLARED} (“{SHORT}”) sells analytics.\n{sentence}\n"
    state = _run(tmp_path, text, _Backend([DECLARED, SHORT, TARGET], SHORT, sentence))
    assert len(_bound(state)) == 1, _bound(state)
    reg = [o for o in state.get("entity_candidate") if o.attributes.get("is_protagonist")]
    assert len(reg) == 1
    short = _short(state)
    assert short and all(o.attributes.get("resolves_to") == reg[0].object_id for o in short)
    assert short[0].attributes.get("resolved_by") == "doc_alias:defined_term"
    # the edge the model wrote on the short name is the registrant's
    assert any(r["predicate"] == "acquired" and r["subject"] == reg[0].object_id
               for r in state.get("admitted_relationship"))


def test_a_short_name_quoted_before_the_registrant_binds_too(tmp_path):
    sentence = f"{SHORT} acquired {TARGET} in March."
    text = (f"As used in this report, the terms “{SHORT},” “we” and “our” mean "
            f"{DECLARED} and its subsidiaries.\n{sentence}\n")
    state = _run(tmp_path, text, _Backend([DECLARED, SHORT, TARGET], SHORT, sentence))
    assert len(_bound(state)) == 1, _bound(state)
    assert "quoted before the registrant" in _bound(state)[0]["reason"]


def test_a_name_the_filing_never_defines_for_its_filer_stays_its_own_node(tmp_path):
    other = "Northwind Labs"     # shares a word, but no defining parenthetical and not a short form of the name
    sentence = f"{other} acquired {TARGET} in March."
    text = f"{DECLARED} (“the Group”) sells analytics.\n{sentence}\n"
    state = _run(tmp_path, text, _Backend([DECLARED, other, TARGET], other, sentence))
    assert _bound(state) == []
    labs = [o for o in state.get("entity_candidate") if o.attributes.get("surface") == other]
    assert labs and not labs[0].attributes.get("resolves_to")
