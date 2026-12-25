"""The probe artifact and flows, BUILT IN TEST CODE — no generated file is copied.

VP Eng close review (BLOCKER 1):
a bundle-like fixture must be produced by test code, never vendored from a
generator's output path. Everything here is written from scratch for the probe:

* :func:`build_artifact` — a v6.3 compiled-artifact dict with two types and five
  predicates, every value chosen for the mechanism it reaches (not for a domain);
  the pack vocabulary is a handful of generic English function words and marks,
  declared as the compiled list fields (``list_fields``, schema 6.3.48) by the shared double's own writer.
* :func:`flow` — the five flow classes the probe runs (discovery D/DH, fan-out
  F/FG, agentic), as step lists; step names and positions follow the ratified
  v6.3 flows, which ``test_the_probe_flows_keep_the_ratified_step_order`` checks
  against the governed copies in ``tests/fixtures/flows`` (read, not copied).

Every surface name in a probe text is fabricated.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

_NEGATION = {"tokens": ["not", "no longer", "formerly", "former", "previously", "ceased"],
             "source": "literal"}
_SEATS = lambda obj: {"subject": {"dominance_ratio": 1.25, "confidence_floor": {"COMPANY": 0.5}},  # noqa: E731
                      "object": {"dominance_ratio": 1.25, "confidence_floor": {obj: 0.5}}}
_FLOOR = {"anchor": 0.0, "cue_claim": 0.3, "model_proposal": 0.5, "construction": 0.0, "agentic_proposal": 0.5}

#: The pack blocks the probe flows read, as generic English (no instance names).
_VOCABULARY = {
    "abbreviations": ["approx", "etc", "vs"],
    "brand_symbols": ["©", "®", "℠", "™"],
    "definite_determiners": ["her", "his", "its", "my", "our", "that", "the", "their",
                             "these", "this", "those", "whose", "your"],
    "function_words": ["a", "an", "and", "are", "as", "at", "by", "for", "from", "if", "in",
                       "is", "its", "of", "on", "or", "the", "these", "to", "was", "were",
                       "with"],
    "honorifics": ["Dr", "Mr", "Mrs", "Ms"],
    "list_delimiters": [",", ";", "and", "or"],
}


def _formation(**over: Any) -> Dict[str, Any]:
    base = {"type_signature": False, "enumeration": "disabled", "subject_gate": "disabled",
            "object_typing_by_role": "disabled", "subject_coreference": "disabled",
            "possessive_is_rel_marker": False, "object_seat": "first_typed_after_trigger",
            "acquirer_clause_licence": False, "possessor_parent": False,
            "structural_token_endpoint": True, "subject_clause_gap_tokens": 4,
            "structural_token_min_lower_occurrences": 3}
    base.update(over)
    return base


def _predicate(definition, obj, label, *, kind, anchors=(), cues=None, formation=None,
               symmetric=False, role="subject"):
    rel = {"definition": definition, "subject_types": ["COMPANY"], "object_types": [obj],
           "symmetric": symmetric, "protagonist_role": role, "relation_kind": kind,
           "signal_strength": 0.3, "excludes": [], "extraction_hints": {},
           "anchors": [{"tokens": list(anchors), "source": "literal"}] if anchors else [],
           "negation": [dict(_NEGATION)], "formation": formation or _formation(),
           "confidence_floor": dict(_FLOOR), "seats": _SEATS(obj), "model_label": label}
    if cues is not None:
        rel["cues"] = cues
    return rel


def _type(definition, label, anchors, keywords=()):
    return {"anchors": anchors,
            "keywords": [{"tokens": list(keywords), "source": "literal"}] if keywords else [],
            "stoplist": [{"tokens": ["company", "firm"], "source": "literal",
                          "match": "whole_surface"}],
            "negation": [], "span_completion": "enabled", "confidence_floor": 0.5,
            "definition": definition, "surface_policy": "core", "model_label": label}


def _weights() -> Dict[str, Any]:
    fam = {f: {"value": v, "lineage": "bootstrap"} for f, v in (
        ("agentic", 0.7), ("anchor", 0.85), ("gliner", 0.7), ("keyword", 0.9),
        ("master_data", 0.8), ("role", 0.5), ("seat_prior", 0.5),
        ("type_signature", 0.5), ("sibling", 0.5))}
    fam["spacy"] = {"value": 0.7, "lineage": "bootstrap", "normalization": 0.5}
    return fam


def build_artifact(kinds: Optional[Dict[str, Optional[str]]] = None) -> Dict[str, Any]:
    """A fresh probe artifact. ``kinds`` overrides ``relation_kind`` per predicate;
    ``None`` removes the field (the undeclared arm)."""
    from tests._native_bundle_double import _pack_defaults, _with_lists

    # a format-4 artifact; the round's blocks from the shared double, this probe's
    # own blocks over them
    from tests._adr110 import legal_block
    vocabulary = {**_pack_defaults(), **copy.deepcopy(_VOCABULARY),
                  # the probe's own legal forms (the retired `corporate_suffixes` words), as the one block
                  "corporate_legal_forms": legal_block("Co", "Corp", "Corporation", "Inc", "LLC", "Ltd")}
    relationships = {
        # trigger rule (anchor phrase) + ent-first type-signature seam (cue "took over")
        "acquired": _predicate(
            "One company gains control of another.", "COMPANY", "acquired", kind="standard",
            anchors=("acquired", "purchased"),
            cues={"threshold": 1.0, "tokens": [{"token": "took over", "weight": 1.0}]},
            formation=_formation(type_signature=True, acquirer_clause_licence=True)),
        # trigger rule only; a symmetric pair with no cue block
        "competes_with": _predicate(
            "Two companies are rivals.", "COMPANY", "competes with", kind="cross_hub",
            anchors=("competes with", "rivals"), symmetric=True, role=None),
        # rel-first claimed-span seam: a cue sum claims the span, offerings take seats
        "offers": _predicate(
            "A company sells a named offering.", "COMMERCIAL_OFFERING", "offers",
            kind="standard",
            cues={"threshold": 1.0, "tokens": [
                {"token": "sells", "weight": 1.0}, {"token": "product", "weight": 0.2},
                {"token": "clients", "weight": 0.2}]},
            formation=_formation(type_signature=True, object_seat="typed_offerings_in_span",
                                 enumeration="enabled", possessive_is_rel_marker=True,
                                 possessor_seat="subject", subject_coreference=["COMPANY"])),
        # two predicates the cue-refusal probes arm (or leave unarmed) per test
        "partners_with": _predicate(
            "Two companies work together.", "COMPANY", "partners with", kind="cross_hub",
            anchors=("partnered with",)),
        "licenses": _predicate(
            "A company licenses a named offering.", "COMMERCIAL_OFFERING", "licenses",
            kind="standard", anchors=("licensed",)),
    }
    for name, kind in (kinds or {}).items():
        if kind is None:
            relationships[name].pop("relation_kind", None)
        else:
            relationships[name]["relation_kind"] = kind
    return _with_lists({
        "artifact": "compiled_domain_bundle",
        "artifact_format": 4,
        "bundle_schema_version": "6.3.48",
        "identity": {"bundle_schema_version": "6.3.48",
                     "name": "unread-levers-probe", "domain": "probe",
                     "domain_version": "0.0.1-probe",
                     "description": "Built in test code for the unread-levers probe."},
        "ontology": {
            "children_by_parent": {"ORG": ["COMPANY"], "PRODUCT": ["COMMERCIAL_OFFERING"]},
            "effective_lists": {
                "COMPANY": _type(
                    "A named business entity.", "company",
                    [{"tokens": ["Corp", "Corporation", "Inc", "LLC", "Ltd"],
                      "source": "literal", "position": "trailing", "surface": "strip"}]),
                "COMMERCIAL_OFFERING": _type(
                    "A named product or service offered commercially.", "offering",
                    [{"tokens": ["™", "®"], "source": "literal",
                      "position": "trailing", "surface": "strip", "role": "delimiter"}]),
            },
            "suppress": [],
        },
        "evidence_weights": {"COMPANY": _weights(), "COMMERCIAL_OFFERING": _weights()},
        "evidence_weights_basis": "declared_lineage:bootstrap",
        "relationships": relationships,
        "protagonist": {"declaration_type": "COMPANY", "self_reference": [
            {"tokens": ["our", "we"], "source": "literal", "use": "resolve",
             "referent": "protagonist", "match": "whole_surface"}]},
        "identity_resolution": {"dominance_ratio": 1.25, "recency_window_sentences": 5,
                                "families": {f: {"weight": 0.5} for f in (
                                    "agreement", "contrast", "declared", "head_noun",
                                    "legal_suffix", "recency", "surname")}},
        "gliner_label_mode": "plain_set",
    }, vocabulary)


# --------------------------------------------------------------------------- flows

_IDENTITY = {"version": "6.3.0", "pipeline_schema_version": "6.3",
             "engine_release": "core_extractor_2026.09.1"}
_SIEVES = {"step": "clean_candidates", "policy": {"sieves": [
    "lowercase_multiword", "span_shape", "sentence_initial_function_word",
    "ixbrl_camelcase_residue"]}}
_OBSERVE = lambda k: {"step": "observe_type", "tags": ["typing"], "policy": {  # noqa: E731
    "quorum_min_families": 1, "dominance": {"test": "ratio", "threshold": 1.25},
    "abstention": ["UNKNOWN", "AMBIGUOUS"], "protection": ["identity_confirmed_entropy_lock"],
    "k_truncation": k}}
_CLOSE = [{"step": "re_observe", "passes": 1, "monotone": "strictly_improving",
           "retraction": "derived_markers", "min_independent_sources": 2},
          {"step": "admit", "graduation": {"min_rel_support": 0}},
          {"step": "suppressed_entity_registry"}]


def _ent_first(components: List[str], k: int, extractors: List[Dict[str, Any]]):
    return ([{"step": "preprocess_layout"},
             {"step": "chunk_text", "max_chars": 4000, "overlap": 200},
             {"step": "detect_entities", "components": components}, _SIEVES,
             {"step": "evidence_keywords"}, {"step": "evidence_anchors"},
             {"step": "register_doc_aliases"}, _OBSERVE(k), {"step": "identity_snap"}]
            + extractors + [{"step": "sieve_relationships", "tags": ["bind_relationships"]}]
            + _CLOSE)


def _rel_first(components: List[str], k: int, glirel: bool):
    return ([{"step": "preprocess_layout"},
             {"step": "scan_relationship_signals", "tags": ["rel_scan"]},
             {"step": "birth_slugs", "policy": {"max_candidates_per_role": 50, "top_k": 50}},
             {"step": "coalesce_slugs", "identity": "normalized_surface_and_section"},
             _SIEVES, {"step": "evidence_keywords"},
             {"step": "evidence_model_ner", "components": components},
             {"step": "evidence_anchors"}]
            + ([{"step": "enrich_relation_model"}] if glirel else [])
            + [{"step": "register_doc_aliases"}, {"step": "claim_spans"}, _OBSERVE(k),
               {"step": "identity_snap"},
               {"step": "bind_relationships", "policy": {"max_occurrences_per_role": 50}}]
            + _CLOSE)


_TRIGGER = {"step": "extract_relationships_trigger", "tags": ["bind_relationships"]}
_HMODULE = {"step": "extract_relationships_hmodule", "tags": ["bind_relationships"]}

#: probe class -> (the ratified flow whose step order it keeps, its step list).
FLOWS = {
    "d": ("discovery_rapid", lambda: _ent_first(["spacy"], 3, [_TRIGGER])),
    "dh": ("discovery_deep", lambda: _ent_first(["spacy", "gliner"], 5, [_HMODULE, _TRIGGER])),
    "f": ("fan_out_rapid", lambda: _rel_first(["spacy"], 3, glirel=False)),
    "fg": ("fan_out_deep", lambda: _rel_first(["spacy", "gliner"], 5, glirel=True)),
    "agentic": ("agentic_flash", lambda: [
        {"step": "preprocess_layout"},
        {"step": "chunk_text", "max_chars": 12000, "overlap": 400},
        {"step": "agentic_extract", "template": "full_shot"},
        {"step": "enforce_schema"},
        {"step": "admit", "graduation": {"min_rel_support": 0}},
        {"step": "suppressed_entity_registry"}]),
}

#: The agentic flow's inline template, as the ratified flash flow declares it.
_FULL_SHOT = ("Persona: {persona_prompt}. Full-shot extraction over {n} chunks; you are "
              "processing chunk {i}. Extract entities and relationships. Field definitions: "
              "{domain_field_definitions}. Output must follow: {domain_schema}. "
              "{domain_pre_prompt} {domain_post_prompt}")


def flow(name: str) -> Dict[str, Any]:
    """The probe flow ``name`` as a v6.3 flow dict (graduation floor 0)."""
    ratified, steps = FLOWS[name]
    out = {"identity": {"name": f"probe_{name}", "display_name": f"probe {name}",
                        "description": f"unread-levers probe, step order of {ratified}",
                        **_IDENTITY},
           "dependencies": {"linguistic_pack": "linguistic/en@6"},
           "flow": __import__("tests._fixture_flows", fromlist=["x"]).collapse_order_steps(steps())}
    if name == "agentic":
        out["prompts"] = {"full_shot": {"region": "extraction", "value": _FULL_SHOT}}
    else:
        out["scoring_scope"] = "birth_seeded" if name in ("d", "dh") else "full_vocab"
    return out
