"""Unit tests for the example∩eval=∅ disjointness gate (clean-seed part 4).

Covers the Task-1 acceptance bar: a leaky bundle fails with the right
offenders; a disjoint bundle passes; alias / subsidiary / surface-variant
forms are caught; the gate is entity-set-parameterized and domain-agnostic
(hardcodes no company); an empty eval set trivially passes.
"""

from __future__ import annotations

from tests._adr110 import gate_forms, pack_blocks

# RE-PINNED (ADR-110 T12): the gate's legal forms are passed in (required)
LF = gate_forms()
#: R12: the leading determiners are the pack's definite_determiners block, whole
DET = tuple(pack_blocks("definite_determiners")["definite_determiners"])

from pathlib import Path

import pytest

from kgspin_core.execution.disjointness_gate import (
    FIELD_CLASS_EXAMPLE,
    FIELD_CLASS_RULE_CONFIG,
    MATCH_CONTAINED,
    MATCH_CORE_FORM,
    MATCH_EXACT_ALIAS,
    MATCH_NORMALIZED,
    validate_examples_disjoint,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "disjointness"
EVAL_SET = FIXTURES / "eval-entity-set.json"
LEAKY = FIXTURES / "leaky_bundle.yaml"
CLEAN = FIXTURES / "clean_bundle.yaml"


# ---------------------------------------------------------------------------
# Fixture-bundle level
# ---------------------------------------------------------------------------


def test_leaky_bundle_fails() -> None:
    result = validate_examples_disjoint(LEAKY, EVAL_SET, legal_forms=LF, leading_determiners=DET)
    assert result.is_disjoint is False
    assert result.passed is False
    assert len(result.offenders) >= 1


def test_clean_bundle_passes() -> None:
    result = validate_examples_disjoint(CLEAN, EVAL_SET, legal_forms=LF, leading_determiners=DET)
    assert result.is_disjoint is True
    assert result.offenders == []


def test_leaky_offenders_cover_every_leak_class() -> None:
    result = validate_examples_disjoint(LEAKY, EVAL_SET, legal_forms=LF, leading_determiners=DET)

    # Example leak via free-text containment ("Apple Inc." in a sentence).
    assert any(
        o.field_class == FIELD_CLASS_EXAMPLE
        and o.match_tier == MATCH_CONTAINED
        and o.matched_eval_entity == "Apple Inc."
        for o in result.offenders
    )
    # Rule/config leak via exact alias ("MSFT" keyword == Microsoft alias).
    assert any(
        o.field_class == FIELD_CLASS_RULE_CONFIG
        and o.match_tier == MATCH_EXACT_ALIAS
        and o.token == "MSFT"
        and o.matched_eval_entity == "Microsoft Corporation"
        for o in result.offenders
    )


def test_subsidiary_alias_forms_caught() -> None:
    """Subsidiary surfaces (Janssen -> J&J, Optum -> UnitedHealth) leak."""
    result = validate_examples_disjoint(LEAKY, EVAL_SET, legal_forms=LF, leading_determiners=DET)
    matched = {(o.token, o.matched_eval_entity) for o in result.offenders}
    assert ("Janssen", "Johnson & Johnson") in matched
    assert ("Optum", "UnitedHealth Group") in matched


def test_alias_morphology_caught() -> None:
    """'Thomas D. Avelin' in an example resolves to eval entity 'Tom Avelin'."""
    result = validate_examples_disjoint(LEAKY, EVAL_SET, legal_forms=LF, leading_determiners=DET)
    assert any(
        o.matched_eval_entity == "Tom Avelin" for o in result.offenders
    )


def test_ampersand_variant_caught_via_declared_alias() -> None:
    """'Johnson and Johnson' in an example must hit eval entity
    'Johnson & Johnson'. Under the manifest normalizer '&' is stripped
    (→ 'johnson johnson'), so the '... and ...' spelling is caught via the
    declared 'Johnson and Johnson' alias key, not by &<->and rewriting."""
    result = validate_examples_disjoint(LEAKY, EVAL_SET, legal_forms=LF, leading_determiners=DET)
    assert any(
        o.matched_eval_entity == "Johnson & Johnson"
        and o.token == "johnson and johnson"
        for o in result.offenders
    )


def test_disjoint_real_entities_not_flagged() -> None:
    """Real-but-disjoint entities (General Motors, Mara Quillon) are allowed —
    the gate enforces disjointness, not 'no real entities in examples'."""
    result = validate_examples_disjoint(LEAKY, EVAL_SET, legal_forms=LF, leading_determiners=DET)
    flagged = {o.matched_eval_entity for o in result.offenders}
    assert "General Motors" not in flagged
    assert "Mara Quillon" not in flagged
    # And none of the offender tokens are the disjoint surfaces.
    tokens = " ".join(o.token for o in result.offenders).lower()
    assert "general motors" not in tokens
    assert "mara quillon" not in tokens


# ---------------------------------------------------------------------------
# In-memory bundles + parameterization
# ---------------------------------------------------------------------------


def _eval_dict():
    return {
        "entities": [
            {"name": "Apple Inc.", "type": "COMPANY", "aliases": ["Apple", "AAPL"]},
        ]
    }


def test_accepts_in_memory_bundle_dict() -> None:
    bundle = {
        "types": {
            "ORG": {
                "subtypes": {
                    "COMPANY": {
                        "positive_examples": ["Apple Inc. makes phones."],
                        "keywords": ["company"],
                    }
                }
            }
        }
    }
    result = validate_examples_disjoint(bundle, _eval_dict(), legal_forms=LF, leading_determiners=DET)
    assert not result.is_disjoint
    assert result.offenders[0].matched_eval_entity == "Apple Inc."


def test_empty_eval_set_trivially_passes() -> None:
    bundle = {
        "types": {"ORG": {"subtypes": {"COMPANY": {
            "positive_examples": ["Apple Inc. makes phones."]}}}}
    }
    result = validate_examples_disjoint(bundle, {"entities": []}, legal_forms=LF, leading_determiners=DET)
    assert result.is_disjoint is True
    assert result.offenders == []


def test_domain_agnostic_clinical_eval_set() -> None:
    """Same gate, a clinical eval set — no financial hardcoding anywhere."""
    clinical_eval = {
        "entities": [
            {"name": "Globex Inc.", "type": "COMPANY",
             "aliases": ["Globex", "GLX"]},
            {"name": "Keytruda", "type": "DRUG", "aliases": []},
        ]
    }
    bundle = {
        "types": {"ORG": {"subtypes": {"COMPANY": {
            "positive_examples": ["GLX reported trial results for Keytruda."],
            "keywords": ["Globex"],
        }}}}
    }
    result = validate_examples_disjoint(bundle, clinical_eval, legal_forms=LF, leading_determiners=DET)
    assert not result.is_disjoint
    matched = {o.matched_eval_entity for o in result.offenders}
    assert "Globex Inc." in matched
    assert "Keytruda" in matched


def test_stats_populated() -> None:
    result = validate_examples_disjoint(CLEAN, EVAL_SET, legal_forms=LF, leading_determiners=DET)
    assert result.stats["eval_entities"] == 8
    assert result.stats["example_fields_scanned"] > 0
    assert result.stats["rule_fields_scanned"] > 0


@pytest.mark.parametrize("tier,eval_set,bundle", [
    # exact alias: token == declared alias (extraction seed-lock parity)
    (MATCH_EXACT_ALIAS,
     {"entities": [{"name": "Apple Inc.", "type": "COMPANY", "aliases": ["AAPL"]}]},
     {"entity_stoplist": ["AAPL"]}),
    # normalized: token normalize() hits an eval key directly
    (MATCH_NORMALIZED,
     {"entities": [{"name": "Apple Inc.", "type": "COMPANY", "aliases": []}]},
     {"entity_stoplist": ["Apple Inc"]}),          # → "apple inc"
    # core_form: token normalize() MISSES, but suffix-stripped core_form hits.
    # Eval name "Apple" (no suffix) → keys {"apple"}; token "Apple GmbH"
    # → normalize "apple gmbh" (miss), core_form "apple" (hit).
    # RE-PINNED (ADR-110 T12): was "Apple Holdings"; "Holdings" is in no legal-form block, so it is no longer
    # stripped (that token now matches on the `contained` tier). A legal form exercises the tier.
    (MATCH_CORE_FORM,
     {"entities": [{"name": "Apple", "type": "COMPANY", "aliases": []}]},
     {"entity_stoplist": ["Apple GmbH"]}),
    # contained: eval surface appears inside a free-text example
    (MATCH_CONTAINED,
     {"entities": [{"name": "Apple Inc.", "type": "COMPANY", "aliases": ["AAPL"]}]},
     {"types": {"ORG": {"subtypes": {"COMPANY": {
         "positive_examples": ["AAPL is a great stock."]}}}}}),
])
def test_match_tiers_are_exercised_somewhere(tier, eval_set, bundle) -> None:
    """Every match tier should fire on at least one constructed input."""
    result = validate_examples_disjoint(bundle, eval_set, legal_forms=LF, leading_determiners=DET)
    assert any(o.match_tier == tier for o in result.offenders), result.offenders


def test_core_form_catches_bare_name_without_explicit_alias() -> None:
    """The manifest-conforming under-catch fix: a bundle surface 'Apple'
    must hit eval 'Apple Inc.' via core_form EVEN WITH NO explicit alias —
    this is the leak that slipped through before convergence onto the
    manifest normalizer."""
    eval_set = {"entities": [
        {"name": "Apple Inc.", "type": "COMPANY", "aliases": []}]}  # no "Apple" alias
    bundle = {"types": {"ORG": {"subtypes": {"COMPANY": {
        "keywords": ["Apple"], "positive_examples": ["Apple ships chips."]}}}}}
    result = validate_examples_disjoint(bundle, eval_set, legal_forms=LF, leading_determiners=DET)
    assert not result.is_disjoint
    assert any(o.matched_eval_entity == "Apple Inc." for o in result.offenders)
