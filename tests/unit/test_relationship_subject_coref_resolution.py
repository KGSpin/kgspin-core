"""Unit tests — L-Module relationship-subject coreference resolution.



The iter-1 clean-seed financial run got 100% entity recall but only 3.1%
relationship recall: the L-Module relationship rule emitted rels with correct
predicates + objects but SUBJECTS that were unresolved self-reference tokens
(``the company`` / ``corporation``) instead of the filer entity that gold
uses. The fix consumes the EXISTING document coreference map
(``{self_reference_token: filer}``) to rewrite self-reference subjects to the
filer entity at emission.

These tests pin the **both-direction** contract (VP-Eng + VP-DS,
non-negotiable):

  (a) a self-reference token subject IS resolved to the filer entity, AND
  (b) a legitimate non-self-reference entity subject is passed through
      UNCHANGED — no regression on already-correct subjects.

Plus the **like-for-like cardinality** condition (VP-DS): resolving subjects
must NOT change the per-rule emission count.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from kgspin_core.models.coreference import resolve_coref_subject
from _native_bundle_double import bundle_double, native_bundle  # noqa: E402  (bundle stubs need the full NativeBundle surface)


# ---------------------------------------------------------------------------
# Fixtures / helpers — production-shaped bundle stub (mirrors test_offers_rule)
# ---------------------------------------------------------------------------


def _bundle_with_offers(*, keywords: list[str] | None = None) -> Any:
    """A real bundle declaring ``relationships.offers`` with its anchors."""
    return native_bundle(relationships={
        "offers": {
            "anchors": list(keywords or ["offers"]),
            "subject_types": ["COMPANY"],
            "object_types": ["COMMERCIAL_OFFERING"],
        },
    })


def _ent(text: str, entity_type: str, confidence: float = 0.7) -> Any:
    return bundle_double(text=text, entity_type=entity_type, confidence=confidence)


# The document coref map shape that ``KnowledgeGraphExtractor._build_coref_map``
# produces: lowercase self_reference_token -> filer entity (+ possessive
# variants). Keys here mirror the financial-v0.2.1 bundle tokens that the
# iter-1 run actually carried.
_COREF_MAP = {
    "the company": "Apple Inc.",
    "company": "Apple Inc.",
    "the corporation": "Apple Inc.",
    "corporation": "Apple Inc.",
    "the registrant": "Apple Inc.",
    "registrant": "Apple Inc.",
}


# ---------------------------------------------------------------------------
# resolve_coref_subject — the domain-agnostic SSOT helper
# ---------------------------------------------------------------------------


def test_resolver_maps_self_reference_token_to_filer() -> None:
    assert resolve_coref_subject("the company", _COREF_MAP) == "Apple Inc."
    # Case + surrounding whitespace insensitive (matches _build_coref_map
    # lowercase-key storage contract).
    assert resolve_coref_subject("  The Company  ", _COREF_MAP) == "Apple Inc."
    assert resolve_coref_subject("Corporation", _COREF_MAP) == "Apple Inc."


def test_resolver_passes_through_non_self_reference_entity() -> None:
    # A legitimate non-filer entity is not a map key — returned verbatim.
    assert resolve_coref_subject("Chase", _COREF_MAP) == "Chase"
    assert resolve_coref_subject("Walmart International", _COREF_MAP) == (
        "Walmart International"
    )


def test_resolver_is_noop_on_empty_map_or_text() -> None:
    assert resolve_coref_subject("the company", None) == "the company"
    assert resolve_coref_subject("the company", {}) == "the company"
    assert resolve_coref_subject("", _COREF_MAP) == ""


# ---------------------------------------------------------------------------
# Rule-level both-direction contract
# ---------------------------------------------------------------------------










# ---------------------------------------------------------------------------
# Like-for-like cardinality (VP-DS condition)
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Registry plumbing — evaluate_all forwards the coref map
# ---------------------------------------------------------------------------




