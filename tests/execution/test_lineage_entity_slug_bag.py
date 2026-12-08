"""Tests for `lineage.Entity.slug_bag` offset preservation (sprint-v2 Task B).

ADR-036 Revision B: `lineage.Entity` carries `slug_bag` natively so the
fan-out path no longer drops `entity_dicts` at the kg_orchestrator
boundary. The fan_out_orchestrator emits a `slug_bag` key per
entity_dict; the kg_orchestrator's _fan_out_pass attaches it onto each
materialized lineage.Entity by lower-cased text key.

Tests here cover the data-class invariants and the lookup-keying
contract; the full pipeline run is covered by the e2e fan-out tests.
"""
from __future__ import annotations

from kgspin_core.execution._fan_out_types import SlugCandidate
from kgspin_core.execution._slug_span import SlugSpan
from kgspin_core.models.lineage import (
    Entity,
    Evidence,
    ExtractionMethod,
)


def _make_entity(text: str = "Acme Corp") -> Entity:
    ev = Evidence(
        source_document="doc-001",
        chunk_id="c0",
        sentence_index=0,
        sentence_text="Acme Corp announced earnings.",
    )
    return Entity(
        id="ent-test",
        text=text,
        normalized_text=text.lower(),
        entity_type="ORG",
        confidence=0.9,
        evidence=ev,
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
    )


def test_lineage_entity_slug_bag_default_empty():
    """Entities built without fan-out path land with empty slug_bag."""
    ent = _make_entity()
    assert ent.slug_bag == []


def test_lineage_entity_slug_bag_accepts_spans_with_candidates():
    """A SlugSpan with a candidates list survives attachment + read-back."""
    cand = SlugCandidate(
        raw_text="Acme Corp",
        char_offset=0,
        sentence_index=0,
        type_scores={"ORG": 0.95},
    )
    span = SlugSpan(
        text="Acme Corp",
        char_offset=0,
        char_len=9,
        ner_signal=True,
        type_confidence=0.95,
        candidates=[cand],
    )
    ent = _make_entity()
    ent.slug_bag.append(span)
    assert len(ent.slug_bag) == 1
    assert ent.slug_bag[0].text == "Acme Corp"
    assert len(ent.slug_bag[0].candidates) == 1
    assert ent.slug_bag[0].candidates[0].raw_text == "Acme Corp"


def test_lineage_entity_to_dict_minimal_omits_slug_bag():
    """Default verbosity hides slug_bag (byte-identity gate)."""
    ent = _make_entity()
    ent.slug_bag.append(
        SlugSpan(text="Acme Corp", char_offset=0, char_len=9)
    )
    d = ent.to_dict()
    assert "slug_bag" not in d


def test_lineage_entity_to_dict_full_emits_slug_bag():
    """`verbosity='full'` emits slug_bag with the candidates audit trail."""
    cand = SlugCandidate(
        raw_text="Acme Corp",
        char_offset=0,
        sentence_index=0,
        type_scores={"ORG": 0.95},
    )
    span = SlugSpan(
        text="Acme Corp",
        char_offset=0,
        char_len=9,
        ner_signal=True,
        type_confidence=0.95,
        candidates=[cand],
    )
    ent = _make_entity()
    ent.slug_bag.append(span)
    d = ent.to_dict(verbosity="full")
    assert "slug_bag" in d
    assert d["slug_bag"][0]["text"] == "Acme Corp"
    assert d["slug_bag"][0]["candidates"][0]["raw_text"] == "Acme Corp"
    assert d["slug_bag"][0]["candidates"][0]["type_scores"] == {"ORG": 0.95}
