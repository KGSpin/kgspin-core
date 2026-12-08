"""Phase-A source-span capture + relationship provenance block.


Covers:
  * the pure ``stamp_source_spans`` text-search helper (the verifiable
    invariant, and honest misses that leave the span ``None``);
  * the cross-repo provenance block emitted by ``Relationship.to_dict()``
    (exact contract field names + shapes; Phase-B fields NOT emitted);
  * the end-to-end demo-signal: after stamping, the persisted
    ``source_sentence`` is byte-exactly the slice at ``source_span`` in the
    reference document.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from kgspin_core.models.lineage import (
    Entity,
    Evidence,
    ExtractionMethod,
    Relationship,
)
from kgspin_core.provenance.source_span import stamp_source_spans


_TS = datetime(2026, 6, 17, 12, 0, 0, tzinfo=timezone.utc)

# A small "document" with one duplicated sentence to exercise find() behaviour.
DOC = (
    "Acme Corp announced earnings. The market reacted.\n"
    "Beta Inc acquired Gamma LLC. The market reacted."
)


def _entity(text: str, etype: str, sentence: str) -> Entity:
    return Entity(
        id="",
        text=text,
        normalized_text=text.lower(),
        entity_type=etype,
        confidence=0.9,
        evidence=Evidence(
            source_document="edgar:ACME:10-Q",
            chunk_id="chunk-0",
            sentence_index=0,
            sentence_text=sentence,
        ),
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
        timestamp=_TS,
    )


def _rel(subject_text: str, predicate: str, object_text: str, sentence: str) -> Relationship:
    return Relationship(
        id="",
        subject=_entity(subject_text, "ORG", sentence),
        predicate=predicate,
        object=_entity(object_text, "EVENT", sentence),
        confidence=0.45,
        evidence=Evidence(
            source_document="edgar:ACME:10-Q",
            chunk_id="chunk-0",
            sentence_index=0,
            sentence_text=sentence,
        ),
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
        timestamp=_TS,
    )


# --------------------------------------------------------------------------- #
# stamp_source_spans — the pure helper
# --------------------------------------------------------------------------- #


def test_stamp_locates_verbatim_sentence_and_holds_invariant():
    """Span offsets index the verbatim sentence: doc[start:end] == sentence."""
    sentence = "Acme Corp announced earnings."
    rel = _rel("Acme Corp", "ANNOUNCED", "earnings", sentence)
    assert rel.evidence.character_span is None  # unpopulated before stamping

    stamped = stamp_source_spans([rel], DOC)

    assert stamped == 1
    start, end = rel.evidence.character_span
    assert DOC[start:end] == sentence
    assert start == 0
    assert end == len(sentence)


def test_stamp_returns_count_of_located_spans():
    rels = [
        _rel("Acme Corp", "ANNOUNCED", "earnings", "Acme Corp announced earnings."),
        _rel("Beta Inc", "ACQUIRED", "Gamma LLC", "Beta Inc acquired Gamma LLC."),
    ]
    assert stamp_source_spans(rels, DOC) == 2
    for rel in rels:
        s, e = rel.evidence.character_span
        assert DOC[s:e] == rel.evidence.sentence_text


def test_non_verbatim_sentence_leaves_span_none():
    """A paraphrased / non-substring evidence string is NOT fabricated."""
    # e.g. an agentic LLM-provided evidence string that is not verbatim.
    rel = _rel("Acme Corp", "ANNOUNCED", "earnings", "Acme announced its earnings.")
    stamped = stamp_source_spans([rel], DOC)
    assert stamped == 0
    assert rel.evidence.character_span is None


def test_empty_sentence_text_is_skipped():
    rel = _rel("Acme Corp", "ANNOUNCED", "earnings", "")
    assert stamp_source_spans([rel], DOC) == 0
    assert rel.evidence.character_span is None


def test_empty_reference_text_stamps_nothing():
    rel = _rel("Acme Corp", "ANNOUNCED", "earnings", "Acme Corp announced earnings.")
    assert stamp_source_spans([rel], "") == 0
    assert rel.evidence.character_span is None


def test_relationship_with_no_evidence_is_tolerated():
    class _Bare:
        evidence = None

    # Must not raise; nothing to stamp.
    assert stamp_source_spans([_Bare()], DOC) == 0


def test_stamp_is_idempotent():
    sentence = "Beta Inc acquired Gamma LLC."
    rel = _rel("Beta Inc", "ACQUIRED", "Gamma LLC", sentence)
    stamp_source_spans([rel], DOC)
    first = rel.evidence.character_span
    stamp_source_spans([rel], DOC)
    assert rel.evidence.character_span == first
    s, e = first
    assert DOC[s:e] == sentence


# --------------------------------------------------------------------------- #
# Relationship.to_dict() — the cross-repo provenance block
# --------------------------------------------------------------------------- #


def test_provenance_block_has_exact_contract_field_names():
    sentence = "Acme Corp announced earnings."
    rel = _rel("Acme Corp", "ANNOUNCED", "earnings", sentence)
    stamp_source_spans([rel], DOC)

    prov = rel.to_dict()["provenance"]

    assert set(prov.keys()) == {"source_span", "source_sentence", "source_doc_id"}
    assert prov["source_sentence"] == sentence
    assert prov["source_doc_id"] == "edgar:ACME:10-Q"
    assert prov["source_span"] == {"char_start": 0, "char_end": len(sentence)}


def test_provenance_block_present_on_every_edge_even_without_span():
    """The block is always emitted; source_span is None when unlocated."""
    rel = _rel("Acme Corp", "ANNOUNCED", "earnings", "Acme announced its earnings.")
    # deliberately NOT stamped against a matching doc
    prov = rel.to_dict()["provenance"]
    assert prov["source_span"] is None
    assert prov["source_sentence"] == "Acme announced its earnings."
    assert prov["source_doc_id"] == "edgar:ACME:10-Q"


def test_provenance_block_omits_phase_b_fields():
    """Phase B (confidence / verification_status) MUST NOT ship this phase."""
    rel = _rel("Acme Corp", "ANNOUNCED", "earnings", "Acme Corp announced earnings.")
    stamp_source_spans([rel], DOC)
    prov = rel.to_dict()["provenance"]
    assert "confidence" not in prov
    assert "verification_status" not in prov


def test_demo_signal_persisted_sentence_is_verifiable_in_doc():
    """End-to-end: the serialized source_sentence is byte-exactly the slice
    at source_span in the reference document — real evidence, not a template."""
    sentence = "Beta Inc acquired Gamma LLC."
    rel = _rel("Beta Inc", "ACQUIRED", "Gamma LLC", sentence)
    stamp_source_spans([rel], DOC)

    prov = rel.to_dict()["provenance"]
    span = prov["source_span"]
    assert DOC[span["char_start"]:span["char_end"]] == prov["source_sentence"]
    # and it is NOT a synthesized {subject}{predicate}{object} template
    assert prov["source_sentence"] != "Beta Inc ACQUIRED Gamma LLC"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
