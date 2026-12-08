"""Unit tests — the single shared self-reference→filer resolution pass.



``resolve_self_reference_endpoints`` is THE one shared step (called from
``KnowledgeGraphExtractor.run_pipeline``) that resolves self-reference endpoints
to the filer IN THE EMITTED GRAPH for relationships emitted by ANY source, then
enforces the registrant-role direction (BUG-038) and drops self-loops.

These tests pin the non-negotiable contracts:

  Task 1 — self-reference subject AND object resolve to the filer; a real
           non-filer entity is untouched (both-direction); idempotent over an
           already-resolved endpoint.
  Lineage — the rewrite is an annotation: ``evidence`` survives verbatim and the
           ORIGINAL surface is recorded in ``coreference_source`` (erasing =
           REJECT).
  Task 2 — ``is_subsidiary_of`` (registrant_role=object): ``the Company's
           subsidiary Red River`` resolves+orients to ``Red River
           is_subsidiary_of <filer>`` — positive + inverted-negative.
  Self-loop — a degenerate post-resolution edge is dropped.
"""

from __future__ import annotations

from kgspin_core.models.coreference import resolve_self_reference_endpoints
from kgspin_core.models.lineage import (
    Entity,
    Evidence,
    ExtractionMethod,
    Relationship,
)


FILER = "Johnson & Johnson"

# The document coref map shape ``_build_coref_map`` produces: lowercase
# self_reference_token -> filer (mirrors financial-v0.2.2 tokens incl. bare
# ``company`` / ``co``).
COREF_MAP = {
    "the company": FILER,
    "company": FILER,
    "the registrant": FILER,
    "registrant": FILER,
    "co": FILER,
}

# is_subsidiary_of: the registrant is the OBJECT (parent); acquired: the
# registrant is the SUBJECT (actor). Mirrors bundle.relationship_direction_metadata.
DIRECTION = {
    "is_subsidiary_of": {"registrant_role": "object"},
    "acquired": {"registrant_role": "subject"},
}


def _ev(sentence: str = "The Company acquired Shockwave Medical Inc.") -> Evidence:
    return Evidence(
        source_document="JNJ",
        chunk_id="c1",
        sentence_index=3,
        sentence_text=sentence,
        character_span=(10, 21),
    )


def _ent(text: str, etype: str = "COMPANY", *, ev: Evidence | None = None) -> Entity:
    return Entity(
        id="",
        text=text,
        normalized_text=text,
        entity_type=etype,
        confidence=0.55,
        evidence=ev or _ev(),
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
    )


def _rel(
    subj: Entity,
    pred: str,
    obj: Entity,
    *,
    method: ExtractionMethod = ExtractionMethod.SEMANTIC_FINGERPRINT,
    ev: Evidence | None = None,
) -> Relationship:
    e = ev or _ev()
    return Relationship(
        id="",
        subject=subj,
        predicate=pred,
        object=obj,
        confidence=0.55,
        evidence=e,
        extraction_method=method,
    )


# ---------------------------------------------------------------------------
# Task 1 — self-reference resolution (both endpoints), both-direction contract
# ---------------------------------------------------------------------------


def test_self_reference_subject_resolves_to_filer() -> None:
    rels = resolve_self_reference_endpoints(
        [_rel(_ent("company"), "acquired", _ent("Shockwave Medical Inc."))],
        COREF_MAP,
        main_entity=FILER,
    )
    assert len(rels) == 1
    assert rels[0].subject.text == FILER
    assert rels[0].subject.normalized_text == FILER
    assert rels[0].object.text == "Shockwave Medical Inc."
    # entity_type preserved on resolution.
    assert rels[0].subject.entity_type == "COMPANY"


def test_self_reference_object_resolves_to_filer() -> None:
    # competes_with has no direction metadata, so no swap — only resolution.
    rels = resolve_self_reference_endpoints(
        [_rel(_ent("Shockwave Medical Inc."), "competes_with", _ent("the company"))],
        COREF_MAP,
        main_entity=FILER,
    )
    assert len(rels) == 1
    assert rels[0].object.text == FILER
    assert rels[0].subject.text == "Shockwave Medical Inc."


def test_real_non_filer_entity_untouched() -> None:
    rels = resolve_self_reference_endpoints(
        [_rel(_ent("Chase"), "acquired", _ent("Walmart International"))],
        COREF_MAP,
        main_entity=FILER,
    )
    assert rels[0].subject.text == "Chase"
    assert rels[0].object.text == "Walmart International"
    assert rels[0].subject.coreference_source is None  # never annotated


def test_idempotent_on_already_resolved_endpoint() -> None:
    # An endpoint already carrying the filer surface (e.g. resolved at emission)
    # is not a coref_map key — the pass is a no-op on it.
    rels = resolve_self_reference_endpoints(
        [_rel(_ent(FILER), "acquired", _ent("Shockwave Medical Inc."))],
        COREF_MAP,
        main_entity=FILER,
    )
    assert rels[0].subject.text == FILER
    assert rels[0].subject.coreference_source is None


def test_noop_on_empty_map() -> None:
    rels = resolve_self_reference_endpoints(
        [_rel(_ent("company"), "acquired", _ent("Shockwave Medical Inc."))],
        None,
        main_entity=FILER,
    )
    assert rels[0].subject.text == "company"  # unresolved (no map)


# ---------------------------------------------------------------------------
# Lineage preservation (annotation, not destructive replacement)
# ---------------------------------------------------------------------------


def test_lineage_preserved_evidence_and_original_surface() -> None:
    sentence = "The Company acquired Shockwave Medical Inc. in 2024."
    ev = _ev(sentence)
    rels = resolve_self_reference_endpoints(
        [_rel(_ent("company", ev=ev), "acquired", _ent("Shockwave Medical Inc.", ev=ev), ev=ev)],
        COREF_MAP,
        main_entity=FILER,
    )
    subj = rels[0].subject
    # surface rewritten to the filer ...
    assert subj.text == FILER
    # ... but the ORIGINAL self-reference surface survives as provenance ...
    assert subj.coreference_source == "company"
    # ... and the evidence span (sentence + offsets + source doc) is verbatim.
    assert subj.evidence.sentence_text == sentence
    assert subj.evidence.character_span == (10, 21)
    assert subj.evidence.source_document == "JNJ"
    assert rels[0].evidence.sentence_text == sentence
    assert rels[0].metadata.get("coref_resolved") is True


# ---------------------------------------------------------------------------
# Task 2 / BUG-038 — registrant-role direction enforcement
# ---------------------------------------------------------------------------


def test_is_subsidiary_of_direction_filer_moves_to_object() -> None:
    """``the Company's subsidiary Red River`` is emitted positionally as
    ``<filer> is_subsidiary_of Red River``; registrant_role=object reorients it
    to the truth ``Red River is_subsidiary_of <filer>``."""
    rels = resolve_self_reference_endpoints(
        [_rel(_ent("the company"), "is_subsidiary_of", _ent("Red River Talc, LLC"))],
        COREF_MAP,
        main_entity=FILER,
        direction_metadata=DIRECTION,
    )
    assert len(rels) == 1
    assert rels[0].subject.text == "Red River Talc, LLC"
    assert rels[0].object.text == FILER
    assert rels[0].metadata.get("direction_enforced") == "object"


def test_is_subsidiary_of_already_correct_not_swapped() -> None:
    """Inverted-negative: when the filer is already the object, no swap."""
    rels = resolve_self_reference_endpoints(
        [_rel(_ent("Red River Talc, LLC"), "is_subsidiary_of", _ent("the company"))],
        COREF_MAP,
        main_entity=FILER,
        direction_metadata=DIRECTION,
    )
    assert rels[0].subject.text == "Red River Talc, LLC"
    assert rels[0].object.text == FILER
    assert rels[0].metadata.get("direction_enforced") is None


def test_acquired_registrant_subject_not_swapped_when_correct() -> None:
    """acquired registrant_role=subject: filer-as-subject is already correct."""
    rels = resolve_self_reference_endpoints(
        [_rel(_ent("the company"), "acquired", _ent("Shockwave Medical Inc."))],
        COREF_MAP,
        main_entity=FILER,
        direction_metadata=DIRECTION,
    )
    assert rels[0].subject.text == FILER
    assert rels[0].object.text == "Shockwave Medical Inc."
    assert rels[0].metadata.get("direction_enforced") is None


def test_direction_not_enforced_when_filer_absent() -> None:
    """The metadata constrains only the registrant; a non-filer pair is left
    exactly as positionally emitted."""
    rels = resolve_self_reference_endpoints(
        [_rel(_ent("Acme Corp"), "is_subsidiary_of", _ent("Beta LLC"))],
        COREF_MAP,
        main_entity=FILER,
        direction_metadata=DIRECTION,
    )
    assert rels[0].subject.text == "Acme Corp"
    assert rels[0].object.text == "Beta LLC"


# ---------------------------------------------------------------------------
# Self-loop drop
# ---------------------------------------------------------------------------


def test_self_loop_after_resolution_is_dropped() -> None:
    """``company acquired the registrant`` resolves both endpoints to the filer
    → degenerate self-loop → dropped."""
    rels = resolve_self_reference_endpoints(
        [_rel(_ent("company"), "acquired", _ent("the registrant"))],
        COREF_MAP,
        main_entity=FILER,
        direction_metadata=DIRECTION,
    )
    assert rels == []


def test_literal_self_loop_dropped() -> None:
    rels = resolve_self_reference_endpoints(
        [_rel(_ent(FILER), "acquired", _ent(FILER))],
        COREF_MAP,
        main_entity=FILER,
    )
    assert rels == []
