"""Regression guard for.

Pre-followup, ``Entity`` and ``Relationship`` defaulted
``extraction_method`` to ``ExtractionMethod.SEMANTIC_FINGERPRINT``.
That silent default masked the JNJ-deep zero-confidence flood:
366 anchor-emitted entities
were tagged as fingerprint hits and stalled diagnosis for a full day.

VP-Eng mandated removing the default so provenance must be asserted
at every construction site. These tests pin that contract — adding
a default back would silently re-open the same failure mode.
"""

from __future__ import annotations

import pytest

from kgspin_core.models.lineage import Entity, Evidence, Relationship


def _evidence() -> Evidence:
    return Evidence(
        source_document="doc.txt",
        chunk_id="c0",
        sentence_index=0,
        sentence_text="Acme acquired Beta.",
    )


def test_entity_requires_extraction_method() -> None:
    """Constructing Entity without extraction_method must raise TypeError."""
    with pytest.raises(TypeError, match="extraction_method"):
        Entity(
            id="",
            text="Acme",
            normalized_text="acme",
            entity_type="COMPANY",
            confidence=0.9,
            evidence=_evidence(),
        )


def test_relationship_requires_extraction_method() -> None:
    """Constructing Relationship without extraction_method must raise TypeError."""
    from kgspin_core.models.lineage import ExtractionMethod

    subj = Entity(
        id="",
        text="Acme",
        normalized_text="acme",
        entity_type="COMPANY",
        confidence=0.9,
        evidence=_evidence(),
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
    )
    obj = Entity(
        id="",
        text="Beta",
        normalized_text="beta",
        entity_type="COMPANY",
        confidence=0.9,
        evidence=_evidence(),
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
    )
    with pytest.raises(TypeError, match="extraction_method"):
        Relationship(
            id="",
            subject=subj,
            predicate="acquired",
            object=obj,
            confidence=0.85,
            evidence=_evidence(),
        )
