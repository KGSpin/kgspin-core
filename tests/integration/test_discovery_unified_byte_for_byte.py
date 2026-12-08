"""FLEET-ADR-051 Phase B — byte-for-byte regression bar.

For each fixture document, run ``DiscoveryBalancedExtractor.extract`` once
with ``use_unified_detection=False`` (legacy ``_discovery_rapid_pass``)
and once with ``use_unified_detection=True`` (unified
``detect_entities`` + ``quantum_collapse`` path). Assert deep equality
on the resulting ``ExtractionResult``:

- entity set: text, entity_type, confidence (sorted by normalized text)
- relationship set: subject/predicate/object identity, confidence
- per-cluster exact-vs-partial accounting (C6) — captured indirectly via
  the SpanCluster behavior of the unified path

Per the sprint plan, fixture-document equivalence is the Phase-B AC
gate; full 4-ticker eval regeneration is a follow-up.
"""

from __future__ import annotations

import logging
from typing import Any, List, Tuple

import pytest

from kgspin_interface.pipelines import DiscoveryBalancedExtractorConfig


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_env_disable_forces_legacy_path
#   test_unified_emits_extracted_entity_objects_via_collapse_rule
#   test_unified_matches_legacy_byte_for_byte
# --------------------------------------------------------------------------


logger = logging.getLogger(__name__)


def _build_minimal_bundle():
    """Minimal bundle for byte-for-byte fixtures.

    Matches the bundle in ``tests/test_discovery_rapid_early_return.py``
    so legacy + unified paths see exactly the same configuration surface.
    Empty entity_constraints / relationship_constraints / fingerprints
    keep the L-Module tail deterministic.
    """
    from kgspin_core.execution.extractor import ExtractionBundle

    return ExtractionBundle(
        version="v1.0.0",
        relationship_constraints={},
        extraction_instructions="",
        extraction_start_signal=None,
    )


def _make_extractor(*, use_unified_detection: bool):
    from kgspin_core.execution.extractors import DiscoveryBalancedExtractor

    config = DiscoveryBalancedExtractorConfig(
        extractor="discovery_balanced",
        name="discovery_balanced",
        version="test",
        description="test",
    )
    extractor = DiscoveryBalancedExtractor(
        bundle=_build_minimal_bundle(), config=config,
    )
    extractor.use_unified_detection = use_unified_detection
    return extractor


def _entity_signature(entities) -> List[Tuple[str, str, float]]:
    """Stable, comparable shape for the entity set.

    Sort by (lowercased text, entity_type) for deterministic ordering —
    legacy / unified paths might produce the same entities in different
    insertion order (per sprint-plan Risks §4). Compare on the bytes
    that matter for downstream consumers: text, type, confidence.
    """
    sig = []
    for e in entities:
        sig.append((
            (e.text or "").strip().lower(),
            e.entity_type or "UNKNOWN",
            round(float(e.confidence or 0.0), 6),
        ))
    return sorted(sig)


def _relationship_signature(relationships) -> List[Tuple[str, str, str, float]]:
    """Stable, comparable shape for the relationship set."""
    sig = []
    for r in relationships:
        subj_text = getattr(getattr(r, "subject", None), "text", "") or ""
        obj_text = getattr(getattr(r, "object", None), "text", "") or ""
        sig.append((
            subj_text.strip().lower(),
            r.predicate or "",
            obj_text.strip().lower(),
            round(float(r.confidence or 0.0), 6),
        ))
    return sorted(sig)


# Fixture documents per sprint-plan §Tasks#5 — small in-repo docs that
# exercise the cases the bar promises to cover:
#   1. Clean filer + main-entity case (ORG mention without ambiguity)
#   2. Multi-subsidiary case (parent ORG + child ORG via "subsidiary")
#   3. Person+title (GST) case (a "John Smith, CEO" style dep-parse)
#   4. Honorific-coalescence case (Mr. + bare-name same person)
#   5. Mixed case (everything together)
FIXTURES = [
    ("clean_filer",
     "Acme Corp filed its annual report yesterday in Delaware.",
     "Acme Corp"),
    ("multi_subsidiary",
     "Globex Industries owns multiple subsidiaries. Globex Pharmaceutical "
     "is its largest subsidiary. Globex Robotics also reports to Globex Industries.",
     "Globex Industries"),
    ("person_title_gst",
     "Sunil Parekar, the CEO of Alphabet Inc, addressed shareholders today. "
     "He emphasized growth in cloud services.",
     "Alphabet Inc"),
    ("honorific_coalescence",
     "Mr. Tom Avelin spoke about new initiatives. Tom Avelin later met with regulators "
     "in Washington. Avelin is the head of Apple Inc.",
     "Apple Inc"),
    ("mixed_case",
     "Microsoft Corporation reported strong earnings. Sanjit Varrow, the CEO, "
     "noted the growth of Azure. Microsoft's Redmond headquarters remains the "
     "company's main office.",
     "Microsoft Corporation"),
]


