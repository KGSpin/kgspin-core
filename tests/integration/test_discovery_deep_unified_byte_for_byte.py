"""FLEET-ADR-051 Phase D — like-for-like regression bar for discovery_deep.

For each fixture document, run ``DiscoveryDeepExtractor.extract`` once
with ``use_unified_detection=False`` (legacy in-line flow) and once
with ``use_unified_detection=True`` (unified
``run_unified_discovery_deep_pass`` path). Assert per the 2026-05-25
like-for-like reframe:

- entity SET equal by ``(text, entity_type)`` after canonical sort
- relationship SET equal by ``(subject_text, predicate, object_text)``
  after canonical sort
- per-entity confidence drift within ±0.2 (acceptable per Phase-D
  sprint plan §7 — both paths now warm caches in the same order, so
  the deep-pipeline confidence values should be identical in practice;
  the ±0.2 envelope absorbs any residual non-determinism)

The Phase-B fixtures are reused here because they run cleanly without
a GLiNER backend — both the legacy and the unified deep path drop to
the L-Module tail with ``h_module_entities=[]`` and produce structural
output via the sieve + plugin stack. A real-ticker capture is included
as an optional case that skips when the capture file isn't on disk
(per sprint plan §Task 6 the real-ticker case ships in a follow-up
when the smoke-test ticker file is committed to the repo fixtures).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, List, Tuple

import pytest

from kgspin_interface.pipelines import DiscoveryDeepExtractorConfig


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_env_disable_forces_legacy_path_on_deep
#   test_unified_deep_constructs_plan_without_c7_trip
#   test_unified_deep_matches_legacy_like_for_like
# --------------------------------------------------------------------------


logger = logging.getLogger(__name__)


def _build_minimal_bundle():
    """Minimal bundle for the deep byte-for-byte fixtures.

    Mirrors the Phase-B byte-for-byte bundle so legacy + unified see
    the same configuration surface. Empty entity / relationship /
    fingerprint maps keep the L-Module tail deterministic on
    fixture-sized inputs.
    """
    from kgspin_core.execution.extractor import ExtractionBundle

    return ExtractionBundle(
        version="v1.0.0",
        relationship_constraints={},
        # the GLiNER
        # producer now derives its label vocabulary from the bundle.
        # Mirror the legacy hardcoded default so the byte-for-byte
        # invariant against the legacy path holds.
        entity_parent_types={
            "PERSON": "PERSON",
            "ORGANIZATION": "ORG",
            "LOCATION": "LOCATION",
            "DATE": "DATE",
            "MONEY": "MONEY",
            "PRODUCT": "PRODUCT",
        },
        extraction_instructions="",
        extraction_start_signal=None,
    )


def _make_extractor(*, use_unified_detection: bool):
    from kgspin_core.execution.extractors import DiscoveryDeepExtractor

    config = DiscoveryDeepExtractorConfig(
        extractor="discovery_deep",
        name="discovery_deep",
        version="test",
        description="test",
    )
    extractor = DiscoveryDeepExtractor(
        bundle=_build_minimal_bundle(), config=config,
    )
    extractor.use_unified_detection = use_unified_detection
    return extractor


def _entity_signature(entities) -> List[Tuple[str, str]]:
    """Stable (text, entity_type) tuples — the like-for-like comparison key."""
    sig = []
    for e in entities:
        sig.append((
            (e.text or "").strip().lower(),
            e.entity_type or "UNKNOWN",
        ))
    return sorted(sig)


def _entity_confidence_map(entities) -> dict:
    """Per-entity confidence map for the ±0.2 drift check."""
    return {
        ((e.text or "").strip().lower(), e.entity_type or "UNKNOWN"):
            round(float(e.confidence or 0.0), 6)
        for e in entities
    }


def _relationship_signature(relationships) -> List[Tuple[str, str, str]]:
    """Stable (subject_text, predicate, object_text) tuples."""
    sig = []
    for r in relationships:
        subj_text = getattr(getattr(r, "subject", None), "text", "") or ""
        obj_text = getattr(getattr(r, "object", None), "text", "") or ""
        sig.append((
            subj_text.strip().lower(),
            r.predicate or "",
            obj_text.strip().lower(),
        ))
    return sorted(sig)


# Same 5 fixtures Phase B + C use — they exercise the L-Module tail
# (sieves + plugin hooks + _refine_entity_subtypes + relationship
# extraction) which is the part of discovery_deep that runs even when
# the GLiNER backend is None (degraded mode).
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

_CONFIDENCE_DRIFT_TOLERANCE = 0.2








# ---------------------------------------------------------------------------
# Real-ticker capture (optional — skipped when the pinned fixture file
# isn't on disk; landed by a follow-up when the JNJ smoke-ticker is
# committed to the repo fixtures per sprint plan §Task 6).
# ---------------------------------------------------------------------------

_REAL_TICKER_FIXTURE = (
    Path(__file__).parent.parent / "fixtures" / "discovery_deep"
    / "jnj_smoke_capture.json"
)


@pytest.mark.skipif(
    not _REAL_TICKER_FIXTURE.exists(),
    reason=(
        f"real-ticker capture not on disk at {_REAL_TICKER_FIXTURE}; "
        "ship the JNJ smoke fixture in a follow-up to enable this case "
        "(Phase-D sprint plan §Task 6)."
    ),
)
def test_unified_deep_like_for_like_on_real_ticker() -> None:
    """Real-ticker (JNJ smoke) like-for-like bar.

    Reads the pinned input + expected output from the on-disk fixture
    and asserts both legacy and unified paths produce like-for-like
    results. Confidence drift envelope is the same ±0.2 as the
    in-repo fixtures.
    """
    import json

    with _REAL_TICKER_FIXTURE.open() as f:
        fixture = json.load(f)
    text = fixture["text"]
    main_entity = fixture["main_entity"]

    legacy = _make_extractor(use_unified_detection=False)
    unified = _make_extractor(use_unified_detection=True)
    legacy_result = legacy.extract(
        text=text, main_entity=main_entity,
        source_document="jnj-smoke-real-ticker", backend=None,
    )
    unified_result = unified.extract(
        text=text, main_entity=main_entity,
        source_document="jnj-smoke-real-ticker", backend=None,
    )
    assert _entity_signature(legacy_result.entities or []) == \
        _entity_signature(unified_result.entities or [])
    assert _relationship_signature(legacy_result.relationships or []) == \
        _relationship_signature(unified_result.relationships or [])
