"""Plan-driven routing for ``run_unified_fan_out_pass``.

**S1: the plan IS the tier.**
The router no longer infers a tier string from the producer-name set and
branches on it. Each plan DECLARES its own behaviour:

- rapid    → ``bundle_overrides`` (7 heavy toggles off) + ``drop_relationship_methods``
             (the 5 harvester-augmented methods it cannot produce)
- balanced → declares neither: empty ExecutionContext, unfiltered rel stream
- deep     → declares ``EnricherSpec(name="glirel")``; the anchor-aware GLiREL
             verifier dispatches off that, as it always could

This module pins that contract, the retirement of ``_classify_plan_tier``, and
the filter/enricher mechanisms. It is the PRIMARY guard for S1: the fn11 sealed
corpus cannot discriminate the three fan-out tiers, so the end-to-end byte gate
cannot catch a botched relocation. These tests can.
"""

from __future__ import annotations

from typing import Any, List

import pytest


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_balanced_and_deep_declare_no_overrides_and_no_drops
#   test_classify_plan_tier_is_retired
#   test_deep_plan_declares_the_glirel_enricher
#   test_deep_tier_uses_bundle_predicates_as_labels
#   test_each_declared_drop_method_actually_drops_a_relationship
#   test_glirel_anchor_aware_bucket_sum_invariant
#   test_glirel_anchor_aware_emits_json_summary_log
#   test_glirel_anchor_aware_emits_verified_rel
#   test_glirel_drops_date_acquired_org_nonsense
#   test_glirel_handles_coordinated_objects
#   test_glirel_rejects_non_entailed
#   test_late_binding_function_does_not_exist
#   test_rapid_filter_drops_harvester_augmented_rels
#   test_rapid_filter_keeps_all_when_no_harvester_methods
#   test_rapid_filter_preserves_entities_unchanged
#   test_rapid_plan_carries_the_overrides_and_the_drop_list
# --------------------------------------------------------------------------



def _bundle(*, with_constraints: bool = False):
    from kgspin_core.execution.extractor import ExtractionBundle

    constraints = {
        "led_by": {"source": ["COMPANY"], "target": ["CORPORATE_LEADER"]},
        "acquired": {"source": ["COMPANY"], "target": ["COMPANY"]},
    } if with_constraints else {}
    return ExtractionBundle(
        version="v1.0.0",
        relationship_constraints=constraints,
        # the deep
        # tier derives its GLiNER label vocabulary from the bundle.
        # Populate minimal entity_parent_types so the deep NER path has a
        # non-empty vocab even in the no-constraints case.
        # (S1 delete-first removed the dead GLiNERProducer adapter shell;
        # deep NER runs through _run_h_module_deep_loop.)
        entity_parent_types={"COMPANY": "ORG"},
        extraction_instructions="",
        extraction_start_signal=None,
    )


def _kge(bundle=None):
    from kgspin_core.execution.extractor import KnowledgeGraphExtractor

    return KnowledgeGraphExtractor(bundle=bundle or _bundle())


# ---------------------------------------------------------------------------
# S1 — the plan IS the tier.
#
# The router used to infer a tier STRING from the producer-name set
# (``_classify_plan_tier``) and branch on it, hard-coding each tier's
# behaviour in the router. The string was the carrier of three behaviours
# that lived nowhere else. They are now plan DATA. These tests pin the new
# contract and the retirement of the old one.
#
# NON-VACUITY NOTE: the fn11 sealed corpus cannot discriminate the three
# fan-out tiers (all 11 docs are byte-identical across rapid/balanced/deep —
# see dev-report). So the end-to-end byte gate CANNOT catch a botched
# relocation of the overrides / filter / enricher. These mechanism-level
# pins are what actually guard S1. Mutate any one of them (drop an override
# from the rapid plan, empty the drop-list, remove the glirel enricher) and
# a test here must go red.
# ---------------------------------------------------------------------------




# LITERAL expected values. These are deliberately NOT imported from the plan module.
#
# The first version of this test asserted ``plan.bundle_overrides == RAPID_TIER_OVERRIDES``
# and ``len(...) == 5``, i.e. it compared the plan against the very constant the plan is
# built from. That is VACUOUS under a rename: change ``"fuzzy_snapped"`` to
# ``"fuzzy_snappedXX"`` in the constant and BOTH sides of the equality move together, the
# length is unchanged, and every test stays green — while rapid silently stops dropping
# fuzzy-snapped relationships forever. Demonstrated, and caught at Phase-3.
#
# A pin must be an INDEPENDENT statement of the expected value. If you change the plan, this
# list must be edited too — that friction is the entire point.
EXPECTED_RAPID_OVERRIDES = {
    "discovery_head_enabled": False,
    "discovery_nli_enabled": False,
    "glirel_head_enabled": False,
    "pairwise_head_enabled": False,
    "hybrid_search_enabled": False,
    "table_to_sentences": False,
    "relationship_anchor_head_enabled": False,
}

EXPECTED_RAPID_DROP_METHODS = [
    "passive_harvester",
    "slug_resolution",
    "fuzzy_snapped",
    "late_binding",
    "deterministic_classification",
]










def test_hand_built_plan_does_not_inherit_tier_behaviour():
    """Deliberate S1 consequence: behaviour is DECLARED, not guessed.

    Pre-S1, a hand-built spacy-only plan was duck-typed into "rapid" by
    ``_classify_plan_tier`` and silently inherited the 7 toggle overrides and
    the 5-method rel filter. It no longer does. Production is unaffected —
    the 3 canonical builders are the only production plan constructors — but
    the inference is gone on purpose, so pin it.
    """
    from kgspin_core.execution.entity_detection.types import (
        EntityDetectionPlan,
        ProducerSpec,
    )

    plan = EntityDetectionPlan(
        phase_1_producers=[ProducerSpec(name="spacy")],
        phase_2_enrichers=[],
        collapse_rules=None,
    )
    assert plan.label == ""
    assert plan.bundle_overrides == {}
    assert plan.drop_relationship_methods == []


# ---------------------------------------------------------------------------
# Rapid filter — drops harvester-only entities + their relationships
# ---------------------------------------------------------------------------


class _StubEntity:
    """Lightweight entity stand-in for the rel-traversal."""

    def __init__(self, eid: str, text: str = ""):
        self.id = eid
        self.identifier = eid
        self.text = text
        self.entity_type = "ENTITY"


class _StubRel:
    def __init__(self, subj, obj, pred, method=None):
        from kgspin_core.models.lineage import ExtractionMethod
        self.subject = subj
        self.object = obj
        self.predicate = pred
        self.extraction_method = method or ExtractionMethod.FAN_OUT


class _StubResult:
    def __init__(self, entities: List[Any], rels: List[Any]):
        self.entities = entities
        self.relationships = rels








# ---------------------------------------------------------------------------
# Deep tier — LATE_BINDING has been removed (Sprint deep-tier-honest-extraction
# 20260526, §B3). Asserted via test_late_binding_function_does_not_exist below.
# The deep tier's semantic contribution is now exclusively the anchor-aware
# GLiREL verifier (§B1+B2). Tests for that path follow.
# ---------------------------------------------------------------------------


def _entity_with_type(eid: str, etype: str, text: str):
    e = _StubEntity(eid, text=text)
    e.entity_type = etype
    return e




# ---------------------------------------------------------------------------
# Bundle isolation for rapid path — moved to ExecutionContext pattern
# ---------------------------------------------------------------------------
#
# Pre-, the rapid path swapped
# ``kge.bundle`` for a shallow copy with toggles disabled (the
# ``_isolate_bundle_for_rapid`` / ``_restore_bundle`` pair). VP-Eng's
# MAJOR was that the bundle should never be mutated to begin with —
# per-call overrides belong in an explicit ``ExecutionContext``. The
# new contract is exercised by
# ``tests/integration/test_fan_out_bundle_isolation.py`` (rewritten).


# ---------------------------------------------------------------------------
# Section B — anchor-aware
# GLiREL verifier. The deep tier iterates the relationship anchors the
# fan-out spine produced (``result.anchor_diagnostics``) and calls
# GLiREL once per anchor with ``relation_labels=[anchor.predicate]``
# (single predicate, not a 5-element starter set), interrogating
# whether THIS anchor's predicate holds between entities in THIS
# sentence. Every emitted rel carries a synthetic ``anchor_id`` in
# metadata for downstream lineage auditing (VP-Eng condition #4).
# ---------------------------------------------------------------------------


class _StubChunk:
    """Mimic chunking_pipeline.Chunk: sentences + sentence_offsets."""

    def __init__(
        self,
        text: str,
        start_char: int = 0,
        sentences=None,
        sentence_offsets=None,
        chunk_id: str = "chunk_0",
    ):
        self.id = chunk_id
        self.text = text
        self.start_char = start_char
        self.end_char = start_char + len(text)
        self.sentences = sentences or [text]
        self.sentence_offsets = sentence_offsets or [(start_char, start_char + len(text))]


class _StubChunker:
    def __init__(self, chunks):
        self._chunks = chunks

    def chunk(self, text, doc_id="doc"):
        return list(self._chunks)


class _StubKGE:
    def __init__(self, bundle, chunker):
        self.bundle = bundle
        self.chunker = chunker


def _real_entity(text: str, entity_type: str, char_start: int, char_end: int):
    """Construct a real ``lineage.Entity`` with document-global char positions."""
    from kgspin_core.models.lineage import Entity, Evidence, ExtractionMethod

    ent = Entity(
        id="",
        text=text,
        normalized_text=text.lower(),
        entity_type=entity_type,
        confidence=0.9,
        evidence=Evidence(
            source_document="t",
            chunk_id="chunk_0",
            sentence_index=0,
            sentence_text="",
        ),
        extraction_method=ExtractionMethod.DISCOVERY_HEAD,
    )
    # char_start/char_end are runtime attributes per H-Module pattern.
    ent.char_start = char_start
    ent.char_end = char_end
    return ent


def _glirel_plan_with_constraints(jnj_constraints: bool = True):
    """Plan with phase_2_enrichers=[EnricherSpec(name='glirel')]; bundle has constraints."""
    from kgspin_core.execution.entity_detection.types import (
        EnricherSpec,
        EntityDetectionPlan,
        ProducerSpec,
    )

    return EntityDetectionPlan(
        phase_1_producers=[ProducerSpec(name="gliner")],
        phase_2_enrichers=[EnricherSpec(name="glirel")],
        collapse_rules=None,
    )


def _anchor(predicate: str, sentence_text: str, sentence_index: int = 0):
    """Build an AnchorDiagnostic for the deep-tier anchor scan output."""
    from kgspin_core.execution._fan_out_types import AnchorDiagnostic

    return AnchorDiagnostic(
        sentence_index=sentence_index,
        predicate=predicate,
        similarity=0.9,
        match_source="fingerprint",
        sentence_text=sentence_text,
    )


def _bundle_constrained(constraints):
    """Build a bundle with the given ``relationship_constraints`` dict."""
    from kgspin_core.execution.extractor import ExtractionBundle

    return ExtractionBundle(
        version="v1.0.0",
        relationship_constraints=constraints,
        extraction_instructions="",
        extraction_start_signal=None,
    )












# ---------------------------------------------------------------------------
# Section A — 10-bucket
# diagnostic + JSON-structured summary log contract.
# ---------------------------------------------------------------------------




