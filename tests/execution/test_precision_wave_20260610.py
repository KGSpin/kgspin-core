"""unit tests for F1-core / F2-core.

Pinned examples come from an internal RCA:

* F1 (RCA-1): single-token lowercase admissions `biosimilar` / `contract`
  and the multi-word `covered outpatient drugs` (JNJ chunk_267).
* F2 (RCA-2): multi-word offers keywords `a treatment for` /
  `is indicated for` were unmatchable on fan-out's single-token Path 2.
"""

from __future__ import annotations

from kgspin_core.execution.anchor_head_gate import ANCHOR_SIGNAL_STRENGTH_KEY
import pytest

from kgspin_core.execution.anchor_scanner import (
    _scan_for_anchors,
    build_anchor_keyword_map,
    build_anchor_phrase_table,
    get_anchor_phrase_table,
)
from _native_bundle_double import native_bundle  # noqa: E402  (bundle stubs need the full NativeBundle surface)


# ── helpers ─────────────────────────────────────────────────────────────

JNJ_DOC = (
    "Johnson & Johnson develops REMICADE (infliximab), a treatment for "
    "rheumatoid arthritis. REMICADE is indicated for Crohn's disease. "
    "The biosimilar market expanded. A biosimilar competes with REMICADE. "
    "Each biosimilar version is cheaper. The contract was renewed; a "
    "contract dispute followed; the contract terms held. Globex remains "
    "a competitor. Globex and Globex again."
)


def _cand(subj, st, obj, ot, predicate="offers", source_path="anchor_head"):
    return SieveCandidate(
        subject_text=subj, subject_type=st, predicate=predicate,
        object_text=obj, object_type=ot, confidence=0.9,
        evidence_sentence="x", chunk_id="c0", sentence_idx=0,
        source_path=source_path,
    )


# ── F1-core: Filter E lowercase extension ───────────────────────────────

class TestFilterETruecasingOracle:
    def _sieve(self, **kw):
        defaults = dict(
            proper_noun_gate_enabled=True,
            document_text=JNJ_DOC,
            type_saw_enabled=False,
            entropy_saw_enabled=False,
        )
        defaults.update(kw)
        return CleaningSieve(**defaults)












# ── F2-core: multi-word anchor phrase scan ──────────────────────────────

REL_ANCHORS = {
    "offers": {
        "enabled": True, ANCHOR_SIGNAL_STRENGTH_KEY: 0.8,
        "keywords": ["markets", "a treatment for", "is indicated for"],
    },
    "competes_with": {
        "enabled": True, ANCHOR_SIGNAL_STRENGTH_KEY: 0.7,
        "keywords": ["competition"],
    },
    "disabled_rel": {
        "enabled": False, ANCHOR_SIGNAL_STRENGTH_KEY: 0.5,
        "keywords": ["multi word never", "single"],
    },
}


def _Bundle(anchors):
    """A real bundle whose `relationships.<REL>` declare the scanner-shaped
    `anchors` above, in the YAML's own shape.

    The v6.3 loader always scans phrases, and a predicate is
    `enabled` exactly when it declares anchors — so a disabled entry is written
    as a predicate declaring none.
    """
    return native_bundle(relationships={
        name: {"anchors": list(spec["keywords"]) if spec.get("enabled") else [],
               "signal_strength": spec[ANCHOR_SIGNAL_STRENGTH_KEY]}
        for name, spec in anchors.items()})


class TestAnchorPhraseScan:
    def test_phrase_table_holds_only_enabled_multiword_keywords(self):
        table = build_anchor_phrase_table(REL_ANCHORS)
        phrases = {p for entries in table.values() for (_, p, _, _) in entries}
        assert phrases == {"a treatment for", "is indicated for"}

    def test_single_token_map_unchanged_by_phrase_support(self):
        kw_map = build_anchor_keyword_map(REL_ANCHORS)
        assert "markets" in kw_map
        # Multi-word keywords still land in the single-token map (legacy
        # shape, unmatchable there) — Path 2b is what matches them.
        assert "a treatment for" in kw_map

    def test_pinned_remicade_context_anchors_offers(self):
        # RCA-2 S1 drop point: this sentence previously produced ZERO
        # offers anchors (multi-word keyword unmatchable).
        sents = [{
            "text": "REMICADE (infliximab), a treatment for rheumatoid "
                    "arthritis, is sold worldwide.",
            "index": 0,
        }]
        hits = _scan_for_anchors(sents, _Bundle(REL_ANCHORS), None)
        offers = [h for h in hits if h.predicate == "offers"]
        assert len(offers) == 1
        assert offers[0].anchor_span == "a treatment for"
        assert offers[0].anchor_start >= 0
        assert offers[0].confidence == pytest.approx(0.8)

    def test_pinned_is_indicated_for_anchors_offers(self):
        sents = [{
            "text": "REMICADE is indicated for Crohn's disease.",
            "index": 0,
        }]
        hits = _scan_for_anchors(sents, _Bundle(REL_ANCHORS), None)
        assert [h.anchor_span for h in hits
                if h.predicate == "offers"] == ["is indicated for"]

    def test_single_token_behavior_unchanged_without_multiword_keywords(self):
        # Parity: a bundle with only single-token keywords produces the
        # same hits whether or not phrase support exists (empty table).
        anchors = {
            "offers": {"enabled": True, ANCHOR_SIGNAL_STRENGTH_KEY: 0.8,
                       "keywords": ["markets"]},
        }
        bundle = _Bundle(anchors)
        assert build_anchor_phrase_table(anchors) == {}
        sents = [
            {"text": "The company markets STELARA worldwide.", "index": 0},
            {"text": "REMICADE is indicated for Crohn's disease.", "index": 1},
        ]
        hits = _scan_for_anchors(sents, bundle, None)
        assert [(h.sentence_index, h.predicate, h.anchor_span)
                for h in hits] == [(0, "offers", "markets")]

    def test_phrase_and_single_token_coexist_in_one_sentence(self):
        sents = [{
            "text": "Amid competition, REMICADE is indicated for Crohn's "
                    "disease.",
            "index": 0,
        }]
        hits = _scan_for_anchors(sents, _Bundle(REL_ANCHORS), None)
        spans = {(h.predicate, h.anchor_span) for h in hits}
        assert ("competes_with", "competition") in spans
        assert ("offers", "is indicated for") in spans

    def test_phrase_emitted_once_per_sentence_predicate(self):
        sents = [{
            "text": "It is indicated for X and is indicated for Y.",
            "index": 0,
        }]
        hits = _scan_for_anchors(sents, _Bundle(REL_ANCHORS), None)
        assert len([h for h in hits
                    if h.anchor_span == "is indicated for"]) == 1

    def test_phrase_table_prebuilt_once_per_bundle(self):
        bundle = _Bundle(REL_ANCHORS)
        assert get_anchor_phrase_table(bundle) is get_anchor_phrase_table(bundle)

    def test_no_partial_phrase_match(self):
        sents = [{"text": "This is indicated clearly.", "index": 0}]
        hits = _scan_for_anchors(sents, _Bundle(REL_ANCHORS), None)
        assert hits == []
