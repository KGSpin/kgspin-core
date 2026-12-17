"""RCA-pinning tests —.

These tests LOCK the diagnosed behaviors so the fix sprint can flip them
deliberately (each test names the RCA finding it pins). They assert CURRENT
behavior — no production code was changed in the RCA sprint.

Zero-LLM, zero-model: pure unit tests over the casing battery, the anchor
keyword map, the sieve's Proper Noun Gate, and the role projection.
"""

from kgspin_core.execution.anchor_head_gate import ANCHOR_SIGNAL_STRENGTH_KEY
from kgspin_core.execution.anchor_scanner import (
    _scan_for_anchors,
    build_anchor_keyword_map,
)
from tests._adr110 import pack_blocks

#: R1: the anchor stopwords are the pack's function_words block, whole
STOPWORDS = frozenset(w.lower() for w in pack_blocks("function_words")["function_words"])
from kgspin_core.execution.types import SieveCandidate
from kgspin_core.execution._fan_out_types import SlugCandidate
from _native_bundle_double import native_bundle  # noqa: E402  (a real bundle over YAML-shaped content)


# ---------------------------------------------------------------------------
# RCA-1: the casing battery itself works — it is its WIRING that is orphaned.
# ---------------------------------------------------------------------------

# TestProperNounBattery REMOVED: ``looks_like_proper_noun`` / ``is_proper_noun_by_ratio`` are deleted (vocabulary
# review rule 5): no caller in core or the fleet.


class TestProperNounGateWiring:
    """RCA-1 root condition: the gate exists and works when enabled —
    but every active bundle compiles precision_pass={} so it is OFF."""

    @staticmethod
    def _candidate(subject="covered outpatient drugs"):
        return SieveCandidate(
            subject_text=subject, subject_type="COMMERCIAL_OFFERING",
            predicate="offers", object_text="Johnson & Johnson",
            object_type="COMPANY", confidence=0.8,
            evidence_sentence="x", chunk_id="c1", sentence_idx=0,
            source_path="discovery",
        )




# ---------------------------------------------------------------------------
# RCA-2: anchor-stage mechanics that drop REMICADE on the fan-out path.
# ---------------------------------------------------------------------------

class TestFanOutAnchorMechanics:
    ANCHORS = {
        "offers": {
            "keywords": ["include", "a treatment for", "product", "sells"],
            ANCHOR_SIGNAL_STRENGTH_KEY: 0.3, "enabled": True,
        },
    }

    def test_include_is_no_longer_stopworded_on_fan_out(self):
        """RE-PINNED (vocabulary review R1): the stopwords are the pack's function_words block,
        read whole, and `include` is not in it, so a declared `include` anchor fires now (measured)."""
        m = build_anchor_keyword_map(self.ANCHORS, stopwords=STOPWORDS)
        assert "include" in m
        assert "product" in m and "sells" in m


    def test_single_token_generic_keyword_fires(self):
        """The recompiled bundle's `product`-class single-token generics are
        what widened the funnel (243→533 anchor hits on JNJ)."""
        offers = TestFanOutAnchorMechanics.ANCHORS["offers"]
        bundle = native_bundle(vocabulary=pack_blocks("function_words"), relationships={"offers": {
            "anchors": list(offers["keywords"]),
            "signal_strength": offers[ANCHOR_SIGNAL_STRENGTH_KEY]}})
        sents = [{"text": "Its second largest product, STELARA, grew.",
                  "index": 0, "chunk_id": "c"}]
        hits = _scan_for_anchors(sents, bundle, None)
        assert [h.anchor_span for h in hits] == ["product"]
        assert hits[0].predicate == "offers"


class TestRoleProjectionDropPoint:
    """RCA-2 drop point (slug fan-out role projection): a PRODUCT-dominant slug
    cannot bind either role of competes_with (COMPANY/COMPANY)."""

    @staticmethod
    def _remicade_slug():
        return SlugCandidate(
            raw_text="REMICADE",
            type_scores={"COMMERCIAL_OFFERING": 0.58, "PRODUCT": 0.37,
                         "COMPANY": 0.01},
        )


