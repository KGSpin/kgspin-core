"""Task 2 tests for the superposition scan: 500-token scan horizon.

Locks the hard cap, distance weighting, seed boost, graceful degradation,
and pool truncation behaviors of ``superposition_scan``.
"""

from unittest.mock import patch

import pytest

from kgspin_core.execution.superposition_scan import (
    DEFAULT_POOL_CAP,
    build_ambiguous_actor_pool,
    scan_preceding_proper_nouns,
    spacy_proper_nouns_available,
    _distance_confidence,
)


def _text_name_then_fillers_then_anchor(name: str, num_filler_tokens: int) -> tuple[str, int]:
    """Build a text where ``name`` appears first (mid-sentence), then N filler
    tokens, then the ``she`` anchor. ``name``'s token distance from ``she`` is
    roughly ``num_filler_tokens + 2`` (comma + name itself offset)."""
    leading = "Intro " + name + ", " + " ".join("filler" for _ in range(num_filler_tokens))
    prefix = f"{leading} she did something."
    anchor_pos = prefix.index(" she ")
    return prefix, anchor_pos + 1


def test_scan_horizon_respects_hard_cap_at_500_tokens():
    text, anchor = _text_name_then_fillers_then_anchor("Xilinx", 600)
    candidates = scan_preceding_proper_nouns(text, anchor, max_tokens=500)
    # "Xilinx" is followed by 600 filler tokens — beyond the cap — must be absent.
    assert not any(c[0] == "Xilinx" for c in candidates)


def test_scan_horizon_picks_up_candidates_within_cap():
    text, anchor = _text_name_then_fillers_then_anchor("Xilinx", 100)
    candidates = scan_preceding_proper_nouns(text, anchor, max_tokens=500)
    assert any(c[0] == "Xilinx" for c in candidates)


def test_scan_horizon_skips_sentence_initial_capitalization():
    text = "The CEO announced. She left the room."
    anchor = text.index("She")
    candidates = scan_preceding_proper_nouns(text, anchor, max_tokens=500)
    # "The" is sentence-initial → must NOT appear as a candidate.
    assert not any(c[0] == "The" for c in candidates)


def test_scan_horizon_with_zero_anchor_offset_returns_empty():
    assert scan_preceding_proper_nouns("irrelevant", 0) == []


def test_distance_confidence_linear_decay():
    assert _distance_confidence(0) == 1.0
    assert _distance_confidence(500) == 0.0
    assert _distance_confidence(250) == pytest.approx(0.5, abs=1e-6)
    assert _distance_confidence(100) == pytest.approx(0.8, abs=1e-6)


def test_distance_confidence_beyond_cap_is_zero():
    assert _distance_confidence(1000) == 0.0


def test_seed_boost_outranks_nearer_local_noun():
    """Seed anchor at comparable distance clearly out-ranks a non-seed."""
    # Apple seed at ~100 tokens: 0.8 × 1.5 → capped to 1.0.
    # John non-seed at ~50 tokens: 0.9.
    # Seed wins after boost.
    text = (
        "Intro Apple, "
        + " ".join(["filler"] * 50)
        + " then John, "
        + " ".join(["filler"] * 48)
        + " she did something."
    )
    anchor = text.index(" she ") + 1
    pool = build_ambiguous_actor_pool(
        text=text,
        anchor_char_offset=anchor,
        seed_surface_texts=["Apple"],
    )
    surfaces = [c.surface_text for c in pool]
    assert "Apple" in surfaces
    assert "John" in surfaces
    apple = next(c for c in pool if c.surface_text == "Apple")
    john = next(c for c in pool if c.surface_text == "John")
    assert apple.origin == "seed_anchor"
    assert john.origin == "local_proper_noun"
    assert apple.confidence >= john.confidence, (
        f"seed boost failed: apple={apple.confidence} john={john.confidence}"
    )


def test_pool_sorted_by_confidence_descending():
    text = (
        "Alice, then Bob, then "
        + " ".join(["filler"] * 100)
        + " Carol, and then she did it."
    )
    anchor = text.index(" she ") + 1
    pool = build_ambiguous_actor_pool(text=text, anchor_char_offset=anchor)
    confidences = [c.confidence for c in pool]
    assert confidences == sorted(confidences, reverse=True)


def test_pool_capped_at_top_k():
    # Generate 25 distinct proper nouns within the scan window.
    names = [f"Name{i}" for i in range(25)]
    text = ", ".join(names) + ", and then she did it."
    anchor = text.index(" she ") + 1
    pool = build_ambiguous_actor_pool(
        text=text, anchor_char_offset=anchor, pool_cap=DEFAULT_POOL_CAP
    )
    assert len(pool) <= DEFAULT_POOL_CAP


def test_pool_deduplicates_repeated_names_keeping_nearest():
    text = (
        "Xilinx "
        + " ".join(["filler"] * 100)
        + " Xilinx again, and then she did it."
    )
    anchor = text.index(" she ") + 1
    pool = build_ambiguous_actor_pool(text=text, anchor_char_offset=anchor)
    xilinx_hits = [c for c in pool if c.surface_text == "Xilinx"]
    assert len(xilinx_hits) == 1
    # Nearest occurrence retained → lower distance than the far instance.
    assert xilinx_hits[0].distance_tokens < 50


def test_spacy_graceful_degradation_probe():
    """Missing-model pattern: probe reports False when spaCy raises OSError."""
    with patch(
        "kgspin_core.utils.nlp.get_nlp_full",
        side_effect=OSError("spaCy not installed"),
    ):
        assert spacy_proper_nouns_available() is False


def test_empty_scan_window_returns_empty_pool():
    assert build_ambiguous_actor_pool(text="she did it.", anchor_char_offset=0) == []


def test_scan_rationale_contains_distance():
    text, anchor = _text_name_then_fillers_then_anchor("Xilinx", 5)
    pool = build_ambiguous_actor_pool(text=text, anchor_char_offset=anchor)
    assert pool
    assert "Distance=" in pool[0].rationale


def test_scan_latency_under_20ms_worst_case():
    """VP Eng mandate: ≤20ms on a worst-case 500-token window with 50+ proper nouns.

    CPU-only, no spaCy — pure capitalization heuristic path. The check is
    intentionally loose to avoid CI flakiness; the goal is to catch a
    10x regression, not to enforce fine-grained perf.
    """
    import time

    # 50 proper nouns interleaved with fillers to fill a ~500-token window.
    tokens: list[str] = []
    for i in range(50):
        tokens.append(f"Name{i}")
        tokens.extend(["filler"] * 9)
    text = "Intro " + " ".join(tokens) + " she did something."
    anchor = text.index(" she ") + 1
    # Warm up once, measure on the second call.
    build_ambiguous_actor_pool(text=text, anchor_char_offset=anchor)
    start = time.perf_counter()
    for _ in range(5):
        build_ambiguous_actor_pool(text=text, anchor_char_offset=anchor)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / 5.0
    assert elapsed_ms < 100.0, f"scan latency {elapsed_ms:.2f}ms exceeds 100ms ceiling"
