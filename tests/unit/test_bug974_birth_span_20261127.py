"""BUG-974 birth-span correction: a detection is recorded WHERE THE DETECTOR HIT IT.

Before: ``detect_entities``' span inventory found each detection by a raw ``chunk["text"].find(surface)`` and, under
the default ``first_per_chunk``, kept only the first match. "Lantern" hit by the detector at 27 in "Lantern Vexal
Systems said Lantern acquired Quorvex in May." was recorded at [0, 7], inside the registrant's name, so the seat site
read no role for it (lorem v32 E2108). Now the hit's own span is recorded; the text is searched only for the other
occurrences and for a hit without offsets, word-bounded and never inside another detection's span.
"""
from __future__ import annotations

import kgspin_core.flow.spine_bindings as SB

TEXT = "Lantern Vexal Systems said Lantern acquired Quorvex in May."
REGISTRANT = (0, 21)        # "Lantern Vexal Systems"
BARE = (27, 34)             # the standalone "Lantern"


def _chunk(text=TEXT, start=0):
    return {"text": text, "start": start, "offsets": [(0, start, len(text))]}


def test_the_detection_is_recorded_at_its_own_hit_not_inside_the_registrant():
    out = SB._detection_inventory(_chunk(), "Lantern", doc_span=BARE, own=BARE,
                                  hit_spans=[REGISTRANT, BARE], inventory="first_per_chunk")
    assert out["spans"] == [BARE]                         # was [(0, 7)]
    assert out["from_detector"] == 1 and out["by_search"] == 0
    assert out["every"] == [BARE] and out["suppressed"] == 0   # the [0, 7] match is the registrant's text


def test_a_hit_without_offsets_is_searched_word_bounded_and_outside_other_detections():
    out = SB._detection_inventory(_chunk(), "Lantern", doc_span=None, own=None,
                                  hit_spans=[REGISTRANT], inventory="first_per_chunk")
    assert out["spans"] == [BARE] and out["by_search"] == 1 and out["from_detector"] == 0
    # word-bounded: "Lant" inside a word is never an occurrence
    none = SB._detection_inventory(_chunk("Lanterns glow."), "Lantern", doc_span=None, own=None,
                                   hit_spans=[], inventory="first_per_chunk")
    assert none["in_chunk"] is False and none["spans"] == []


def test_the_counts_stay_truthful_under_both_inventories():
    text = "Brantel met Quorvex. Later Brantel acquired Quorvex."
    first = SB._detection_inventory(_chunk(text), "Brantel", doc_span=(27, 34), own=(27, 34),
                                    hit_spans=[(27, 34)], inventory="first_per_chunk")
    assert first["spans"] == [(27, 34)]                   # the hit, not the earlier raw match at 0
    assert first["every"] == [(0, 7), (27, 34)] and first["suppressed"] == 1
    every = SB._detection_inventory(_chunk(text), "Brantel", doc_span=(27, 34), own=(27, 34),
                                    hit_spans=[(27, 34)], inventory="all")
    assert every["spans"] == [(0, 7), (27, 34)] and every["suppressed"] == 0


def test_the_document_offset_map_is_used_not_the_chunk_start():
    # a chunk whose joined text sits at document offset 100: spans are document offsets
    out = SB._detection_inventory(_chunk(start=100), "Lantern", doc_span=(127, 134), own=BARE,
                                  hit_spans=[REGISTRANT, BARE], inventory="first_per_chunk")
    assert out["spans"] == [(127, 134)]


def test_the_occurrence_search_skips_matches_inside_another_detection():
    assert SB._chunk_occurrences(TEXT, "Lantern", None, [REGISTRANT]) == [27]
    assert SB._chunk_occurrences(TEXT, "Lantern", None, []) == [0, 27]
    # the detection's own span is never "another" detection
    assert SB._chunk_occurrences(TEXT, "Lantern Vexal Systems", REGISTRANT, [REGISTRANT]) == [0]
