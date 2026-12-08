"""BUG-977: the seat sites read EVERY detector hit of a candidate in the sentence.

Under the default ``first_per_chunk`` the identity inventory records one span per surface per chunk, the earliest
hit (BUG-974). A later standalone hit ("Brassvane competes with Alder Corporation, ..." after "Brassvane is the
registrant ...") was suppressed there, and the seat sites read only recorded spans, so the name was never seated
where it is written. The detector's hits now travel on the candidate (``hit_spans``) and the seat rule reads them.
"""
from __future__ import annotations

from types import SimpleNamespace as N

import kgspin_core.flow.spine_bindings as SB

TEXT = "Brassvane is the registrant here. Brassvane competes with Alder Corporation."


def _obj(all_spans, hit_spans=None):
    attrs = {"surface": "Brassvane", "all_spans": all_spans}
    if hit_spans is not None:
        attrs["hit_spans"] = hit_spans
    return N(object_id="default:brassvane", attributes=attrs)


def _sent():
    return {"index": 0, "start": 0, "end": len(TEXT), "text": TEXT}


def test_a_surface_hit_twice_in_one_chunk_is_seated_at_both_hits():
    obj = _obj([[0, 9]], hit_spans=[[0, 9], [34, 43]])
    found, by_surface = SB._occurrences_for(_sent(), obj, TEXT.lower(), "brassvane")
    assert sorted(a for a, _l, _f in found) == [0, 34]
    assert by_surface is False


def test_without_detector_hits_only_the_recorded_span_is_read():
    obj = _obj([[0, 9]])
    found, by_surface = SB._occurrences_for(_sent(), obj, TEXT.lower(), "brassvane")
    assert [a for a, _l, _f in found] == [0] and by_surface is False


def test_a_hit_inside_another_detection_is_not_a_standalone_mention():
    # "Lantern" at [0, 7] inside "Lantern Vexal Systems" [0, 21]: not its own mention; at [27, 34] it is
    hits = [(0, 21), (0, 7), (27, 34)]
    assert SB._hit_is_standalone((0, 7), hits) is False
    assert SB._hit_is_standalone((27, 34), hits) is True
    assert SB._hit_is_standalone((0, 21), hits) is True
    assert SB._hit_is_standalone(None, hits) is False


def test_the_fallback_is_recorded_only_when_there_is_no_span_and_no_hit():
    none = _obj([])
    found, by_surface = SB._occurrences_for(_sent(), none, TEXT.lower(), "brassvane")
    assert by_surface is True and sorted(a for a, _l, _f in found) == [0, 34]
    hit_only = _obj([], hit_spans=[[34, 43]])
    found, by_surface = SB._occurrences_for(_sent(), hit_only, TEXT.lower(), "brassvane")
    assert by_surface is False and [a for a, _l, _f in found] == [34]


def test_the_identity_inventory_still_records_one_span_per_surface_per_chunk():
    chunk = {"text": TEXT, "start": 0}
    inv = SB._detection_inventory(chunk, "Brassvane", (34, 43), (34, 43), [(0, 9), (34, 43)], "first_per_chunk")
    assert len(inv["spans"]) == 1
