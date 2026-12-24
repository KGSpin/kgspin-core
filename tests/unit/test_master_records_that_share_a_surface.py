"""Several master records written with one surface name none of them: the order of the file decides nothing.

The type they all agree on is still evidence, at the lowest confidence among them; where they differ there is none.
"""
from types import SimpleNamespace as NS

import pytest

from kgspin_core.algebra import MarkerArray, TypedObject
from kgspin_core.flow import spine_bindings as sb


def _record(rid, type_name, **over):
    return {"id": rid, "type": type_name, "surface": "Quillon", "confidence": 1.0, **over}


def _snap(monkeypatch, *records):
    events = []
    monkeypatch.setattr(sb, "_mark", lambda _s, _st, mech, outcome, _why, **k: events.append((mech, outcome, k)))
    obj = TypedObject(object_id="default:quillon", markers=MarkerArray(), attributes={"surface": "Quillon"})
    state = NS(get=lambda _k: [obj], signals=NS(events=[]), has=lambda _k: False, one=lambda _k: {})
    ctx = NS(services={"master_data": {f"key {i}": r for i, r in enumerate(records)}}, flow=None)
    out = sb._master_data_markers(state, NS(capability=NS(name="identity_snap"), knobs={}), ctx, objects=[obj])
    return [(m.type_name, m.raw_score, m.derivation.detail["record"]) for m in out], [
        k for m, _o, k in events if m == "master_data_match"]


@pytest.mark.parametrize("flip", (False, True))
def test_two_types_give_no_evidence_whichever_is_first(monkeypatch, flip):
    records = [_record("M-1", "COMPANY"), _record("M-2", "COMMERCIAL_OFFERING")]
    markers, events = _snap(monkeypatch, *(records[::-1] if flip else records))
    assert markers == []
    assert [(e["reason_code"], e["records"]) for e in events] == [("ambiguous_surface", ["M-1", "M-2"])]


def test_a_type_they_share_is_evidence_and_names_no_record(monkeypatch):
    markers, events = _snap(monkeypatch, _record("M-1", "COMPANY"), _record("M-3", "COMPANY", confidence=0.6))
    assert markers == [("COMPANY", 0.6, None)]
    assert events[0]["reason_code"] == "ambiguous_surface"


def test_one_record_under_two_keys_is_one_record(monkeypatch):
    markers, _events = _snap(monkeypatch, _record("M-1", "COMPANY"), _record("M-1", "COMPANY"))
    assert markers == [("COMPANY", 1.0, "M-1")]
