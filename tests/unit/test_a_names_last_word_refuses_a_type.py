"""A type's stoplist entry with `match: last_word`: a name ending in the word cannot take that type, and no other name is
touched."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.algebra import Derivation, EvidenceMarker, MarkerArray, TypedObject
from kgspin_core.capabilities.adornments import AnchorEntryError, validate_entry
from kgspin_core.execution.anchor_match import ends_with
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.state import FlowState
from kgspin_core.flow.state_export import _Decoder, _Encoder


@pytest.mark.parametrize("surface, entry, want", [
    ("Class D Badge", "badge", True),
    ("Class D Badge.", "badge", True),
    ("Velmar Tickets™", "tickets", True),
    ("Tickets", "tickets", True),
    ("Class D Paper Badge", "paper badge", True),
    ("Badge Ledger Pro", "badge", False),
    ("Superbadge", "badge", False),
    ("Paper Badge", "class d paper badge", False),
    ("Class D Badge", "™", False),
])
def test_the_entry_is_the_last_whole_word_of_the_name(surface, entry, want):
    assert ends_with(surface, entry) is want


def test_a_case_sensitive_entry_is_compared_as_written():
    assert ends_with("Class D Badge", "Badge", keep_case=True)
    assert not ends_with("Class D Badge", "badge", keep_case=True)


def test_the_value_belongs_to_a_stoplist_and_reads_no_position():
    assert validate_entry("stoplist", {"tokens": ["badge"], "match": "last_word"})["match"] == "last_word"
    with pytest.raises(AnchorEntryError, match="positional"):
        validate_entry("stoplist", {"tokens": ["badge"], "match": "last_word", "case": "positional"})
    for sugar in ("anchors", "keywords", "self_reference"):
        with pytest.raises(AnchorEntryError, match="last_word"):
            validate_entry(sugar, {"tokens": ["badge"], "match": "last_word"})


STEP = SimpleNamespace(capability=SimpleNamespace(name="observe_type"), label="observe_type")


def _vote(type_name):
    return EvidenceMarker(source_id=f"model:{type_name}", family="gliner", type_name=type_name, raw_score=0.9,
                          derivation=Derivation("lorem", detail={}))


def _candidate(surface, **attributes):
    obj = TypedObject(object_id=f"default:{surface.lower()}", attributes={"surface": surface, **attributes})
    obj.markers.append(_vote("OFFERING"))
    return obj


def _refuse(monkeypatch, *objects, **entry):
    entry = {"tokens": ["badge"], "match": "last_word", **entry}
    monkeypatch.setattr(sb, "_type_vocabulary", lambda _b: {"OFFERING": {"stoplist": [entry]}, "COMPANY": {"stoplist": []}})
    monkeypatch.setattr(sb, "_type_key", lambda _b, t: f"ontology.PRODUCT.{t}")
    monkeypatch.setattr(sb, "_parent_tier_read", lambda *_a: (None, None))
    state = FlowState()
    state.put("entity_candidate", list(objects))
    sb._refuse_types_by_last_word(state, STEP, None, objects)
    return [e for e in state.signals.events if e.inputs.get("reason_code") == "stoplist_last_word"]


def test_no_vote_for_the_type_counts_before_or_after_and_another_type_is_open(monkeypatch):
    obj = _candidate("Class D Badge")
    assert len(_refuse(monkeypatch, obj)) == 1
    obj.markers.append(_vote("OFFERING"))
    obj.markers.append(_vote("COMPANY"))
    assert [m.type_name for m in obj.markers.live()] == ["COMPANY"]
    assert len(obj.markers) == 3, "the markers stay in the array"
    assert [m.type_name for m in obj.markers.subset(lambda m: True).live()] == ["COMPANY"]


def test_a_second_reading_says_nothing_twice(monkeypatch):
    obj = _candidate("Class D Badge")
    assert _refuse(monkeypatch, obj) and not _refuse(monkeypatch, obj)


def test_names_the_entry_does_not_end_and_the_main_entity_keep_the_type(monkeypatch):
    kept = [_candidate("Badge Ledger Pro"), _candidate("Orvik Badge", is_protagonist=True),
            _candidate("our badge", **{sb.RESOLVES_TO: "default:orvik corporation"})]
    assert not _refuse(monkeypatch, *kept)
    assert all(len(o.markers.live()) == 1 for o in kept)


def test_another_match_value_is_not_read_here(monkeypatch):
    obj = _candidate("Class D Badge")
    assert not _refuse(monkeypatch, obj, match="compositional") and obj.markers.live()


def test_a_refused_type_survives_an_export(monkeypatch):
    array = MarkerArray([_vote("OFFERING")])
    assert array.refuse("OFFERING", "badge") and not array.refuse("OFFERING", "badge")
    read = _Decoder({}).dec(_Encoder({}).enc(array))
    assert read.refused == array.refused == {"OFFERING": "badge"} and read.live() == () and len(read) == 1
