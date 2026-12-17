"""The §1.4 export: what the extract records so binding never reads prose (T-C1 part 2).

Lorem fixtures. A stub run state stands in for a finished ``FlowState`` (the export
reads only ``layout_document``, the admitted entities' recorded occurrences / projected
spans / attributes, and the admitted relationships).
"""

from __future__ import annotations

import copy

import pytest
from kgspin_interface.master_binding import BindingExport

from kgspin_core.flow.native_genre import MalformedGenre, NativeGenre
from kgspin_core.master_binding import (
    MalformedIdentifierShape,
    attach_binding_export,
    binding_export,
    find_identifier_matches,
    identifier_shapes_of,
)

TEXT = "Lorem Corp (QX: LRM) and Nova met. Lorem was there. Ref KEY 0042."
SHAPES = [
    {"id": "qualified", "key_kind": "tk",
     "pattern": r"\((?P<qualifier>[A-Z]{2}):\s*(?P<value>[A-Z]{2,5})\)"},
    {"id": "keyed", "key_kind": "aa", "pattern": r"\bKEY\s+(\d{1,10})\b"},
]


class _Obj:
    def __init__(self, oid, attributes):
        self.object_id = oid
        self.attributes = attributes


class _State:
    def __init__(self, layout, entities, rels):
        self._d = {"layout_document": [layout], "admitted_entity": entities,
                   "admitted_relationship": rels}

    def has(self, kind):
        return bool(self._d.get(kind))

    def one(self, kind):
        return self._d[kind][0]

    def get(self, kind):
        return list(self._d.get(kind, ()))


def _state(inserted=()):
    lorem = _Obj("o:lorem", {"surface": "Lorem Corp", "decision_payload": {
        "occurrences": [{"start": 0, "end": 10, "token_kind": "surface", "match": "exact"}]},
        "projected_spans": [{"span": (35, 40), "surface": "Lorem", "projected": True}],
        "seat": "Regio"})
    nova = _Obj("o:nova", {"surface": "Nova", "decision_payload": {
        "occurrences": [{"start": 25, "end": 29}]}})
    rels = [{"subject": "o:nova", "predicate": "part_of", "object": "o:lorem"},
            {"subject": "o:nova", "predicate": "uses", "object": "o:lorem"}]
    return _State({"record": TEXT, "inserted_blocks": list(inserted)}, [lorem, nova], rels)


def test_identifier_matches_record_value_spans_and_qualifiers():
    ms = find_identifier_matches(TEXT, identifier_shapes_of(SHAPES))
    assert [(m.shape_id, m.value, m.qualifier, TEXT[m.char_start:m.char_end]) for m in ms] == [
        ("qualified", "LRM", "QX", "LRM"), ("keyed", "0042", None, "0042")]


def test_a_shape_that_captures_nothing_or_does_not_compile_is_refused():
    with pytest.raises(MalformedIdentifierShape):
        identifier_shapes_of([{"id": "x", "key_kind": "k", "pattern": "abc"}])
    with pytest.raises(MalformedIdentifierShape):
        identifier_shapes_of([{"id": "x", "key_kind": "k", "pattern": "(unclosed"}])
    with pytest.raises(MalformedIdentifierShape):
        identifier_shapes_of([{"id": "", "key_kind": "k", "pattern": "(a)"}])


def test_export_carries_mentions_matches_attributes_and_seats():
    ex = binding_export(_state(), structured_fields={"filer_key": "42"},
                        identifier_shapes={"identifier_shapes": SHAPES},
                        declared_attribute_names=("seat",), hierarchy={"part_of": "object"})
    BindingExport.model_validate(ex)
    assert ex["entity_mentions"]["o:lorem"] == [
        {"surface": "Lorem Corp", "char_start": 0, "char_end": 10},
        {"surface": "Lorem", "char_start": 35, "char_end": 40}]
    assert ex["entity_mentions"]["o:nova"] == [{"surface": "Nova", "char_start": 25,
                                                "char_end": 29}]
    assert [m["value"] for m in ex["identifier_matches"]] == ["LRM", "0042"]
    assert ex["declared_attributes"] == [{"entity_id": "o:lorem", "name": "seat",
                                          "value": "Regio"}]
    assert ex["hierarchy_seats"] == [{"subject": "o:nova", "predicate": "part_of",
                                      "object": "o:lorem", "parent_seat": "object"}]
    assert ex["structured_fields"] == {"filer_key": "42"} and ex["evidence_absent"] == []


def test_projected_spans_map_through_the_layout_offsets():
    # an inserted 5-char block before the projected span shifts it back to input offsets
    st = _state()
    st._d["admitted_entity"][0].attributes["projected_spans"] = [{"span": (40, 45)}]
    st._d["layout_document"][0]["inserted_blocks"] = [[20, 25]]
    ex = binding_export(st, structured_fields={}, identifier_shapes=[])
    assert {"surface": "Lorem", "char_start": 35, "char_end": 40} in \
        ex["entity_mentions"]["o:lorem"]


def test_absent_inputs_are_recorded_not_guessed():
    ex = binding_export(_state())
    assert ex["evidence_absent"] == ["identifier_shapes", "structured_fields"]
    st = _State({}, [], [])
    assert "mentions" in binding_export(st)["evidence_absent"]


def test_attach_adds_fields_and_changes_nothing_else():
    kg = {"entities": [{"id": "o:lorem", "text": "Lorem Corp", "confidence": 0.5},
                       {"id": "o:other", "text": "Other"}],
          "relationships": [{"subject": {"id": "o:nova"}, "predicate": "uses"}],
          "_extra": {"identity": {"doc": "d"}}}
    before = copy.deepcopy(kg)
    ex = binding_export(_state(), structured_fields={}, identifier_shapes=SHAPES)
    out = attach_binding_export(kg, ex)
    assert kg == before
    added_top = {"structured_fields", "identifier_matches", "declared_attributes",
                 "hierarchy_seats", "binding_evidence_absent"}
    assert {k: v for k, v in out.items() if k not in added_top | {"entities"}} == \
        {k: v for k, v in before.items() if k != "entities"}
    for b, a in zip(before["entities"], out["entities"]):
        assert {k: v for k, v in a.items() if k != "mentions"} == b
    assert "mentions" not in out["entities"][1]
    assert len(out["entities"][0]["mentions"]) == 2


def test_native_genre_identifier_shapes_accessor():
    base = {"identity": {"name": "lorem_genre", "version": "0.1", "genre_schema_version": "6.3"}}
    assert NativeGenre(base).identifier_shapes == []
    g = NativeGenre({**base, "identifier_shapes": SHAPES})
    assert g.identifier_shapes == SHAPES
    assert len(identifier_shapes_of(g)) == 2
    with pytest.raises(MalformedGenre):
        NativeGenre({**base, "identifier_shapes": {"a": 1}}).identifier_shapes


def test_export_over_a_real_flow_state_with_admit_occurrences():
    """VP Eng MAJOR-03 (Phase 3): a real ``FlowState`` and ``TypedObject``s, occurrences made
    by admit's own ``entity_occurrences`` from LAYOUT spans through a layout offset map with
    two inserted blocks, a resolved alias member, a projected mention and a span touching an
    inserted block (which must not be exported)."""
    from kgspin_core.algebra.objects import TypedObject
    from kgspin_core.execution import _rule_provenance as RP
    from kgspin_core.execution._evidence_offsets import LayoutOffsetMap
    from kgspin_core.flow.state import FlowState

    record = "Lorem Corp met Nova. Later, Lorem said Nova grew. Lorem Corp closed."
    # the layout text inserts "[H1] " before char 0 and "[H2] " before char 21
    blocks = [(0, 5), (26, 31)]
    text = "[H1] " + record[:21] + "[H2] " + record[21:]
    omap = LayoutOffsetMap(blocks)

    def lay(a, b):          # an input span -> its layout span
        shift = 5 if a < 21 else 10
        return (a + shift, b + shift)

    lorem = TypedObject("o:lorem", attributes={
        "surface": "Lorem Corp", "all_spans": [lay(0, 10), lay(50, 60), (1, 4)],
        "projected_spans": [{"span": lay(28, 33), "surface": "Lorem", "projected": True}]})
    alias = TypedObject("o:lorem-alias", attributes={
        "surface": "Lorem", "resolves_to": "o:lorem", "resolved_by": "doc_alias:x",
        "all_spans": [lay(28, 33)]})
    nova = TypedObject("o:nova", attributes={"surface": "Nova",
                                             "all_spans": [lay(15, 19), lay(39, 43)]})
    for obj, members in ((lorem, [lorem, alias]), (nova, [nova])):
        occ, _bad = RP.entity_occurrences(obj, members, to_input=omap.to_input, text=record)
        obj.attributes["decision_payload"] = {"occurrences": occ}
    st = FlowState()
    st.put("layout_document", [{"text": text, "record": record, "inserted_blocks": blocks}])
    st.put("admitted_entity", [lorem, nova])
    ex = binding_export(st, structured_fields={}, identifier_shapes=[])
    got = {k: [(m["surface"], m["char_start"], m["char_end"]) for m in v]
           for k, v in ex["entity_mentions"].items()}
    assert got == {"o:lorem": [("Lorem Corp", 0, 10), ("Lorem", 28, 33), ("Lorem Corp", 50, 60)],
                   "o:nova": [("Nova", 15, 19), ("Nova", 39, 43)]}
    for spans in got.values():
        for surface, a, b in spans:
            assert record[a:b] == surface
