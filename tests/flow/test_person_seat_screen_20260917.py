"""The PERSON-seat screen — an endpoint in a person-family seat must have the shape of a person's name.

Exposing cases: round-2 audit (tuner 200f44f1) edges #9 ``cro -> jpmorgan chase co``
and #11 ``employees -> treasury`` — spans a detector typed PERSON that are not
people, seated when the candidate artifact widened ``holds_position_at``'s subject
seat to PERSON.

The screen names no type, role or honorific: the person types are the ones the
pack's honorifics block asserts, the role vocabulary is the artifact's own anchors
and stoplists on those types, and the written shape is the language's (`person_name_patterns`).

MODEL-FREE: the gate is judged on recorded candidates; lorem names only.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from _native_bundle_double import native_bundle

from kgspin_core.flow.spine_bindings import (
    NOT_A_PERSON_SHAPE, REL_ADMISSION_REFUSED, _person_name_shaped, _person_seat_shape_gate,
    _person_seat_vocabulary,
)

_HONORIFICS = ["Mr.", "Ms.", "Dr."]
_ONTOLOGY = {
    "COMPANY": {"anchors": [{"tokens": ["Inc", "Corp"]}]},
    "PERSON": {"anchors": [{"tokens": list(_HONORIFICS)}]},
    "CORPORATE_LEADER": {"anchors": [{"tokens": ["chief executive officer", "director",
                                                  "officer"]}],
                         "stoplist": {"whole_surface": [{"tokens": ["board"]}]}},
}
_FAMILIES = {"ORG": ["COMPANY"], "PERSON": ["CORPORATE_LEADER", "PERSON"]}


def _bundle(ontology=None, families=_FAMILIES, honorifics=_HONORIFICS, **lists):
    """A real artifact: the types, the two relationships and the pack blocks the
    screen reads, in the YAML's own shape."""
    return native_bundle(
        ontology=ontology if ontology is not None else _ONTOLOGY,
        tiers=families,
        relationships={
            "leads": {"subject_types": ["CORPORATE_LEADER", "PERSON"],
                      "object_types": ["COMPANY"], "anchors": ["serves as"],
                      # an anchored predicate declares its signal_strength
                      "signal_strength": 0.3},
            "supplies": {"subject_types": ["COMPANY"], "object_types": ["COMPANY"],
                         "anchors": []}},
        vocabulary={"honorifics": list(honorifics),
                    "definite_determiners": ["the", "its"], **lists})


class _State:
    verbose = False

    def __init__(self, candidates):
        self._c = candidates
        self.events = []

    def get(self, name):
        return self._c

    def emit(self, ev):
        self.events.append(ev)


def _cand(object_id, surface, **attrs):
    return SimpleNamespace(object_id=object_id, attributes={"surface": surface, **attrs},
                           verdict=None)


_STEP = SimpleNamespace(capability=SimpleNamespace(name="admit"))


def _edge(s, o, predicate="leads"):
    return {"subject": s, "predicate": predicate, "object": o, "evidence_source": "anchor"}


def _gate(rels, *cands, bundle=None):
    state = _State(list(cands))
    kept = _person_seat_shape_gate(state, _STEP, bundle or _bundle(), rels)
    return state, {(r["subject"], r["object"]) for r in kept}


def _shape(surface, bundle=None):
    bundle = bundle or _bundle()
    _by, h, r, d = _person_seat_vocabulary(bundle)
    return _person_name_shaped(surface, patterns=bundle.lists.require("person_name_patterns", reader="_person_seat_shape_gate"),
                               honorifics=h, roles=r, determiners=d)


# ==========================================================================
# the vocabulary is the artifact's
# ==========================================================================

def test_the_person_types_are_the_ones_the_honorifics_assert_and_their_family():
    by_type, honorifics, roles, determiners = _person_seat_vocabulary(_bundle())
    assert set(by_type) == {"PERSON", "CORPORATE_LEADER"}
    assert {"mr", "ms", "dr"} <= honorifics
    assert {"chief executive officer", "director", "officer", "board", "serves as"} <= roles
    assert "inc" not in roles, "a non-person type's anchors are not role vocabulary"
    assert determiners == {"the", "its"}


def test_control_an_artifact_whose_honorifics_assert_no_type_has_no_person_seat():
    ontology = {k: v for k, v in _ONTOLOGY.items() if k != "PERSON"}
    by_type, *_rest = _person_seat_vocabulary(_bundle(ontology=ontology))
    assert by_type == {}
    state, kept = _gate([_edge("d:cro", "d:vorta corp")], _cand("d:cro", "CRO"),
                        _cand("d:vorta corp", "Vorta Corp"), bundle=_bundle(ontology=ontology))
    assert kept == {("d:cro", "d:vorta corp")}
    assert [e.outcome for e in state.events] == ["no_op"]


# ==========================================================================
# the shape — the audit's exposing surfaces and their controls
# ==========================================================================

@pytest.mark.parametrize("surface,why", [
    ("CRO", "no_person_name_pattern"),
    ("employees", "no_person_name_pattern"),
    ("the Operating Committee", "opens_on_determiner"),
    ("Director", "role_vocabulary"),
    ("Chief Executive Officer", "role_vocabulary"),
    ("Deputy Officer", "role_vocabulary_head"),
    ("Board", "role_vocabulary"),
    ("Vorta & Holm Incentive Plan", "no_person_name_pattern"),
])
def test_role_tokens_and_common_nouns_are_not_person_shaped(surface, why):
    assert _shape(surface) == (False, why)


@pytest.mark.parametrize("surface", [
    "Wren Oyelaran", "Oyelaran", "Ms. V. Holm", "E. A. Quenby", "R. J. Lumen Jr.",
    "MIRA HOLM", "Dara O'Vane", "Tessa Boler Vorn", "Jan-Piet Vorn", "Ada van Holm",
    "Ivo D. Quenby III", "Dr. Holm",
])
def test_names_initials_and_honorific_forms_are_person_shaped(surface):
    ok, why = _shape(surface)
    assert ok, (surface, why)


# ==========================================================================
# the gate at admission
# ==========================================================================

def test_the_role_token_and_the_common_noun_edges_are_refused_and_the_officers_kept():
    cands = (_cand("d:cro", "CRO"), _cand("d:employees", "employees"),
             _cand("d:wren oyelaran", "Wren Oyelaran"), _cand("d:holm", "HOLM HOLDEN"),
             _cand("d:vorta corp", "Vorta Corp"), _cand("d:treasury", "Treasury"))
    rels = [_edge("d:cro", "d:vorta corp"), _edge("d:employees", "d:treasury"),
            _edge("d:wren oyelaran", "d:vorta corp"), _edge("d:holm", "d:vorta corp")]
    state, kept = _gate(rels, *cands)
    assert kept == {("d:wren oyelaran", "d:vorta corp"), ("d:holm", "d:vorta corp")}
    refusals = [e for e in state.events if e.outcome == "refused"]
    assert len(refusals) == 2
    for ev in refusals:
        assert ev.inputs["reason_code"] == NOT_A_PERSON_SHAPE
        assert ev.inputs["seat_reasons"] == [f"subject.{NOT_A_PERSON_SHAPE}"]
    assert rels[0][REL_ADMISSION_REFUSED] == NOT_A_PERSON_SHAPE, "refused on the merits: final"


def test_a_doc_alias_mention_that_is_name_shaped_carries_the_identity():
    """The identity's recorded surface is a short uppercase form; the name it was
    written as elsewhere in the document resolves onto it (C7)."""
    cands = (_cand("d:holm", "HOLM"),
             _cand("d:ms holm", "Ms. Holm", resolves_to="d:holm",
                   resolved_by="doc_alias:lone_token"),
             _cand("d:vorta corp", "Vorta Corp"))
    _state, kept = _gate([_edge("d:holm", "d:vorta corp")], *cands)
    assert kept == {("d:holm", "d:vorta corp")}


def test_control_a_self_reference_resolution_is_not_a_written_form_of_a_name():
    cands = (_cand("d:cro", "CRO"),
             _cand("d:he", "Mr. Holm", resolves_to="d:cro", resolved_by="self_reference"),
             _cand("d:vorta corp", "Vorta Corp"))
    _state, kept = _gate([_edge("d:cro", "d:vorta corp")], *cands)
    assert kept == set()


def test_control_seats_outside_a_person_family_are_not_judged():
    cands = (_cand("d:cro", "CRO"), _cand("d:vorta corp", "Vorta Corp"))
    state, kept = _gate([_edge("d:vorta corp", "d:cro", predicate="supplies")], *cands)
    assert kept == {("d:vorta corp", "d:cro")}
    summary = state.events[-1]
    assert summary.outcome == "no_op" and summary.inputs["judged"] == 0


def test_a_lone_capitals_surname_of_a_written_name_is_a_name():
    """Round-2 audit #12 (TRUE): a conformed signature's lone ``HOBSON`` beside the
    full name. An initialism (``CRO``) has no such full name. The exception is the record's: a type whose
    ``document_name_matching`` lists ``lone_token``."""
    record = {"document_name_matching": {"key_steps": ["fold_case", "lone_token"], "naming": "longest_form"}}
    named = _bundle(ontology={**_ONTOLOGY, "PERSON": {**_ONTOLOGY["PERSON"], **record}})
    cands = (_cand("d:holden", "HOLDEN"), _cand("d:mira holden", "Mira Holden"),
             _cand("d:cro", "CRO"), _cand("d:vorta corp", "Vorta Corp"))
    state, kept = _gate([_edge("d:holden", "d:vorta corp"), _edge("d:cro", "d:vorta corp")],
                        *cands, bundle=named)
    assert kept == {("d:holden", "d:vorta corp")}
    assert _shape("HOLDEN") == (False, "no_person_name_pattern"), "without the document's full name"
    _state, kept = _gate([_edge("d:holden", "d:vorta corp")], *cands)
    assert kept == set(), "no record lists lone_token"


def test_no_declared_pattern_is_no_gate():
    """An empty list and an absent field alike: no language states the shape, so no name is refused for it."""
    cands = (_cand("d:cro", "CRO"), _cand("d:employees", "employees"), _cand("d:vorta corp", "Vorta Corp"))
    rels = [_edge("d:cro", "d:vorta corp"), _edge("d:employees", "d:vorta corp")]
    state, kept = _gate(rels, *cands, bundle=_bundle(person_name_patterns=[]))
    assert len(kept) == 2 and [e.outcome for e in state.events] == ["no_op"]
    _state, kept = _gate([dict(r) for r in rels], *cands)
    assert kept == set()


def test_a_bundle_states_the_shape_of_its_own_names():
    """Names written small, for a made-up language: the pattern is the bundle's, not the engine's."""
    small = [{"key": "small", "pattern": r"^\p{Ll}+ \p{Ll}+$", "meaning": "two small words", "enabled": True}]
    cands = (_cand("d:orla vennick", "orla vennick"), _cand("d:wren oyelaran", "Wren Oyelaran"),
             _cand("d:vorta corp", "Vorta Corp"))
    bundle = _bundle(person_name_patterns=small)
    ok, _why = _person_name_shaped("orla vennick", patterns=bundle.lists.require("person_name_patterns", reader="_person_seat_shape_gate"),
                                   honorifics=frozenset(), roles=frozenset(), determiners=frozenset())
    assert ok
    _state, kept = _gate([_edge("d:wren oyelaran", "d:vorta corp")], *cands, bundle=bundle)
    assert kept == set()

