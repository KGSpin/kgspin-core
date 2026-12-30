"""A name of the PARENT type competes for a seat that is typed by its role.

``ontology.children_by_parent`` says a leader is a person, and a detector that knows only persons can never say
"leader". Where a relationship types a seat by its role (``formation.object_typing_by_role``,
``subject_typing_by_role``), an unsettled name whose own evidence names the parent of the seat's type is a candidate for
the seat, with a candidate at the other end, and takes the relationship's one vote before the types settle. The types
settle as always: a vote alone says no more than its own weight.

One rule read from the hierarchy; no type and no relationship is named in the engine. Every name is invented.
"""

from __future__ import annotations

from types import SimpleNamespace as N

import pytest

from kgspin_core.algebra import Calibrator, MarkerArray
from kgspin_core.algebra.markers import Derivation, EvidenceMarker
from kgspin_core.algebra.observation import ObservationPolicy, observe

POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
TREE = {"PERSON": ["CORPORATE_LEADER", "CLINICIAN", "PERSON"], "ORG": ["COMPANY", "FUND", "ORG"]}
TYPES = [t for children in TREE.values() for t in children]
FLOOR = 0.6


# --------------------------------------------------------------------------- the seat's candidates

def _run(text, votes, *, subject=("COMPANY",), types=("CORPORATE_LEADER",), hits=None, by_role=True):
    """`discover_relationship_candidates` over names already on the wire, each with its detector votes."""
    from tests._native_bundle_double import formation, native_bundle

    from kgspin_core.capabilities import CAPABILITIES
    from kgspin_core.flow import spine_bindings as sb
    from tests._step import compiled_step
    from kgspin_core.flow.executor import FlowState
    bundle = native_bundle(
        ontology={t: {"evidence_weights": {"spacy": 1.0, "gliner": 1.0, "seat_prior": 0.5},
                      "confidence_floor": FLOOR} for t in TYPES},
        tiers=TREE,
        relationships={"appointed": {"subject_types": list(subject), "object_types": list(types), "anchors": ["appointed"],
                                     "signal_strength": 0.3, "formation": {
                                         **formation(("appointed",), object_typing_by_role=by_role)["appointed"],
                                         **({"subject_typing_by_role": "enabled"} if by_role else {})}}})
    objects = []
    for surface, *marks in votes:
        at = text.index(surface)
        obj = sb.TypedObject(f"default:{surface.lower()}", MarkerArray(), attributes={
            "surface": surface, "span": (at, at + len(surface)), "all_spans": [(at, at + len(surface))]})
        for family, type_name, score in marks:
            obj.markers.append(EvidenceMarker(source_id=family, family=family, type_name=type_name, raw_score=score,
                                              derivation=Derivation("model_ner")))
        objects.append(obj)
    state = FlowState()
    state.put("layout_document", [{"text": text, "sentences": [{"index": 0, "start": 0, "end": len(text), "text": text}]}])
    state.put("entity_candidate", objects)
    if hits:
        from kgspin_core.execution.anchor_scanner import _scan_for_anchors
        found = list(_scan_for_anchors(state.one("layout_document")["sentences"], bundle, None))
        state.put("rel_signal", hits(found))
    steps = tuple(compiled_step(i, CAPABILITIES[n], (), {}, policy=POLICY if n == "observe_type" else None)
                  for i, n in enumerate(["discover_relationship_candidates", "observe_type",
                                         "extract_relationships_trigger"]))
    calibrator = Calibrator({t: {"spacy": 1.0, "gliner": 1.0, "seat_prior": 0.5} for t in TYPES})
    services = {"bundle": bundle, "calibrator": calibrator}
    sb.discover_relationship_candidates(state, steps[0], N(services=services, service=services.__getitem__,
                                                           flow=N(steps=steps)))
    return {(o.attributes["surface"], m.type_name) for o in objects for m in o.markers.live() if m.family == "seat_prior"}


TEXT = "Darvale Industries appointed Lorne Baskett in May."
COMPANY = ("Darvale Industries", ("spacy", "COMPANY", 0.9))
LEADER = ("Lorne Baskett", "CORPORATE_LEADER")


@pytest.fixture(autouse=True)
def no_parser(monkeypatch):
    import kgspin_core.utils.nlp as nlp

    def _none():
        raise OSError("no parser in this test")
    monkeypatch.setattr(nlp, "get_nlp_full", _none)


def test_a_person_across_from_a_company_takes_the_leader_seats_vote():
    assert LEADER in _run(TEXT, [COMPANY, ("Lorne Baskett", ("spacy", "PERSON", 0.4))])


def test_a_seat_not_typed_by_its_role_gives_a_person_no_vote():
    assert not _run(TEXT, [COMPANY, ("Lorne Baskett", ("spacy", "PERSON", 0.4))], by_role=False) - {
        ("Darvale Industries", "COMPANY")}


def test_a_name_that_settles_a_type_or_shows_another_sub_type_takes_none():
    for votes in ([("spacy", "PERSON", 0.9)], [("spacy", "PERSON", 0.4), ("gliner", "CLINICIAN", 0.2)],
                  [("spacy", "PERSON", 0.4), ("gliner", "FUND", 0.9)]):
        assert LEADER not in _run(TEXT, [COMPANY, ("Lorne Baskett", *votes)])


def test_the_rule_is_the_hierarchys_on_either_seat_under_any_parent():
    text = "Orvik Trust appointed Darvale Partners in May."
    names = [("Orvik Trust", ("spacy", "ORG", 0.4)), ("Darvale Partners", ("spacy", "ORG", 0.4))]
    assert _run(text, names, subject=("FUND",), types=("COMPANY",)) == {("Orvik Trust", "FUND"),
                                                                        ("Darvale Partners", "COMPANY")}
    text = "Lorne Baskett appointed Darvale Industries in May."
    assert _run(text, [("Lorne Baskett", ("spacy", "PERSON", 0.4)), COMPANY], subject=("CORPORATE_LEADER",),
                types=("COMPANY",)) == {LEADER, ("Darvale Industries", "COMPANY")}


@pytest.mark.parametrize("vote, typed", [(0.5, False), (0.6, False), (0.7, True)])
def test_the_relationships_vote_settles_the_type_only_over_the_declared_floor(vote, typed):
    markers = MarkerArray()
    for family, type_name, score in (("spacy", "PERSON", 0.4), ("seat_prior", "CORPORATE_LEADER", vote)):
        markers.append(EvidenceMarker(source_id=family, family=family, type_name=type_name, raw_score=score,
                                      derivation=Derivation("probe")))
    weights = Calibrator({t: {"spacy": 1.0, "seat_prior": 1.0} for t in TYPES})
    v = observe(markers, POLICY, weights, type_confidence_floor={t: FLOOR for t in TYPES})
    assert (v.type_name == "CORPORATE_LEADER") is typed


def test_a_person_with_no_candidate_at_the_other_seat_takes_none():
    assert LEADER not in _run(TEXT, [("Darvale Industries",), ("Lorne Baskett", ("spacy", "PERSON", 0.4))])


def test_a_seat_whose_type_is_not_under_person_gives_a_person_no_vote():
    assert not [v for v in _run(TEXT, [COMPANY, ("Lorne Baskett", ("spacy", "PERSON", 0.4))], types=("COMPANY",))
                if v[0] == "Lorne Baskett"]


def test_a_person_outside_the_seat_takes_none():
    text = "Wenna Strake wrote that Darvale Industries appointed Lorne Baskett in May."
    cast = _run(text, [COMPANY, ("Wenna Strake", ("spacy", "PERSON", 0.4)), ("Lorne Baskett", ("spacy", "PERSON", 0.4))])
    assert LEADER in cast and not [v for v in cast if v[0] == "Wenna Strake"]


@pytest.mark.parametrize("weights, winner", [((0.3, 0.5), "Dana Quillon"), ((0.5, 0.3), "Lorne Baskett"),
                                             ((0.4, 0.4), "Lorne Baskett")])
def test_the_stronger_of_two_persons_takes_the_seat_whatever_the_hit_order(weights, winner):
    text = "Darvale Industries appointed Lorne Baskett before Dana Quillon and appointed nobody else."
    names = [COMPANY, *((n, ("spacy", "PERSON", w)) for n, w in zip(("Lorne Baskett", "Dana Quillon"), weights))]
    for hits in (None, lambda h: h, lambda h: list(reversed(h))):
        cast = _run(text, names, hits=hits)
        assert {v[0] for v in cast if v[1] == "CORPORATE_LEADER"} == {winner}
