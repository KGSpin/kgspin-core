"""`protagonist_role` seats the main entity where the text leaves that seat empty. It never turns a pair whose two ends
are written: not the relation model's proposal (either step that proposes), not the shared binder's reading order."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

import kgspin_core.tools.relation_model as rm
from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.flow import _reading_worth as _RW
from kgspin_core.flow import spine_bindings as sb
from tests._step import compiled_step
from kgspin_core.flow.state import FlowState
from tests.fixtures.unread_levers.synthetic import build_artifact
from tests._starting_values import complete_bundle

FIRST, SECOND = "Orvane Corp", "Tellmark Inc"
FIRST_ID, SECOND_ID = f"default:{FIRST.lower()}", f"default:{SECOND.lower()}"
POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)


def _company(name: str, at: int, main: bool) -> TypedObject:
    markers = MarkerArray()
    markers.append(EvidenceMarker(source_id="gliner", family="gliner", type_name="COMPANY", raw_score=0.9))
    obj = TypedObject(object_id=f"default:{name.lower()}", markers=markers, attributes={
        "surface": name, "span": (at, at + len(name)), "all_spans": [(at, at + len(name))], "is_protagonist": main})
    obj.verdict = observe(markers, POLICY, Calibrator({"COMPANY": {"gliner": 1.0}}), type_confidence_floor={"COMPANY": 0.5})
    return obj


@pytest.mark.parametrize("role", ["subject", "object"])
@pytest.mark.parametrize("main", [FIRST, SECOND])
@pytest.mark.parametrize("step, source, options", [
    ("enrich_relation_model", "relation_model", {"typed_only": False, "seat_check": False}),
    ("extract_relationships_hmodule", "hmodule", {"typed_only": True, "seat_check": True})])
def test_a_model_proposal_keeps_the_models_order(monkeypatch, step, source, options, main, role):
    text = f"{FIRST} now owns all of {SECOND}."

    class Tool:
        def predict_relations_batch(self, windows, _labels, **_options):
            return [[{"label": "acquired", "score": 0.9, "head_text": FIRST, "tail_text": SECOND}] for _ in windows]
    monkeypatch.setattr(rm, "get_relation_tool", lambda *_a, **_k: Tool())
    artifact = build_artifact()
    artifact["relationships"]["acquired"]["protagonist_role"] = role
    state = FlowState()
    state.put("layout_document", [{"text": text, "sentences": [
        {"index": 0, "start": 0, "end": len(text), "text": text, "section_id": "default"}]}])
    state.put("entity_candidate", [_company(n, text.index(n), n == main) for n in (FIRST, SECOND)])
    assert sb.main_entity_id(state) == f"default:{main.lower()}"
    sb._relation_model_propose(state, compiled_step(0, CAPABILITIES[step], (), {}),
                               NS(services={"bundle": complete_bundle(artifact)}, flow=None), source=source,
                               pair_threshold=0.3, **options)
    assert [(r["subject"], r["object"]) for r in state.get("relationship_candidate")] == [(FIRST_ID, SECOND_ID)]


@pytest.mark.parametrize("role", ["subject", "object"])
@pytest.mark.parametrize("main", [FIRST, SECOND])
def test_the_shared_binder_seats_two_written_companies_by_the_text(main, role):
    seats = {"subject_types": ["COMPANY"], "object_types": ["COMPANY"], "symmetric": False, "protagonist_role": role}
    cands = [_company(FIRST, 0, main == FIRST), _company(SECOND, 30, main == SECOND)]
    pair = sb._seat_endpoints(
        FlowState(), compiled_step(0, CAPABILITIES["bind_relationships"], (), {}),
        NS(predicate="acquired", sentence_index=0), [(o.attributes["span"][0], o) for o in cands], 20, seats,
        f"default:{main.lower()}", {o.object_id: o for o in cands}, [], None, [])
    assert tuple(o.object_id for o in pair) == (FIRST_ID, SECOND_ID)


@pytest.mark.parametrize("role, opposite", [("subject", SECOND_ID), ("object", FIRST_ID), ("either", None)])
def test_opposite_its_seat_is_read_from_the_role(role, opposite):
    seats = {"subject_types": ["COMPANY"], "object_types": ["COMPANY"], "protagonist_role": role}
    pair = (NS(object_id=FIRST_ID, attributes={}), NS(object_id=SECOND_ID, attributes={}))
    for main in (FIRST_ID, SECOND_ID, "default:elsewhere", None):
        assert sb._opposite_protagonist_seat(seats, *pair, main) is (main is not None and main == opposite)


def _edge(subject, obj, *, sentence, bind=False, model=True, predicate="acquired"):
    rel = {"subject": subject, "predicate": predicate, "object": obj, "evidence": sentence, "confidence": 0.9,
           "source": "hmodule" if model else "trigger",
           "evidence_source": sb.SOURCE_MODEL_PROPOSAL if model else sb.SOURCE_ANCHOR}
    if not model:
        rel[sb.DIRECTION_STAMP_KEY] = {"basis": "bind" if bind else "none", "determined": bind}
    return rel


@pytest.mark.parametrize("bind, elsewhere, predicate, against, refused", [
    (True, False, "acquired", None, True), (False, False, "acquired", None, False),
    (True, True, "acquired", None, False), (True, False, "competes_with", None, False),
    # worth 0 without its licence, or denied by a contrast, it states no direction
    (True, False, "acquired", _RW.LICENSING, False), (True, False, "acquired", _RW.CONTRAST, False)])
def test_a_model_proposal_that_reverses_a_bound_anchor_of_its_sentence_is_refused(monkeypatch, bind, elsewhere, predicate,
                                                                                  against, refused):
    judge = _RW.Judge.judge
    monkeypatch.setattr(_RW.Judge, "judge", lambda self, rel: judge(self, rel) if against is None else [
        j._replace(against={against: 1.0}, worth=0.0) for j in judge(self, rel)])
    said, other = f"{FIRST} acquired {SECOND}.", f"{SECOND} and {FIRST} met."
    artifact = build_artifact()
    artifact["relationships"]["competes_with"]["direction"] = "undirected"
    state = FlowState()
    state.put("layout_document", [{"text": f"{said} {other}", "sentences": [
        {"index": i, "start": 0, "end": len(t), "text": t} for i, t in enumerate((said, other))]}])
    anchor = _edge(FIRST_ID, SECOND_ID, sentence=said, bind=bind, model=False, predicate=predicate)
    model = _edge(SECOND_ID, FIRST_ID, sentence=other if elsewhere else said, predicate=predicate)
    kept = sb._bound_anchor_direction_gate(state, compiled_step(0, CAPABILITIES["admit"], (), {}),
                                           NS(services={"bundle": complete_bundle(artifact)}, flow=None), [model, anchor])
    assert kept == ([anchor] if refused else [model, anchor])
