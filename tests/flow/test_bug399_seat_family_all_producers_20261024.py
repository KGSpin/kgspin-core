"""BUG-399: the seat-family screen judges EVERY producer, not only model proposals.

A COMPANY seated as the subject of a person-seat predicate was refused only when a model
proposed it (BUG-420); the trigger path and the officer-table path admitted it. The screen
is now general: after type settlement, an endpoint whose settled type lies outside the
family of every declared seat type is refused (``reason_code=seat_family_mismatch``,
ledgered with the producer). A predicate with no declared seat types is unconstrained.

MODEL-FREE: judged on recorded verdicts; fictional names; the fixture bundle content is
``tests/fixtures/bug399_seat_family/seats.json``.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from kgspin_core.flow.spine_bindings import (
    ENDPOINT_OUTSIDE_SEAT_FAMILY, REL_ADMISSION_REFUSED, SEAT_FAMILY_MISMATCH,
    _model_proposal_seat_gate, _seat_family_gate,
)
from tests._native_bundle_double import native_bundle

_FIX = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "bug399_seat_family"
                   / "seats.json").read_text())
_BUNDLE = native_bundle(tiers=_FIX["tiers"], relationships=_FIX["relationships"])
_STEP = SimpleNamespace(capability=SimpleNamespace(name="admit"))


class _State:
    verbose = False

    def __init__(self, candidates):
        self._c = candidates
        self.events = []

    def get(self, _name):
        return self._c

    def emit(self, ev):
        self.events.append(ev)


def _cand(object_id, type_name):
    verdict = SimpleNamespace(typed=True, type_name=type_name, state="typed")
    return SimpleNamespace(object_id=object_id, attributes={"surface": object_id}, verdict=verdict)


_CANDS = (_cand("d:orvik holdings", "COMPANY"), _cand("d:tessa quill", "PERSON"),
          _cand("d:brassvane", "COMPANY"), _cand("d:chief steward", "CORPORATE_LEADER"))


def _edge(s, o, predicate="lorem_holds_seat_at", **stamp):
    return {"subject": s, "predicate": predicate, "object": o, **stamp}


def _run(rels):
    """As ``admit`` runs them: the model-proposal case, then (after the specific screens)
    the general one."""
    state = _State(list(_CANDS))
    kept = _model_proposal_seat_gate(state, _STEP, _BUNDLE, rels)
    kept = _seat_family_gate(state, _STEP, _BUNDLE, kept)
    return state, kept


def _refusals(state):
    return [e for e in state.events if e.outcome == "refused"]


def test_trigger_path_out_of_family_subject_refused():
    rel = _edge("d:orvik holdings", "d:brassvane", source="trigger", evidence_source="anchor")
    state, kept = _run([rel])
    assert kept == []
    [ev] = _refusals(state)
    assert ev.inputs["reason_code"] == SEAT_FAMILY_MISMATCH and ev.inputs["producer"] == "trigger"
    assert ev.inputs["seats_settled_outside"]["subject"]["settled"] == ["COMPANY"]
    assert rel[REL_ADMISSION_REFUSED] == SEAT_FAMILY_MISMATCH
    [summary] = [e for e in state.events if e.outcome == "applied"
                 and e.inputs.get("reason_code") == SEAT_FAMILY_MISMATCH]
    assert summary.inputs == {"judged": 1, "refused": 1, "reason_code": SEAT_FAMILY_MISMATCH}


def test_table_path_out_of_family_subject_refused():
    rel = _edge("d:brassvane", "d:orvik holdings", source="trigger", formation="officer_table",
                evidence_source="anchor")
    state, kept = _run([rel])
    assert kept == [] and _refusals(state)[0].inputs["reason_code"] == SEAT_FAMILY_MISMATCH


def test_model_proposal_behaviour_unchanged():
    rel = _edge("d:orvik holdings", "d:brassvane", source="hmodule", evidence_source="model_proposal")
    state, kept = _run([rel])
    assert kept == []
    [ev] = _refusals(state)
    assert ev.inputs["reason_code"] == ENDPOINT_OUTSIDE_SEAT_FAMILY and "producer" not in ev.inputs


def test_undeclared_seat_types_unconstrained():
    rel = _edge("d:orvik holdings", "d:tessa quill", predicate="lorem_mentions", source="trigger")
    state, kept = _run([rel])
    assert kept == [rel] and not _refusals(state)


def test_in_family_subject_admitted():
    """CONTROL: a PERSON or a CORPORATE_LEADER subject, a COMPANY object."""
    rels = [_edge("d:tessa quill", "d:brassvane", source="trigger", evidence_source="anchor"),
            _edge("d:chief steward", "d:orvik holdings", source="anchor_binder")]
    state, kept = _run(rels)
    assert kept == rels and not _refusals(state)
    # a summary is written only when the screen refused something
    assert not [e for e in state.events if e.inputs.get("reason_code") == SEAT_FAMILY_MISMATCH]
