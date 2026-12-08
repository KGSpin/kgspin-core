"""BUG-420 — admission REFUSES a model-proposal edge whose endpoint settled OUTSIDE its seat's type FAMILY.

Ruled 2026-09-16: symmetric with the possessive fixed point. Measured on lorem-v9
(``advises`` subject seat [PERSON, CORPORATE_LEADER]): "Chief Scientist Vera Holm
advises SpinCo …" emitted five wrong ``advises`` edges, SpinCo (settled COMPANY)
among them in the subject seat, while admission only traced
``endpoint_bound_on_mass no_op … did not settle there``.

ruling (same night, on the measured stop): the FAMILY reading. A verdict in the
same ``ontology.children_by_parent`` family as a declared seat type is NOT outside
the seat (the literal reading refused 9 gold ``holds_position_at`` facts: persons
settled PERSON in a CORPORATE_LEADER-only seat).

MODEL-FREE: the gate is judged on recorded verdicts; lorem names only.
"""

from __future__ import annotations

from types import SimpleNamespace

from kgspin_core.flow.spine_bindings import (
    ENDPOINT_OUTSIDE_SEAT_FAMILY, _model_proposal_seat_gate,
)
from tests._native_bundle_double import native_bundle

#: ``ontology.<SPACY_TYPE>`` — the parent tier, i.e. ``children_by_parent``.
_TIERS = {"ORG": ["COMPANY"], "PERSON": ["CORPORATE_LEADER", "PERSON"],
          "PRODUCT": ["COMMERCIAL_OFFERING"]}

_RELATIONSHIPS = {
    "advises": {"subject_types": ["PERSON", "CORPORATE_LEADER"],
                "object_types": ["COMPANY"]},
    "holds_position_at": {"subject_types": ["CORPORATE_LEADER"],
                          "object_types": ["COMPANY"]}}

_BUNDLE = native_bundle(tiers=_TIERS, relationships=_RELATIONSHIPS)


class _State:
    verbose = False

    def __init__(self, candidates):
        self._c = candidates
        self.events = []

    def get(self, name):
        return self._c

    def emit(self, ev):
        self.events.append(ev)


def _cand(object_id, state, type_name=""):
    verdict = SimpleNamespace(typed=state == "typed", type_name=type_name, state=state)
    return SimpleNamespace(object_id=object_id, attributes={"surface": object_id},
                           verdict=verdict)


_STEP = SimpleNamespace(capability=SimpleNamespace(name="admit"))


def _edge(s, o, source="model_proposal"):
    return {"subject": s, "predicate": "advises", "object": o, "evidence_source": source}


def _run(rels, *cands):
    state = _State(list(cands))
    kept = _model_proposal_seat_gate(state, _STEP, _BUNDLE, rels)
    return state, {(r["subject"], r["object"]) for r in kept}


_PEOPLE = (_cand("d:vera holm", "typed", "PERSON"), _cand("d:spinco", "typed", "COMPANY"),
           _cand("d:chief scientist", "typed", "CORPORATE_LEADER"),
           _cand("d:holm", "AMBIGUOUS"))


def test_the_five_measured_edges_keep_only_the_ones_inside_their_seats():
    rels = [_edge("d:vera holm", "d:spinco"),            # correct
            _edge("d:spinco", "d:vera holm"),            # subject COMPANY, object PERSON
            _edge("d:holm", "d:chief scientist"),        # object CORPORATE_LEADER
            _edge("d:vera holm", "d:holm"),              # object AMBIGUOUS: not judged
            _edge("d:spinco", "d:chief scientist")]      # both outside
    state, kept = _run(rels, *_PEOPLE)
    assert kept == {("d:vera holm", "d:spinco"), ("d:vera holm", "d:holm")}
    refused = [e for e in state.events if e.outcome == "refused"]
    assert len(refused) == 3
    assert all(dict(e.inputs)["reason_code"] == ENDPOINT_OUTSIDE_SEAT_FAMILY for e in refused)


def test_a_refused_edge_is_stamped_final():
    """BUG-409's stamp: no later pass (the hub restore) may resurrect it."""
    from kgspin_core.flow.spine_bindings import REL_ADMISSION_REFUSED

    rel = _edge("d:spinco", "d:vera holm")
    _run([rel], *_PEOPLE)
    assert rel[REL_ADMISSION_REFUSED] == ENDPOINT_OUTSIDE_SEAT_FAMILY


def test_control_other_producers_are_not_judged_here():
    rels = [_edge("d:spinco", "d:vera holm", source="anchor"),
            _edge("d:spinco", "d:vera holm", source="cue_claim")]
    state, kept = _run(rels, *_PEOPLE)
    assert len(kept) == 1 and not state.events, (
        "no model-proposal edge on the wire: the gate is not even announced")


def test_control_a_multi_type_seat_accepts_either_declared_type():
    rels = [_edge("d:chief scientist", "d:spinco")]
    state, kept = _run(rels, *_PEOPLE)
    assert kept == {("d:chief scientist", "d:spinco")}
    assert [e.outcome for e in state.events] == ["no_op"]


def test_a_sibling_in_the_seat_family_is_kept_and_says_so():
    """The ruling's kept side: a person settled PERSON in a CORPORATE_LEADER-only
    subject seat (the nine measured gold facts)."""
    from kgspin_core.flow.spine_bindings import SEAT_FAMILY_SIBLING

    rel = dict(_edge("d:vera holm", "d:spinco"), predicate="holds_position_at")
    state, kept = _run([rel], *_PEOPLE)
    assert kept == {("d:vera holm", "d:spinco")}
    traced = [e for e in state.events if dict(e.inputs).get("reason_code") == SEAT_FAMILY_SIBLING]
    assert len(traced) == 1 and traced[0].outcome == "applied"
    assert dict(traced[0].inputs)["seats_settled_in_family"]["subject"]["families"] == ["PERSON"]


def test_cross_family_is_refused_even_where_a_sibling_seat_exists():
    """The ruling's refused side: a COMPANY in the same CORPORATE_LEADER seat."""
    rel = dict(_edge("d:spinco", "d:spinco"), predicate="holds_position_at")
    state, kept = _run([rel], *_PEOPLE)
    assert kept == set()
    assert [e.outcome for e in state.events].count("refused") == 1


def test_control_a_bundle_declaring_no_families_is_judged_by_types_alone():
    from kgspin_core.flow.spine_bindings import _model_proposal_seat_gate as gate

    bare = native_bundle(relationships=_RELATIONSHIPS)
    assert bare.ontology.children_by_parent == {}
    rel = dict(_edge("d:vera holm", "d:spinco"), predicate="holds_position_at")
    state = _State(list(_PEOPLE))
    assert gate(state, _STEP, bare, [rel]) == []
