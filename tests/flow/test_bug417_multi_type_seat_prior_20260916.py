"""BUG-417 — the subject-seat prior arms for EVERY type the seat declares.



THE LEDGER (lorem-v6.3.8-v9, P20 "Bob Jones advises SpinCo…", identical at
ea89a7a and 7ff130d)::

    extract_relationships_hmodule / endpoint_type_binding / REFUSED
      'advises' proposed 'default:spinco' -> 'default:bob jones' at 0.826, but the
      subject seat wants PERSON/CORPORATE_LEADER and the candidate carries no
      such mass in its universe

``advises.subject_types`` went from ``[PERSON]`` (v8) to ``[PERSON,
CORPORATE_LEADER]`` (v9) and the subject-seat prior — "a prior ASSERTS a type
and cannot choose between two" — cast nothing, so
``ontology.PERSON.PERSON.evidence_weights.seat_prior.value`` read NOT-EXERCISED.

The rule under the parent-is-a-set ruling: one vote per declared type, each at
its own ``ontology.<T>.evidence_weights.seat_prior``; BUG-412's strongest-vote settling
still applies. Model-free; lorem-shaped names; generic type classes.
"""

from __future__ import annotations

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.spine_bindings import _cast_seat_priors
from kgspin_core.flow.state import FlowState
from tests._native_bundle_double import native_bundle

#: ``ontology.<T>.evidence_weights`` — the cells the seat prior reads.
_CELLS = {
    "PERSON": {"seat_prior": {"value": 0.5, "lineage": "test"}},
    "CORPORATE_LEADER": {"seat_prior": 0.4},
    "COMPANY": {"seat_prior": 0.5},
}


def _artifact(cells=_CELLS):
    # Every type under its spaCy parent, as compile_v63 emits it: the ledger key
    # is the fully-qualified path.
    return native_bundle(ontology={t: {"evidence_weights": c} for t, c in cells.items()},
                         tiers={"PERSON": [t for t in ("PERSON", "CORPORATE_LEADER") if t in cells],
                                "ORG": [t for t in ("COMPANY",) if t in cells]})


SEATS = {"subject_types": ["PERSON", "CORPORATE_LEADER"], "object_types": ["COMPANY"]}


def _cast(seats=SEATS, artifact=None):
    artifact = artifact if artifact is not None else _artifact()
    state = FlowState()
    step = CompiledStep(0, CAPABILITIES["extract_relationships_hmodule"], (), {})
    subject = TypedObject(object_id="default:bob jones", markers=MarkerArray(),
                          attributes={"surface": "Bob Jones"})
    obj = TypedObject(object_id="default:spinco", markers=MarkerArray(),
                      attributes={"surface": "SpinCo"})
    markers: list = []
    out = _cast_seat_priors(state, step, artifact, predicate="advises", seats=seats,
                            subject=subject, obj=obj, basis="model_proposal",
                            module="hmodule", sentence_index=0, markers_out=markers)
    events = [e for e in state.signal_ledger()["mechanism_events"]
              if e["mechanism"] == "seat_prior"]
    return out, subject, obj, markers, events


def test_a_two_type_seat_casts_a_prior_for_each_declared_type():
    out, subject, _obj, _markers, events = _cast()
    assert out["subject"] == {"PERSON": 0.5, "CORPORATE_LEADER": 0.4}
    cast = {(m.type_name, m.source_id) for m in subject.markers.live()}
    assert cast == {("PERSON", "seat_prior:advises:subject:PERSON"),
                    ("CORPORATE_LEADER", "seat_prior:advises:subject:CORPORATE_LEADER")}
    keys = {e["inputs"].get("bundle_key") for e in events
            if e["outcome"] == "applied" and e["inputs"].get("seat") == "subject"}
    assert "ontology.PERSON.PERSON.evidence_weights.seat_prior.value" in keys, (
        "P20's entered proof: the PERSON cell is READ on the subject seat")
    assert "ontology.PERSON.CORPORATE_LEADER.evidence_weights.seat_prior.value" in keys


def test_a_one_type_seat_keeps_its_source_id():
    _out, _subject, obj, _markers, _events = _cast()
    assert [m.source_id for m in obj.markers.live()] == ["seat_prior:advises:object"], (
        "every artifact whose seats declare one type is byte-identical")


def test_both_votes_survive_dedupe_and_each_type_is_weighed():
    _out, subject, _obj, _markers, _events = _cast()
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
    weights = {t: {"seat_prior": w if not isinstance(w, dict) else w["value"]}
               for t, w in ((t, c["seat_prior"]) for t, c in _CELLS.items())}
    verdict = observe(subject.markers, policy, Calibrator(weights))
    assert dict(verdict.distribution) == {"PERSON": 0.5, "CORPORATE_LEADER": 0.4}


def test_a_type_without_a_declared_weight_is_refused_by_name_and_the_other_still_votes():
    # CORPORATE_LEADER and COMPANY are declared types (under their spaCy parents)
    # that carry no seat_prior cell — the ledger names the missing cell by its
    # fully-qualified path.
    partial = native_bundle(
        ontology={"PERSON": {"evidence_weights": {"seat_prior": 0.5}},
                  "CORPORATE_LEADER": {}, "COMPANY": {}},
        tiers={"PERSON": ["PERSON", "CORPORATE_LEADER"], "ORG": ["COMPANY"]})

    out, subject, _obj, _markers, events = _cast(artifact=partial)
    assert out["subject"] == {"PERSON": 0.5}
    assert [m.type_name for m in subject.markers.live()] == ["PERSON"]
    refused = [e for e in events if e["outcome"] == "refused"]
    assert any(e["inputs"].get("bundle_key") == "ontology.PERSON.CORPORATE_LEADER.evidence_weights.seat_prior.value"
               for e in refused)
