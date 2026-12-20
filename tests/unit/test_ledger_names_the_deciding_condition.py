"""Two ledger messages name the condition that actually decided.

* A seat that casts no relationship typing vote: the parse is blamed only when it ran on candidates and wrote the
  role empty; when no candidate on that side carries independent evidence for an admitted type, the message says so.
* An object seated by structural role with no seat prior on it: "no prior weight declared" only when the artifact
  declares none; when a weight is declared, the message says no prior was cast on this candidate.
Text only: the decisions are unchanged. The helpers are tested directly, and each message is produced by the step
that writes it (`discover_relationship_candidates`, `extract_relationships_trigger`) on a one-sentence document.
Model-free: the parse is stubbed to report the role it was asked about, and fictional names are used.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.spine_bindings import _by_role_unprimed_text, _no_typing_vote_text
from kgspin_core.flow.state import FlowState
from tests._native_bundle_double import formation, native_bundle


def test_an_empty_pool_is_not_blamed_on_the_parse():
    text = _no_typing_vote_text("lorem_rel", 0, "object", "dependency_empty", parse_pool_empty=True)
    assert "parse" not in text
    assert "no candidate on the object side carries independent evidence" in text


def test_the_parse_is_named_when_it_ran_on_candidates():
    text = _no_typing_vote_text("lorem_rel", 2, "subject", "dependency_empty", parse_pool_empty=False)
    assert "the parse writes the subject role empty" in text and "sentence 2" in text


def test_no_candidate_reads_as_before():
    text = _no_typing_vote_text("lorem_rel", 0, "object", "no_candidate", parse_pool_empty=False)
    assert "parse" not in text and text.endswith("this seat casts no relationship vote")


def test_a_declared_weight_is_not_reported_as_undeclared():
    text = _by_role_unprimed_text("CORPORATE_LEADER", 0, weight_declared=True)
    assert "no prior weight declared" not in text
    assert "a prior weight is declared, but no seat prior was cast on this candidate" in text


def test_an_undeclared_weight_still_says_so():
    assert "no prior weight declared" in _by_role_unprimed_text("CORPORATE_LEADER", 0, weight_declared=False)


# -- the call sites ---------------------------------------------------------------------------------------------------

TEXT = "Lorem Corporation acquired the ipsum."
POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)


def _candidate(surface, type_name=None):
    at = TEXT.index(surface)
    obj = TypedObject(f"default:{surface.lower()}", MarkerArray(),
                      attributes={"surface": surface, "span": (at, at + len(surface)),
                                  "all_spans": [(at, at + len(surface))]})
    if type_name:
        obj.markers.append(EvidenceMarker(source_id="spacy", family="spacy", type_name=type_name, raw_score=1.0,
                                          derivation=Derivation("model_ner")))
    obj.verdict = observe(obj.markers, POLICY, Calibrator({"COMPANY": {"spacy": 0.7}}), object_id=obj.object_id,
                          type_confidence_floor={"COMPANY": 0.5})
    return obj


def _run(monkeypatch, capability, *, role_status, product_weights):
    import kgspin_core.utils.nlp as nlp

    def _no_parser():
        raise OSError("no parser in this test")
    monkeypatch.setattr(nlp, "get_nlp_full", _no_parser)
    monkeypatch.setattr(sb._DependencyPicker, "pick_among", lambda self, *a, **k: sb._DepSeatPick(role_status))
    bundle = native_bundle(
        ontology={"COMPANY": {"evidence_weights": {"spacy": 0.7}}, "PRODUCT": {"evidence_weights": product_weights}},
        tiers={"ORG": ["COMPANY"], "PRODUCT": ["PRODUCT"]},
        relationships={"acquired": {"subject_types": ["COMPANY"], "object_types": ["PRODUCT"],
                                    "anchors": ["acquired"], "signal_strength": 0.3,
                                    "formation": formation(("acquired",), object_typing_by_role=True)["acquired"]}})
    state = FlowState()
    state.put("layout_document", [{"text": TEXT, "sentences": [{"index": 0, "start": 0, "end": len(TEXT),
                                                                "text": TEXT}]}])
    state.put("entity_candidate", [_candidate("Lorem Corporation", "COMPANY"), _candidate("ipsum")])
    steps = tuple(CompiledStep(i, CAPABILITIES[n], (), {}) for i, n in enumerate([capability, "admit"]))
    getattr(sb, capability)(state, steps[0], SimpleNamespace(services={"bundle": bundle},
                                                             flow=SimpleNamespace(steps=steps)))
    return state.signal_ledger()["mechanism_events"]


def test_the_discovery_step_blames_the_parse_only_where_it_ran_on_candidates(monkeypatch):
    """The parse reports both roles empty. The subject seat had a candidate carrying COMPANY (the parse ran on
    it); the object seat had no candidate carrying PRODUCT (an empty pool decided, not the parse)."""
    events = _run(monkeypatch, "discover_relationship_candidates", role_status="empty", product_weights={})
    found = [e for e in events if e["inputs"].get("reason_code") == sb.NO_CANDIDATE_ON_INDEPENDENT_EVIDENCE]
    # messages only: the event's structured reason code is the site's own
    assert [e.get("reason_code") for e in found] == [sb.NO_CANDIDATE_ON_INDEPENDENT_EVIDENCE] * 2
    texts = {e["inputs"]["seat"]: e["reason"] for e in found}
    assert "the parse writes the subject role empty" in texts["subject"]
    assert "parse" not in texts["object"]
    assert "no candidate on the object side carries independent evidence" in texts["object"]


@pytest.mark.parametrize("weights, declared", [({"seat_prior": 0.5}, True), ({}, False)])
def test_the_trigger_names_a_declared_prior_weight(monkeypatch, weights, declared):
    """'ipsum' takes the object seat by its role with no seat prior on it (the trigger casts none under the
    collapse order); the message says a weight is declared exactly when one is."""
    events = _run(monkeypatch, "extract_relationships_trigger", role_status="no_role", product_weights=weights)
    [event] = [e for e in events if e["inputs"].get("reason_code") == "object_typing_by_role"]
    # messages only: the event's structured reason code is the site's own, unchanged
    assert event.get("reason_code") == "object_typing_by_role"
    text = event["reason"]
    assert ("a prior weight is declared, but no seat prior was cast on this candidate" in text) is declared
    assert ("no prior weight declared" in text) is not declared
