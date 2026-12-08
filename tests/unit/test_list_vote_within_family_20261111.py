"""(ruling a2): the list vote follows the collapse's within-family rule.

`algebra.observation.observe` weighs a candidate against the types OUTSIDE its `children_by_parent` family only
(`dominance_test/within_family_siblings_excluded`), unless a master-data identity vote sits in that family. The list
expected-type vote (`execution._list_unit.list_expected_type`) took its runner-up from every type, so blueprint
E1107/E1108 (officers carrying CORPORATE_LEADER and its parent PERSON) cast nothing under `list_vote.min_margin` 0.4.
Now its runner-up is the best type outside the dominant's family; a dominant with no outside type is uncontested;
siblings contest again when a member carries a master-data identity vote in the family. `min_margin` is untouched.
"""
from __future__ import annotations

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.execution._list_unit import (
    SIBLING_BELOW_MIN_MARGIN, TYPE_SOURCE_EXPECTED_VALUE, list_expected_type,
)
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.spine_bindings import _index_list_units, _ListVote
from kgspin_core.flow.state import FlowState

from tests.unit.test_list_segment_binding_20261111 import _bundle, _candidate, _sentences

#: lorem v29 `ontology.children_by_parent`: PERSON: [CORPORATE_LEADER, PERSON], ORG: [COMPANY]
PARENT_OF = {"CORPORATE_LEADER": "PERSON", "PERSON": "PERSON", "COMPANY": "ORG"}
#: the mean own shares the probe measured (core 2c5a7c4f5 + re-pin)
E1107_EV = {"COMPANY": 0.056452, "CORPORATE_LEADER": 0.491263, "PERSON": 0.452285}
E1108_EV = {"CORPORATE_LEADER": 0.598878, "PERSON": 0.401122}


def _vote(ev, **kw):
    return list_expected_type([dict(ev)] * 4, minimum_members=3, min_margin=0.4, **kw)


# ── the arithmetic ────────────────────────────────────────────────────────────────────────────────────────────

def test_control_without_the_family_map_the_parent_contests_as_before():
    v = _vote(E1107_EV)
    assert v.why == SIBLING_BELOW_MIN_MARGIN and round(v.margin, 6) == 0.038978
    assert v.siblings_excluded == () and not v.uncontested


def test_e1107_shape_the_runner_up_is_the_best_type_outside_the_family():
    v = _vote(E1107_EV, parent_of=PARENT_OF)
    assert v.why == TYPE_SOURCE_EXPECTED_VALUE and v.dominant == "CORPORATE_LEADER"
    assert v.siblings_excluded == ("PERSON",) and not v.uncontested
    assert round(v.margin, 6) == round(0.491263 - 0.056452, 6), "COMPANY is the runner-up"
    assert v.share == E1107_EV["CORPORATE_LEADER"], "the cast share is unchanged"


def test_e1108_shape_a_dominant_with_no_outside_type_is_uncontested():
    v = _vote(E1108_EV, parent_of=PARENT_OF)
    assert v.why == TYPE_SOURCE_EXPECTED_VALUE and v.uncontested and v.siblings_excluded == ("PERSON",)


def test_uncontested_still_needs_minimum_members():
    v = list_expected_type([dict(E1108_EV)] * 2, minimum_members=3, min_margin=0.4, parent_of=PARENT_OF)
    assert v.why != TYPE_SOURCE_EXPECTED_VALUE


def test_master_data_in_the_family_siblings_contest_again():
    v = _vote(E1107_EV, parent_of=PARENT_OF, families_contested={"PERSON"})
    assert v.why == SIBLING_BELOW_MIN_MARGIN and v.siblings_excluded == ()
    assert round(v.margin, 6) == 0.038978


def test_a_type_outside_the_family_still_contests():
    ev = {"CORPORATE_LEADER": 0.5, "PERSON": 0.2, "COMPANY": 0.3}
    v = _vote(ev, parent_of=PARENT_OF)
    assert v.why == SIBLING_BELOW_MIN_MARGIN and round(v.margin, 6) == 0.2


# ── the wiring: `_ListVote` + `_index_list_units` in the discover step ────────────────────────────────────────

TEXT = "The officers named are Orrin Velt, Jessa Marrow, Tobin Calloway, and Idra Fenwick."
NAMES = ("Orrin Velt", "Jessa Marrow", "Tobin Calloway", "Idra Fenwick")
CAL = {"CORPORATE_LEADER": {"spacy": 0.7, "sibling": 0.5}, "PERSON": {"gliner": 0.6, "master_data": 1.0}}


def _members():
    objs = [_candidate(n, TEXT.index(n)) for n in NAMES]          # spacy CORPORATE_LEADER
    for o in objs:
        o.markers.append(EvidenceMarker(source_id="gliner", family="gliner", type_name="PERSON", raw_score=1.0,
                                        derivation=Derivation("model_ner")))
    return objs


def _run(objs, parent_of):
    st = FlowState()
    sents = _sentences(TEXT)
    st.put("layout_document", [{"text": TEXT, "sentences": sents}])
    in_sentence = {0: sorted((o.attributes["span"][0], o) for o in objs)}
    step = CompiledStep(0, CAPABILITIES["discover_relationship_candidates"], (), {})
    lv = _ListVote(_bundle(), ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5),
                   Calibrator(CAL), parent_of=parent_of)
    votes = _index_list_units(st, step, _bundle(), sentences=sents, in_sentence=in_sentence,
                              canonical={o.object_id: o for o in objs}, layout={"text": TEXT}, bound_units=[],
                              module="discover", list_vote=lv)
    return st, votes


def _events(st, code):
    return [e for e in st.signals.events if e.mechanism == "sibling_vote" and e.inputs.get("reason_code") == code]


def test_wired_the_list_casts_and_ledgers_the_exclusion():
    objs = _members()
    st, votes = _run(objs, PARENT_OF)
    assert votes == 4
    ex = _events(st, "within_family_siblings_excluded")
    assert len(ex) == 1 and ex[0].inputs["siblings"] == ["PERSON"] and ex[0].inputs["family"] == "PERSON"
    assert ex[0].inputs["uncontested"] is True
    assert all(any(m.family == "sibling" and m.type_name == "CORPORATE_LEADER" for m in o.markers.live())
               for o in objs)


def test_wired_control_no_family_map_no_vote():
    st, votes = _run(_members(), {})
    assert votes == 0 and _events(st, SIBLING_BELOW_MIN_MARGIN) and not _events(st, "within_family_siblings_excluded")


def test_wired_a_master_data_identity_vote_in_the_family_restores_the_contest():
    objs = _members()
    objs[3].markers.append(EvidenceMarker(source_id="master", family="master_data", type_name="PERSON",
                                          raw_score=0.05, derivation=Derivation("master_data")))
    st, votes = _run(objs, PARENT_OF)
    assert not _events(st, "within_family_siblings_excluded")
    assert votes == 0 and _events(st, SIBLING_BELOW_MIN_MARGIN)
