"""Admission weighs every reading of a relationship on what that reading itself read.

One rule per test: what speaks against a reading, by how much, which floor it meets, and what an edge several readings
formed carries. Hand-written readings on a real run's sentences, and whole runs of both flows. Every name is invented;
no model is loaded but the parser.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Dict, List

import pytest

from kgspin_core.execution import _licensing_clause_window as W
from kgspin_core.flow import _formations as FM
from kgspin_core.flow import _reading_worth as RW
from kgspin_core.flow import _rel_producers as RP
from kgspin_core.flow import spine_bindings as sb
from tests.flow import test_every_formation_records_its_evidence as records
from tests.flow import test_fan_out_reads_seats_as_discovery as seats
from tests.flow import test_prd139_embedded_master_flow as embedded
from tests.flow.test_prd139_embedded_master_flow import run
from tests.flow.test_shadow_verdicts_record_and_decide_nothing import CUES, LEAD, Stage, artifact

PAIR = ("Orvik Corporation", "Harvell Corporation")
FLOORS = {"anchor": 0.7, "cue_claim": 0.3, "model_proposal": 0.5, "construction": 0.6, "agentic_proposal": 0.4}
SOURCES = {"anchor": "anchor", "bind": "anchor", "embedded_master": "anchor", "cue_claim": "cue_claim",
           "model_proposal": "model_proposal", "construction": "construction", "agentic_proposal": "agentic_proposal"}


@pytest.fixture
def stage(monkeypatch):
    return lambda text, art=None: Stage(text, art or artifact(), monkeypatch)


def judged(st: Stage, edge: Dict[str, Any]) -> List[RW.Judged]:
    return RW.Judge(st.state, sb._bundle(st.ctx), {edge["predicate"]}).judge(edge)


def policy_of(st: Stage) -> Any:
    return W.policy_from_bundle(sb._bundle(st.ctx), "acquired")


def summed(mass: float, **weights: float) -> Dict[str, Any]:
    return {"evidence_weights": {k: {"value": weights.get(k, 1.0)} for k in RP.PRODUCERS},
            "confidence_floor": {"mass": mass}}


# ------------------------------------------------------------------ the number


@pytest.mark.parametrize("confidence, weight, terms, value, cut", [
    (0.9, 1.0, {}, 0.9, False),
    (0.9, 0.5, {"distance": 0.1}, 0.35, False),
    (0.3, 1.0, {"contradictor": 0.5}, 0.0, True),
    (0.5, 1.0, {"contradictor": 0.5}, 0.0, True),
    (0.0, 1.0, {}, 0.0, False),                                  # 0 with nothing against it is only a 0
    (0.1234567891, 1.0, {}, 0.1234567891, False),                # and nothing against it is no rounding
])
def test_worth_is_never_below_zero_and_says_what_cut_it(confidence, weight, terms, value, cut):
    assert RP.worth(confidence, weight, terms) == (value, cut)


# ------------------------------------------------------------------ the licence of the trigger word


TWO_CLAUSES = "Orvik Corporation grew; the group acquired Harvell Corporation."


def test_only_a_trigger_reading_loses_worth_with_its_licence(stage):
    st = stage(TWO_CLAUSES)
    anchor, model = judged(st, st.edge(*PAIR, st.formed(*PAIR, word="acquired", producer=RP.PRODUCER_ANCHOR,
                                                        confidence=0.6), st.formed(*PAIR)))
    assert (dict(anchor.why), dict(anchor.against), anchor.worth, anchor.stands) == (
        {RW.LICENSING: W.CROSS_CLAUSE_REASON}, {RW.LICENSING: 1.0}, 0.0, False)
    assert (dict(model.against), model.worth, model.stands) == ({}, 0.9, True)


def test_a_declared_weight_is_what_a_lost_licence_costs(stage):
    st = stage(TWO_CLAUSES, artifact(precision={"licensing_cue": {**CUES, "weight": 0.25}}))
    (anchor,) = judged(st, st.edge(*PAIR, st.formed(*PAIR, word="acquired", producer=RP.PRODUCER_ANCHOR,
                                                    confidence=0.6)))
    assert (dict(anchor.against), anchor.worth) == ({RW.LICENSING: 0.25}, 0.35)


@pytest.mark.parametrize("weight", [-0.1, "much", True, float("nan")])
def test_a_licence_weight_that_is_no_number_of_zero_or_more_is_refused(stage, weight):
    with pytest.raises(Exception, match="weight"):
        policy_of(stage(TWO_CLAUSES, artifact(precision={"licensing_cue": {**CUES, "weight": weight}})))


def test_where_no_parse_reads_the_contrast_an_inverted_trigger_loses_its_licence_and_an_endpoint_nothing_wrote_does_not(stage):
    pair = ("Corvane Corporation", "Harvell Corporation")
    st = stage("Corvane Corporation leased, rather than acquired, Harvell Corporation.")
    a, b = len(LEAD), len(st.text)
    f = st.formed(*pair, word="acquired")
    assert RW.licence(f, st.text[a:b], a, policy_of(st)) == W.INVERTED_CUE_REASON
    assert RW.licence(f, st.text[a:b], a, policy_of(st), contrasts_read=True) is None
    st = stage("Corvane Corporation acquired Harvell Corporation.")
    f = st.formed(*pair, word="acquired")
    f["endpoint_spans"]["subject"] = None
    assert RW.licence(f, st.text[a:], a, policy_of(st)) is None


def test_a_list_member_stands_in_its_headers_clause(stage):
    st = stage("Orvik Corporation acquired: Harvell Corporation; Castrel Corporation.")
    a = len(LEAD)
    f = st.formed("Orvik Corporation", "Castrel Corporation", word="acquired")
    assert RW.licence(f, st.text[a:], a, policy_of(st)) == W.CROSS_CLAUSE_REASON
    f[FM.LIST_CUE_AT] = st.span("acquired")[0]
    assert RW.licence(f, st.text[a:], a, policy_of(st)) is None


def test_the_licence_is_read_in_the_triggers_own_clause_and_as_declared(stage):
    st = stage("Orvik Corporation grew; Corvane Corporation leased and, rather than acquired, Harvell Corporation.")
    policy, a = policy_of(st), len(LEAD)
    own = st.formed("Corvane Corporation", "Harvell Corporation", word="acquired")
    assert RW.licence(own, st.text[a:], a, policy) == W.INVERTED_CUE_REASON
    across = st.formed(*PAIR, word="acquired")
    assert RW.licence(across, st.text[a:], a, policy) == W.CROSS_CLAUSE_REASON
    allowed = dataclasses.replace(policy, refuse_cross_clause=False)
    assert RW.licence(across, st.text[a:], a, allowed) == W.INVERTED_CUE_REASON
    assert RW.licence(own, st.text[a:], a, dataclasses.replace(policy, enabled=False)) is None


def test_one_licensed_trigger_word_is_enough_and_a_word_outside_the_clause_is_none(stage):
    st = stage("Corvane Corporation acquired, rather than acquired, Harvell Corporation; Orvik Corporation acquired "
               "nobody.")
    policy, a = policy_of(st), len(LEAD)
    first, inverted, elsewhere = (st.span("acquired", n) for n in range(3))

    def why(*spans, enabled=policy):
        f = st.formed("Corvane Corporation", "Harvell Corporation", word="acquired")
        f["element"]["spans"] = list(spans)
        return RW.licence(f, st.text[a:], a, enabled)
    assert why(inverted) == W.INVERTED_CUE_REASON and why(first, inverted) is why(inverted, first) is None
    assert why(elsewhere) == W.NO_LICENSING_CUE_REASON
    assert why(elsewhere, enabled=dataclasses.replace(policy, require_cue_in_clause=False)) is None


# ------------------------------------------------------------------ the clause licence


def test_the_clause_licence_reaches_every_reading_but_the_anchors(stage):
    art = artifact()
    art["relationships"]["acquired"]["formation"]["acquirer_clause_licence"] = True
    st = stage("Orvik Corporation acquired Harvell Corporation, and Castrel Corporation cheered.", art)
    wrong = ("Castrel Corporation", "Harvell Corporation")
    for producer in (RP.PRODUCER_MODEL_PROPOSAL, RP.PRODUCER_AGENTIC_PROPOSAL, RP.PRODUCER_CONSTRUCTION):
        bad, anchor = judged(st, st.edge(*wrong, st.formed(*wrong, producer=producer),
                                         st.formed(*wrong, word="acquired", producer=RP.PRODUCER_ANCHOR)))
        assert bad.why[RW.CLAUSE_LICENCE][0] == sb.AGENT_UNLICENSED
        assert (dict(bad.against), bad.worth) == ({RW.CLAUSE_LICENCE: 1.0}, 0.0)
        assert RW.CLAUSE_LICENCE not in anchor.against
    (good,) = judged(st, st.edge(*PAIR, st.formed(*PAIR)))
    assert good.worth == 0.9
    art["relationships"]["acquired"]["formation"]["clause_licence_weight"] = 0.3
    st = stage("Orvik Corporation acquired Harvell Corporation, and Castrel Corporation cheered.", art)
    (bad,) = judged(st, st.edge(*wrong, st.formed(*wrong)))
    assert (dict(bad.against), bad.worth) == ({RW.CLAUSE_LICENCE: 0.3}, 0.6)


# ------------------------------------------------------------------ contradictor and distance


def test_a_contradictor_and_the_sentences_apart_lower_every_reading_they_reach(stage):
    text = "Orvik Corporation acquired Harvell Corporation, though only certain assets moved. It closed in May."
    weights = {"contradictor": {"value": 0.5}, "sentence_distance": {"value": 0.1}}
    st = stage(text, artifact(contradictors=[{"tokens": ["certain assets"]}], seat_choice={"weights": weights}))
    near, far, clean = judged(st, st.edge(*PAIR, st.formed(*PAIR), st.formed(*PAIR, sentences=[1, 2]),
                                          st.formed(*PAIR, sentences=2)))
    assert (dict(near.against), near.worth, near.why[RW.CONTRADICTOR]) == ({"contradictor": 0.5}, 0.4, "certain assets")
    assert (dict(far.against), far.worth) == ({"contradictor": 0.5, "sentence_distance": 0.1}, 0.3)
    assert (dict(clean.against), clean.worth) == ({}, 0.9)
    member = {**st.formed(*PAIR, sentences=[1, 2]), FM.LIST_CUE_AT: st.span("acquired")[0]}
    (member,) = judged(st, st.edge(*PAIR, member))
    assert "sentence_distance" not in member.against             # a list member stands with its header
    st = stage(text, artifact(contradictors=[{"tokens": ["certain assets"]}]))
    (free,) = judged(st, st.edge(*PAIR, st.formed(*PAIR, sentences=[1, 2])))
    assert dict(free.against) == {}                              # nothing weighs them


# ------------------------------------------------------------------ the floors


@pytest.mark.parametrize("producer, source", sorted(SOURCES.items()))
def test_a_reading_meets_the_floor_of_its_own_evidence_source(stage, producer, source):
    st = stage("Orvik Corporation acquired Harvell Corporation.", artifact(confidence_floor=FLOORS))
    for confidence, stands in ((FLOORS[source], True), (FLOORS[source] - 0.01, False)):      # cleared at its number
        (j,) = judged(st, st.edge(*PAIR, st.formed(*PAIR, producer=producer, confidence=confidence), source=source))
        assert (j.floor, j.stands) == (FLOORS[source], stands)


def test_an_edge_stands_on_any_reading_that_reaches_its_own_floor(stage):
    st = stage("Orvik Corporation acquired Harvell Corporation.", artifact(confidence_floor=FLOORS))
    low = st.formed(*PAIR, word="acquired", producer=RP.PRODUCER_ANCHOR, confidence=0.6)
    edge = st.edge(*PAIR, low, st.formed(*PAIR, confidence=0.55), source="anchor", confidence=0.6)
    readings = judged(st, edge)
    assert [j.stands for j in readings] == [False, True]
    RW.stamp(edge, readings)
    assert RP.headline(edge) == 1                                # the one worth more reached no floor
    shown = RP.with_headline(edge, 1)
    assert (shown["confidence"], shown["producer"]) == (0.55, "model_proposal")


def test_a_reading_something_took_to_zero_reaches_no_floor(stage):
    floors = {k: 0.0 for k in FLOORS}
    st = stage(TWO_CLAUSES, artifact(confidence_floor=floors))
    cut, zero = judged(st, st.edge(*PAIR, st.formed(*PAIR, word="acquired", producer=RP.PRODUCER_ANCHOR),
                                   st.formed(*PAIR, confidence=0.0)))
    assert (cut.worth, cut.stands, zero.worth, zero.stands) == (0.0, False, 0.0, True)


def test_a_summed_floor_takes_each_producers_best_reading(stage):
    st = stage(TWO_CLAUSES, artifact(**summed(0.45, model_proposal=0.5)))
    failed = st.formed(*PAIR, word="acquired", producer=RP.PRODUCER_ANCHOR, confidence=0.3)
    readings = judged(st, st.edge(*PAIR, *(st.formed(*PAIR, confidence=c) for c in (0.8, 0.9)), failed))
    assert [j.worth for j in readings] == [0.4, 0.45, 0.0]
    mass, contributors = RP.collapse(readings)
    assert mass == 0.45 and not RP.admitted(mass, 0.45)          # strictly above the one floor
    assert [(c["producer"], c["mass"], c.get("against")) for c in contributors] == [
        ("anchor", 0.0, {RW.LICENSING: 1.0}), ("model_proposal", 0.45, None)]


def test_a_failed_licence_takes_a_producers_whole_weight_on_a_summed_floor(stage):
    st = stage(TWO_CLAUSES, artifact(**summed(0.4, cue_claim=0.5)))
    (j,) = judged(st, st.edge(*PAIR, st.formed(*PAIR, word="acquired", producer=RP.PRODUCER_CUE_CLAIM)))
    assert (dict(j.against), j.worth) == ({RW.LICENSING: 0.5}, 0.0)


# ------------------------------------------------------------------ the headline


def stamped(*rows) -> Dict[str, Any]:
    return {FM.FORMATIONS_KEY: [{"producer": p, "worth": w, "stands": s} for p, w, s in rows]}


@pytest.mark.parametrize("rows, front", [
    ((("anchor", 0.6, True), ("model_proposal", 0.9, True)), 1),
    ((("model_proposal", 0.9, False), ("anchor", 0.6, True)), 1),
    ((("model_proposal", 0.6, True), ("anchor", 0.6, True)), 1),          # a tie: the earlier producer
    ((("anchor", 0.6, True), ("anchor", 0.6, True)), 0),                  # then the earlier reading
    ((("anchor", 0.6, False),), None)])
def test_the_headline_is_the_reading_worth_most_of_those_that_stand(rows, front):
    assert RP.headline(stamped(*rows)) == front


# ------------------------------------------------------------------ one edge per triple


def test_edges_of_one_triple_become_one_with_every_reading(stage):
    st = stage("Orvik Corporation acquired Harvell Corporation.")
    model = st.edge(*PAIR, st.formed(*PAIR), confidence=0.9)
    anchor = st.edge(*PAIR, st.formed(*PAIR, word="acquired", producer=RP.PRODUCER_ANCHOR, confidence=0.6),
                     source="anchor", confidence=0.6)
    other = st.edge("Harvell Corporation", "Orvik Corporation", st.formed("Harvell Corporation", "Orvik Corporation"))
    got = sb._one_edge_per_triple(st.state, st.step, [model, other, anchor])
    assert got == [other, anchor]                                # the edge the text formed says how it was read
    assert anchor["support"] == 2
    assert [f["producer"] for f in anchor[FM.FORMATIONS_KEY]] == ["anchor", "model_proposal"]
    assert set(RP.ensure(anchor)) == {"anchor", "model_proposal"}


# ------------------------------------------------------------------ whole runs


def kinds(state, mechanism: str) -> List[Any]:
    return [(e.outcome, (e.inputs or {}).get("reason_code")) for e in state.signals.events if e.mechanism == mechanism]


@pytest.mark.parametrize("flow_name", ["d", "f"])
def test_a_lost_licence_costs_the_reading_and_the_floor_refuses_the_edge(flow_name):
    text = LEAD + "Corvane Corporation \u2014 after a long search \u2014 acquired Harvell Corporation.\n\n"
    state = run(flow_name, artifact(), text=text)
    assert not [r for r in state.get("admitted_relationship") if r["predicate"] == "acquired"]
    assert ("applied", W.CROSS_CLAUSE_REASON) in kinds(state, "precision_lever")
    art = copy.deepcopy(artifact(precision={"licensing_cue": {**CUES, "weight": 0.0}}))
    state = run(flow_name, art, text=text)
    (edge,) = [r for r in state.get("admitted_relationship") if r["predicate"] == "acquired"]
    front = edge[FM.FORMATIONS_KEY][0]
    assert front["against"] == {RW.LICENSING: 0.0} and front["stands"]


# ------------------------------------------------------------------ a proposal is met, never replaced


class Proposed(dict):
    """A wire on which a relation model already proposed every pair anything asks about."""

    def __missing__(self, triple):
        self[triple] = {"subject": triple[0], "predicate": triple[1], "object": triple[2], "confidence": 0.9,
                        "support": 1, "source": "hmodule", "evidence_source": "model_proposal", FM.FORMATIONS_KEY: []}
        return self[triple]

    def __contains__(self, triple):
        return triple[1] in ("acquired", "is_subsidiary_of", "offers", "competes_with") or super().__contains__(triple)

    def get(self, triple, default=None):
        return self[triple] if triple in self else default


COORDINATED = LEAD + ("Orvik Corporation and Brisk Corporation acquired Castrel Corporation, Darvale Corporation and "
                      "Ferrow Corporation in March.\n\n")
MEMBERS = LEAD + ("Pellwater Corporation competitors include Castrel Corporation, Darvale Corporation and Ferrow "
                  "Corporation.\n\n")
BOUND = LEAD + ("Orvik Corporation's subsidiaries include Castrel Corporation, Darvale Corporation and Ferrow "
                "Corporation.\n\n")


def enumerated() -> Dict[str, Any]:
    art = artifact()
    art["relationships"]["acquired"]["formation"]["enumeration"] = "enabled"
    return art


@pytest.mark.parametrize("flow_name, art, text, reasons, kw", [
    ("d", enumerated, COORDINATED, {"trigger", "coordinated_subject", "enumeration"}, {}),
    ("f", artifact, LEAD + "Orvik Corporation acquired Castrel Corporation.\n\n", {"anchor_binder"}, {}),
    ("d", records._members, MEMBERS, {"co_member_list"}, {}),
    ("f", records._bound, BOUND, {"anchor_bind"}, {}),
    ("f", lambda: seats._compounds("core"), records.COMPOUND, {"compound_formation", "possessive_fixed_point"},
     {"master": seats.MAKER}),
    ("f", lambda: embedded.artifact(cell=1.0), embedded.TEXT, {"embedded_master"}, {})])
def test_a_reading_of_the_text_forms_its_own_edge_beside_a_proposal(monkeypatch, flow_name, art, text, reasons, kw):
    seen: Dict[bool, set] = {}
    for proposed in (False, True):
        with monkeypatch.context() as m:
            if proposed:
                m.setattr(sb, "_wire_by_triple", lambda state: Proposed())
            state = run(flow_name, art(), text=text, **kw)
        seen[proposed] = {(r["subject"], r["predicate"], r["object"], f["formation_reason"]["reason"])
                          for r in state.get("relationship_candidate") for f in r[FM.FORMATIONS_KEY]
                          if f["formation_reason"]["reason"] in reasons and r.get("source") != "hmodule"}
    # a possessive the other way round is a candidate only where the pair is not on the wire already
    assert seen[True] <= seen[False] and {row[3] for row in seen[True]} == {row[3] for row in seen[False]} == reasons


# ------------------------------------------------------------------ the declared weights


@pytest.mark.parametrize("weight, accepted", [(0, True), (0.25, True), (3, True), (-0.1, False), ("half", False),
                                              (True, False), (float("nan"), False)])
def test_a_clause_licence_weight_is_a_number_of_zero_or_more(weight, accepted):
    from kgspin_core.execution._native_formation import clause_licence_weight
    from kgspin_core.flow.native_bundle import NativeBundle
    art = artifact()
    art["relationships"]["acquired"]["formation"]["clause_licence_weight"] = weight

    def read() -> Any:
        return clause_licence_weight(NativeBundle(art), "acquired")
    if accepted:
        assert read() == weight
    else:
        with pytest.raises(Exception, match="clause_licence_weight"):
            read()


# ------------------------------------------------------------------ a list member stands with its header


def listed() -> Dict[str, Any]:
    art = records._bound()
    art["relationships"]["is_subsidiary_of"]["formation"]["enumeration"] = "enabled"
    return art


@pytest.mark.parametrize("flow_name, art, text, reason", [
    ("d", enumerated, COORDINATED, "enumeration"), ("d", records._members, MEMBERS, "co_member_list"),
    ("f", listed, BOUND, "anchor_bind"),
    ("d", artifact, LEAD + "The group sells the following:\n\n• Quill 7 Pro™\n• Vessal Kit™\n• Tessaly Kit™\n\n",
     "list_unit")])
def test_a_list_member_records_where_its_header_stands(flow_name, art, text, reason):
    state = run(flow_name, art(), text=text)
    members = [f for r in state.get("admitted_relationship") for f in r[FM.FORMATIONS_KEY]
               if f["formation_reason"]["reason"] == reason and FM.LIST_CUE_AT in f]
    assert members
    for f in members:
        assert FM.sentences_apart(f) == 0
        assert text[f[FM.LIST_CUE_AT]:].startswith(f["element"]["tokens"][0])
