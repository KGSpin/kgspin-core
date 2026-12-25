"""What judging each formation on its own evidence would decide is recorded, and decides nothing.

Four records: a contrast's reach, a contrast that denies the trigger word, each formation's worth, and each endpoint's
independence. Every test reads the records of a real run, or judges hand-written formations on a real run's sentences;
the graph is what it was without them. Every name is invented; no model is loaded but the parser.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Dict, List

import pytest

from kgspin_core.algebra import ledger
from kgspin_core.execution import _licensing_clause_window as W
from kgspin_core.flow import _formations as FM
from kgspin_core.flow import _rel_producers as RP
from kgspin_core.flow import _shadow_verdicts as SV
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.utils.nlp import get_nlp_full
from tests.fixtures.unread_levers.synthetic import build_artifact
from tests.flow.test_prd139_embedded_master_flow import run

LEAD = "Pellwater Corporation reported results.\n\n"
CUES = {"enabled": "enabled", "cue_window_tokens": 4, "inversion_cues": ["rather than", "instead of", "without"]}
MARKERS = ("rather than", "instead of", "without", "is almost absent")


def artifact(**fields: Any) -> Dict[str, Any]:
    art = build_artifact()
    acquired = art["relationships"]["acquired"]
    acquired["precision"] = {"licensing_cue": copy.deepcopy(CUES)}
    acquired["formation"]["acquirer_clause_licence"] = False
    acquired.update(copy.deepcopy(fields))
    return art


class Stage:
    """One run, and the admission step's own view of it."""

    def __init__(self, text: str, art: Dict[str, Any], monkeypatch) -> None:
        self.text, seen = LEAD + text + "\n\n", {}
        real = SV.shadow

        def spy(state, step, ctx, rels, **kw):
            if not kw:
                seen.update(state=state, step=step, ctx=ctx)
            return real(state, step, ctx, rels, **kw)
        monkeypatch.setattr(SV, "shadow", spy)
        self.state = run("d", art, text=self.text)
        self.__dict__.update(seen)
        monkeypatch.setattr(SV, "shadow", real)

    def span(self, words: str, nth: int = 0) -> List[int]:
        at = -1
        for _ in range(nth + 1):
            at = self.text.index(words, at + 1)
        return [at, at + len(words)]

    def edge(self, subject: str, obj: str, *formations: Dict[str, Any], predicate: str = "acquired",
             source: str = "model_proposal", confidence: float = 0.9) -> Dict[str, Any]:
        return {"subject": f"default:{subject.lower()}", "predicate": predicate, "object": f"default:{obj.lower()}",
                "confidence": confidence, "evidence_source": source, "evidence": self.text[len(LEAD):].strip()[:300],
                FM.FORMATIONS_KEY: list(formations)}

    def formed(self, subject: str, obj: str, *, word: str = "", producer: str = RP.PRODUCER_MODEL_PROPOSAL,
               confidence: float = 0.9, sentences: Any = 1, nth: int = 0) -> Dict[str, Any]:
        return FM.record(producer=producer, element=FM.ANCHOR_TOKEN if word else FM.NO_ELEMENT, reason="hand_written",
                         confidence=confidence, basis=FM.MEASURED, support_span=(0, len(self.text)),
                         sentence_index=sentences, subject=self.span(subject), object=self.span(obj),
                         spans=[self.span(word, nth)] if word else (), tokens=[word] if word else ())

    def judge(self, *rels: Dict[str, Any], **kw: Any) -> Dict[str, List[Dict[str, Any]]]:
        self.state.signals.suppressions.clear()
        before = copy.deepcopy(rels), len(self.state.signals.events)
        SV.shadow(self.state, self.step, self.ctx, list(rels), **kw)
        assert (rels, len(self.state.signals.events)) == before
        return records(self.state)


def records(state) -> Dict[str, List[Dict[str, Any]]]:
    return {r.mechanism: r.items for r in state.signals.suppressions if r.mechanism.startswith("shadow_")}


def admitted(state):
    return {(r["subject"], r["predicate"], r["object"]) for r in state.get("admitted_relationship")}


@pytest.fixture
def stage(monkeypatch):
    return lambda text, art=None: Stage(text, art or artifact(), monkeypatch)


# ------------------------------------------------------------------ what a contrast marker governs


@pytest.fixture(scope="module")
def parser():
    art = artifact()
    from kgspin_core.execution.ner_models import bind_model_set, declaration_of
    from kgspin_core.flow.native_bundle import NativeBundle
    with bind_model_set(declaration_of(NativeBundle(art)).effective(None)):
        yield get_nlp_full()


@pytest.mark.parametrize("text, words", [
    ("Castrel Corporation, rather than Orvik Corporation, is a subsidiary of Darvale Corporation.",
     "Orvik Corporation"),
    ("Rather than Orvik Corporation or Pellam Corporation, Castrel Corporation is a subsidiary of Darvale Corporation.",
     "Orvik Corporation or Pellam Corporation"),
    # a name of four words: the reach is the constituent, not a number of words
    ("Castrel Corporation, rather than Orvik Global Holdings Corporation, is a subsidiary of Darvale Corporation.",
     "Orvik Global Holdings Corporation"),
    # the word the marker introduces, with or without a comma after it
    ("Rather than build its own plant Orvik Corporation acquired Harvell Corporation.", "build its own plant"),
    ("Rather than build its own plant, Orvik Corporation acquired Harvell Corporation.", "build its own plant"),
    # the conjunct: a verb in place of another shares the object that follows both
    ("Corvane Corporation leased, rather than acquired, Harvell Corporation.", "acquired"),
    # and keeps its own object where the main verb has one
    ("Orvik Corporation sold Brisk Corporation, rather than acquired Harvell Corporation.",
     "acquired Harvell Corporation"),
    ("Orvik Corporation, without its subsidiary Castrel Corporation, acquired Harvell Corporation.",
     "its subsidiary Castrel Corporation"),
    ("Orvik Corporation acquired Harvell Corporation instead of Pellam Corporation.", "Pellam Corporation"),
])
def test_a_marker_governs_the_constituent_it_introduces(parser, text, words):
    (g,) = SV.governed(parser(text), text, MARKERS)
    held = " ".join(text[a:b] for a, b in g.spans)
    assert [text[a:b] for a, b in g.spans] == [held]            # words that follow each other are one span
    (a, b), = g.spans
    assert g.holds((a, a + 1)) and g.holds((b - 1, b)) and not g.holds((b, b + 1)) and not g.holds((a - 1, b))
    assert held.replace(" ,", "").strip(" ,") == words


@pytest.mark.parametrize("text, spans", [
    # only a verb shares its complements with the main verb; a noun keeps its own
    ("Orvik Corporation fell, rather than shares of Pellam Corporation, in May.", ["shares of Pellam Corporation"]),
    # and what a verb shares is cut out of the constituent, which goes on after it
    ("Corvane Corporation leased, rather than quickly acquired Harvell Corporation and sold, its plant.",
     ["quickly acquired", "and sold,"])])
def test_what_two_verbs_share_is_outside_the_contrast(parser, text, spans):
    (g,) = SV.governed(parser(text), text, MARKERS)
    assert [text[a:b] for a, b in g.spans] == spans


@pytest.mark.parametrize("text", ["Use of the kit is almost absent.", "Orvik Corporation grew without.",
                                  "Demand is almost absent, and Orvik Corporation acquired Harvell Corporation."])
def test_a_marker_that_introduces_nothing_governs_nothing(parser, text):
    assert SV.governed(parser(text), text, MARKERS) == []
    assert SV.governed(None, text, MARKERS) == []


@pytest.mark.parametrize("markers", [("than", "rather than"), ("rather than", "than")])
def test_every_place_a_marker_stands_is_read_once_in_reading_order(parser, markers):
    text = ("Orvik Corporation, rather than Pellam Corporation, acquired Harvell Corporation, without Castrel "
            "Corporation, rather than Brisk Corporation.")
    got = SV.governed(parser(text), text, ("without", *markers))
    assert [g.marker for g in got] == ["rather than", "without", "rather than"]
    assert [g.at for g in got] == sorted(g.at for g in got)
    assert [text[slice(*g.at)] for g in got] == [g.marker for g in got]


def test_a_letter_that_lowers_to_two_moves_no_offset(stage, parser):
    text = "\u0130\u0130\u0130\u0130 Corporation acquired Harvell Corporation instead of Pellam Corporation."
    (g,) = SV.governed(parser(text), text, MARKERS)
    assert text[slice(*g.at)] == "instead of"
    st = stage("Corvane Corporation acquired Harvell Corporation.")
    policy = W.policy_from_bundle(sb._bundle(st.ctx), "acquired")
    text = "\u0130" * 8 + " leased and, rather than acquired, Harvell"
    span = [text.index("acquired"), text.index("acquired") + 8]
    f = FM.record(producer="anchor", element=FM.ANCHOR_TOKEN, reason="x", confidence=0.3, basis=FM.MEASURED,
                  support_span=(0, len(text)), sentence_index=0, spans=[span])
    assert SV.licence(f, text, 0, policy) == W.INVERTED_CUE_REASON


# ------------------------------------------------------------------ the contrast records


def test_a_formation_across_a_contrast_would_be_refused_and_is_not(stage):
    st = stage("Castrel Corporation, rather than Orvik Corporation, acquired Darvale Corporation.")
    got = st.judge(st.edge("Orvik Corporation", "Darvale Corporation",
                           st.formed("Orvik Corporation", "Darvale Corporation")),
                   st.edge("Castrel Corporation", "Darvale Corporation",
                           st.formed("Castrel Corporation", "Darvale Corporation")))
    (item,) = got["shadow_governance"]
    assert (item["subject"], item["reading"], item["would"], item["marker"]) == (
        "default:orvik corporation", "mixed", "refused", "rather than")
    assert (item["inside"], item["outside"]) == (["Orvik Corporation"], ["Darvale Corporation"])
    assert [st.text[a:b].strip(" ,") for a, b in item["governed"]] == ["Orvik Corporation"]
    would = {w["subject"]: (w["would_admit_on_worth"], w["would_admit"]) for w in got["shadow_worth"]}
    assert would == {"default:orvik corporation": (True, False), "default:castrel corporation": (True, True)}
    assert "shadow_contrast_kill" not in got


def test_a_fact_wholly_inside_a_contrast_would_stand_on_its_pronoun(stage):
    st = stage("Orvik Corporation, without its subsidiary Castrel Corporation, acquired Harvell Corporation.")
    got = st.judge(st.edge("Castrel Corporation", "Orvik Corporation",
                           st.formed("Castrel Corporation", "Orvik Corporation")),
                   st.edge("Orvik Corporation", "Harvell Corporation",
                           st.formed("Orvik Corporation", "Harvell Corporation", word="acquired")),
                   st.edge("Castrel Corporation", "Harvell Corporation",
                           st.formed("Castrel Corporation", "Harvell Corporation")))
    # "its" is Orvik inside the contrast; Orvik written outside it is a party to the main statement all the same
    assert {(i["subject"], i["object"]): i["would"] for i in got["shadow_governance"]} == {
        ("default:castrel corporation", "default:orvik corporation"): "kept",
        ("default:castrel corporation", "default:harvell corporation"): "refused"}


def test_a_contrasted_trigger_word_would_refuse_every_producers_edge(stage):
    st = stage("Corvane Corporation leased, rather than acquired, Harvell Corporation.")
    edge = st.edge("Corvane Corporation", "Harvell Corporation", st.formed("Corvane Corporation", "Harvell Corporation"))
    got = st.judge(edge)
    word, pair = got["shadow_contrast_kill"]
    assert (word["word"], word["marker"], word["element"]) == ("acquired", "rather than", st.span("acquired"))
    assert [st.text[a:b].strip(" ,") for a, b in word["governed"]] == ["acquired"]
    assert (pair["subject"], pair["object"], pair["would"]) == (
        "default:corvane corporation", "default:harvell corporation", "refused")
    (w,) = got["shadow_worth"]
    assert w["contradicted"] and w["would_admit_on_worth"] and not w["would_admit"]
    twin = stage("Corvane Corporation acquired, rather than leased, Harvell Corporation.")
    got = twin.judge(twin.edge("Corvane Corporation", "Harvell Corporation",
                               twin.formed("Corvane Corporation", "Harvell Corporation")))
    assert "shadow_contrast_kill" not in got and got["shadow_worth"][0]["would_admit"]


def test_asking_what_a_contrast_would_refuse_takes_no_event_number(stage):
    st = stage("Corvane Corporation leased, rather than acquired, Harvell Corporation.")
    edge = st.edge("Corvane Corporation", "Harvell Corporation", st.formed("Corvane Corporation", "Harvell Corporation"))
    with st.state.signals.sequencing():
        first = next(ledger._RUN_SEQ.get())
        assert "shadow_contrast_kill" in st.judge(edge)
        assert next(ledger._RUN_SEQ.get()) == first + 1


def test_a_trigger_inside_a_contrast_stands_across_it_from_its_endpoints(stage):
    st = stage("Corvane Corporation leased, rather than acquired, Harvell Corporation.")
    pair = ("Corvane Corporation", "Harvell Corporation")
    (item,) = st.judge(st.edge(*pair, st.formed(*pair, word="acquired"), st.formed(*pair)))["shadow_governance"]
    assert (item["reading"], item["inside"], item["outside"]) == ("mixed", ["acquired"], list(pair))


def test_only_a_pronoun_inside_brings_an_endpoint_outside_in(stage):
    """No pronoun inside: the last name before the contrast stays outside it, and the pair stands across."""
    st = stage("Castrel Corporation, rather than Orvik Corporation, acquired Darvale Corporation.")
    pair = ("Castrel Corporation", "Orvik Corporation")
    (item,) = st.judge(st.edge(*pair, st.formed(*pair)))["shadow_governance"]
    assert (item["would"], item["outside"]) == ("refused", ["Castrel Corporation"])


def test_a_contrast_that_holds_a_pronoun_names_somebody(stage):
    st = stage("Corvane Corporation leased Harvell Corporation rather than acquired it.")
    pair = ("Corvane Corporation", "Harvell Corporation")
    assert "shadow_contrast_kill" not in st.judge(st.edge(*pair, st.formed(*pair, word="acquired")))


def test_an_edge_without_a_number_clears_its_floor_as_today():
    got = SV._today(None, {"evidence_source": "model_proposal", "confidence": None}, {"model_proposal": 0.5})
    assert (got["confidence"], got["floor"], got["clears"]) == (None, 0.5, True)


def test_a_formation_wholly_inside_a_contrast_would_stand(stage):
    st = stage("Orvik Corporation, without its subsidiary Castrel Corporation, acquired Harvell Corporation.")
    pair = ("Castrel Corporation", "Orvik Corporation")
    (w,) = st.judge(st.edge(*pair, st.formed(*pair)))["shadow_worth"]
    assert w["formations"][0]["stands"]


def test_a_relationship_whose_licence_is_off_reads_no_contrast(stage):
    art = artifact(precision={"licensing_cue": {**CUES, "enabled": "disabled"}})
    st = stage("Corvane Corporation leased, rather than acquired, Harvell Corporation.", art)
    pair = ("Corvane Corporation", "Harvell Corporation")
    got = st.judge(st.edge(*pair, st.formed(*pair, word="acquired")))
    assert set(got) == {"shadow_worth", "shadow_independence"}
    assert got["shadow_worth"][0]["formations"][0]["licence"] is None


def test_a_contrast_in_the_second_sentence_of_a_formation_is_read_there(stage):
    st = stage("Corvane Corporation grew. It leased, rather than acquired, Harvell Corporation.")
    pair = ("Corvane Corporation", "Harvell Corporation")
    word, *_ = st.judge(st.edge(*pair, st.formed(*pair, word="acquired", sentences=[1, 2])))["shadow_contrast_kill"]
    assert (word["sentence_index"], word["element"]) == (2, st.span("acquired"))


def test_a_trigger_word_only_a_formation_read_is_contradicted_too(stage):
    st = stage("Corvane Corporation leased, rather than visited, Harvell Corporation.")
    pair = ("Corvane Corporation", "Harvell Corporation")
    word, edge = st.judge(st.edge(*pair, st.formed(*pair, word="visited", producer=RP.PRODUCER_CUE_CLAIM)))[
        "shadow_contrast_kill"]
    assert (word["word"], word["element"], edge["would"]) == ("visited", st.span("visited"), "refused")
    assert "shadow_contrast_kill" not in st.judge(st.edge(*pair, st.formed(*pair)))


def test_two_relationships_of_one_sentence_are_contradicted_apart(stage):
    art = artifact()
    art["relationships"]["competes_with"]["precision"] = {"licensing_cue": copy.deepcopy(CUES)}
    st = stage("Corvane Corporation leased, rather than acquired, Harvell Corporation.", art)
    pair = ("Corvane Corporation", "Harvell Corporation")
    got = st.judge(st.edge(*pair, st.formed(*pair)), st.edge(*pair, st.formed(*pair), predicate="competes_with"))
    assert {w["predicate"]: w["contradicted"] for w in got["shadow_worth"]} == {"acquired": True, "competes_with": False}


def test_an_edge_one_formation_takes_across_and_another_does_not_would_stand(stage):
    st = stage("Orvik Corporation acquired Harvell Corporation instead of Pellam Corporation. Orvik Corporation "
               "acquired Pellam Corporation.")
    pair = ("Orvik Corporation", "Pellam Corporation")
    again = st.formed(*pair, sentences=2)
    again["endpoint_spans"] = {"subject": st.span(pair[0], 1), "object": st.span(pair[1], 1)}
    (item,) = (got := st.judge(st.edge(*pair, st.formed(*pair), again)))["shadow_governance"]
    assert item["sentence_index"] == 1 and item["would"] == "refused"
    (w,) = got["shadow_worth"]
    assert [f["stands"] for f in w["formations"]] == [False, True] and w["would_admit"]


@pytest.mark.parametrize("sentence, stands_for", [
    ("Orvik Corporation, without its subsidiary Castrel Corporation, acquired Harvell Corporation.", "orvik"),
    ("Pellam Corporation said Orvik Corporation, without its subsidiary Castrel Corporation, acquired Harvell "
     "Corporation.", "orvik"),
    ("Without its subsidiary Castrel Corporation, Orvik Corporation acquired Harvell Corporation.", "orvik")])
def test_a_pronoun_inside_stands_for_the_last_name_before_else_the_first_after(stage, sentence, stands_for):
    st = stage(sentence)
    names = [n for n in ("Orvik Corporation", "Pellam Corporation", "Harvell Corporation") if n in sentence]
    got = st.judge(*(st.edge("Castrel Corporation", n, st.formed("Castrel Corporation", n)) for n in names))
    assert {i["object"].split(":")[1].split()[0] for i in got["shadow_governance"] if i["would"] == "kept"} == {stands_for}


def test_a_contrast_that_names_somebody_denies_only_what_it_names(stage):
    st = stage("Orvik Corporation sold Brisk Corporation, rather than acquired Harvell Corporation.")
    pair = ("Orvik Corporation", "Harvell Corporation")
    got = st.judge(st.edge(*pair, st.formed(*pair, word="acquired")))
    assert "shadow_contrast_kill" not in got and not got["shadow_worth"][0]["contradicted"]
    assert got["shadow_governance"][0]["would"] == "refused"


def test_a_contrast_is_read_only_in_a_flow_that_parses(stage):
    st = stage("Castrel Corporation, rather than Orvik Corporation, acquired Darvale Corporation.")
    from types import SimpleNamespace as NS

    class Unparsed:
        def __init__(self, ctx):
            self._ctx, self.flow = ctx, NS(steps=[NS(capability=NS(parses=False, name="admit"))])

        def __getattr__(self, name):
            return getattr(self._ctx, name)
    st.ctx = Unparsed(st.ctx)
    got = st.judge(st.edge("Orvik Corporation", "Darvale Corporation",
                           st.formed("Orvik Corporation", "Darvale Corporation")), refused_today=W.CROSS_CLAUSE_REASON)
    assert set(got) == {"shadow_worth"}


# ------------------------------------------------------------------ worth


@pytest.mark.parametrize("confidence, weight, terms, value, cut", [
    (0.9, 1.0, {}, 0.9, False),
    (0.9, 0.5, {"distance": 0.1}, 0.35, False),
    (0.3, 1.0, {"contradictor": 0.5}, 0.0, True),
    (0.5, 1.0, {"contradictor": 0.5}, 0.0, True),
    (0.0, 1.0, {}, 0.0, False),                                  # 0 with nothing against it is only a 0
])
def test_worth_is_never_below_zero_and_says_what_cut_it(confidence, weight, terms, value, cut):
    assert RP.worth(confidence, weight, terms) == (value, cut)


TWO_CLAUSES = "Orvik Corporation grew; the group acquired Harvell Corporation."


def test_only_a_trigger_formation_loses_worth_with_its_licence(stage):
    st = stage(TWO_CLAUSES)
    got = st.judge(st.edge("Orvik Corporation", "Harvell Corporation",
                           st.formed("Orvik Corporation", "Harvell Corporation", word="acquired",
                                     producer=RP.PRODUCER_ANCHOR, confidence=0.6),
                           st.formed("Orvik Corporation", "Harvell Corporation")))
    anchor, model = got["shadow_worth"][0]["formations"]
    assert (anchor["licence"], anchor["terms"], anchor["worth"]) == (W.CROSS_CLAUSE_REASON, {"licensing": 1.0}, 0.0)
    assert not anchor["clears"]                                  # a formation a term took to 0 adds nothing at any floor
    assert (model["licence"], model["terms"], model["worth"]) == (None, {}, 0.9)


def test_an_inverted_trigger_loses_its_licence_and_an_endpoint_nothing_wrote_does_not(stage):
    st = stage("Corvane Corporation leased, rather than acquired, Harvell Corporation.")
    policy = W.policy_from_bundle(sb._bundle(st.ctx), "acquired")
    a, b = len(LEAD), len(st.text)
    f = st.formed("Corvane Corporation", "Harvell Corporation", word="acquired")
    assert SV.licence(f, st.text[a:b], a, policy) == W.INVERTED_CUE_REASON
    st = stage("Corvane Corporation acquired Harvell Corporation.")
    f = st.formed("Corvane Corporation", "Harvell Corporation", word="acquired")
    f["endpoint_spans"]["subject"] = None
    assert SV.licence(f, st.text[a:], a, policy) is None


def test_a_list_stands_in_its_headers_clause(stage):
    st = stage("Orvik Corporation acquired: Harvell Corporation; Castrel Corporation.")
    policy = W.policy_from_bundle(sb._bundle(st.ctx), "acquired")
    a = len(LEAD)
    f = st.formed("Orvik Corporation", "Castrel Corporation", word="acquired")
    assert SV.licence(f, st.text[a:], a, policy) == W.CROSS_CLAUSE_REASON
    f["formation_reason"]["element"] = FM.LIST_HEADER
    assert SV.licence(f, st.text[a:], a, policy) is None


def test_a_list_with_no_written_subject_stands_in_its_headers_clause(stage):
    st = stage("The group acquired: Harvell Corporation; Castrel Corporation.")
    policy = W.policy_from_bundle(sb._bundle(st.ctx), "acquired")
    f = st.formed("Harvell Corporation", "Castrel Corporation", word="acquired")
    f["endpoint_spans"]["subject"] = None
    a = len(LEAD)
    assert SV.licence(f, st.text[a:], a, policy) is not None
    f["formation_reason"]["element"] = FM.LIST_HEADER
    assert SV.licence(f, st.text[a:], a, policy) is None


def test_the_licence_is_read_in_the_triggers_own_clause_and_as_declared(stage):
    st = stage("Orvik Corporation grew; Corvane Corporation leased and, rather than acquired, Harvell Corporation.")
    policy = W.policy_from_bundle(sb._bundle(st.ctx), "acquired")
    a = len(LEAD)
    own = st.formed("Corvane Corporation", "Harvell Corporation", word="acquired")
    assert SV.licence(own, st.text[a:], a, policy) == W.INVERTED_CUE_REASON
    across = st.formed("Orvik Corporation", "Harvell Corporation", word="acquired")
    assert SV.licence(across, st.text[a:], a, policy) == W.CROSS_CLAUSE_REASON
    allowed = dataclasses.replace(policy, refuse_cross_clause=False)
    assert SV.licence(across, st.text[a:], a, allowed) == W.INVERTED_CUE_REASON
    assert SV.licence(own, st.text[a:], a, dataclasses.replace(policy, enabled=False)) is None


def test_one_licensed_trigger_word_is_enough_and_a_word_outside_the_clause_is_none(stage):
    st = stage("Corvane Corporation acquired, rather than acquired, Harvell Corporation; Orvik Corporation acquired "
               "nobody.")
    policy = W.policy_from_bundle(sb._bundle(st.ctx), "acquired")
    a = len(LEAD)
    pair = ("Corvane Corporation", "Harvell Corporation")
    first, inverted, elsewhere = (st.span("acquired", n) for n in range(3))

    def why(*spans, enabled=policy):
        f = st.formed(*pair, word="acquired")
        f["element"]["spans"] = list(spans)
        return SV.licence(f, st.text[a:], a, enabled)
    assert why(inverted) == W.INVERTED_CUE_REASON and why(first, inverted) is why(inverted, first) is None
    assert why(elsewhere) == W.NO_LICENSING_CUE_REASON
    assert why(elsewhere, enabled=dataclasses.replace(policy, require_cue_in_clause=False)) is None


def test_a_contradictor_and_the_sentences_apart_lower_every_formation_they_reach(stage):
    art = artifact(contradictors=[{"tokens": ["certain assets"]}],
                   seat_choice={"weights": {"contradictor": {"value": 0.5}, "sentence_distance": {"value": 0.1}}})
    st = stage("Orvik Corporation acquired Harvell Corporation, though only certain assets moved. It closed in May.",
               art)
    got = st.judge(st.edge("Orvik Corporation", "Harvell Corporation",
                           st.formed("Orvik Corporation", "Harvell Corporation"),
                           st.formed("Orvik Corporation", "Harvell Corporation", sentences=[1, 2]),
                           st.formed("Orvik Corporation", "Harvell Corporation", sentences=2)))
    near, far, clean = got["shadow_worth"][0]["formations"]
    assert (near["terms"], near["worth"], near["contradictor"]) == ({"contradictor": 0.5}, 0.4, "certain assets")
    assert (far["terms"], far["worth"], far["sentences_apart"]) == ({"contradictor": 0.5, "distance": 0.1}, 0.3, 1)
    assert (clean["terms"], clean["worth"]) == ({}, 0.9)
    unweighted = artifact(contradictors=[{"tokens": ["certain assets"]}])
    st = stage(st.text[len(LEAD):].strip(), unweighted)
    (row,) = st.judge(st.edge("Orvik Corporation", "Harvell Corporation", st.formed(
        "Orvik Corporation", "Harvell Corporation", sentences=[1, 2])))["shadow_worth"][0]["formations"]
    assert (row["terms"], row["contradictor"], row["sentences_apart"]) == ({}, None, 1)      # nothing weighs them


def test_the_clause_licence_reaches_every_formation_but_the_anchors(stage):
    art = artifact()
    art["relationships"]["acquired"]["formation"]["acquirer_clause_licence"] = True
    st = stage("Orvik Corporation acquired Harvell Corporation, and Castrel Corporation cheered.", art)
    wrong = dict(subject="Castrel Corporation", obj="Harvell Corporation")
    got = st.judge(st.edge(*wrong.values(), st.formed(*wrong.values()),
                           st.formed(*wrong.values(), word="acquired", producer=RP.PRODUCER_ANCHOR)),
                   st.edge("Orvik Corporation", "Harvell Corporation",
                           st.formed("Orvik Corporation", "Harvell Corporation")))
    bad, good = got["shadow_worth"]
    model, anchor = bad["formations"]
    assert model["clause_licence"] == sb.MODEL_PROPOSAL_AGENT_UNLICENSED and model["terms"] == {"clause_licence": 1.0}
    assert anchor["clause_licence"] is None
    assert bad["refused_today_by"] == sb.MODEL_PROPOSAL_AGENT_UNLICENSED
    (item,) = st.judge(st.edge(*wrong.values(), st.formed(*wrong.values()), source="anchor"))["shadow_worth"]
    assert item["refused_today_by"] is None                      # today only a model proposal is refused so
    assert good["formations"][0]["terms"] == {} and good["refused_today_by"] is None


def test_another_formation_than_the_headline_would_admit_the_edge(stage):
    art = artifact(confidence_floor={"anchor": 0.7, "model_proposal": 0.5, "cue_claim": 0.3, "construction": 0.7,
                                     "agentic_proposal": 0.5})
    st = stage("Orvik Corporation acquired Harvell Corporation.", art)
    pair = ("Orvik Corporation", "Harvell Corporation")
    anchor = st.formed(*pair, word="acquired", producer=RP.PRODUCER_ANCHOR, confidence=0.6)
    got = st.judge(st.edge(*pair, anchor, st.formed(*pair), source="anchor", confidence=0.6))["shadow_worth"][0]
    assert got["today"] == [{"source": "anchor", "confidence": 0.6, "floor": 0.7, "clears": False}]
    assert got["would_admit"] and got["admitted_by_another_formation"]
    got = st.judge(st.edge(*pair, anchor, source="anchor", confidence=0.6))["shadow_worth"][0]
    assert not got["would_admit"] and not got["admitted_by_another_formation"]
    for value, clears in ((0.7, True), (0.69, False)):           # a floor is cleared at its own number
        at = {**anchor, "confidence": value}
        got = st.judge(st.edge(*pair, at, source="anchor", confidence=value))["shadow_worth"][0]
        assert got["today"][0]["clears"] is got["formations"][0]["clears"] is got["would_admit"] is clears
        assert not got["admitted_by_another_formation"]


@pytest.mark.parametrize("producer, source", [
    ("anchor", "anchor"), ("bind", "anchor"), ("embedded_master", "anchor"), ("cue_claim", "cue_claim"),
    ("model_proposal", "model_proposal"), ("construction", "construction"), ("agentic_proposal", "agentic_proposal")])
def test_a_formation_meets_the_floor_of_its_own_evidence_source(stage, producer, source):
    floors = {"anchor": 0.7, "cue_claim": 0.3, "model_proposal": 0.5, "construction": 0.6, "agentic_proposal": 0.4}
    pair = ("Orvik Corporation", "Harvell Corporation")
    st = stage("Orvik Corporation acquired Harvell Corporation.", artifact(confidence_floor=floors))
    (w,) = st.judge(st.edge(*pair, st.formed(*pair, producer=producer, confidence=0.1), source=source,
                            confidence=0.1))["shadow_worth"]
    assert w["formations"][0]["floor"] == w["today"][0]["floor"] == floors[source]
    assert not w["formations"][0]["clears"] and not w["today"][0]["clears"]
    # and none where a source has no cell, as admission reads it (a bundle that leaves one out is refused at loading)
    assert SV._floor({k: v for k, v in floors.items() if k != source}, producer) is None and SV._floor(None, producer) is None


@pytest.mark.parametrize("producer, own, declared, weighed", [
    ("anchor", 0.7, True, 0.7), ("anchor", 0.7, False, 1.0), ("anchor", None, True, 1.0),
    ("model_proposal", 0.7, False, 0.7), ("model_proposal", None, True, 1.0)])
def test_what_a_formation_is_weighed_at_on_a_summed_floor(producer, own, declared, weighed):
    assert SV._carried({"confidence": 0.6}, {"producer": producer, "confidence": own}, ({}, 0.4, declared)) == weighed
    assert SV._carried({"confidence": 0.6}, {"producer": producer, "confidence": own}, None) == (own or 0.6)


def test_a_failed_licence_takes_a_producers_whole_weight_and_a_contrast_its_mass(stage):
    weights = {k: {"value": 0.5} for k in RP.PRODUCERS}
    art = artifact(evidence_weights=weights, confidence_floor={"mass": 0.4})
    art["relationships"]["acquired"]["formation"]["acquirer_clause_licence"] = True
    st = stage("Castrel Corporation, rather than Orvik Corporation, acquired Darvale Corporation; Harvell Corporation "
               "grew.", art)
    cut = st.formed("Castrel Corporation", "Harvell Corporation", word="acquired", producer=RP.PRODUCER_CUE_CLAIM)
    (w,) = st.judge(st.edge("Castrel Corporation", "Harvell Corporation", cut))["shadow_worth"]
    assert w["formations"][0]["terms"]["licensing"] == 0.5
    across = ("Orvik Corporation", "Darvale Corporation")
    (w,) = st.judge(st.edge(*across, st.formed(*across)))["shadow_worth"]
    assert w["formations"][0]["terms"] == {"clause_licence": 0.5}
    fine = ("Castrel Corporation", "Darvale Corporation")
    mixed, whole = {**st.formed(*across), "confidence": 0.9}, {**st.formed(*fine), "confidence": 0.9}
    (w,) = st.judge(st.edge(*fine, mixed))["shadow_worth"]
    assert (w["mass"], w["standing_mass"], w["would_admit_on_worth"], w["would_admit"]) == (0.45, 0.0, True, False)
    (w,) = st.judge(st.edge(*fine, mixed, whole))["shadow_worth"]
    assert (w["mass"], w["standing_mass"], w["would_admit"]) == (0.45, 0.45, True)


@pytest.mark.parametrize("summed", [True, False])
def test_a_confidence_nobody_stated_is_weighed_as_admission_weighs_it(stage, summed):
    fields = dict(evidence_weights={"anchor": {"value": 0.5}, "model_proposal": {"value": 0.5}, "cue_claim":
                                    {"value": 1.0}, "bind": {"value": 1.0}, "embedded_master": {"value": 1.0},
                                    "construction": {"value": 0.5}, "agentic_proposal": {"value": 0.5}},
                  confidence_floor={"mass": 0.4}) if summed else {}
    st = stage("Orvik Corporation acquired Harvell Corporation.", artifact(**fields))
    pair = ("Orvik Corporation", "Harvell Corporation")
    anchor = {**st.formed(*pair, word="acquired", producer=RP.PRODUCER_ANCHOR), "confidence": None}
    model = {**st.formed(*pair), "confidence": None}
    (w,) = st.judge(st.edge(*pair, anchor, model, confidence=0.6))["shadow_worth"]
    # at full strength on a summed floor, else at the edge's own number
    assert [f["confidence"] for f in w["formations"]] == ([1.0, 1.0] if summed else [0.6, 0.6])


def test_a_summed_floor_takes_each_producers_strongest_worth(stage):
    art = artifact(evidence_weights={"anchor": {"value": 1.0}, "model_proposal": {"value": 0.5},
                                     "cue_claim": {"value": 1.0}, "bind": {"value": 1.0}, "embedded_master":
                                     {"value": 1.0}, "construction": {"value": 1.0}, "agentic_proposal":
                                     {"value": 0.5}}, confidence_floor={"mass": 0.45})
    st = stage(TWO_CLAUSES, art)
    pair = ("Orvik Corporation", "Harvell Corporation")
    model = [st.formed(*pair, confidence=c) for c in (0.8, 0.9)]
    failed = st.formed(*pair, word="acquired", producer=RP.PRODUCER_ANCHOR, confidence=0.3)
    got = st.judge(st.edge(*pair, *model, failed))["shadow_worth"][0]
    assert (got["arm"], got["mass"], got["floor"]) == ("summed", 0.45, 0.45)
    assert [f["worth"] for f in got["formations"]] == [0.4, 0.45, 0.0]
    assert not got["would_admit_on_worth"]                       # strictly above the one floor, as today
    assert st.judge(st.edge(*pair, st.formed(*pair, confidence=0.92)))["shadow_worth"][0]["would_admit_on_worth"]


# ------------------------------------------------------------------ independence


def test_both_seats_are_judged_on_their_own_evidence(stage, monkeypatch):
    st = stage("Orvik Corporation acquired Harvell Corporation.")
    pair = ("Orvik Corporation", "Harvell Corporation")
    names = {f"default:{n.lower()}": ("COMPANY", 1.0) for n in pair}
    monkeypatch.setattr(sb, "_possessive_independent_types", lambda state, ctx, step: dict(names))
    (item,) = st.judge(st.edge(*pair, st.formed(*pair)))["shadow_independence"]
    assert item["would"] == "kept" and all(s["settled"] for s in item["seats"].values())
    assert item["seats"]["subject"]["independent"] == ["COMPANY", 1.0]
    for who, seat in ((pair[0], "subject"), (pair[1], "object")):
        for own in (None, ("COMMERCIAL_OFFERING", 1.0)):
            one = {k: v for k, v in names.items() if k != f"default:{who.lower()}"}
            if own:
                one[f"default:{who.lower()}"] = own
            monkeypatch.setattr(sb, "_possessive_independent_types", lambda state, ctx, step, one=one: one)
            got = st.judge(st.edge(*pair, st.formed(*pair)))
            (item,) = got["shadow_independence"]
            assert item["would"] == "refused" and not item["seats"][seat]["settled"]
            assert got["shadow_worth"][0]["would_admit_on_worth"] and not got["shadow_worth"][0]["would_admit"]


# ------------------------------------------------------------------ where they are written


@pytest.mark.parametrize("flow_name", ["d", "f"])
def test_the_records_are_written_and_move_nothing(flow_name, monkeypatch):
    text = LEAD + "Corvane Corporation acquired Harvell Corporation instead of Pellam Corporation.\n\n"
    told = run(flow_name, artifact(), text=text)
    monkeypatch.setattr(SV, "shadow", lambda *a, **k: None)
    silent = run(flow_name, artifact(), text=text)
    assert {"shadow_worth", "shadow_independence"} <= set(records(told)) and not records(silent)
    assert admitted(told) == admitted(silent) != set()
    assert [e.to_ledger() for e in told.signals.events] == [e.to_ledger() for e in silent.signals.events]


@pytest.mark.parametrize("flow_name, step", [("d", "sieve_relationships"), ("f", "bind_relationships")])
def test_an_edge_the_licence_refuses_is_weighed_where_it_is_refused(flow_name, step):
    state = run(flow_name, artifact(), text=LEAD + "Corvane Corporation leased, rather than acquired, Harvell "
                "Corporation.\n\n")
    (item,) = [i for r in state.signals.suppressions if r.mechanism == "shadow_worth" and r.step == step
               for i in r.items]
    assert item["refused_today_by"] == W.INVERTED_CUE_REASON
    assert item["formations"][0]["terms"] == {"licensing": 1.0} and not item["would_admit"]


def test_the_other_levers_refusals_are_not_weighed(stage):
    st = stage("Orvik Corporation acquired Harvell Corporation.")
    pair = ("Orvik Corporation", "Harvell Corporation")
    assert st.judge(st.edge(*pair, st.formed(*pair)), refused_today="generic_endpoint") == {}
    (item,) = st.judge(st.edge(*pair, st.formed(*pair)), refused_today=W.CROSS_CLAUSE_REASON)["shadow_worth"]
    assert item["refused_today_by"] == W.CROSS_CLAUSE_REASON and item["would_admit"]
