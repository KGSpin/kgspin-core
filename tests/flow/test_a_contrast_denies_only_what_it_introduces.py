"""A contrast phrase denies the words it introduces, and nothing else.

What a phrase introduces is read from the parse; a reading whose parts stand on both sides of it is worth 0. Hand-written
readings on a real run's sentences, and whole runs of both flows. Every name is invented; no model is loaded but the
parser.
"""

from __future__ import annotations

import copy

import pytest

from kgspin_core.flow import _contrast as CT
from kgspin_core.flow import _formations as FM
from kgspin_core.flow import _reading_worth as RW
from kgspin_core.flow import _rel_producers as RP
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.utils.nlp import get_nlp_full
from tests.flow.test_prd139_embedded_master_flow import run
from tests.flow.test_shadow_verdicts_record_and_decide_nothing import CUES, LEAD, Stage, artifact

PHRASES = ("rather than", "instead of", "without", "is almost absent")
ORVIK, PELLAM, HARVELL, CASTREL, DARVALE, CORVANE = (
    f"{n} Corporation" for n in ("Orvik", "Pellam", "Harvell", "Castrel", "Darvale", "Corvane"))


@pytest.fixture(scope="module")
def parser():
    from kgspin_core.execution.ner_models import bind_model_set, declaration_of
    from kgspin_core.flow.native_bundle import NativeBundle
    with bind_model_set(declaration_of(NativeBundle(artifact())).effective(None)):
        yield get_nlp_full()


@pytest.fixture
def stage(monkeypatch):
    return lambda text, art=None: Stage(text, art or artifact(), monkeypatch)


def judged(st: Stage, edge, parses: bool = True):
    judge = RW.Judge(st.state, sb._bundle(st.ctx), {edge["predicate"]}, parses=parses)
    return judge, judge.judge(edge)


def worths(st: Stage, edge):
    return [(j.worth, RW.CONTRAST in j.against) for j in judged(st, edge)[1]]


def both(*predicates: str):
    """The artifact with each relationship named declaring the phrases, one it does not have made like `partners_with`."""
    art = artifact()
    for p in predicates:
        rel = art["relationships"].setdefault(p, copy.deepcopy(art["relationships"]["partners_with"]))
        rel["precision"] = {"licensing_cue": copy.deepcopy(CUES)}
        rel["model_label"] = WORDS[p]
        rel["anchors"] = [{"tokens": [WORDS[p]], "source": "literal"}]
    return art


WORDS = {"divested": "divested", "competes_with": "competes with", "is_subsidiary_of": "is a subsidiary of"}


DENIED, STANDS = (0.0, True), (0.9, False)


# ------------------------------------------------------------------ what a phrase introduces


@pytest.mark.parametrize("text, words", [
    (f"{CASTREL}, rather than {ORVIK}, is a subsidiary of {DARVALE}.", [ORVIK]),
    (f"Rather than {ORVIK} or {PELLAM}, {CASTREL} is a subsidiary of {DARVALE}.", [f"{ORVIK} or {PELLAM}"]),
    # a name of four words: the reach is what the phrase introduces, not a number of words
    (f"{CASTREL}, rather than Orvik Global Holdings Corporation, is a subsidiary of {DARVALE}.",
     ["Orvik Global Holdings Corporation"]),
    # the word the phrase hangs on, with or without a comma after it
    (f"Rather than build its own plant {ORVIK} acquired {HARVELL}.", ["build its own plant"]),
    (f"Rather than build its own plant, {ORVIK} acquired {HARVELL}.", ["build its own plant"]),
    # a verb in place of another shares the object that follows both, and keeps its own where the main verb has one
    (f"{CORVANE} leased, rather than acquired, {HARVELL}.", ["acquired"]),
    (f"{ORVIK} divested, instead of acquired, {HARVELL}.", ["acquired"]),
    (f"{ORVIK} sold Brisk Corporation, rather than acquired {HARVELL}.", [f"acquired {HARVELL}"]),
    (f"{ORVIK}, without its subsidiary {CASTREL}, acquired {HARVELL}.", [f"its subsidiary {CASTREL}"]),
    (f"{ORVIK}, without delay, acquired {HARVELL}.", ["delay"]),
    (f"{ORVIK} acquired {HARVELL} instead of {PELLAM}.", [PELLAM]),
    # what two verbs share is cut out of the middle
    (f"{CORVANE} leased, rather than quickly acquired {HARVELL} and sold, its plant.", ["quickly acquired", "and sold"]),
    # where the parse hangs nothing on the phrase: what begins right behind it
    (f"Clinics use {ORVIK}'s Quellor Suite instead of {PELLAM}'s Vessal Kit.", [f"{PELLAM}'s Vessal Kit"]),
    (f"{PELLAM}, which {ORVIK} rather than {CASTREL} acquired, makes valves.", [CASTREL]),
])
def test_a_phrase_introduces_what_the_parse_hangs_on_it(parser, text, words):
    (g,) = CT.introduced(parser(text), text, PHRASES)
    assert [text[a:b].strip(" ,") for a, b in g.spans] == words
    (a, _), (_, b) = g.spans[0], g.spans[-1]
    assert g.holds((a, a + 1)) and g.holds((b - 1, b)) and not g.holds((b, b + 1)) and not g.holds((a - 1, b))


@pytest.mark.parametrize("text", ["Use of the kit is almost absent.", f"{ORVIK} grew without.",
                                  f"Demand is almost absent, and {ORVIK} acquired {HARVELL}."])
def test_a_phrase_that_introduces_nothing_denies_nothing(parser, text):
    assert CT.introduced(parser(text), text, PHRASES) == [] == CT.introduced(None, text, PHRASES)


@pytest.mark.parametrize("phrases", [("than", "rather than"), ("rather than", "than")])
def test_every_place_a_phrase_stands_is_read_once_in_reading_order(parser, phrases):
    text = f"{ORVIK}, rather than {PELLAM}, acquired {HARVELL}, without {CASTREL}, rather than Brisk Corporation."
    got = CT.introduced(parser(text), text, ("without", *phrases))
    assert [text[slice(*g.at)] for g in got] == [g.phrase for g in got] == ["rather than", "without", "rather than"]


def test_a_letter_that_lowers_to_two_moves_no_offset(parser):
    text = f"\u0130\u0130\u0130\u0130 Corporation acquired {HARVELL} instead of {PELLAM}."
    (g,) = CT.introduced(parser(text), text, PHRASES)
    assert text[slice(*g.at)] == "instead of"


# ------------------------------------------------------------------ every producer's reading


PRODUCERS = [(RP.PRODUCER_MODEL_PROPOSAL, ""), (RP.PRODUCER_ANCHOR, "acquired"), (RP.PRODUCER_BIND, "acquired"),
             (RP.PRODUCER_CUE_CLAIM, "acquired"), (RP.PRODUCER_CONSTRUCTION, "")]


@pytest.mark.parametrize("producer, word", PRODUCERS)
@pytest.mark.parametrize("text, denied, stands", [
    (f"{CASTREL}, rather than {ORVIK}, acquired {DARVALE}.", (ORVIK, DARVALE), (CASTREL, DARVALE)),
    (f"{ORVIK} acquired {HARVELL} instead of {PELLAM}.", (ORVIK, PELLAM), (ORVIK, HARVELL)),
    (f"Without {PELLAM}, {ORVIK} acquired {HARVELL}.", (PELLAM, HARVELL), (ORVIK, HARVELL))])
def test_a_company_the_phrase_introduces_is_no_party_whoever_says_so(stage, producer, word, text, denied, stands):
    st = stage(text)
    for pair, worth in ((denied, DENIED), (stands, STANDS)):
        assert worths(st, st.edge(*pair, st.formed(*pair, word=word, producer=producer))) == [worth]


@pytest.mark.parametrize("producer, word", PRODUCERS[:4])
def test_a_word_the_phrase_introduces_is_denied_and_the_other_stands(stage, producer, word):
    st = stage(f"{ORVIK} divested, instead of acquired, {HARVELL}.", both("divested"))
    pair = (ORVIK, HARVELL)
    assert worths(st, st.edge(*pair, st.formed(*pair, word=word, producer=producer))) == [DENIED]
    other = word and "divested"
    assert worths(st, st.edge(*pair, st.formed(*pair, word=other, producer=producer), predicate="divested")) == [STANDS]


def test_only_the_reading_across_the_contrast_is_denied(stage):
    st = stage(f"{ORVIK} acquired {HARVELL} instead of {PELLAM}. {ORVIK} acquired {PELLAM}.")
    pair = (ORVIK, PELLAM)
    again = st.formed(*pair, sentences=2)
    again["endpoint_spans"] = {"subject": st.span(ORVIK, 1), "object": st.span(PELLAM, 1)}
    judge, readings = judged(st, st.edge(*pair, st.formed(*pair), again))
    assert [j.stands for j in readings] == [False, True]
    why = readings[0].why[RW.CONTRAST]
    assert (why["phrase"], why["sentence_index"], why["inside"], why["outside"]) == (
        "instead of", 1, [PELLAM], [ORVIK, "acquired"])
    assert [st.text[a:b].strip(".") for a, b in why["introduces"]] == [PELLAM]


def test_a_fact_wholly_inside_stands(stage):
    st = stage(f"Rather than {ORVIK}'s parent {PELLAM}, {CASTREL} is a subsidiary of {DARVALE}.",
               both("is_subsidiary_of"))
    for pair, worth in (((ORVIK, PELLAM), STANDS), ((PELLAM, DARVALE), DENIED), ((CASTREL, DARVALE), STANDS),
                        ((CASTREL, ORVIK), DENIED)):
        assert worths(st, st.edge(*pair, st.formed(*pair), predicate="is_subsidiary_of")) == [worth]


# ------------------------------------------------------------------ a possessive inside


def test_its_is_the_subject_and_the_relationship_word_says_which_statement_is_read(stage):
    st = stage(f"{ORVIK} acquired {HARVELL} rather than its rival {PELLAM}.", both("competes_with"))
    pair = (ORVIK, PELLAM)
    assert worths(st, st.edge(*pair, st.formed(*pair), predicate="competes_with")) == [STANDS]
    assert worths(st, st.edge(*pair, st.formed(*pair), predicate="acquired")) == [DENIED]
    other = (HARVELL, PELLAM)                                    # the nearer name is not whose rival it is
    assert worths(st, st.edge(*other, st.formed(*other), predicate="competes_with")) == [DENIED]


@pytest.mark.parametrize("text", [
    f"{ORVIK}, without its subsidiary {CASTREL}, acquired {HARVELL}.",
    f"Without its subsidiary {CASTREL}, {ORVIK} acquired {HARVELL}."])
def test_its_is_the_subject_before_the_phrase_or_after_it(stage, text):
    st = stage(text, both("is_subsidiary_of"))
    for parent, worth in ((ORVIK, STANDS), (HARVELL, DENIED)):
        pair = (CASTREL, parent)
        assert worths(st, st.edge(*pair, st.formed(*pair), predicate="is_subsidiary_of")) == [worth]
    assert worths(st, st.edge(CASTREL, HARVELL, st.formed(CASTREL, HARVELL))) == [DENIED]
    assert worths(st, st.edge(ORVIK, CASTREL, st.formed(ORVIK, CASTREL))) == [DENIED]


# ------------------------------------------------------------------ a reading that names no word


def test_a_word_the_contrast_gives_to_somebody_else_says_nothing_of_the_pair_outside(stage):
    st = stage(f"{ORVIK} bought {HARVELL}, rather than acquired {PELLAM}.")
    assert worths(st, st.edge(ORVIK, HARVELL, st.formed(ORVIK, HARVELL))) == [STANDS]
    assert worths(st, st.edge(ORVIK, PELLAM, st.formed(ORVIK, PELLAM))) == [DENIED]


def test_the_word_between_the_names_is_the_one_read(stage):
    st = stage(f"{ORVIK} leased, rather than acquired, {HARVELL}, and later acquired {PELLAM}.")
    assert worths(st, st.edge(ORVIK, HARVELL, st.formed(ORVIK, HARVELL))) == [DENIED]
    assert worths(st, st.edge(ORVIK, PELLAM, st.formed(ORVIK, PELLAM))) == [STANDS]


def test_one_word_on_the_side_of_the_names_is_enough(stage):
    st = stage(f"{CORVANE} acquired, rather than acquired, {HARVELL}.")
    pair = (CORVANE, HARVELL)
    f = st.formed(*pair, word="acquired")
    first, second = (st.span("acquired", n) for n in range(2))
    for spans, worth in (([first], STANDS), ([second], DENIED), ([first, second], STANDS)):
        f["element"]["spans"] = spans
        assert worths(st, st.edge(*pair, f)) == [worth]


# ------------------------------------------------------------------ where the rule does not act


def test_a_phrase_before_the_word_that_introduces_something_else_takes_no_licence(stage):
    st = stage(f"{ORVIK}, without delay, acquired {HARVELL}.")
    edge = st.edge(ORVIK, HARVELL, st.formed(ORVIK, HARVELL, word="acquired"))
    (reading,) = judged(st, edge)[1]
    assert (dict(reading.against), reading.worth) == ({}, 0.9)


def test_a_relationship_that_declares_no_phrase_or_no_licence_reads_no_contrast(stage):
    text, pair = f"{ORVIK} acquired {HARVELL} instead of {PELLAM}.", (ORVIK, PELLAM)
    for cue in ({**CUES, "inversion_cues": ["other than"]}, {**CUES, "enabled": "disabled"}):
        st = stage(text, artifact(precision={"licensing_cue": cue}))
        assert worths(st, st.edge(*pair, st.formed(*pair))) == [STANDS]


def test_a_flow_that_does_not_parse_denies_nothing_and_says_so(stage):
    st = stage(f"{ORVIK} acquired {HARVELL} instead of {PELLAM}.")
    edge = st.edge(ORVIK, PELLAM, st.formed(ORVIK, PELLAM))
    judge, (reading,) = judged(st, edge, parses=False)
    assert (reading.worth, judge.contrasts.unread) == (0.9, {"acquired"})
    judge, _ = judged(st, edge)
    assert judge.contrasts.unread == set()
    st = stage(f"{ORVIK} acquired {HARVELL}.")
    judge, _ = judged(st, st.edge(ORVIK, HARVELL, st.formed(ORVIK, HARVELL)), parses=False)
    assert judge.contrasts.unread == set()                       # no phrase in the text: nothing went unread


# ------------------------------------------------------------------ whole runs


def edges(state):
    return {(r["subject"].split(":")[1].split()[0], r["predicate"], r["object"].split(":")[1].split()[0])
            for r in state.get("admitted_relationship")}


def events(state, code: str):
    return [e for e in state.signals.events if (e.inputs or {}).get("reason_code") == code]


@pytest.mark.parametrize("weight", [None, 0.0])
@pytest.mark.parametrize("flow_name", ["d", "f"])
def test_admission_refuses_what_the_contrast_denies_whatever_a_licence_costs(flow_name, weight):
    cue = CUES if weight is None else {**CUES, "weight": weight}
    text = LEAD + f"{CORVANE} leased, rather than acquired, {HARVELL}.\n\n"
    state = run(flow_name, artifact(precision={"licensing_cue": cue}), text=text)
    assert not edges(state)
    (event,) = events(state, sb.CONTRAST_DENIED)
    assert (event.mechanism, event.inputs["bundle_key"], event.inputs["contrast"]["phrase"]) == (
        "precision_lever", "relationships.acquired.precision.licensing_cue.inversion_cues", "rather than")
    assert events(state, "rel_confidence_floor")


@pytest.mark.parametrize("flow_name", ["d", "f"])
def test_admission_keeps_the_statement_beside_the_contrast(flow_name):
    text = LEAD + f"{ORVIK} acquired {HARVELL} instead of {PELLAM}.\n\n"
    assert edges(run(flow_name, artifact(), text=text)) == {("orvik", "acquired", "harvell")}


def test_admission_with_no_parse_records_the_phrase_it_could_not_read(monkeypatch):
    real = RW.Judge
    monkeypatch.setattr(RW, "Judge", lambda state, bundle, predicates, parses: real(state, bundle, predicates))
    state = run("d", artifact(), text=LEAD + f"{ORVIK} acquired {HARVELL} instead of {PELLAM}.\n\n")
    (event,) = events(state, sb.CONTRAST_UNREAD)
    assert (event.outcome, event.inputs["predicate"]) == ("no_op", "acquired")
    assert not events(state, sb.CONTRAST_DENIED)
