"""A sentence that denies a statement, or only supposes it, speaks against the readings of that statement and of no other.

Read from the parse of one sentence at a time. Hand-written sentences, readings on a real run's sentences, and whole runs
of both flows. Every name is invented; no model is loaded but the parser.
"""

from __future__ import annotations

import copy

import pytest

from kgspin_core.flow import _assertion as AS
from kgspin_core.flow import _reading_worth as RW
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.native_bundle import MalformedArtifact
from kgspin_core.relationship_fields import fillers
from kgspin_core.utils.nlp import get_nlp_full
from tests._ner_models_double import ambient_set
from tests._starting_values import complete_bundle
from tests.flow.test_prd139_embedded_master_flow import run
from tests.flow.test_shadow_verdicts_record_and_decide_nothing import CUES, LEAD, Stage, artifact
from tests.unit.test_relationship_fields_experimental import DATA, GRAMMAR

ORVIK, PELLAM, HARVELL, CASTREL = (f"{n} Corporation" for n in ("Orvik", "Pellam", "Harvell", "Castrel"))
SAID = {"denial_words": ["no", "neither", "failed to", "denied", "abandoned", "at no time"],
        "denial_weight": 1.0, "speculation_words": ["may", "would", "considering", "if"], "speculation_weight": 1.0,
        "marker_links": 1, "statement_links": 1}
POLICY = AS.Policy(tuple(SAID["denial_words"]), 1.0, tuple(SAID["speculation_words"]), 1.0, 1, 1)
D, S = AS.DENIAL, AS.SPECULATION


@pytest.fixture(scope="module")
def parser():
    from kgspin_core.execution.ner_models import bind_model_set
    with bind_model_set(ambient_set()):
        yield get_nlp_full()


def spans(text, *words):
    return [(text.index(w), text.index(w) + len(w)) for w in words]


def said(parser, text, a, b, word=None, policy=POLICY):
    """What ``text`` says against the reading of ``a`` and ``b`` by ``word`` (None: a model's reading, no word)."""
    text = text.replace("O.", ORVIK).replace("P.", PELLAM).replace("H.", HARVELL).replace("C.", CASTREL)
    names = spans(text, *(n.replace("O.", ORVIK).replace("P.", PELLAM).replace("H.", HARVELL).replace("C.", CASTREL)
                          for n in (a, b)))
    marker = AS.against(parser(text), text, names, spans(text, word) if word else [], policy)
    return marker and (marker.kind, marker.word)


@pytest.mark.parametrize("word", ["acquire", None])
@pytest.mark.parametrize("text, expected", [
    ("O. did not acquire H. last year.", (D, "not")), ("O. failed to acquire H.", (D, "failed to")),
    ("O. denied that it would acquire H.", (D, "denied")), ("O. may acquire H.", (S, "may")),
    ("It is not true that O. will acquire H.", (D, "not")), ("O. did not fail to acquire H.", (D, "not")),
    ("O. will acquire H. in March.", None), ("O. will acquire H. in May.", None),
    ("O. will acquire H., and did not lease P.", None), ("O., known for not paying dividends, will acquire H.", None)])
def test_a_marker_speaks_for_the_statement_it_attaches_to(parser, text, expected, word):
    policy = POLICY._replace(denial_words=POLICY.denial_words[:2] + ("denied", "failed to"))
    assert said(parser, text, "O.", "H.", word, policy) == expected


def test_a_denied_denial_states_the_fact(parser):
    policy = POLICY._replace(denial_words=("fail to", "failed to"))
    assert said(parser, "O. did not fail to acquire H.", "O.", "H.", "acquire", policy) is None


@pytest.mark.parametrize("text, a, b, denied", [
    ("O. competes with H. and P., but not C.", "O.", "C.", True), ("O. competes with H. and P., but not C.", "O.", "H.", False),
    ("O. competes with H. and P., but not C.", "O.", "P.", False), ("O., not H., competes with C.", "H.", "C.", True),
    ("O., not H., competes with C.", "O.", "C.", False)])
def test_an_exclusion_takes_out_the_name_it_stands_before(parser, text, a, b, denied):
    assert said(parser, text, a, b, "competes with") == ((D, "not") if denied else None)


def test_a_word_that_opens_a_clause_speaks_for_it_and_for_what_it_is_a_condition_of(parser):
    text = "P. sells C. if O. acquires H."
    assert said(parser, text, "O.", "H.", "acquires") == said(parser, text, "P.", "C.", "sells") == (S, "if")
    text = "P. sells C. and asks if O. acquired H."
    assert said(parser, text, "O.", "H.", "acquired") == (S, "if")
    assert said(parser, text, "P.", "C.", "sells") is None


def test_the_reaches_are_the_bundles(parser):
    plain, above = "O. did not acquire H.", "It is not true that O. acquired H."
    assert said(parser, plain, "O.", "H.", "acquire", POLICY._replace(marker_links=0)) is None
    assert said(parser, above, "O.", "H.", "acquired") == (D, "not")
    assert said(parser, above, "O.", "H.", "acquired", POLICY._replace(statement_links=0)) is None
    assert said(parser, plain, "O.", "H.", "acquire", POLICY._replace(denial_weight=0.0, speculation_weight=0.0)) is None


# ------------------------------------------------------------------ what a denial costs a reading


def written(**over):
    return artifact(precision={"licensing_cue": copy.deepcopy(CUES), "assertion": {**SAID, **over}})


def edges(state):
    return {(r["subject"].split(":")[1].split()[0], r["predicate"], r["object"].split(":")[1].split()[0])
            for r in state.get("admitted_relationship")}


FACT = {("pellam", "acquired", "harvell")}


@pytest.mark.parametrize("flow_name", ["d", "f"])
@pytest.mark.parametrize("text, over, expected", [
    ("has not acquired", {}, set()), ("has not acquired", {"denial_weight": 0.0}, FACT),
    ("may have acquired", {}, set()), ("may have acquired", {"speculation_weight": 0.0}, FACT),
    ("may have acquired", {"speculation_words": []}, FACT), ("has not acquired", {"denial_weight": 0.0, "speculation_weight": 0.0}, FACT),
    ("has acquired", {}, FACT)])
def test_admission_weighs_what_the_sentence_says(flow_name, text, over, expected):
    state = run(flow_name, written(**over), text=LEAD + f"{PELLAM} {text} {HARVELL}.\n\n")
    assert edges(state) == expected
    told = {e.inputs["reason_code"]: e for e in state.signals.events if e.mechanism == "assertion"}
    if expected:
        return
    code = sb.STATEMENT_DENIED if "not" in text else sb.STATEMENT_SUPPOSED
    event = told[code]
    kind = D if "not" in text else S
    assert event.inputs["bundle_key"] == f"relationship_defaults.precision.assertion.{kind}_weight"
    assert event.inputs["marker"]["word"] == ("not" if "not" in text else "may")


@pytest.mark.parametrize("flow_name", ["d", "f"])
def test_a_denial_reaches_neither_the_next_sentence_nor_the_one_before(flow_name):
    text = f"{PELLAM} acquired {HARVELL}. {CASTREL} has not acquired {HARVELL}. {CASTREL} acquired {PELLAM}."
    assert edges(run(flow_name, written(), text=LEAD + text + "\n\n")) == FACT | {("castrel", "acquired", "pellam")}


def test_a_flow_that_does_not_parse_asks_nothing(monkeypatch):
    st = Stage(f"{ORVIK} has not acquired {HARVELL}.", written(), monkeypatch)
    edge = st.edge(ORVIK, HARVELL, st.formed(ORVIK, HARVELL, word="acquired"))
    worth = [RW.Judge(st.state, sb._bundle(st.ctx), {"acquired"}, parses=p).judge(edge)[0].worth for p in (True, False)]
    assert worth == [0.0, 0.9]


# ------------------------------------------------------------------ the settings are written


@pytest.mark.parametrize("key", list(SAID))
def test_a_missing_setting_is_refused_by_name(key):
    art = written()
    from tests._starting_values import with_starting_values
    from kgspin_core.flow.native_bundle import NativeBundle
    whole = with_starting_values(art)
    NativeBundle(whole)
    del whole["relationship_defaults"]["precision"]["assertion"][key]
    with pytest.raises(MalformedArtifact, match=f"relationship_defaults.precision.assertion.{key}"):
        NativeBundle(whole)


@pytest.mark.parametrize("key, value", [
    ("denial_weight", -1.0), ("denial_weight", "refuse"), ("speculation_weight", True), ("marker_links", 1.5),
    ("statement_links", -1)])
def test_an_unreadable_setting_is_refused_by_name(key, value):
    with pytest.raises(MalformedArtifact, match=key):
        complete_bundle(written(**{key: value}))


# ------------------------------------------------------------------ past and future leave the fact and mark it


@pytest.mark.parametrize("text, a, b, expected", [
    ("O. plans to acquire H.", "O.", "H.", ("future", "infinitive")),
    ("O. signed an agreement to acquire H.", "O.", "H.", ("future", "infinitive")),
    ("O. will acquire H.", "O.", "H.", ("future", "future_auxiliary")),
    ("O. began to acquire H.", "O.", "H.", None),
    ("O. used to compete with H.", "O.", "H.", ("past", "past_marker")),
    ("O. was a unit of H. until the merger.", "O.", "H.", ("past", "end_marker")),
    ("O. is a unit of H. until the merger.", "O.", "H.", ("present", "finite_verb")),
    ("O. sells H., while P. discontinued C.", "P.", "C.", ("past", "past_marker")),
    ("O. sells H., while P. discontinued C.", "O.", "H.", ("present", "finite_verb"))])
def test_the_tense_of_a_kept_fact(parser, text, a, b, expected):
    for short, name in (("O.", ORVIK), ("P.", PELLAM), ("H.", HARVELL), ("C.", CASTREL)):
        text, a, b = text.replace(short, name), a.replace(short, name), b.replace(short, name)
    (s, o), toks = spans(text, a, b), fillers.tokens_of(parser(text), 0, text)
    sentence = fillers.StatingSentence(predicate="acquired", text=text, start=0, subject=s, object=o)
    frame = fillers.frame_of(toks, sentence, GRAMMAR, frozenset())
    got = fillers._tense(toks, frame, DATA, GRAMMAR, sentence, (), None)
    assert (got and (got[0], got[2])) == expected


def test_a_name_written_twice_is_placed_by_the_mention_nearest_the_other():
    """A pair with no recorded spans is placed by its written names."""
    assert sb._closest_pair([(0, 5), (40, 45)], [(50, 55)]) == ((40, 45), (50, 55))
    assert sb._closest_pair([(10, 15)], [(0, 5), (20, 25)]) == ((10, 15), (0, 5))
    assert sb._closest_pair([(0, 10)], [(5, 8)]) is None


@pytest.mark.parametrize("text, a, b, expected", [
    ("It is not true that O. never acquired H.", "O.", "H.", None),                       # one statement inside the other
    ("It is not true that O. acquired H.", "O.", "H.", (D, "not")), ("O. never acquired H.", "O.", "H.", (D, "never")),
    ("O. never, not once, acquired H.", "O.", "H.", (D, "never")),                        # one verb, two words
    ("O. did not and never will acquire H.", "O.", "H.", (D, "never")),                     # verbs side by side
    ("O. has not bought and has never acquired H.", "O.", "H.", (D, "never")),
    ("O. did not acquire P., not even H.", "O.", "H.", (D, "not")),                       # a mark on a name adds none
    ("O. did not acquire P., not even H.", "O.", "P.", (D, "not")),
    ("It is not true that O. did not fail to acquire H.", "O.", "H.", (D, "not")),        # three
    ("O. did not fail to complete the acquisition of H.", "O.", "H.", None), ("No one denied that O. acquired H.", "O.", "H.", None)])
def test_a_denial_counts_by_the_verb_it_denies(parser, text, a, b, expected):
    policy = POLICY._replace(denial_words=("no", "denied", "fail to"), marker_links=2)
    word = next(w for w in ("acquisition", "acquired", "acquire") if w in text)
    assert said(parser, text, a, b, word, policy) == expected
