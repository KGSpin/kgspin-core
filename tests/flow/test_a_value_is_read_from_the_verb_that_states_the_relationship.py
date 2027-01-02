"""A relationship's date, amount and tense come from the verb that states it, not from whatever verb joins its two names.

Every name is invented; no model is loaded but the parser.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from kgspin_core.relationship_fields import fillers, stamp
from kgspin_core.surface import parser_facts
from kgspin_core.utils.nlp import get_nlp_full
from tests._ner_models_double import ambient_set
from tests.unit.test_relationship_fields_experimental import DATA

NAMES = {"T.": "Talbrin Corporation", "O.": "Orvel Corporation", "K.": "Kesh Corporation"}
CUES = re.compile(r"(?i)chairman|-owned|completed the acquisition of|acquisition of|\bacquired?\b")


@pytest.fixture(scope="module")
def parser():
    from kgspin_core.execution.ner_models import bind_model_set
    with bind_model_set(ambient_set()):
        yield get_nlp_full()


def read(parser, text, cues=True, frame_only=False):
    """``(governing verb, {field: raw text})`` of T.'s acquisition of O.; ``cues`` False: a relationship that declares
    none. ``frame_only``: whether there is a frame, in place of the values."""
    for short, name in NAMES.items():
        text = text.replace(short, name)
    s, o = ((text.index(NAMES[n]), text.index(NAMES[n]) + len(NAMES[n])) for n in ("T.", "O."))
    sentence = fillers.StatingSentence("acquired", text, 0, s, o,
                                       tuple(m.span() for m in CUES.finditer(text)) if cues else None)
    toks = fillers.tokens_of(parser(text), 0, text)
    grammar = stamp.grammar_of(parser_facts.active(reader="test"))
    frame = fillers.frame_of(toks, sentence, grammar, frozenset())
    if frame_only:
        return frame and frame.verb is not None and toks[frame.verb].text or None, frame is not None
    got = fillers.fill(sentence, toks, declared={"when": True, "amount": True, "tense": True}, data=DATA, grammar=grammar)
    return frame and toks[frame.verb].text, {e.field: e.raw for e in got.entries}


@pytest.mark.parametrize("text, verb, values", [
    ("T. paid $5 million in 2021 to O., which it acquired in 2019.", "acquired", {"when": "2019"}),
    ("T. sued O., which it acquired in 2019, in 2021.", "acquired", {"when": "2019"}),
    ("T. paid $5 million to O., which it acquired in 2019.", "acquired", {"when": "2019"}),
    ("T. paid $5 million in 2021 regarding O., which it acquired in 2019.", "acquired", {"when": "2019"}),
    ("T., which acquired it in 2019, paid O. $5 million in 2021.", "acquired", {"when": "2019"}),
    ("T. paid $5 million in 2021 to O., which it acquired for $9 million in 2019.", "acquired",
     {"when": "2019", "amount": "$9 million"}),
    ("T. paid $5 million in 2021 to O., which it completed the acquisition of in 2019.", "completed", {"when": "2019"})])
def test_a_relative_clause_that_states_the_relationship_gives_its_values(parser, text, verb, values):
    assert read(parser, text) == (verb, values)


@pytest.mark.parametrize("text", [
    "T. sued O. in 2021 after it acquired the company in 2019.",                  # a clause on neither name
    "T. paid $5 million in 2021 to O., which the company acquired in 2019.",      # the clause names T. by no pronoun
    "T. sold valves in 2021 to O., which was acquired by it in 2019.",
    "T. paid $5 million in 2021 to O., acquired in 2019.",
    "T. paid $5 million in 2021 to O., which it took over in 2019."])             # two verbs on both names and no cue
def test_a_verb_that_cannot_be_tied_to_the_relationship_gives_no_value(parser, text):
    assert read(parser, text) == (None, {})


@pytest.mark.parametrize("text, verb, values", [
    ("T. acquired O., which it had supplied since 2010, in 2019 for $5 million.", "acquired",
     {"when": "2019", "amount": "$5 million"}),
    ("T. paid $5 million for O. in 2019.", "paid", {"when": "2019", "amount": "$5 million"}),
    ("T. paid $5 million for O., which makes valves, in 2019.", "paid", {"when": "2019", "amount": "$5 million"}),
    ("T. bought O. in 2019 and acquired K. in 2021.", "bought", {"when": "2019"}),
    ("T. bought O. in 2019 and completed the acquisition of K. in 2021.", "bought", {"when": "2019"}),
    ("O., which T. acquired in 2019, makes valves.", "acquired", {"when": "2019"})])
def test_the_verb_between_the_names_is_read_where_it_states_the_relationship_or_no_other_does(parser, text, verb, values):
    assert read(parser, text) == (verb, values)


@pytest.mark.parametrize("text, verb", [
    ("The award went to Chairman T. of O.", None),                       # the cue is a part of a name; no verb on the path
    ("T.'s majority-owned unit is O.", "is")])                          # a participle inside a noun's phrase is no clause
def test_a_cue_in_the_phrase_of_a_word_on_the_path_belongs_to_the_path(parser, text, verb):
    frame_verb, values = read(parser, text, frame_only=True)
    assert (frame_verb, values) == (verb, True)


def test_a_relationship_that_declares_no_cue_is_read_from_the_path(parser):
    assert read(parser, "T. supplies O., which it will acquire in 2027.", cues=False) == ("supplies", {"tense": "supplies"})
    assert read(parser, "T. supplies O., which it will acquire in 2027.") == ("acquire", {"when": "2027", "tense": "will"})


def test_the_cues_are_the_scan_s_own_hits_in_document_offsets():
    """A cue behind text the layout pass inserted is placed where the document writes it; one inside that text is nowhere."""
    def hit(rel, index, at, span):
        return SimpleNamespace(predicate=rel, sentence_index=index, anchor_start=at, anchor_span=span)

    def rel(*words):
        return SimpleNamespace(anchor_scan={"keywords": list(words)})
    hits = [hit("acquired", 1, 4, "acquired"), hit("acquired", 0, 2, "acquired"), hit("sued", 1, 0, "sued")]
    bundle = SimpleNamespace(relationships={"acquired": rel("acquired"), "divested": rel("divested"), "offers": rel()})
    layout = {"sentences": [{"index": 0, "start": 0}, {"index": 1, "start": 20}], "inserted_blocks": [(0, 15)]}
    assert stamp._cues_written(SimpleNamespace(get={"rel_signal": hits}.get), bundle, layout) == {
        "acquired": ((9, 17),), "divested": ()}
