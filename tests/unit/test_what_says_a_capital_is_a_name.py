"""What says that a capitalised word is a name: the four signals of the null prior and the two votes of a capital, each
at the weight the bundle writes. Every name is invented; no model is loaded."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
from kgspin_core.execution import _null_prior as NP
from kgspin_core.execution._positional_case import SentenceIndex, opening_words
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.executor import ExecutionError

ONES = dict.fromkeys(NP.SIGNALS, 1.0)
RECORD = {"arm": "on", "weight_source": "declared", "weight": {"value": 0.5}, "signal_weights": ONES, "midpoint": 0.5}


def _decide(signals, **changes):
    prior = NP.parse_record({**RECORD, **changes}, "p")
    return NP.decide(dict(zip(NP.SIGNALS, signals)), prior, prior.weight, 0.8)


@pytest.mark.parametrize("signals, wins", [
    ((1, 0, 0, 0), True), ((0, 1, 0, 0), True), ((0, 0, 1, 0), True), ((0, 0, 0, 1), True), ((0, 0, 0, 0), False),
    ((-1, 1, 0, 0), False), ((-1, 1, 1, 0), True), ((-1, 0, 0, 0), False)])
def test_the_starting_weights_count_every_signal_once(signals, wins):
    assert _decide(signals) == (wins, float(sum(signals)), 0.4)


@pytest.mark.parametrize("name", NP.SIGNALS)
def test_a_signal_counts_what_the_bundle_says(name):
    alone = tuple(int(s == name) for s in NP.SIGNALS)
    assert _decide(alone)[0] and not _decide(alone, signal_weights={**ONES, name: 0.0})[0]


def test_an_even_case_is_decided_at_the_written_midpoint():
    assert not _decide((0, 0, 0, 0))[0]
    assert _decide((0, 0, 0, 0), midpoint=0.6)[0]
    assert not _decide((0, 0, 0, 0), weight={"value": 0.3}, midpoint=0.2)[0]


def test_weights_that_cancel_are_even():
    tenths = dict(zip(NP.SIGNALS, (0.3, 0.1, 0.2, 0.0)))
    assert _decide((-1, 1, 1, 0), signal_weights=tenths) == (False, 0.0, 0.4)


@pytest.mark.parametrize("changes, said", [
    ({"signal_weights": None}, "signal_weights"), ({"midpoint": None}, "midpoint"), ({"midpoint": 1.5}, "midpoint"),
    ({"signal_weights": {**ONES, "name_case": -1}}, "signal_weights.name_case"),
    ({"signal_weights": {**ONES, "ghost": 1.0}}, "signal_weights"),
    ({"signal_weights": {k: 1.0 for k in NP.SIGNALS[1:]}}, "signal_weights")])
def test_an_armed_record_that_leaves_a_number_out_is_refused(changes, said):
    with pytest.raises(NP.NullPriorError, match=said):
        NP.parse_record({**RECORD, **changes}, "p")


# -- the two votes of a capital --------------------------------------------------------------------------------------

FW = frozenset({"the", "of", "and"})
LEXICON = SimpleNamespace(classify=lambda w: SimpleNamespace(common=w.lower() in {"orchard"}), pin=lambda: "x")


def _doc(text):
    sentences, at = [], 0
    for part in text.split(". "):
        sentences.append({"start": at, "end": at + len(part) + 1})
        at += len(part) + 2
    return text, SentenceIndex(sentences), FW


def _span(text, name):
    return (text.find(name), text.find(name) + len(name))


@pytest.mark.parametrize("text, name, words", [
    ("Quorrel declined to comment.", "Quorrel", ("Quorrel",)),
    ("Quorrel's owners declined to comment.", "Quorrel's", ("Quorrel",)),
    ("Investors blamed Quorrel for it.", "Quorrel", ()),
    ("quorrel declined to comment.", "quorrel", ()),
    ("Quorrel Wins Prize", "Quorrel", ()),                      # a Title-Case line
    ("It rained. Quorrel declined.", "Quorrel", ("Quorrel",))])
def test_the_word_a_name_opens_its_sentence_with(text, name, words):
    _, index, fw = _doc(text)
    assert opening_words(text, index, [_span(text, name)], function_words=fw) == words


def _votes(text, name, weights, lexicon=LEXICON, monkeypatch=None):
    said = []
    monkeypatch.setattr(sb, "_mark", lambda *_a, **k: said.append(k["family"]))
    monkeypatch.setattr(sb, "_embedded_master_lexicon", lambda _ctx: lexicon)
    obj = SimpleNamespace(object_id="o", markers=MarkerArray(), attributes={"surface": name, "span": _span(text, name)})
    obj.markers.append(EvidenceMarker(source_id="spacy", family="spacy", type_name="COMPANY", raw_score=0.5))
    bundle = SimpleNamespace(ontology={"COMPANY": SimpleNamespace(evidence_weights=weights)})
    out = sb._capitalisation_votes(None, SimpleNamespace(label="s"), None, bundle, _doc(text), objects=[obj])
    return [(m.family, m.type_name) for m in out], said


OFF = {"value": 0.0, "lineage": "bootstrap"}
HALF = {"value": 0.5, "lineage": "bootstrap"}


@pytest.mark.parametrize("text, name, want", [
    ("Investors blamed Quorrel for it.", "Quorrel", "capitalization"),
    ("Investors blamed Orchard for it.", "Orchard", "capitalization"),
    ("Quorrel declined to comment.", "Quorrel", "sentence_opening"),
    ("Orchard declined to comment.", "Orchard", None),
    ("The Quorrel Group declined to comment.", "The Quorrel Group", None)])
def test_each_capital_votes_where_it_says_something(monkeypatch, text, name, want):
    got, _ = _votes(text, name, {"capitalization": HALF, "sentence_opening": HALF}, monkeypatch=monkeypatch)
    assert got == ([(want, "COMPANY")] if want else [])


def test_a_weight_of_zero_casts_nothing_and_says_nothing(monkeypatch):
    for text in ("Investors blamed Quorrel for it.", "Quorrel declined to comment."):
        assert _votes(text, "Quorrel", {"capitalization": OFF, "sentence_opening": OFF}, lexicon=None,
                      monkeypatch=monkeypatch) == ([], [])


def test_a_weight_that_needs_the_lexicon_is_refused_without_one(monkeypatch):
    with pytest.raises(ExecutionError, match="sentence_opening"):
        _votes("Quorrel declined.", "Quorrel", {"capitalization": OFF, "sentence_opening": HALF}, lexicon=None,
               monkeypatch=monkeypatch)
