"""T6 — the lorem passages and recorded replies are internally consistent .

The behavioural asserts that RUN the selector and the corrector over these passages end to end through the
experiment runner are tests/flow/test_hybrid_modes_lorem_passages_20261104.py (locked). This file pins the
fixture itself: the engine's segmenter numbers the sentences as recorded, every recorded quote
sits where its positions say, and the expected selection follows from the selector inputs by the
plan's rule as ruled in (option C: signal or >= 2 CANDIDATE mentions, +-1 context, clipped at the
document edges), over the real post_typing cut the fixture records (r1.2).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from kgspin_core.prompting.numbered import SentenceIndex, sentence_positions

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "hybrid_modes" / "passages.json"
DOC = json.loads(FIX.read_text())


def _p(pid):
    return DOC["passages"][pid]


def test_the_text_is_ascii_and_the_sentences_are_the_engines():
    for pid, p in DOC["passages"].items():
        assert p["text"].isascii(), pid
        idx = SentenceIndex(p["text"])
        assert [[s.index, s.start, s.end] for s in idx.sentences] == p["sentences"], pid


def test_every_recorded_quote_sits_at_its_positions():
    def check(pid, ev, present=True):
        p = _p(pid)
        i, s, e = p["sentences"][ev["sentence_index"]]
        span = sentence_positions(p["text"][s:e], s, ev["char_start"], ev["char_end"])
        assert span is not None
        assert (p["text"][span[0]:span[1]] == ev["quote"]) is present, (pid, ev)
        return list(span)
    sel = _p("HM-SEL-1")
    rels = sel["recorded_m3_reply"]["relationships"]
    assert check("HM-SEL-1", rels[0]["evidence"]) == sel["expected_m3_verdicts"][0]["layout_span"]
    assert check("HM-SEL-1", rels[1]["evidence"]) and rels[1]["evidence"]["sentence_index"] in sel["expected"]["dropped_sentences"]
    adds = _p("HM-COR-1")["recorded_m4_reply"]["add"]
    assert check("HM-COR-1", adds[0]["evidence"]) == _p("HM-COR-1")["expected_m4"]["add_verdicts"][0]["layout_span"]
    assert "evidence" not in adds[1]
    assert adds[2]["evidence"]["quote"] not in _p("HM-COR-1")["text"]


def test_the_expected_selection_follows_from_the_inputs_by_the_rule():
    sel = _p("HM-SEL-1")
    sents = sel["sentences"]
    inputs = sel["selector_inputs"]
    mentions = {}
    for c in inputs["candidates"]:
        for start, end in c["all_spans"]:
            assert sel["text"][start:end] == c["surface"]
            k = next(i for i, s, e in sents if s <= start < e)
            mentions[k] = mentions.get(k, 0) + 1
    seeds = set(inputs["rel_signal_sentences"]) | {k for k, n in mentions.items() if n >= 2}
    kept = sorted({j for k in seeds for j in (k - 1, k, k + 1) if 0 <= j < len(sents)})
    assert kept == sel["expected"]["kept_sentences"]
    assert sorted(set(range(len(sents))) - set(kept)) == sel["expected"]["dropped_sentences"]


def test_the_passages_carry_no_digit():
    # invented names and lorem filler only; a digit would read as a date or an amount
    for pid, p in DOC["passages"].items():
        assert not re.search(r"\d", p["text"]), pid
