"""B2 (ADR-117 §2, §10): one compiled Matcher over the SurfaceIndex.

Model-free: a tiny stub parser supplies whitespace tokens and the lemmas the tests use, so the ``lemma`` fold can
be shown (BUG-606) without a spaCy model. Every pattern comes from the test's own bundle mapping.
"""
from __future__ import annotations

import random
import re

from kgspin_core.surface.folds import FoldSet
from kgspin_core.surface.index import SurfaceIndex
from kgspin_core.surface.matcher import Matcher, compile_patterns, declared_patterns

LEMMAS = {"competes": "compete", "compete": "compete", "competed": "compete", "acquired": "acquire",
          "acquires": "acquire"}
EXACT = FoldSet.parse("exact")
FOLDED = FoldSet.parse(["lower", "norm", "lemma"])


class _Tok:
    def __init__(self, text, idx):
        self.text, self.idx = text, idx
        self.lemma_ = LEMMAS.get(text.casefold(), text.casefold())


class _StubNLP:
    """Whitespace tokens with ``.idx``/``.text``/``.lemma_``, trailing punctuation as its own token."""

    def __call__(self, text):
        return [_Tok(m.group(0), m.start()) for m in re.finditer(r"[A-Za-z0-9’'\-]+|[^\sA-Za-z0-9]", text)]

    def pipe(self, texts):
        return (self(t) for t in texts)


NLP = _StubNLP()


def _layout(text):
    sents = []
    for m in re.finditer(r"[^\n]+", text):
        sents.append({"text": m.group(0), "start": m.start(), "end": m.end(), "section_shape": "prose",
                      "section_title": ""})
    return {"text": text, "sentences": sents}


BUNDLE = {
    "relationships": {
        "competes_with": {"anchors": [{"tokens": ["competes with"], "source": "literal"}], "negation": []},
        "acquired": {"anchors": [{"tokens": ["acquired", "agreed to acquire"]}]},
    },
    "ontology": {"effective_lists": {"COMPANY": {"keywords": [{"tokens": ["corporation"]}], "stoplist": []}}},
    "protagonist": {"self_reference": [{"tokens": ["we", "the company"]}]},
}


def _matcher(text, foldset, bundle=BUNDLE):
    idx = SurfaceIndex.build(_layout(text), NLP, {}, foldset)
    return Matcher(idx, compile_patterns(bundle, {}, foldset, nlp=NLP))


def _ids(matches):
    return {(m.pattern_id, m.fold_used) for m in matches}


def test_606_an_inflected_cue_misses_at_exact_and_hits_under_lemma():
    text = "We compete with Orvik Corporation."
    assert not [m for m in _matcher(text, EXACT).scan() if m.pattern_id.startswith("relationships.competes_with")]
    hits = [m for m in _matcher(text, FOLDED).scan() if m.pattern_id.startswith("relationships.competes_with")]
    assert len(hits) == 1 and hits[0].fold_used == "lemma"
    assert text[hits[0].start:hits[0].end] == "compete with"


def test_the_most_literal_fold_is_reported():
    text = "Brassvane competes with Orvik. the corporation said so; The Corporation agreed."
    got = _ids(_matcher(text, FOLDED).scan())
    assert ("relationships.competes_with.anchors[0]", "exact") in got
    assert ("ontology.COMPANY.keywords[0]", "exact") in got        # "corporation" written as declared
    lowered = [m for m in _matcher(text, FOLDED).scan() if text[m.start:m.end] == "Corporation"]
    assert lowered and {m.fold_used for m in lowered} == {"lower"}


def test_window_query_equals_filtering_a_full_scan():
    text = ("We compete with Orvik Corporation. Brassvane acquired Quintar. The company competes with Tessaly. "
            "Orvik agreed to acquire Lumen.")
    m = _matcher(text, FOLDED)
    full = m.scan()
    for lo, hi in [(0, 40), (20, 90), (35, len(text)), (0, len(text))]:
        assert m.scan((lo, hi)) == [x for x in full if x.start >= lo and x.end <= hi]


def test_a_pattern_never_crosses_a_hard_boundary():
    text = "Brassvane competes\n\nwith Orvik."
    assert not [x for x in _matcher(text, FOLDED).scan() if x.pattern_id.startswith("relationships.competes_with")]
    joined = "Brassvane competes with Orvik."
    assert [x for x in _matcher(joined, FOLDED).scan() if x.pattern_id.startswith("relationships.competes_with")]


def test_exact_equals_a_naive_literal_token_sequence_search():
    rng = random.Random(20261024)
    words = ["Brassvane", "competes", "with", "Orvik", "acquired", "agreed", "to", "acquire", "we", "the",
             "company", "Company", "corporation", "and", "chips"]
    for _ in range(30):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(5, 40))) + "."
        m = _matcher(text, EXACT)
        toks = [t.text for t in m.index.tokens]
        naive = set()
        for pid, pattern in m.compiled.patterns.items():
            n = len(pattern)
            for i in range(len(toks) - n + 1):
                if tuple(toks[i:i + n]) == pattern:
                    naive.add((i, i + n, pid.split("#")[0]))
        assert {(x.token_span[0], x.token_span[1], x.pattern_id) for x in m.scan()} == naive


def test_pattern_ids_name_their_bundle_source():
    ids = {pid for pid, _t in declared_patterns(BUNDLE)}
    assert ids == {"relationships.competes_with.anchors[0]", "relationships.acquired.anchors[0]",
                   "ontology.COMPANY.keywords[0]", "protagonist.self_reference[0]"}
    compiled = compile_patterns(BUNDLE, {}, FOLDED, nlp=NLP)
    assert set(compiled.tries) == set(FOLDED.kinds)


def test_an_undeclared_block_yields_no_pattern():
    compiled = compile_patterns({"relationships": {"competes_with": {"anchors": []}}}, {}, FOLDED)
    assert len(compiled) == 0 and _matcher("We compete with Orvik.", FOLDED, {}).scan() == []


def test_the_document_is_scanned_once():
    m = _matcher("We compete with Orvik Corporation.", FOLDED)
    calls = []
    original = m._scan_document
    m._scan_document = lambda: calls.append(1) or original()
    m.scan()
    m.scan((0, 10))
    m.scan()
    assert calls == [1]
