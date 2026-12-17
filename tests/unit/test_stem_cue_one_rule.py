"""A stemmed cue has one rule, read by the engine's cue matcher, the evidence validator and the deterministic
provenance, and the two reporters report the same span: the whole word the cue begins."""
from __future__ import annotations

import pytest

from kgspin_core.evidence import validate as v
from kgspin_core.execution import _cue_claim, _rule_provenance, _word_edges

CASES = [
    ("include", "Its products including Vantor.", "including"),
    ("include", "Its products include Vantor.", "include"),
    ("include", "Its products includes Vantor.", "includes"),
    ("merge", "Brassvane is merging with Vantor.", "merging"),
    ("license", "Brassvane is licensing Vantor's technology.", "licensing"),
    ("acquire", "Brassvane is acquiring Vantor.", "acquiring"),
    ("produce", "Brassvane is producing Vantor.", "producing"),
    ("product", "Brassvane products include Vantor.", "products"),
]


def _validator_span(sentence: str, cue: str):
    verdict = v.validate_evidence({"quote": sentence}, sentence, subject_surface=sentence.split()[0],
                                  object_surface="Vantor", cues=[(cue, True)])
    return verdict.cue_span


@pytest.mark.parametrize("cue,sentence,word", CASES)
def test_engine_validator_and_provenance_agree_on_the_whole_word(cue, sentence, word):
    at = sentence.index(word)
    span = (at, at + len(word))
    assert _cue_claim._find(sentence.lower(), cue, stem=True) == at
    assert _validator_span(sentence, cue) == span
    assert _rule_provenance.find_surfaces(sentence, [(cue, True)]) == [span]


@pytest.mark.parametrize("sentence", ["Brassvane supplies Vantor.", "Brassvane completed the acquisition of Vantor."])
def test_an_inflection_that_changes_another_letter_stays_unmatched(sentence):
    cue = "supply" if "supplies" in sentence else "acquire"
    assert _cue_claim._find(sentence.lower(), cue, stem=True) == -1
    assert _validator_span(sentence, cue) is None
    assert _rule_provenance.find_surfaces(sentence, [(cue, True)]) == []


def test_a_stemmed_cue_never_starts_inside_a_word():
    for hay in ("byproducts", "reincluding"):
        assert _word_edges.search_stem(hay, "product" if "product" in hay else "include") is None


def test_the_elision_arm_needs_a_final_vowel_and_three_letters():
    assert _word_edges.stem_heads("include") == ("include", "includ")
    assert _word_edges.stem_heads("supply") == ("supply",)
    assert _word_edges.stem_heads("go") == ("go",)


def test_an_unstemmed_cue_is_still_a_whole_word():
    assert _cue_claim._find("its products including vantor.", "include", stem=False) == -1
    assert _validator_span("Its products including Vantor.", "include") is not None   # stemmed (as above)
    verdict = v.validate_evidence({"quote": "Its products including Vantor."}, "Its products including Vantor.",
                                  subject_surface="Its", object_surface="Vantor", cues=["include"])
    assert verdict.cue_span is None
    assert _rule_provenance.find_surfaces("Its products including Vantor.", [("include", False)]) == []


def test_all_three_read_the_shared_rule():
    assert _cue_claim.search_stem is _word_edges.search_stem
    assert v.search_stem is _word_edges.search_stem
    assert _rule_provenance.stem_pattern is _word_edges.stem_pattern
