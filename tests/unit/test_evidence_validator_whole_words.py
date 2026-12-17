"""The evidence validator finds an endpoint surface or a cue only as a whole word, by the shared rule.

Before, an endpoint surface was found with a plain substring search, so "Intel" was verified inside "Intelligent".
The validator and the evidence surface offsets both call ``_word_edges.search_whole``; the last two tests fail if
either stops calling it.
"""
from __future__ import annotations

from kgspin_core.evidence import validate as v
from kgspin_core.execution import _evidence_offsets, _word_edges

TEXT = "Intelligent Systems acquired Beta Corp in 2020. Intel acquired Gamma Labs in 2021."


def test_a_surface_inside_a_longer_word_is_not_verified():
    verdict = v.validate_evidence({"quote": "Intelligent Systems acquired Beta Corp"}, TEXT,
                                  subject_surface="Intel", object_surface="Beta Corp")
    assert not verdict.verified
    assert verdict.reason == v.SURFACE_MISSING
    assert "subject" in verdict.detail


def test_a_whole_word_surface_is_verified():
    verdict = v.validate_evidence({"quote": "Intel acquired Gamma Labs"}, TEXT,
                                  subject_surface="Intel", object_surface="Gamma Labs")
    assert verdict.verified
    assert TEXT[slice(*verdict.subject_span)] == "Intel"


def test_a_plural_is_a_longer_word():
    verdict = v.validate_evidence({"quote": "The Directors approved the plan"},
                                  "The Directors approved the plan with Acme.",
                                  subject_surface="Director", object_surface="Acme")
    assert not verdict.verified


def test_a_cue_inside_a_longer_word_is_not_its_span():
    text = "Intel reacquired and acquired Gamma Labs."
    verdict = v.validate_evidence({"quote": text}, text, subject_surface="Intel", object_surface="Gamma Labs",
                                  cues=("acquired",))
    assert verdict.cue_span == (text.index(" acquired") + 1, text.index(" acquired") + 1 + len("acquired"))


def test_a_stemmed_cue_is_found_in_its_inflected_forms_with_the_whole_word_as_its_span():
    for text, word in (("Acme products include the Widget.", "products"),
                       ("Acme production includes the Widget.", "production"),
                       ("Acme product lines include the Widget.", "product")):
        verdict = v.validate_evidence({"quote": text}, text, subject_surface="Acme", object_surface="Widget",
                                      cues=(("product", True),))
        at = text.index(word)
        assert verdict.cue_span == (at, at + len(word)), text


def test_a_cue_without_stem_is_still_a_whole_word():
    text = "Acme airline flights carry the Widget."
    for cues in (("line",), (("line", False),)):
        verdict = v.validate_evidence({"quote": text}, text, subject_surface="Acme", object_surface="Widget",
                                      cues=cues)
        assert verdict.cue_span is None, cues


def test_a_stemmed_cue_does_not_start_inside_a_word():
    text = "Acme byproducts include the Widget."
    verdict = v.validate_evidence({"quote": text}, text, subject_surface="Acme", object_surface="Widget",
                                  cues=(("product", True),))
    assert verdict.cue_span is None


def test_the_bundle_cue_set_carries_its_stem_flag_to_the_validator():
    from types import SimpleNamespace as NS

    from kgspin_core.execution._agentic_helpers import cue_surfaces
    cue_set = NS(tokens=(NS(token="product", stem=True), NS(token="line|lines", stem=False),
                         NS(token="product", stem=False)))
    assert cue_surfaces(cue_set) == (("product", True), ("line", False), ("lines", False))
    assert cue_surfaces(None) == ()
    text = "Acme products include the Widget."
    verdict = v.validate_evidence({"quote": text}, text, subject_surface="Acme", object_surface="Widget",
                                  cues=cue_surfaces(cue_set))
    # the span is the whole word the stemmed cue begins ("products"), the span the provenance reports too
    assert verdict.cue_span == (5, 13)


def test_the_version_names_the_shared_stem_rule():
    assert v.VALIDATOR_VERSION == "3"
    assert v.validate_evidence("Intel acquired Gamma Labs", TEXT, subject_surface="Intel",
                               object_surface="Gamma Labs").to_dict()["validator_version"] == "3"


def _spy(monkeypatch, module):
    calls = []

    def spy(hay, needle):
        calls.append(needle)
        return _word_edges.search_whole(hay, needle)
    monkeypatch.setattr(module, "search_whole", spy)
    return calls


def test_the_validator_uses_the_shared_helper(monkeypatch):
    assert v.search_whole is _word_edges.search_whole
    calls = _spy(monkeypatch, v)
    v.validate_evidence("Intel acquired Gamma Labs", TEXT, subject_surface="Intel", object_surface="Gamma Labs",
                        cues=("acquired",))
    assert {"Intel", "Gamma Labs", "acquired"} <= set(calls)


def test_the_evidence_offsets_use_the_shared_helper(monkeypatch):
    assert _evidence_offsets.search_whole is _word_edges.search_whole
    calls = _spy(monkeypatch, _evidence_offsets)
    assert _evidence_offsets.surface_cover("Intelligent Systems and Intel", ["Intel"]) == (24, 29)
    assert calls == ["Intel"]


def test_a_stemmed_cue_starts_a_word_after_an_underscore_or_in_an_unspaced_script():
    """The shared rule: an underscore or a letter of a script written without spaces never refuses a match."""
    for text in ("Acme by_products include the Widget.", "Acme とproducts include the Widget."):
        verdict = v.validate_evidence({"quote": text}, text, subject_surface="Acme", object_surface="Widget",
                                      cues=(("product", True),))
        at = text.index("product")
        assert verdict.cue_span == (at, at + len("products")), text


def test_a_stemmed_cue_is_found_where_its_final_vowel_drops_but_not_where_another_letter_changes():
    text = "Acme customers including Widget buyers."
    verdict = v.validate_evidence({"quote": text}, text, subject_surface="Acme", object_surface="Widget",
                                  cues=(("include", True),))
    at = text.index("including")
    assert verdict.cue_span == (at, at + len("including"))
    text = "Acme supplies the Widget."
    verdict = v.validate_evidence({"quote": text}, text, subject_surface="Acme", object_surface="Widget",
                                  cues=(("supply", True),))
    assert verdict.cue_span is None


def test_which_cue_entries_are_read():
    pairs = v._cue_pairs
    # a spelling, a (str, bool) pair, as a tuple or a list
    assert pairs(("acquired", ("product", True), ["line", False])) == (
        ("acquired", False), ("product", True), ("line", False))
    # a sequence of two spellings is two cues
    assert pairs(("acquired", "bought")) == (("acquired", False), ("bought", False))
    assert pairs(["acquired", "bought"]) == (("acquired", False), ("bought", False))
    # an entry that is not a spelling or a (str, bool) pair is skipped, and so is a blank spelling
    assert pairs((("product", 1), ["a", "b"], 7, None, "  ", ("", True), "sells")) == (("sells", False),)
    # a bare spelling and a bare pair passed as the whole value are one cue
    assert pairs("acquired") == (("acquired", False),)
    assert pairs(("product", True)) == (("product", True),)
    assert pairs(["product", False]) == (("product", False),)
    assert pairs(None) == pairs(()) == ()


def test_a_bare_pair_passed_as_the_cues_is_one_stemmed_cue():
    text = "Acme products include the Widget."
    verdict = v.validate_evidence({"quote": text}, text, subject_surface="Acme", object_surface="Widget",
                                  cues=("product", True))
    assert verdict.cue_span == (5, 13)
