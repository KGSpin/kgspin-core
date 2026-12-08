"""BUG-967 + BUG-968 (70): which list an anchor entry came from is told BY CONTENT.

Before: five readers asked "is this the legal-form anchor / the cue-word anchor / the office-titles anchor?" through
the entry's ``source`` string. A bundle that inlines its lists (lorem v31) writes ``source: literal``, so:

* BUG-967: the name-token gate's strip set took every word of every legal-form spelling ("finance" from "Housing
  Finance Company"), and 'Finance' was refused as ``adornment_only``;
* BUG-968: ``office_titles_adjacency_requires`` never applied;
* the load and compile refusals (j) and (k) never fired on an inline anchor.

Now every site reads through ``compile.anchor_lists``: the list the ``source`` names, else the list whose spellings
the entry's tokens are (the WHOLE list, as an inlined site carries it; a subset is not the list).
"""
from __future__ import annotations

import pytest

import kgspin_core.flow.spine_bindings as SB
from kgspin_core.compile.anchor_lists import anchor_lists, legal_form_spellings, source_list
from kgspin_core.compile.includes import IncludeRefused, check_anchor_sources
from kgspin_core.execution._seat_surface import adornment_only, lexicon_from_types
from kgspin_core.flow.list_fields import PackShapeRefusal, check_anchors
from kgspin_core.surface.legal_forms import LegalFormEntry, LegalForms

LEGAL = ["Housing Finance Company", "Inc.", "Limited", "Ms."]          # "Ms." is also an honorific
HONORIFICS = ["Dr.", "Ms.", "Rev."]
TITLES = ["chief executive officer", "controller"]
LEGAL_FORMS = LegalForms([LegalFormEntry(form=s) for s in LEGAL])


def _types(legal_source):
    return {"ORG.COMPANY": {"anchors": [
        {"tokens": list(LEGAL), "surface": "strip", "position": "trailing", "source": legal_source},
        {"tokens": ["TM"], "surface": "strip", "position": "trailing", "source": "literal"},
    ]}, "PERSON": {"anchors": [
        {"tokens": list(HONORIFICS), "surface": "strip", "position": "leading", "source": "literal"},
    ]}}


# -- the helper --------------------------------------------------------------------------------------------------

def test_the_source_name_is_the_fast_path():
    assert source_list("linguistic/vocabulary/office_titles") == "office_titles"
    assert source_list("linguistic/vocabulary/honorifics/suffixes") == "suffixes"
    assert source_list("en@7.0.0#vocabulary.corporate_legal_forms") == "vocabulary.corporate_legal_forms"
    assert source_list("literal") == source_list(None) == source_list("bundle") == ""
    assert anchor_lists({"tokens": ["x"], "source": "linguistic/vocabulary/office_titles"}, {}) == {"office_titles"}


def test_an_inline_entry_is_told_by_its_whole_value():
    lists = {"office_titles": TITLES, "corporate_legal_forms": LEGAL}
    assert anchor_lists({"tokens": list(reversed(TITLES)), "source": "literal"}, lists) == {"office_titles"}
    assert anchor_lists({"tokens": LEGAL, "source": "literal"}, lists) == {"corporate_legal_forms"}
    # a subset is not the list: an inlined site carries the referenced list whole
    assert anchor_lists({"tokens": ["controller"], "source": "literal"}, lists) == frozenset()
    assert anchor_lists({"tokens": [], "source": "literal"}, lists) == frozenset()


def test_legal_form_spellings_follow_the_inlining_rule():
    raw = [{"form": "Inc.", "enabled": True, "aliases": ["Incorporated"]},
           {"form": "GmbH", "enabled": False}, {"form": "Ltd", "enabled": True, "aliases": ["Inc."]}]
    assert legal_form_spellings(raw) == ["Inc.", "Incorporated", "Ltd"]
    assert sorted(legal_form_spellings(LEGAL_FORMS)) == sorted(LEGAL)


# -- BUG-967: the name-token gate's strip set ------------------------------------------------------------------------

def test_an_inline_legal_form_anchor_puts_no_legal_word_in_strip():
    lex = lexicon_from_types(_types("literal"), legal_forms=LEGAL_FORMS)
    assert "finance" not in lex.strip and "housing" not in lex.strip
    assert not adornment_only("Finance", lex)
    assert adornment_only("Inc.", lex)                       # a legal form still leaves as the trailing designation
    assert not adornment_only("Kestavo Inc.", lex)


def test_inline_and_referencing_bundles_build_the_same_strip_set():
    inline = lexicon_from_types(_types("literal"), legal_forms=LEGAL_FORMS)
    referencing = lexicon_from_types(_types("linguistic/vocabulary/corporate_legal_forms"), legal_forms=LEGAL_FORMS)
    assert inline.strip == referencing.strip == frozenset({"tm", "dr", "ms", "rev"})


def test_an_honorific_a_legal_form_also_spells_still_strips():
    """The per-token test of the first BUG-967 tree dropped "Ms."/"Sr."/"Gen." from every bundle's strip set (the
    migration rows found it): only the entry that IS the legal-form list leaves."""
    lex = lexicon_from_types(_types("literal"), legal_forms=LEGAL_FORMS)
    assert "ms" in lex.strip


def test_without_a_legal_form_list_the_anchor_strips_as_written():
    lex = lexicon_from_types(_types("literal"))
    assert {"finance", "housing", "inc", "tm"} <= lex.strip


# -- BUG-961's site, through the same helper -------------------------------------------------------------------------

@pytest.mark.parametrize("legal_source", ["literal", "linguistic/vocabulary/corporate_legal_forms"])
def test_the_decoration_strip_sets_leave_out_the_legal_form_entry_whole(monkeypatch, legal_source):
    monkeypatch.setattr(SB, "_strip_legal_forms", lambda _bundle: LEGAL_FORMS)
    monkeypatch.setattr(SB, "_type_vocabulary", lambda _bundle: _types(legal_source))
    leading, trailing = SB._strip_anchor_tokens(object(), SB._normalize)
    assert trailing == {"tm"}
    assert leading == {SB._normalize(h) for h in HONORIFICS}       # "Ms." stays: it is an honorific entry


# -- BUG-968: the adjacency requirement -----------------------------------------------------------------------------

REQUIRES = {"office_titles": "name_evidence"}


@pytest.mark.parametrize("source", ["literal", "linguistic/vocabulary/office_titles"])
def test_the_adjacency_requirement_finds_its_list_inline_or_referenced(source):
    entry = {"tokens": list(TITLES), "position": "adjacent", "source": source}
    assert SB._adjacency_block(entry, {"office_titles": TITLES}, REQUIRES) == "office_titles"


def test_an_entry_that_is_not_the_list_has_no_requirement():
    entry = {"tokens": ["Investor Contact:"], "position": "leading", "source": "literal"}
    assert SB._adjacency_block(entry, {"office_titles": TITLES}, REQUIRES) == ""


def test_the_list_values_are_read_through_the_declared_reader():
    seen = []

    class _Lists:
        def get(self, field, *, reader):
            seen.append((field, reader))
            return list(TITLES)

    bundle = type("B", (), {"lists": _Lists()})()
    assert SB._adjacency_list_values(bundle, REQUIRES) == {"office_titles": TITLES}
    assert seen == [("office_titles", "_adjacency_requirements")]


# -- (j) and (k), at load and at compile ----------------------------------------------------------------------------

def _bad_position(source, tokens=LEGAL):
    return {"ORG.COMPANY": {"anchors": [{"tokens": list(tokens), "position": "leading", "source": source}]}}


@pytest.mark.parametrize("source", ["literal", "linguistic/vocabulary/corporate_legal_forms"])
def test_load_refusal_j_fires_on_an_inline_legal_form_anchor(source):
    with pytest.raises(PackShapeRefusal, match=r"\[j\]"):
        check_anchors(_bad_position(source), LEGAL_FORMS)


def test_load_refusal_j_leaves_a_part_of_the_list_alone():
    check_anchors(_bad_position("literal", tokens=["Inc."]), LEGAL_FORMS)        # not the list: no refusal


def test_load_refusal_k_still_fires_on_a_named_cue_anchor():
    """The cue words have no list field, so only their name can tell them."""
    types = {"ORG.COMPANY": {"anchors": [{"tokens": ["Bank"], "surface": "strip",
                                          "source": "linguistic/vocabulary/company_cue_words"}]}}
    with pytest.raises(PackShapeRefusal, match=r"\[k\]"):
        check_anchors(types, LEGAL_FORMS)


LF, CUE = "vocabulary.corporate_legal_forms", "vocabulary.company_cue_words"
FIELDS = {LF: [{"form": s, "enabled": True} for s in LEGAL], CUE: ["Bank", "Bancorp"]}


def test_compile_refusal_j_fires_on_an_inline_legal_form_anchor():
    with pytest.raises(IncludeRefused) as exc:
        check_anchor_sources(_bad_position("literal"), legal_form_field=LF, cue_field=CUE, fields=FIELDS)
    assert exc.value.code == "anchor_position_j"


def test_compile_refusal_k_fires_on_an_inline_cue_anchor():
    types = {"ORG.COMPANY": {"anchors": [{"tokens": ["Bancorp", "Bank"], "surface": "strip", "source": "literal"}]}}
    with pytest.raises(IncludeRefused) as exc:
        check_anchor_sources(types, legal_form_field=LF, cue_field=CUE, fields=FIELDS)
    assert exc.value.code == "anchor_surface_k"


def test_compile_refusals_leave_a_well_formed_inline_bundle_alone():
    types = {"ORG.COMPANY": {"anchors": [
        {"tokens": list(LEGAL), "position": "trailing", "surface": "strip", "source": "literal"},
        {"tokens": ["Bancorp", "Bank"], "surface": "keep", "source": "literal"}]}}
    check_anchor_sources(types, legal_form_field=LF, cue_field=CUE, fields=FIELDS)
