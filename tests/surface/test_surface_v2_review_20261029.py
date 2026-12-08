"""the v2 span-completion fixes from the 10-29 fleet review, through ``complete_surface`` and
``policy_from_bundle`` (the production path), at the real defaults (no ``safety`` block, so
``max_extension_tokens`` is 4).

* F1 — the bound counts the tokens ADDED past the born span (v1's budget), not the whole span;
* F2 — every occurrence is completed and disagreement keeps the surface (v1 parity); a designator's sentence-final
  period is not taken; a connective is taken only inside a declared form; ``safety`` values v2 cannot honour are
  refused when a v2 run binds;
* F3 — SpanBounds reads no pack block itself: a brand symbol is never a default designator, and a type that declares
  its own designators does not also get the pack's company suffixes;
* item 4 — a name glued to a bullet keeps its first word.

Names are fictional.
"""
from __future__ import annotations
from kgspin_core.flow.list_fields import ListFieldsView
from tests._adr110 import declared_empty

from types import SimpleNamespace

import pytest

from kgspin_core.algebra.ledger import SignalLedger
from kgspin_core.execution import _span_completion as SC
from kgspin_core.surface import bounds, dispatch
from kgspin_core.surface import refusal as R
from kgspin_core.surface.folds import FoldSet
from kgspin_core.surface.legal_forms import legal_forms_of
from tests._adr110 import legal_block, pack_blocks

pytest.importorskip("spacy")

SUFFIXES = ["Co", "Corp", "Inc", "LLC", "LLP", "Ltd"]


class _Vocab(dict):
    dotless_abbreviations = ()

    def require(self, block, *, reader):
        """The real strict read (``VocabularyView.require``) over this stand-in's flat blocks ."""
        from kgspin_core.flow.native_bundle import VocabularyView
        return VocabularyView({k: v for k, v in self.items() if k != "corporate_legal_forms"}).require(block,
                                                                                                        reader=reader)


def _bundle(span_completion=None, legal=(), **pack):
    # RE-PINNED (ADR-110 R6/R7): the retired suffix blocks become one
    # corporate_legal_forms block, carried both in the vocabulary (the surface pack) and parsed on the pack view
    # R3: an enabled span-completion lever reads the pack's function_words, whole
    vocab = _Vocab({"corporate_legal_forms": legal_block(*SUFFIXES, *legal), **pack_blocks("function_words"), **pack})
    block = {"enabled": True} if span_completion is None else span_completion
    lf = legal_forms_of(vocab)
    return SimpleNamespace(lists=ListFieldsView.of(declared_empty({**vocab, "corporate_legal_forms": lf})),
                           ontology={"ORGLIKE": SimpleNamespace(span_completion=block)})


def _flow(surface="v2"):
    return SimpleNamespace(surface=surface, surface_identity_fold=tuple(FoldSet.parse(["exact"]).kinds))


def _v2(surface, text, bundle=None, **kw):
    bundle = bundle or _bundle()
    policy = SC.policy_from_bundle(bundle, "ORGLIKE")
    with dispatch.bind(_flow(), {"bundle": bundle}):
        return SC.complete_surface(surface, text, policy, **kw)


def _v1(surface, text, bundle=None, **kw):
    return SC.complete_surface(surface, text, SC.policy_from_bundle(bundle or _bundle(), "ORGLIKE"), **kw)


# -- F1 -----------------------------------------------------------------------------------------------------------


def test_the_real_default_budget_is_four_added_tokens_on_both_paths():
    assert SC.policy_from_bundle(_bundle(), "ORGLIKE").max_extension_tokens == 4
    assert bounds.DEFAULT_MAX_ADDED_TOKENS == SC.DEFAULT_MAX_EXTENSION_TOKENS
    assert bounds.AMBIGUOUS == SC.STOP_AMBIGUOUS


def test_a_three_token_name_takes_its_comma_designator():
    text = "Fees went to Kestrow Acceptance Company, LLC under the plan."
    done = _v2("Kestrow Acceptance Company", text)
    assert done.surface == "Kestrow Acceptance Company, LLC"          # 5 tokens: cut at 4 before the fix
    assert text[slice(*done.extended_span)] == done.surface


def test_a_four_token_name_takes_its_designator():
    text = "Vellmore Capital Markets Advisory LLC. acted as agent for the offering."
    done = _v2("Vellmore Capital Markets Advisory", text)
    assert done.surface == "Vellmore Capital Markets Advisory LLC."   # 5 tokens; mid-sentence, its period is kept


def test_more_than_four_added_tokens_cut_and_record_a_cap():
    text = "Quintar Inc Corp Co LLC LLP Ltd shipped."
    ledger = SignalLedger()
    with R.bind(ledger):
        done = _v2("Quintar", text)
    assert done.surface == "Quintar Inc Corp Co LLC" and done.stop_reason == bounds.MAX_TOKENS
    [cap] = [r for r in ledger.trace if r.get("site") == "surface.bounds.complete"]
    assert cap["limit"] == 4 and cap["observed"] == 5


# -- F2 -----------------------------------------------------------------------------------------------------------


def test_occurrences_that_complete_differently_keep_the_surface_on_both_paths():
    text = "Orvane Inc. bought shares of Orvane Ltd. last year."
    for done in (_v2("Orvane", text), _v1("Orvane", text)):
        assert done.surface == "Orvane" and done.stop_reason == SC.STOP_AMBIGUOUS


def test_one_completing_occurrence_is_the_completion_on_both_paths():
    text = "Orvane Inc. met with Orvane staff last year."
    assert _v2("Orvane", text).surface == _v1("Orvane", text).surface == "Orvane Inc."


def test_a_designator_period_that_ends_the_sentence_is_not_taken():
    text = "Key partners include Votrel, LLC."
    assert _v2("Votrel, LLC", text).surface == "Votrel, LLC"
    assert _v2("Votrel", text).surface == "Votrel, LLC"
    mid = "Fennrow Pharmaceuticals Inc. (FNRW) is a company."
    assert _v2("Fennrow Pharmaceuticals", mid).surface == "Fennrow Pharmaceuticals Inc."


def test_a_connective_is_never_crossed_into_a_designator_on_both_paths():
    text = "Varrow Finance and Co reported results."
    bundle = _bundle(list_delimiters=["and"], function_words=["and"])
    assert _v2("Varrow Finance", text, bundle).surface == _v1("Varrow Finance", text, bundle).surface \
        == "Varrow Finance"


@pytest.mark.parametrize("key,value", [("strip_terminal_period", True), ("never_cross_enumeration_comma", False),
                                       ("never_cross_sentence_boundary", False)])
def test_a_safety_value_v2_cannot_honour_is_refused_when_the_run_binds(key, value):
    bundle = _bundle({"enabled": True, "safety": {key: value}})
    with pytest.raises(ValueError, match=f"ontology.ORGLIKE.span_completion.safety.{key}"):
        with dispatch.bind(_flow(), {"bundle": bundle}):
            pass
    with dispatch.bind(_flow("v1"), {"bundle": bundle}):     # v1 honours it: no refusal
        assert dispatch.active() is None


def test_the_honoured_values_and_the_budget_are_not_refused():
    fixed = dict(dispatch.V2_FIXED_SAFETY, max_extension_tokens=6)
    with dispatch.bind(_flow(), {"bundle": _bundle({"enabled": True, "safety": fixed})}):
        assert dispatch.active() is not None


def test_the_fixed_values_are_the_v1_defaults():
    defaults = SC.SpanCompletionPolicy()
    assert {k: getattr(defaults, k) for k in dispatch.V2_FIXED_SAFETY} == dispatch.V2_FIXED_SAFETY


# -- F3 -----------------------------------------------------------------------------------------------------------


def test_a_brand_symbol_is_no_default_designator():
    text = "The Lumora Studio™ suite shipped."
    assert _v2("Lumora Studio", text, _bundle(brand_symbols=["™"])).surface == "Lumora Studio"


def test_a_type_with_its_own_designators_does_not_get_the_pack_suffix_blocks():
    text = "Arlen Vance Co shipped the release."
    own = _bundle({"enabled": True, "corporate_designators": ["Esq"]},
                  legal=["Co"], corporate_name_components=["Co"])
    assert _v2("Arlen Vance", text, own).surface == "Arlen Vance"
    assert _v2("Arlen Vance", text).surface == "Arlen Vance Co"        # no list: v1's pack fallback, as before


# -- item 4 -------------------------------------------------------------------------------------------------------


def test_a_name_glued_to_a_bullet_keeps_its_first_word():
    text = "Products:\n•Lumora Vantix Inc. ships today."
    done = _v2("Lumora Vantix", text)
    assert done.surface == "Lumora Vantix Inc." and text[slice(*done.extended_span)] == done.surface
