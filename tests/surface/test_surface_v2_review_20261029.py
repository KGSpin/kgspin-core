"""Span completion, through ``complete_surface`` and
``policy_from_bundle`` (the production path), at a written budget of 4 added tokens.

* F1 — the bound counts the tokens ADDED past the born span, not the whole span;
* F2 — every occurrence is completed and disagreement keeps the surface; a designator's sentence-final
  period is not taken; a connective is taken only inside a declared form; the setting is a word and its budget a number;
* F3 — SpanBounds reads no pack block itself: a brand symbol is never a designator, the pack's legal forms are;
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


def _bundle(tokens=4, legal=(), **pack):
    # RE-PINNED: the retired suffix blocks become one
    # corporate_legal_forms block, carried both in the vocabulary (the surface pack) and parsed on the pack view
    # R3: an enabled span-completion lever reads the pack's function_words, whole
    vocab = _Vocab({"corporate_legal_forms": legal_block(*SUFFIXES, *legal), **pack_blocks("function_words"), **pack})
    lf = legal_forms_of(vocab)
    return SimpleNamespace(lists=ListFieldsView.of(declared_empty({**vocab, "corporate_legal_forms": lf})),
                           ontology={"ORGLIKE": SimpleNamespace(span_completion=True,
                                                                span_completion_max_extension_tokens=tokens)})


def _done(surface, text, bundle=None, **kw):
    bundle = bundle or _bundle()
    policy = SC.policy_from_bundle(bundle, "ORGLIKE")
    with dispatch.bind({"bundle": bundle}):
        return SC.complete_surface(surface, text, policy, **kw)


# -- F1 -----------------------------------------------------------------------------------------------------------


def test_the_budget_is_the_one_the_bundle_writes():
    assert SC.policy_from_bundle(_bundle(7), "ORGLIKE").max_extension_tokens == 7
    assert bounds.AMBIGUOUS == SC.STOP_AMBIGUOUS


def test_a_three_token_name_takes_its_comma_designator():
    text = "Fees went to Kestrow Acceptance Company, LLC under the plan."
    done = _done("Kestrow Acceptance Company", text)
    assert done.surface == "Kestrow Acceptance Company, LLC"          # 5 tokens: cut at 4 before the fix
    assert text[slice(*done.extended_span)] == done.surface


def test_a_four_token_name_takes_its_designator():
    text = "Vellmore Capital Markets Advisory LLC. acted as agent for the offering."
    done = _done("Vellmore Capital Markets Advisory", text)
    assert done.surface == "Vellmore Capital Markets Advisory LLC."   # 5 tokens; mid-sentence, its period is kept


def test_more_than_four_added_tokens_cut_and_record_a_cap():
    text = "Quintar Inc Corp Co LLC LLP Ltd shipped."
    ledger = SignalLedger()
    with R.bind(ledger):
        done = _done("Quintar", text)
    assert done.surface == "Quintar Inc Corp Co LLC" and done.stop_reason == bounds.MAX_TOKENS
    [cap] = [r for r in ledger.trace if r.get("site") == "surface.bounds.complete"]
    assert cap["limit"] == 4 and cap["observed"] == 5


# -- F2 -----------------------------------------------------------------------------------------------------------


def test_occurrences_that_complete_differently_keep_the_surface():
    text = "Orvane Inc. bought shares of Orvane Ltd. last year."
    done = _done("Orvane", text)
    assert done.surface == "Orvane" and done.stop_reason == SC.STOP_AMBIGUOUS


def test_one_completing_occurrence_is_the_completion():
    text = "Orvane Inc. met with Orvane staff last year."
    assert _done("Orvane", text).surface == "Orvane Inc."


def test_a_designator_period_that_ends_the_sentence_is_not_taken():
    text = "Key partners include Votrel, LLC."
    assert _done("Votrel, LLC", text).surface == "Votrel, LLC"
    assert _done("Votrel", text).surface == "Votrel, LLC"
    mid = "Fennrow Pharmaceuticals Inc. (FNRW) is a company."
    assert _done("Fennrow Pharmaceuticals", mid).surface == "Fennrow Pharmaceuticals Inc."


def test_a_connective_is_never_crossed_into_a_designator():
    text = "Varrow Finance and Co reported results."
    bundle = _bundle(list_delimiters=["and"], function_words=["and"])
    assert _done("Varrow Finance", text, bundle).surface == "Varrow Finance"


def test_the_span_completion_setting_is_a_word_and_its_budget_a_number():
    """`span_completion` is `enabled` or `disabled`. A map of further keys, which no schema declared, is refused."""
    from kgspin_core.flow.native_bundle import NativeBundle, MalformedArtifact
    from tests.fixtures.unread_levers.synthetic import build_artifact

    def load(**over):
        art = build_artifact()
        for name, value in over.items():
            art["ontology"]["effective_lists"]["COMPANY"][name] = value
        return NativeBundle(art).ontology["COMPANY"]

    assert load(span_completion_max_extension_tokens=2).span_completion_max_extension_tokens == 2
    with pytest.raises(MalformedArtifact, match="span_completion"):
        assert load(span_completion={"enabled": True, "safety": {"max_extension_tokens": 6}}).span_completion
    for wrong in (0, -1, 2.5, True, "4"):
        with pytest.raises(MalformedArtifact, match="span_completion_max_extension_tokens"):
            assert load(span_completion_max_extension_tokens=wrong).span_completion_max_extension_tokens
    with pytest.raises(MalformedArtifact, match="COMPANY.span_completion_max_extension_tokens"):
        load(span_completion_max_extension_tokens=None)


def test_a_completion_outside_a_run_is_refused():
    with pytest.raises(RuntimeError, match="no surface run is bound"):
        SC.complete_surface("Orvane", "Orvane Inc. met.", SC.policy_from_bundle(_bundle(), "ORGLIKE"))


# -- F3 -----------------------------------------------------------------------------------------------------------


def test_a_brand_symbol_is_no_default_designator():
    text = "The Lumora Studio™ suite shipped."
    assert _done("Lumora Studio", text, _bundle(brand_symbols=["™"])).surface == "Lumora Studio"


def test_the_packs_legal_forms_are_the_designators():
    text = "Arlen Vance Co shipped the release."
    assert _done("Arlen Vance", text).surface == "Arlen Vance Co"


# -- item 4 -------------------------------------------------------------------------------------------------------


def test_a_name_glued_to_a_bullet_keeps_its_first_word():
    text = "Products:\n•Lumora Vantix Inc. ships today."
    done = _done("Lumora Vantix", text)
    assert done.surface == "Lumora Vantix Inc." and text[slice(*done.extended_span)] == done.surface
