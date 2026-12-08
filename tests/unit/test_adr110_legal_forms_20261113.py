"""FLEET-ADR-110 T3 — the one legal-form matcher (`surface/legal_forms.py`), under the CEO's one rule of 2026-11-13
(E1, ledger ``): a trailing run of whole name tokens is a legal form when
its letters and digits, case-folded, equal those of a listed, enabled spelling. No rule reads capitals, letter counts
or a final period.

Every name below is fictional. Entries are literal blocks in the blueprint contract shape
(`{form, enabled, aliases, ...}` + attributes `{position: end_of_name, final_period: optional}`).
"""
from __future__ import annotations

import inspect

import pytest

from kgspin_core.surface.legal_forms import (
    LegalForms,
    LegalFormsRefusal,
    form_key,
    is_single_letter,
    legal_forms_of,
    validate_block,
)

ATTRS = {"position": "end_of_name", "final_period": "optional", "consolidated_from": ["linguistic/en@7.0.0"]}


def _e(form, enabled=True, aliases=(), **extra):
    d = {"form": form, "enabled": enabled, "elf_codes": [], "languages": ["en"], "jurisdictions": [],
         "source": ["test"]}
    if aliases:
        d["aliases"] = list(aliases)
    d.update(extra)
    return d


BLOCK = [
    _e("Inc."), _e("Ltd."), _e("Co."), _e("LLC"), _e("Company"),
    _e("KG"), _e("AS"), _e("SE"),
    _e("S.A."), _e("Co., Ltd."), _e("S. de R.L."), _e("N.A."),
    _e("Pty"), _e("GmbH"), _e("Limited Liability Company"),
    _e("Oyj", enabled=False, disabled_reason="test"),
]


@pytest.fixture()
def lf():
    return LegalForms.from_block(BLOCK, ATTRS)


# -- the key ----------------------------------------------------------------------------------------------------------

def test_the_key_is_letters_and_digits_case_folded():
    assert form_key("L.L.C.") == form_key("LLC") == form_key("llc") == "llc"
    assert form_key("S. A.") == form_key("S.A.") == form_key("SA") == "sa"
    assert form_key("Co., Ltd.") == form_key("Co Ltd") == "coltd"
    assert form_key("(Pty)") == "pty" and form_key(" & ") == "" and form_key("株式会社") == "株式会社"


# -- case and punctuation are ignored (E1) -----------------------------------------------------------------------------

@pytest.mark.parametrize("name,start", [
    ("Avnet , Inc.", 2), ("AVNET, INC.", 1), ("APPLE INC", 1), ("apple inc", 1),
    ("Brauer Lenz KG", 2), ("BRAUER LENZ KG", 2), ("brauer lenz kg", 2),
    ("Halden Orsk SE", 2), ("HALDEN ORSK SE", 2),
    ("Calder Orsk S.A.", 2), ("Calder Orsk S. A.", 2), ("Calder Orsk SA", 2), ("CALDER ORSK S.A", 2),
    ("Kestrel L.L.C.", 1), ("Kestrel llc", 1),
])
def test_one_rule_for_every_spelling(lf, name, start):
    assert lf.designation_at_end(name.split()) == start


def test_is_form_has_no_context_argument(lf):
    assert lf.is_form("inc") and lf.is_form("INC.") and lf.is_form("Kg") and lf.is_form("se")
    assert "all_caps_run" not in inspect.signature(LegalForms.is_form).parameters
    assert "all_caps_run" not in inspect.signature(LegalForms.designation_at_end).parameters


# -- position (end of name) ---------------------------------------------------------------------------------------

def test_form_at_start_or_middle_is_not_a_designation(lf):
    assert lf.designation_at_end("SE Asia Kestrel".split()) == 3
    assert lf.designation_at_end("Kestrel Co. Board".split()) == 3
    assert lf.designation_at_end("KG Kestrel Holdings".split()) == 3


# -- enabled -------------------------------------------------------------------------------------------------------

def test_disabled_entry_never_matches(lf):
    assert not lf.is_form("Oyj")
    assert lf.designation_at_end("Nerith Oyj".split()) == 2
    assert "Oyj" not in lf.forms()


# -- multi-token, stacked, enclosing punctuation ---------------------------------------------------------------------

def test_longest_first_multi_token_and_stacked(lf):
    assert lf.designation_at_end("Vellmar Trading Co., Ltd.".split()) == 2
    assert lf.designation_at_end("Vellmar Trading Co Ltd".split()) == 2
    assert lf.designation_at_end("Calvo S. de R.L.".split()) == 1
    assert lf.designation_at_end("First Calder Company N.A.".split()) == 2   # stacked forms
    assert lf.designation_at_end("Orsk Limited Liability Company".split()) == 1   # the longest run, not "Company"


def test_a_punctuation_token_never_opens_a_designation(lf):
    assert lf.designation_at_end("Johnson & Co.".split()) == 2


def test_enclosing_punctuation(lf):
    assert lf.designation_at_end("WearOptimo (Pty) Ltd".split()) == 1
    assert lf.is_form("Inc.,")


def test_forms_lists_enabled_spellings(lf):
    assert "S.A." in lf.forms() and "Oyj" not in lf.forms()
    assert lf.spellings() == lf.forms()
    assert len(lf) == 15
    assert lf.entry("S A").form == "S.A."
    assert lf.keys() == frozenset(form_key(s) for s in lf.spellings())


# -- validation (T2 refusals living in the matcher) ----------------------------------------------------------------

@pytest.mark.parametrize("entries,needle", [
    (None, "must be a list of entries"),
    ([{"enabled": True}], "no 'form'"),
    ([_e("Inc.", enabled="yes")], "'enabled' must be a bool"),
    ([_e("...")], "no letter or digit"),
    ([_e("K")], "single-letter"),
    ([_e("K.")], "single-letter"),
    ([_e("株")], "single-letter"),
    ([_e("A / ")], "single-letter"),
    ([_e("Inc."), _e("INC")], "share the key"),
    ([_e("S.A."), _e("S A")], "share the key"),
    ([_e("L.L.C."), _e("LLC")], "share the key"),
])
def test_block_refusals_name_the_block(entries, needle):
    with pytest.raises(LegalFormsRefusal) as exc:
        LegalForms.from_block(entries, ATTRS)
    assert "corporate_legal_forms" in str(exc.value)
    assert needle in str(exc.value)


def test_a_list_with_nothing_enabled_reads_empty():
    """Sprint bundle-includes P3: the parser requires nothing; a declared list with nothing enabled is
    empty, not refused (the former (b))."""
    assert len(LegalForms.from_block([_e("Inc.", enabled=False)], ATTRS)) == 0


def test_an_entrys_own_aliases_may_share_its_key():
    lf = LegalForms.from_block([_e("L.L.C.", aliases=["LLC", "L L C"])], ATTRS)
    assert lf.designation_at_end("Orsk llc".split()) == 1


def test_disabled_single_letter_is_not_refused():
    LegalForms.from_block([_e("Inc."), _e("K", enabled=False)], ATTRS)


@pytest.mark.parametrize("attrs,needle", [
    ({"position": "anywhere", "final_period": "optional"}, "position='anywhere'"),
    ({"position": "end_of_name", "final_period": "required"}, "final_period='required'"),
    ({"position": "end_of_name", "final_period": "optional", "match": "x"}, "unknown block attribute"),
])
def test_attribute_refusals(attrs, needle):
    with pytest.raises(LegalFormsRefusal) as exc:
        validate_block([_e("Inc.")], attrs)
    assert needle in str(exc.value) and "corporate_legal_forms" in str(exc.value)


def test_absent_settings_take_the_contract_settings():
    """P3: no settings declared reads the contract's (``position: end_of_name``), not a refusal (the former (b))."""
    assert [e.form for e in validate_block([_e("Inc.")], None)] == ["Inc."]


def test_consolidated_from_accepted_and_carried():
    lf = LegalForms.from_block([_e("Inc.")], ATTRS)
    assert lf.consolidated_from == ("linguistic/en@7.0.0",)


def test_helpers():
    assert is_single_letter("A/") and not is_single_letter("AB")


def test_legal_forms_of_pack_mapping(lf):
    assert legal_forms_of({"corporate_legal_forms": lf}) is lf
    assert not legal_forms_of({})
    assert legal_forms_of({"corporate_legal_forms": [_e("Inc.")]}).is_form("inc")
