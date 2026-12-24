"""Fan-out reads a name written with a comma before its legal form as one name ("Tarnoq Systems, Inc.").

A capitals run crosses a comma that stands alone when a declared legal form follows it, and ends on that form. Anything
else after the comma starts the next name. The models read the text afterwards: a run no reading reaches the comma of
("<Place>, CO") ends at the comma again, and so does one read up to it as a name whose type carries no legal form
("<Person>, PC").
"""
from __future__ import annotations

import pytest

from tests.fixtures.unread_levers.synthetic import build_artifact
from tests.flow.test_fan_out_reads_seats_as_discovery import _reads, run


def _artifact():
    from tests._adr110 import legal_block
    art = build_artifact()
    art["list_fields"]["corporate_legal_forms"] = legal_block(
        "Co", "Corp", "Corporation", "Inc", "LLC", "Ltd", "CO", "S.A.", "S.A. de C.V.", "AG", "Ms")
    # companies carry a legal form, the other types do not
    art["ontology"]["effective_lists"]["COMPANY"]["anchors"][0]["source"] = "linguistic/vocabulary/corporate_legal_forms"
    return art


def _names(text):
    st = run("f", f"Pellwater Limited reported results.\n\n{text}\n\n", artifact=_artifact())
    return {s["surface"] for s in st.get("slug_candidate")}, st


@pytest.mark.parametrize("text, whole, never", [
    ("Tarnoq Systems, Inc. acquired Orvik Corp.", {"Tarnoq Systems, Inc", "Orvik Corp"}, {"Tarnoq Systems", "Inc"}),
    ("Orvik Co., Ltd. acquired Brisk, LLC.", {"Orvik Co., Ltd", "Brisk, LLC"}, {"Orvik Co", "Ltd", "Brisk"}),
    ("Orvik, S.A. de C.V. hired staff.", {"Orvik, S.A. de C.V"}, {"Orvik, S.A"}),
    # two commas: the second one ends the name
    ("Orvik, Inc., a maker of tools, hired staff.", {"Orvik, Inc"}, {"Orvik"}),
    # a list: each member keeps its own form
    ("Pellen met Orvik, Inc., Tarnoq Corp., Brisk.", {"Orvik, Inc", "Tarnoq Corp", "Brisk"},
     {"Orvik, Inc., Tarnoq Corp"}),
    # the form of a comma name never starts the next one
    ("Tarnoq Systems, Inc. and Pravik Corporation hired staff.", {"Tarnoq Systems, Inc"}, {"Inc. and Pravik Corporation"}),
    # a form that opens the next member is that member's
    ("Banks use Orvik, AG Brisk, Tarnoq.", {"Orvik", "AG Brisk"}, {"Orvik, AG"}),
    # a word that is both a form and a title of a person is a title
    ("Orvik met Quenby, Ms. Marrow and Tarnoq.", {"Quenby"}, {"Quenby, Ms"}),
])
def test_a_run_crosses_a_comma_only_to_the_legal_form_of_its_own_name(text, whole, never):
    born, _st = _names(text)
    assert whole <= born and not never & born, born


def test_a_possessive_after_the_form_stays_outside_the_name():
    born, _st = _names("Tarnoq Systems, Inc.'s plant opened.")
    assert "Tarnoq Systems, Inc." in born


def test_a_name_no_reading_reaches_the_comma_of_ends_at_it(monkeypatch):
    # nothing reads "Tarsk"; the model reads the state's letters alone, which are a declared form
    _reads(monkeypatch, "Orvik Corporation", "CO", "Tarnoq Systems, Inc.", "Pellen Works")
    _born, st = _names("Orvik Corporation closed a plant in Tarsk, CO. Tarnoq Systems, Inc. met Pellen Works, LLC.")
    names = {o.attributes["surface"].rstrip(".") for o in st.get("entity_candidate")}
    assert "Tarsk" in names and not {"Tarsk, CO", "CO"} & names
    # a reading that crosses the comma, or runs up to it, keeps the name whole
    assert "Tarnoq Systems, Inc" in names and "Pellen Works, LLC" in names


def _entities(st):
    return {o.attributes["surface"].rstrip(".") for o in st.get("entity_candidate")}


@pytest.mark.parametrize("read, whole", [
    # a product keeps its name, whatever the letters after it also spell
    ([("Quenby Suite", "COMMERCIAL_OFFERING")], False),
    ([("Quenby Suite", "COMMERCIAL_OFFERING"), ("Quenby Suite, AG", "COMMERCIAL_OFFERING")], False),
    # a reading of a type that carries a legal form, up to the comma or across it
    ([("Quenby Suite", "COMPANY")], True),
    ([("Quenby Suite", "COMMERCIAL_OFFERING"), ("Quenby Suite, AG", "COMPANY")], True),
    # only read across: nobody's name ends at the comma
    ([("Quenby Suite, AG", "COMMERCIAL_OFFERING")], True),
    # the letters alone say nothing about the name before them
    ([("Quenby Suite", "COMMERCIAL_OFFERING"), ("AG", "COMPANY")], False),
])
def test_the_type_read_at_the_comma_says_whether_the_form_is_the_names(monkeypatch, read, whole):
    _reads(monkeypatch, *read)
    _born, st = _names("Orvik Corporation met Quenby Suite, AG, on Monday.")
    assert ("Quenby Suite, AG" in _entities(st)) is whole and ("Quenby Suite" in _entities(st)) is not whole


@pytest.mark.parametrize("read, whole", [
    ([("Quenby Suite", "COMPANY")], False),
    ([("Quenby Suite", "COMMERCIAL_OFFERING"), ("Quenby Suite, AG", "COMPANY")], True),
])
def test_with_no_type_declared_to_carry_a_form_a_reading_across_the_comma_does(monkeypatch, read, whole):
    art = _artifact()
    for spec in art["ontology"]["effective_lists"].values():
        spec["anchors"] = []
    _reads(monkeypatch, *read)
    st = run("f", "Pellwater Limited reported results.\n\nOrvik Corporation met Quenby Suite, AG, on Monday.\n\n",
             artifact=art)
    assert ("Quenby Suite, AG" in _entities(st)) is whole and ("Quenby Suite" in _entities(st)) is not whole
