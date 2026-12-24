"""A declared legal form is matched whole at every reader, however many words it has.

A name and its short form are one company whichever form the long one carries: "Orvane Limited Liability Company" and
"Orvane" as much as "Orvane Corp" and "Orvane".
"""
import pytest

from kgspin_core.flow import spine_bindings as sb

FORMS = frozenset({"inc", "corp", "corporation", "llc", "limited liability company", "limited", "ltd", "co",
                   "s. de r.l", "sp. z o.o", "s.a. de c.v", "s.a", "pty"})
LEAD = frozenset({"the"})


@pytest.mark.parametrize("name, bare, residue", [
    ("Orvane Limited Liability Company", "orvane", ("limited", "liability", "company")),
    ("Orvane S. de R.L.", "orvane", None), ("Orvane Sp. z o.o.", "orvane", None),
    ("Orvane, S.A. de C.V.", "orvane", None), ("The Orvane Corp", "orvane", ("the", "corp")),
    ("Orvane Pty Ltd", "orvane", ("pty", "ltd")), ("Orvane Works", "orvane works", ()),
    ("Liability Company", "liability company", ())])
def test_the_whole_form_is_stripped(name, bare, residue):
    assert sb._stripped_form(name, LEAD, FORMS) == bare
    if residue is not None:
        assert sb._stripped_residue(name, LEAD, FORMS) == residue


def test_a_name_that_is_nothing_but_a_form_is_left_whole():
    assert sb._stripped_form("Limited Liability Company", LEAD, FORMS) == "limited liability company"
    assert sb._stripped_form("Inc", LEAD, FORMS) == "inc"


def test_a_form_is_one_designation_with_its_initials():
    words = ("limited", "liability", "company")
    assert sb._one_designation(words, ("llc",)) and sb._one_designation(("l.l.c",), words)
    assert not sb._one_designation(words, ("inc",))


def test_two_names_joined_by_and_are_two_when_each_closes_on_a_form_of_several_words():
    assert sb._closes_on_form("Orvane Limited Liability Company", FORMS)
    assert sb._closes_on_form("Orvane Inc.'s", FORMS)
    assert not sb._closes_on_form("Limited Liability Company", FORMS) and not sb._closes_on_form("Orvane", FORMS)
