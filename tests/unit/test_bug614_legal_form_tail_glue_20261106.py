"""BUG-614: a line break that leaves a piece holding only declared legal forms does not cut
the name.

Aethlon Medical's 10-K (edgar:0001683168-26-004710) wraps "WearOptimo\\nPty Ltd". The sentence-join cut (layout
line break) split the detection into "WearOptimo" and "Pty Ltd", and the trailing `Ltd` anchor typed the tail
COMPANY. On main it was still admitted and seated: `Aethlon Medical, Inc. -is_subsidiary_of-> Pty Ltd`. A piece made
only of declared legal forms is no name on its own; it stays with the piece before it. (Polar Power's
"Polar\\nPower, Inc." is BUG-614's other case and is already rejoined on main, because the document writes the name
on one line elsewhere.)
"""

from __future__ import annotations

import pytest

from kgspin_core.flow.spine_bindings import _glue_legal_form_tails

#: the forms a pack that declares the Australian "Pty" would carry (the financial pack declares "ltd" today, not
#: "pty": the pack content is blueprint's)
LEGAL = frozenset({"pty", "ltd", "inc", "plc", "s.p.a", "co", "llc", "company", "corporation", "limited"})


@pytest.mark.parametrize("pieces, want", [
    (["WearOptimo", "Pty Ltd"], ["WearOptimo Pty Ltd"]),                 # the Aethlon wrap
    (["Halvey", "Inc."], ["Halvey Inc."]),                               # a lone form
    (["Recordati Industria Chimica e Farmaceutica", "S.p.A."],
     ["Recordati Industria Chimica e Farmaceutica S.p.A."]),
    # RE-PINNED (rule 4, V2b): the letter-count test that kept a spelled-out form alone from gluing
    # is removed, so these glue now. The AVNET page-chrome case is the expected cost; the measurement pass reports it.
    (["Table of Contents", "Company"], ["Table of Contents Company"]),
    (["Acme Holdings", "Corporation"], ["Acme Holdings Corporation"]),
])
def test_bug614_a_legal_form_only_piece_stays_with_its_name(pieces, want):
    assert _glue_legal_form_tails(pieces, LEGAL) == want


@pytest.mark.parametrize("pieces", [
    ["Polar", "Power, Inc."],              # a name token in the tail: not this rule (BUG-614's one-line rejoin)
    ["Alpha Corp", "Beta Ltd"],            # two names
    ["Pty Ltd"],                           # nothing before it to join
])
def test_bug614_guard_a_piece_with_a_name_token_is_left_alone(pieces):
    assert _glue_legal_form_tails(pieces, LEGAL) == pieces


def test_bug614_guard_undeclared_forms_change_nothing():
    """The rule reads only declared forms: the financial pack without "pty" keeps today's cut."""
    assert _glue_legal_form_tails(["WearOptimo", "Pty Ltd"], frozenset({"ltd"})) == ["WearOptimo", "Pty Ltd"]
    assert _glue_legal_form_tails(["WearOptimo", "Pty Ltd"], frozenset()) == ["WearOptimo", "Pty Ltd"]
