"""A site's declared reason code is always written to the ledger; the reason text never decides it.

Before, a declared ``reason_code`` was dropped whenever the reason text carried no digit, so editing a message
could silently remove a structured code. A site that declares no code keeps the old behaviour: no code for a
digit-free reason, the reason's template code for one that carries a number.
"""
from __future__ import annotations

import re

from kgspin_core.algebra.ledger import event

_TEMPLATE_CODE = re.compile(r"^abstention\.applied\.[0-9a-f]{8}$")


def test_a_declared_code_with_digit_free_text_is_written():
    ev = event("s", "abstention", "applied", "no candidate carries a type the seat admits",
               reason_code="no_candidate_on_independent_evidence")
    assert ev.reason_code == "no_candidate_on_independent_evidence"
    assert ev.to_ledger()["reason_code"] == "no_candidate_on_independent_evidence"


def test_a_declared_code_with_digit_bearing_text_is_written():
    ev = event("s", "abstention", "applied", "sentence 3: nothing to seat", reason_code="nothing_to_seat")
    assert ev.to_ledger()["reason_code"] == "nothing_to_seat"


def test_a_site_with_no_declared_code_writes_none():
    ev = event("s", "abstention", "applied", "no candidate carries a type the seat admits")
    assert ev.reason_code is None
    assert "reason_code" not in ev.to_ledger()


def test_an_undeclared_site_with_a_number_keeps_its_template_code():
    a = event("s", "abstention", "applied", "sentence 3: 'Lorem Corp' has 2 candidates")
    b = event("s", "abstention", "applied", "sentence 17: 'Ipsum Ltd' has 5 candidates")
    assert _TEMPLATE_CODE.match(a.reason_code) and a.reason_code == b.reason_code
