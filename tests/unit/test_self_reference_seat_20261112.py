"""The self-reference is an ENTITY fact, so it seats as an ordinary candidate.

A declared
self-reference the entity level resolved onto the registrant stands as the registrant WHERE it is written, on both
seats of every predicate, under the predicate's seat types and ``self_loop``, with no per-predicate setting.

``_self_reference_positions`` is the one function the seat pools read it through (trigger ``occurrences`` /
``occurrences_all``, the fan-out bind context, the cue-claim subject seat). Its two refusals are the entity level's
residue rule read at the occurrence: a token inside another candidate's written name, and a token after a declared
indefinite determiner. These are pure tests; the flow-level behaviour is in
``tests/flow/test_self_reference_seat_flow_20261112.py``.
"""
from __future__ import annotations

import inspect
import re

from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.spine_bindings import SEAT_SELF_REFERENCE, _self_reference_positions

_RE = re.compile(r"(?<!\w)(?:the company|company|our|we)(?!\w)")


def _positions(text, covered=(), indefinite=()):
    return _self_reference_positions(text.lower(), _RE, list(covered), frozenset(indefinite))


def test_a_self_reference_is_positioned_where_it_is_written():
    text = "The Company's major competitors include Arrow Co and Future Co."
    got = _positions(text)
    assert got == [(0, len("the company"), "the company")]


def test_every_occurrence_is_a_position_not_only_the_first():
    text = "We compete with Arrow Co, and our margins depend on it."
    assert [g[2] for g in _positions(text)] == ["we", "our"]


def test_a_token_inside_another_candidates_name_is_not_the_registrant():
    text = "The registrant is a Smaller Reporting Company under the rules."
    at = text.lower().index("smaller reporting company")
    covered = [(at, at + len("smaller reporting company"))]
    assert _positions(text, covered) == []


def test_an_equal_span_does_not_cover_the_token():
    # a candidate occurrence of exactly the token's span is the same mention, not a longer name
    text = "The Company acquired Arrow Co."
    assert _positions(text, [(4, 11)]) == [(0, 11, "the company")]


def test_a_token_after_an_indefinite_determiner_is_some_company_not_the_registrant():
    text = "Arrow Co acquired a company in Ohio."
    assert _positions(text, indefinite={"a", "an"}) == []
    assert _positions(text) == [(text.lower().index("company"), len("company"), "company")]


def test_no_declared_self_reference_positions_nothing():
    assert _self_reference_positions("the company acquired arrow co", None, [], frozenset()) == []


def test_the_seat_basis_name_is_self_reference():
    assert SEAT_SELF_REFERENCE == "self_reference"


def test_the_retired_levers_are_gone_from_the_trigger_and_the_setting_is_not_read_there():
    """Sites 2, 3 and 6 of the r48 read-site map: Lever 2 and the BUG-384 arm are retired, and the trigger no
    longer reads ``formation.subject_coreference`` to seat the registrant. Site 5 (nominal elided agent) still
    reads it, by ruling, so exactly one read remains in the trigger handler."""
    src = inspect.getsource(sb.extract_relationships_trigger)
    assert 'reason_code="subject_coreference"' not in src
    assert 'reason_code="object_coreference"' not in src
    assert "synth_self" not in src
    assert src.count('"subject_coreference"') == 1     # site 5: empty_agent_on_of_patient


def test_the_cue_claim_subject_seat_no_longer_needs_the_setting_or_preempts():
    """Site 11, ruling (b): positional, no setting, no pre-emption from anywhere in the sentence."""
    src = inspect.getsource(sb._seat_claimed_spans)
    assert '_formation_enabled(bundle, predicate, "subject_coreference")' not in src
    assert "self_re.search(low)" not in src
    assert "_self_reference_positions" in src
