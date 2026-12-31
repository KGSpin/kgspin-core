"""``formation.list_unit_claim`` arms the list a cue heads; ``formation.type_signature`` arms the pairs of a sentence.

Each works alone, both together, and with neither a relationship forms on its anchors and the model's word only. No
network and no model beyond the declared parser.
"""
from __future__ import annotations

import pytest

from kgspin_core.execution._cue_claim import CUE_BLOCK_UNREAD
from tests.fixtures.unread_levers.synthetic import build_artifact
from tests.flow.test_every_formation_records_its_evidence import LEAD, run

CUES = {"threshold": 1.0, "tokens": [{"token": "vies with", "weight": 1.0}]}
RIVALS = ("Orvik Corporation", "Brisk Corporation", "Castrel Corporation")
TEXT = LEAD + ("At the fair where Darvale Corporation hired a stand, Orvik Corporation vies with Brisk Corporation "
               "and Castrel Corporation.\n\n")


def _artifact(pairs, lists, cues=True):
    art = build_artifact()
    # two relationships may not pair the same two types
    art["relationships"]["acquired"]["formation"]["type_signature"] = False
    rel = art["relationships"]["competes_with"]
    rel["formation"].update(type_signature=pairs, list_unit_claim=lists)
    if cues:
        rel["cues"] = CUES
    return art


def _read(state):
    """``{reason: the pairs of names it formed}`` for the rivals."""
    out = {}
    for rel in state.get("admitted_relationship"):
        if rel["predicate"] == "competes_with":
            for formation in rel["formations"]:
                pair = frozenset(rel[s].split(":", 1)[-1].split()[0] for s in ("subject", "object"))
                out.setdefault(formation["formation_reason"]["reason"], set()).add(pair)
    return out


LIST = {frozenset(("orvik", "brisk")), frozenset(("orvik", "castrel"))}
#: the rival beside the cue, and the company of the other clause with each rival
PAIRS = {frozenset(("orvik", "brisk")), frozenset(("darvale", "brisk")), frozenset(("darvale", "castrel"))}


def test_the_list_alone_takes_its_members_and_nobody_else():
    assert _read(run("d", _artifact(False, True), text=TEXT)) == {"list_unit": LIST}


def test_the_pairs_alone_form_no_list_and_reach_a_name_outside_it():
    assert _read(run("d", _artifact(True, False), text=TEXT)) == {"type_signature": PAIRS}


def test_both_run_side_by_side():
    assert _read(run("d", _artifact(True, True), text=TEXT)) == {"list_unit": LIST, "type_signature": PAIRS}


def test_neither_forms_nothing_from_a_cue():
    assert _read(run("d", _artifact(False, False, cues=False), text=TEXT)) == {}


def test_a_cue_block_that_neither_reads_is_refused_at_load():
    with pytest.raises(Exception, match=CUE_BLOCK_UNREAD):
        run("d", _artifact(False, False), text=TEXT)


def test_a_list_that_no_cue_heads_is_no_list():
    assert _read(run("d", _artifact(False, True, cues=False), text=TEXT)) == {}


def test_a_word_the_setting_does_not_know_is_refused():
    with pytest.raises(Exception, match="list_unit_claim"):
        run("d", _artifact(False, "sometimes"), text=TEXT)
