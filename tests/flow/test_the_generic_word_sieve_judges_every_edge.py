"""``precision.generic_endpoint_sieve`` on both flows, for an edge no anchor formed.

A surface made only of words the relationship lists as generic is no endpoint, whichever producer formed the edge and
whichever flow it ran on. Every name is invented; no model is loaded but the parser.
"""

from __future__ import annotations

import pytest

from tests.fixtures.unread_levers.synthetic import build_artifact
from tests.flow import test_fan_out_reads_seats_as_discovery as seats

MAIN = "Orvik Corporation"
TEXT = MAIN + " sells Quill 7 Pro™ to schools.\n\n"


def _run(flow, words):
    art = build_artifact()
    if words is not None:
        art["relationships"]["offers"]["precision"] = {
            "generic_endpoint_sieve": {"enabled": True, "generic_noun_lexicon": words}}
    return seats.run(flow, TEXT, MAIN, art)


@pytest.mark.parametrize("flow", seats.FLOWS)
@pytest.mark.parametrize("words", (None, ["quill"]))
def test_a_name_with_a_word_of_its_own_stays(flow, words):
    assert len(seats.rels(_run(flow, words), "offers")) == 1


def test_a_generic_product_is_refused_on_the_fan_out_flow():
    state = _run("f", ["quill", "7", "pro"])
    assert seats.rels(state, "offers") == []
    said = [e for e in state.signal_ledger()["mechanism_events"]
            if e["mechanism"] == "precision_lever" and (e.get("inputs") or {}).get("reason_code") == "generic_endpoint"]
    assert len(said) == 1 and said[0]["inputs"]["bundle_key"].endswith("generic_noun_lexicon")
