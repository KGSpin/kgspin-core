"""BUG-847 — a host that begins with a mastered maker name: maker, offering, edge .

ruling (ledger): "Brantel -offers-> Brantel Modules is
the correct play here." When the embedded-master claim clears its floor on a host that begins with a
mastered maker name, the output is the maker as its master COMPANY, the host as a COMMERCIAL_OFFERING and
the offers edge maker -> host; below the floor no edge; at a zero factor no claim. The trigger's
``seat_unmastered`` refusal of a record that begins with a mastered maker alias (``Quorvex A100``, an
offering record whose head ``Quorvex`` is a COMPANY record) is replaced by that claim path.

Pinned to the RULING, not to the bed's current gold (blueprint re-authors those passages in parallel).
Probe flows ``f`` (fan-out) and ``d`` (discovery) on the unread-levers probe artifact. Invented names.
"""

from __future__ import annotations

import pytest

from tests.flow.test_prd139_embedded_master_flow import (
    FLOWS, artifact, events, rels, run)


def _rec(name, type_="COMPANY"):
    return {"id": f"M-{name.upper()}", "type": type_, "surface": name, "source": "probe",
            "confidence": 1.0, "common": False}


#: master data is companies only (ruling 2026-11-05, ledger)
MASTER = {"brantel": _rec("Brantel"), "quorvex": _rec("Quorvex")}

#: the ruling's three constructs, each a run the maker alias heads; the host is no record
CONSTRUCTS = {
    "category_head": ("Brantel Modules are sold through distributors in Tarsk.",
                      "Brantel", "Brantel Modules"),
    "common_word_remainder": ("Quorvex Power ships inside every laptop the maker builds.",
                              "Quorvex", "Quorvex Power"),
    "named_remainder": ("Brantel Vexor shipped to customers in May.", "Brantel", "Brantel Vexor"),
}
#: E586's second run: a model code after a naked-bound maker (``Quorvex sells ...``)
RECORD = ("Quorvex sells servers to data centers. Its flagship is the Quorvex A100.",
          "Quorvex", "Quorvex A100")
#: a pack that still carries an offering record: the scan resolves makers only
STRAY = dict(MASTER, **{"quorvex a100": _rec("Quorvex A100", "COMMERCIAL_OFFERING")})

#: (cell weight, naked-bound factor): the claim's vote against the strict 0.5 typing floor
ABOVE, BELOW, ZERO = (1.0, 1.0), (0.5, 0.5), (1.0, 0.0)


def _state(flow, text, levels, master=MASTER):
    cell, naked = levels
    return run(flow, artifact(cell=cell, naked=naked), master=master, text=text)


def _typed(state):
    """Admitted surface -> its verdict type."""
    if not state.has("admitted_entity"):
        return {}
    return {o.attributes.get("surface"): getattr(o.verdict, "type_name", None)
            for o in state.get("admitted_entity")}


def _offers(state):
    by_id = {o.object_id: o.attributes.get("surface") for o in state.get("entity_candidate")}
    if state.has("admitted_entity"):
        by_id.update({o.object_id: o.attributes.get("surface") for o in state.get("admitted_entity")})
    return {(by_id.get(r["subject"], r["subject"]), by_id.get(r["object"], r["object"]))
            for r in rels(state, "offers")}


def _claims(state):
    return [e.inputs.get("host") for e in events(state, reason_code="embedded_master_claim")]


@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("construct", sorted(CONSTRUCTS))
def test_bug847_above_the_floor_the_maker_offers_the_host(flow, construct):
    text, maker, host = CONSTRUCTS[construct]
    st = _state(flow, text, ABOVE)
    typed = _typed(st)
    assert typed.get(maker) == "COMPANY"
    assert typed.get(host) == "COMMERCIAL_OFFERING"
    assert (maker, host) in _offers(st)


@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("construct", sorted(CONSTRUCTS))
def test_bug847_below_the_floor_no_edge(flow, construct):
    text, maker, host = CONSTRUCTS[construct]
    st = _state(flow, text, BELOW)
    assert _claims(st) == [host]                       # the claim forms ...
    assert (maker, host) not in _offers(st)            # ... and its vote forms no edge


@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("construct", sorted(CONSTRUCTS))
def test_bug847_a_zero_factor_makes_no_claim(flow, construct):
    text, maker, host = CONSTRUCTS[construct]
    st = _state(flow, text, ZERO)
    assert _claims(st) == []
    assert (maker, host) not in _offers(st)


@pytest.mark.parametrize("master", [MASTER, STRAY], ids=["companies_only", "stray_offering_record"])
@pytest.mark.parametrize("flow", FLOWS)
def test_bug847_a_maker_before_a_model_code_offers_it_and_no_offering_record_is_refused(flow, master):
    text, maker, host = RECORD
    st = _state(flow, text, ABOVE, master=master)
    (summary,) = events(st, reason_code="embedded_master_summary")
    assert "seat_unmastered" not in summary.inputs["refused_by_reason"]
    assert host in _claims(st)
    typed = _typed(st)
    assert typed.get(maker) == "COMPANY" and typed.get(host) == "COMMERCIAL_OFFERING"
    assert (maker, host) in _offers(st)


def test_bug847_the_scan_index_holds_the_seat_types_only():
    from kgspin_core.execution._embedded_master import scan_document
    from kgspin_core.execution._master_alias_index import MasterAliasIndex
    from kgspin_core.flow.spine_bindings import _normalize
    index = MasterAliasIndex(STRAY, _normalize, frozenset({"COMPANY"}))
    (fire,) = scan_document(RECORD[0], index).fires
    assert fire.hit.alias == "quorvex" and fire.run.surface == "Quorvex A100"
    assert [h.type for h in MasterAliasIndex(STRAY, _normalize).heads("the Quorvex A100")] == \
        ["COMMERCIAL_OFFERING"]                     # unfiltered: the longest record wins


#: E586: the claim's vote is exactly the strict 0.5 floor (cell 0.5 x naked-bound 1.0)
AT_FLOOR = (0.5, 1.0)


@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("text, maker, host", [RECORD, CONSTRUCTS["named_remainder"]],
                         ids=["model_code", "named_remainder"])
def test_e586_a_claim_vote_at_the_floor_forms_no_edge_whatever_else_types_the_host(flow, text, maker, host):
    """The claim forms; its own vote does not clear the host type's floor, so no maker -> host edge, even where
    other evidence settles the host (E586 at weight 0.5 formed it before the gate)."""
    st = _state(flow, text, AT_FLOOR)
    assert host in _claims(st)
    assert (maker, host) not in _offers(st)
    refused = events(st, reason_code="embedded_master_claim_floor")
    if _typed(st).get(host) == "COMMERCIAL_OFFERING":
        assert refused, "the host settled from other evidence: the gate must say why no edge formed"
