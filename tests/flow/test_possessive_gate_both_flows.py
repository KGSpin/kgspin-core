"""The possessive gate gives the same result on both flow families, end to end.

The gate judges a construction before its votes, on the members' own evidence, master data included. Fan-out reads
possessives in ``claim_spans``, before the flow's master-data step; discovery reads them in the discover step, after
it. So ``claim_spans`` snaps every candidate and every birth once, between its births pass and its votes pass (the
master-data step then skips them), and the same input gives the same rule on both. (Which possessives each flow
finds is the mention layer's business, not the gate's; the order and possessor cases are in the unit tests.)

A REFUSED FORMATION LEAVES NOTHING: a member it bore that no admitted construction holds is withdrawn, so no other
producer can seat it later.

Probe flows ``f`` (fan-out) and ``d`` (discovery) on the unread-levers probe artifact (``offers``, the possessive
marker on the subject seat, possessor list [COMPANY]). Every name is invented.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest

from tests.fixtures.unread_levers.synthetic import build_artifact, flow
from tests.flow.test_fan_out_reads_seats_as_discovery import _reads

FLOWS = ("f", "d")
#: "Quill" is detected on discovery and born by the possessive on fan-out (a slug fuses "X's Y" there)
OWNED = "Pellwater Corporation reported results for the year.\n\nPellwater Corporation's Quill sells well.\n\n"
MASTER = {"quill": {"id": "M-Q", "type": "COMMERCIAL_OFFERING", "surface": "Quill", "source": "probe",
                    "confidence": 1.0, "common": False}}
#: the possessed run "Chief Brisk Vale Corp" is born by the possessive, refused (no offering evidence), and the
#: anchor "acquired" would seat it as a company
TITLED = ("Pellwater Corporation reported results.\n\n"
          "Pellwater Corporation's Chief Brisk Vale Corp acquired Orlith Corporation.\n\n")
TITLED_ID = "default:chief brisk vale corp"


def _artifact(marker: bool = True, master: bool = False) -> Dict[str, Any]:
    art = build_artifact()
    art["relationships"]["offers"]["formation"]["possessive_is_rel_marker"] = marker
    if master:
        art["ontology"]["effective_lists"]["COMMERCIAL_OFFERING"]["master_data"] = "master/probe@test"
    return art


def run(name: str, art: Dict[str, Any], text: str, master=None):
    from kgspin_core.algebra import Calibrator
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.compiler import compile_flow
    from kgspin_core.flow.executor import Executor
    from kgspin_core.flow.native_bundle import NativeBundle
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS

    bundle = NativeBundle(art)
    weights = {n: s.evidence_weights for n, s in bundle.ontology.items() if s.evidence_weights is not None}
    services = {"bundle": bundle,
                "calibrator": Calibrator(weights, type_paths={n: s.key_path for n, s in bundle.ontology.items()}),
                "main_entity": "Pellwater Corporation", "genre": None, "master_data": master or {},
                "doc_id": f"possessive-gate-{name}"}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        compile_flow(flow(name)), text, ontology=bundle.ontology.eligibility, services=services)


def outputs(state):
    ents = sorted((o.object_id, getattr(o.verdict, "type_name", None))
                  for o in state.get("admitted_entity")) if state.has("admitted_entity") else []
    rels = sorted((r["subject"], r["predicate"], r["object"])
                  for r in state.get("admitted_relationship")) if state.has("admitted_relationship") else []
    return ents, rels


def judged(state):
    return [(e.outcome, e.inputs.get("reason_code")) for e in state.signals.events
            if e.mechanism == "possessive_fixed_point" and e.inputs.get("possessed_object_id") == "default:quill"]


@pytest.fixture(scope="module")
def owned():
    return {name: run(name, _artifact(master=True), OWNED, MASTER) for name in FLOWS}


def test_a_possessed_typed_by_master_data_passes_the_gate_on_both_flows(owned):
    for name in FLOWS:
        assert judged(owned[name]) == [("applied", "possessive_fixed_point")], name
        assert ("default:pellwater corporation", "offers", "default:quill") in outputs(owned[name])[1], name
    assert outputs(owned["f"]) == outputs(owned["d"])


def test_a_member_is_snapped_once_and_before_the_votes(owned):
    for name in FLOWS:
        quill = owned[name].objects["default:quill"]
        assert [m.type_name for m in quill.markers if m.family == "master_data"] == ["COMMERCIAL_OFFERING"], name
    snaps = {name: [(e.step, e.object_id) for e in owned[name].signals.events
                    if e.mechanism == "master_data_match" and e.outcome == "applied"] for name in FLOWS}
    assert snaps["f"] == [("claim_spans", "default:quill")]
    assert snaps["d"] == [("master_data_evidence", "default:quill")]


def test_with_no_master_record_both_flows_refuse(owned):
    for name in FLOWS:
        st = run(name, _artifact(master=True), OWNED, {})
        assert judged(st) == [("refused", "possessive_not_settled_in_seat")], name
        assert not any("default:quill" in r for r in outputs(st)[1]), name


@pytest.mark.parametrize("name", FLOWS)
def test_a_refused_birth_is_withdrawn_and_nothing_seats_it(name, monkeypatch):
    if name == "f":     # the possessive bears a name on fan-out only where no model read one after it: read there, the
        _reads(monkeypatch, "Pellwater Corporation", "Orlith Corporation")          # run is cut into its names first
    on, off = run(name, _artifact(), TITLED), run(name, _artifact(marker=False), TITLED)
    assert outputs(on) == outputs(off)
    assert TITLED_ID not in on.objects
    assert TITLED_ID not in {o.object_id for o in on.get("entity_candidate")}
    assert not any(TITLED_ID in r for r in outputs(on)[1])
    assert [e.object_id for e in on.signals.events
            if e.inputs.get("reason_code") == "possessive_birth_withdrawn"] == [TITLED_ID]
