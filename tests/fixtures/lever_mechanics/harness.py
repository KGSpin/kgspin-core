"""Full-pipeline harness for.

The artifact and the flows are the unread-levers probe's (``tests/fixtures/
unread_levers/synthetic.py``), BUILT IN TEST CODE — no generated file is
vendored. Each test edits the one field its mechanism reads, so a before/after
is a one-field difference. Every surface name is fabricated.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional

from tests.fixtures.unread_levers.synthetic import build_artifact, flow


def artifact(edit: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """The probe artifact, with ``edit`` applied in place."""
    data = build_artifact()
    if edit is not None:
        edit(data)
    return data


def probe_flow(name: str, quorum: Optional[int] = None) -> Dict[str, Any]:
    """Probe flow ``name``; ``quorum`` overrides observe_type's quorum_min_families."""
    out = copy.deepcopy(flow(name))
    if quorum is not None:
        for step in out["flow"]:
            if step.get("step") == "observe_type":
                step["policy"]["quorum_min_families"] = quorum
    return out


def run(flow_def: Dict[str, Any], data: Dict[str, Any], text: str,
        main_entity: str = "Pellwater Corporation"):
    """Run ``flow_def`` over ``text`` end to end; return the final FlowState."""
    from kgspin_core.algebra import Calibrator
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.compiler import compile_flow
    from kgspin_core.flow.executor import Executor
    from kgspin_core.flow.native_bundle import NativeBundle
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS

    bundle = NativeBundle(data)
    weights = {n: s.evidence_weights for n, s in bundle.ontology.items()
               if s.evidence_weights is not None}
    services = {"bundle": bundle,
                "calibrator": Calibrator(
                    weights, type_paths={n: s.key_path for n, s in bundle.ontology.items()}),
                "main_entity": main_entity, "genre": None, "master_data": {},
                "doc_id": "fixwin-b-probe"}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        compile_flow(flow_def), text, ontology=bundle.ontology.eligibility, services=services)


def events(state, mechanism: Optional[str] = None, step: Optional[str] = None) -> List[Any]:
    return [e for e in state.signals.events
            if (mechanism is None or e.mechanism == mechanism)
            and (step is None or e.step == step)]


def edges(state) -> List[tuple]:
    return sorted((r["subject"], r["predicate"], r["object"])
                  for r in state.get("admitted_relationship"))


def admitted(state) -> Dict[str, Optional[str]]:
    return {o.object_id: (o.verdict.type_name if o.verdict and o.verdict.typed else None)
            for o in state.get("admitted_entity")}


def keys_of(event) -> List[str]:
    """Every bundle key one event names: its home and its extra reads."""
    inputs = event.inputs or {}
    out = [inputs["bundle_key"]] if inputs.get("bundle_key") else []
    out += [r["bundle_key"] for r in inputs.get("reads") or ()]
    return out
