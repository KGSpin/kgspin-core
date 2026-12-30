"""A flow, or one step of a flow, built by hand, with every setting a flow must write.

The flow compiler refuses a flow that leaves out a required knob, and the engine supplies none. A test names the knobs
it is about; the rest are the registry's starting values, as the bootstrap writes them into a new flow.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Mapping

from kgspin_core.capabilities._types import Capability
from kgspin_core.capabilities.registry import CAPABILITIES
from kgspin_core.flow.compiler import CompiledStep

from tests._ner_models_double import unnamed_models, with_models


def _started(capability: Capability, written: Mapping[str, Any]) -> Dict[str, Any]:
    """The starting value of each required knob ``written`` leaves out."""
    return {name: copy.deepcopy(spec.bootstrap) for name, spec in capability.knobs.items()
            if name not in written and (spec.required or spec.required_with in written) and spec.bootstrap is not None}


def compiled_step(index: int, capability: Capability, tags: tuple, knobs: Mapping[str, Any], **kw: Any) -> CompiledStep:
    return CompiledStep(index, capability, tags, {**_started(capability, knobs), **unnamed_models(capability, knobs), **knobs}, **kw)


def with_starting_knobs(flow: Mapping[str, Any]) -> Dict[str, Any]:
    """A copy of the flow document with a starting value for every knob its steps leave out, and the shipped flows'
    models wherever a step must name one."""
    out = copy.deepcopy(dict(flow))
    chain = list((out.get("thresholds") or {}).get("threshold_hierarchy") or ())
    for step in out["flow"]:
        new = _started(CAPABILITIES[step["step"]], step)
        step.update(new)
        chain += [n for n in new if n.endswith(("_floor", "_threshold")) and n not in chain]
    out = with_models(out)
    if chain:
        out["thresholds"] = {**(out.get("thresholds") or {}), "threshold_hierarchy": chain}
    return out
