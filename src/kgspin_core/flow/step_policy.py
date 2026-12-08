"""Reading a flow step's ``policy:`` — the pipeline's half of the placement rule.

rows **F3** (the fan-out confidence floor),
**F4** (``clean_candidates.policy.sieves``) and **F8** (the fan-out caps).

THE RULE THIS SEAM EXISTS TO KEEP
----------------------------------
SPEC §A: a value that varies with neither the corpus template nor the domain is
an **algorithmic constant** and belongs to the PIPELINE step, not to a bundle
attribute. Before this sprint the fan-out caps were ``FanOutConfig`` /
``ScoringConfig`` literals in the engine with ``fan_out_*`` bundle overrides —
so the same number had two homes and neither was the flow. F8's acceptance bar
is that *no knob literal remains in engine code*, and that is only achievable if
reading a policy value can return "the flow did not declare one" as a first-class
answer rather than as a default.

Hence :class:`PolicyRead`, and hence :func:`policy_value` having no ``default``
parameter at all. A caller writes:

    cut = policy_value(step, "top_k")
    if cut.present:
        ...apply the cap, and ledger it with cut.policy_key / cut.value...

and an absent entry leaves the code path it guards untouched — which is AC-6
arm C stated as an API: *no behaviour change without a declared field*.

``policy_key`` is the string the ledger carries (contract 1.3, F14). It is
fully qualified — ``scan_relationship_signals.policy.window_tokens`` — because
the same entry name appears on several capabilities and a bare ``top_k`` in a
ledger cannot be joined back to the step that used it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

__all__ = ["PolicyRead", "policy_value", "policy_key_for", "declared_policy"]


@dataclass(frozen=True)
class PolicyRead:
    """One policy lookup: whether the flow declared it, and what it said.

    ``present`` is the load-bearing field. ``value`` is ``None`` when absent,
    and a caller must never read it without checking ``present`` first: ``None``
    is also a legal declared value for an entry whose type admits it, and
    conflating "not declared" with "declared as nothing" is precisely the
    confusion the ``fan_out_*`` bundle overrides had.
    """

    policy_key: str
    present: bool
    value: Any = None

    def __bool__(self) -> bool:
        return self.present

    def ledger_inputs(self, **extra: Any) -> dict:
        """The contract-1.3 structured input for an event citing this read."""
        from kgspin_core.provenance.ledger_contract import input_provenance

        return {**input_provenance(policy_key=self.policy_key, value_used=self.value),
                **extra}


def policy_key_for(step: Any, name: str) -> str:
    """``<capability>.policy.<dotted name>`` — the ledger's join key."""
    capability = getattr(step, "capability", None)
    cap_name = getattr(capability, "name", None) or str(step)
    return f"{cap_name}.policy.{name}"


def policy_value(step: Any, name: str) -> PolicyRead:
    """Read one declared policy entry off a compiled step.

    Raises when the capability does not DECLARE the entry: that is a coding
    error in the handler (it asked for a policy its own registry entry does not
    list), and it must fail at the first run rather than read as "the flow
    declared nothing" forever after. A flow that simply omits a declared entry
    is the ordinary case and returns ``present=False``.
    """
    capability = getattr(step, "capability", None)
    declared = getattr(capability, "policy", None) or {}
    if name not in declared:
        raise KeyError(
            f"{getattr(capability, 'name', step)!r} reads policy entry "
            f"{name!r} but its registry entry declares "
            f"{sorted(declared) or '[]'}. A handler may only read a policy its "
            f"capability declares — otherwise a flow could never set it and the "
            f"read would be indistinguishable from an undeclared flow."
        )
    block: Mapping[str, Any] = getattr(step, "step_policy", None) or {}
    key = policy_key_for(step, name)
    if name not in block:
        return PolicyRead(policy_key=key, present=False)
    return PolicyRead(policy_key=key, present=True, value=block[name])


def declared_policy(step: Any) -> dict:
    """Everything the flow wrote on this step, for a summary ledger event.

    Used once per step that takes policy, so a run's ledger states the
    pipeline constants it ran under even when none of them bound anything —
    a cap that never cut and a cap that was never set must not read the same.
    """
    block: Mapping[str, Any] = getattr(step, "step_policy", None) or {}
    return {policy_key_for(step, k): v for k, v in block.items()}


def optional_float(step: Any, name: str) -> Optional[float]:
    """Convenience for a numeric entry; ``None`` when the flow declared none."""
    read = policy_value(step, name)
    return None if not read.present else float(read.value)


def optional_int(step: Any, name: str) -> Optional[int]:
    read = policy_value(step, name)
    return None if not read.present else int(read.value)
