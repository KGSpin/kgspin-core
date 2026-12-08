"""The comparison gate over FOUR axes (PUBLISHED SEAM).

Provenance became a quadruple: code, bundle, pipeline and MASTER. Two artifacts
are comparable only on the axes a comparison's FRAME declares may differ:

* ``same`` — every axis equal;
* ``axis:<name>`` — exactly that one axis may differ (a master round is
  ``axis:master_version``; an engine parity is ``axis:code_sha``);
* ``drift`` — any difference is allowed, and the result is labelled drift with
  the differing axes named.

An artifact with no ``master_version`` compared with one that has it differs on
the master axis: absent is a value, not a wildcard. An unknown frame raises
``ValueError``. :data:`~kgspin_core.provenance.envelope.COMPARISON_TRIPLE` is
unchanged (additive); :data:`COMPARISON_AXES` is the four-axis tuple.

A downstream tuning gate calls :func:`compare_provenance` and does not re-implement it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from kgspin_core.provenance.envelope import COMPARISON_TRIPLE

__all__ = ["COMPARISON_AXES", "FRAME_SAME", "FRAME_DRIFT", "FRAME_AXIS_PREFIX",
           "compare_provenance"]

#: the comparison triple plus the master axis
COMPARISON_AXES = (*COMPARISON_TRIPLE, "master_version")
FRAME_SAME = "same"
FRAME_DRIFT = "drift"
FRAME_AXIS_PREFIX = "axis:"

_ABSENT = object()


def _axis(block: Mapping[str, Any], name: str) -> Any:
    value = block.get(name, _ABSENT) if isinstance(block, Mapping) else _ABSENT
    return _ABSENT if value is None else value


def _frame_axis(frame: str) -> Optional[str]:
    if frame in (FRAME_SAME, FRAME_DRIFT):
        return None
    if isinstance(frame, str) and frame.startswith(FRAME_AXIS_PREFIX):
        name = frame[len(FRAME_AXIS_PREFIX):]
        if name in COMPARISON_AXES:
            return name
    raise ValueError(
        f"unknown comparison frame {frame!r}: expected {FRAME_SAME!r}, {FRAME_DRIFT!r} or "
        f"'{FRAME_AXIS_PREFIX}<axis>' with <axis> in {list(COMPARISON_AXES)}")


def compare_provenance(a: Mapping[str, Any], b: Mapping[str, Any], frame: str) -> Dict[str, Any]:
    """Whether ``a`` and ``b`` (``_provenance``-shaped mappings) are comparable under ``frame``.

    Returns ``{"comparable": bool, "frame": str, "differing_axes": [...], "refusal": str | None}``.
    ``differing_axes`` lists, in :data:`COMPARISON_AXES` order, every axis whose values
    differ (an axis present on one side only differs)."""
    allowed = _frame_axis(frame)
    differing: List[str] = [name for name in COMPARISON_AXES if _axis(a, name) != _axis(b, name)]
    if frame == FRAME_DRIFT:
        return {"comparable": True, "frame": FRAME_DRIFT, "differing_axes": differing,
                "refusal": None}
    undeclared = [name for name in differing if name != allowed]
    if undeclared:
        declared = "no axis" if allowed is None else f"only {allowed!r}"
        refusal = (f"provenance differs on {undeclared} and frame {frame!r} permits {declared} "
                   f"to differ; frame the comparison (e.g. 'axis:{undeclared[0]}') or label it "
                   f"'{FRAME_DRIFT}'")
        return {"comparable": False, "frame": frame, "differing_axes": differing,
                "refusal": refusal}
    return {"comparable": True, "frame": frame, "differing_axes": differing, "refusal": None}
