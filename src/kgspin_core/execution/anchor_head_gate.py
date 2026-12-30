"""The anchor entry's strength key — what survives of the anchor-head gate.

The anchor-head GATE (``evaluate``, ``AnchorHeadVerdict``, the layer
enumeration and its ``entity_anchor_head_enabled`` bundle read) is REMOVED. Nothing on
a v6.3 flow called it after e7a4f060; the v6.3 ``evidence_anchors`` step asserts
anchors unconditionally. What stays is the anchor ENTRY's strength-key contract,
which the scanner and the compile-time loaders share.
"""

from __future__ import annotations

#: The anchor entry's assigned strength: a value the BUNDLE AUTHOR assigns, not
#: an estimate the engine produced. Fleet-wide rule — ``confidence`` is reserved
#: for estimates, ``*_floor`` / ``min_*`` for bounds.
ANCHOR_SIGNAL_STRENGTH_KEY = "signal_strength"

__all__ = ["ANCHOR_SIGNAL_STRENGTH_KEY"]
