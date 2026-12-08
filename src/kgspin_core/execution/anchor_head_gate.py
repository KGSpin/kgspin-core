"""Anchor-entry key constants — what survives of the anchor-head gate.

The anchor-head GATE (``evaluate``, ``AnchorHeadVerdict``, the layer
enumeration and its ``entity_anchor_head_enabled`` bundle read) is REMOVED
(intent record ``docs/refactor/unserved-keys/anchor_head_gate.md``). Nothing on
a v6.3 flow called it after e7a4f060; the v6.3 ``evidence_anchors`` step asserts
anchors unconditionally. What stays is the anchor ENTRY's strength-key contract,
which the scanner and the compile-time loaders share.
"""

from __future__ import annotations

from typing import Any

#: The anchor entry's assigned strength. Renamed from ``confidence`` by the v5
#: naming wave: it is a value the BUNDLE AUTHOR assigns, not
#: an estimate the engine produced. Fleet-wide rule — ``confidence`` is reserved
#: for estimates, ``*_floor`` / ``min_*`` for bounds.
ANCHOR_SIGNAL_STRENGTH_KEY = "signal_strength"
#: Pre-rename spelling. Read by nothing; detection only.
LEGACY_ANCHOR_STRENGTH_KEY = "confidence"


def normalize_anchor_entry_keys(entry: Any) -> Any:
    """Translate an anchor entry's AUTHORING key names to compiled-contract ones.

    Applies to EVERY anchor family the compiler emits — the type anchors
    (``ontology.<TYPE>.anchors``) and the relationship anchors
    (``relationships.<REL>.anchors``) alike. The two families are different dicts built by
    different code, but they share one key vocabulary, so they must share one
    translator: covering a family at a time is precisely how the v5 rename
    shipped half-migrated twice (an earlier defect, then the relationship-anchor recompile
    hazard).

    Lives beside ``ANCHOR_SIGNAL_STRENGTH_KEY`` because the module that owns the
    name is the module that should own the translation to it. A translator
    living next to one caller is a translator the next caller will not find.

    Only the strength key is translated, and only when the target is absent, so
    an entry already carrying the compiled name is passed through untouched and
    an explicit declaration is never overwritten.
    """
    if not isinstance(entry, dict):
        return entry
    if ANCHOR_SIGNAL_STRENGTH_KEY in entry or LEGACY_ANCHOR_STRENGTH_KEY not in entry:
        return entry
    out = dict(entry)
    out[ANCHOR_SIGNAL_STRENGTH_KEY] = out.pop(LEGACY_ANCHOR_STRENGTH_KEY)
    return out


__all__ = ["ANCHOR_SIGNAL_STRENGTH_KEY", "LEGACY_ANCHOR_STRENGTH_KEY", "normalize_anchor_entry_keys"]
