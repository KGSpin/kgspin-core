"""The titles and name endings a run reads as standing beside a person's name, not in it."""

from __future__ import annotations

from typing import List, Set


def get_bundle_honorifics(bundle) -> List[str]:
    """``vocabulary.honorifics`` in the declared order, each entry once whatever its case."""
    seen_lower: Set[str] = set()
    out: List[str] = []
    for h in map(str, bundle.lists.require("honorifics", reader="get_bundle_honorifics") or ()):
        if h and h.lower() not in seen_lower:
            seen_lower.add(h.lower())
            out.append(h)
    return out
