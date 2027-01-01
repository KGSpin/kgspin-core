"""The precision settings of one relationship, read from the two levels a bundle writes them at.

``relationship_defaults.precision`` states them once for every relationship. ``relationships.<REL>.precision`` writes only
what differs, of the keys the schema lets a relationship write: each takes the place of the bundle-wide one, a list
included (it replaces the bundle-wide list, it is not added to it). A key written at neither level is missing, and
nothing is supplied for it.

The bundle compiler and the engine's loader both read the settings here, so they cannot disagree about a value.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

DEFAULTS, RELATIONSHIPS, PRECISION = "relationship_defaults", "relationships", "precision"
#: the compiler's records beside a list it resolved: which file each entry came from, and what was taken out
_RECORDS = ("__origins", "__removed")


def _levers(block: Any, where: str) -> Dict[str, Dict[str, Any]]:
    """lever -> its written keys; a null is not written."""
    if block is None:
        return {}
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} is {block!r}, not a mapping of levers")
    out: Dict[str, Dict[str, Any]] = {}
    for lever, raw in block.items():
        if raw is not None and not isinstance(raw, Mapping):
            raise ValueError(f"{where}.{lever} is {raw!r}, not a mapping of its settings")
        out[str(lever)] = {k: v for k, v in (raw or {}).items() if v is not None and not str(k).endswith(_RECORDS)}
    return out


def _own(doc: Mapping[str, Any], relationship: str) -> Dict[str, Dict[str, Any]]:
    spec = (doc.get(RELATIONSHIPS) or {}).get(relationship)
    return _levers(spec.get(PRECISION) if isinstance(spec, Mapping) else None, f"{RELATIONSHIPS}.{relationship}.{PRECISION}")


def of_relationship(doc: Mapping[str, Any], relationship: str) -> Dict[str, Dict[str, Any]]:
    """lever -> settings, as ``relationship`` reads them; ``{}`` where neither level writes any."""
    shared = _levers((doc.get(DEFAULTS) or {}).get(PRECISION), f"{DEFAULTS}.{PRECISION}")
    own = _own(doc, relationship)
    return {lever: {**shared.get(lever, {}), **own.get(lever, {})} for lever in {**shared, **own}}


def with_precision(doc: Mapping[str, Any], relationship: str, spec: Any) -> Any:
    """``spec`` (the relationship's body) with the precision settings it reads; unchanged where there are none."""
    read = of_relationship(doc, relationship)
    return {**(spec if isinstance(spec, Mapping) else {}), PRECISION: read} if read else spec


def where_written(doc: Mapping[str, Any], relationship: Optional[str], leaf: str = "") -> str:
    """The path in the bundle of the precision setting ``leaf`` (``<lever>.<key>``) that ``relationship`` reads: its own
    where it writes the key, else the bundle-wide one. Without a leaf, the relationship's own block."""
    if not relationship:
        return RELATIONSHIPS                             # no relationship: the section, never a template
    own = f"{RELATIONSHIPS}.{relationship}.{PRECISION}"
    if not leaf:
        return own
    lever, _, key = leaf.partition(".")
    shared = _levers((doc.get(DEFAULTS) or {}).get(PRECISION), f"{DEFAULTS}.{PRECISION}")
    if key in shared.get(lever, {}) and key not in _own(doc, relationship).get(lever, {}):
        own = f"{DEFAULTS}.{PRECISION}"
    return f"{own}.{leaf}"
