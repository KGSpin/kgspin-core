"""A relationship is directed or undirected BY DEFINITION.

THE ONE SHARED HELPER: every reader that has to put
the two endpoints of an UNDIRECTED edge in order — core's ``admit``, the
agentic path, a scorer's gold key, a consumer's store — calls
:func:`canonical_pair` here, so two readers can never disagree about which
endpoint is first. Pure functions, no core imports, safe to vendor.

THE ORDER: "a strict, platform-independent byte-wise
lexicographic sort of the resolved identity id (UTF-8 bytes), then of the
surface (NFC-normalised UTF-8 bytes)". Python compares ``bytes`` as unsigned
octets, lexicographically — exactly that sort, on every platform, with no
locale and no collation table. The identity id is compared as the bytes it IS
(identity resolution decides what an identity is; this helper never re-keys
one); only the surface tie-break is NFC-normalised, so two spellings of one
surface that differ by composition order sort as one.

THE DECLARATION (schema 6.3.27, ``relationships.<REL>.direction``):
``directed | undirected``. ``symmetric`` is the deprecated alias for ONE schema
version (6.3.27): ``true`` -> ``undirected``, ``false`` -> ``directed``. A
predicate declaring neither is ``directed`` — every artifact compiled before
6.3.27 that never wrote ``symmetric: true`` reads exactly as it did. Core names
no predicate: which predicates are undirected is the artifact's to say.
"""

from __future__ import annotations

import unicodedata
from typing import Any, Iterable, Mapping, Optional, Tuple

__all__ = [
    "DIRECTION_KEY", "ALIAS_KEY", "DIRECTED", "UNDIRECTED", "VALUES",
    "SOURCE_DIRECTION", "SOURCE_ALIAS", "SOURCE_ABSENT", "ALIAS_DEPRECATION",
    "DirectionDefect", "declared_direction", "endpoint_sort_key", "canonical_pair",
    "undirected_predicates", "undirected_in_artifact", "edge_key", "unordered_key",
]

#: The schema's field and its one-version alias (schema 6.3.27).
DIRECTION_KEY = "direction"
ALIAS_KEY = "symmetric"
DIRECTED = "directed"
UNDIRECTED = "undirected"
VALUES = (DIRECTED, UNDIRECTED)

#: Where a predicate's direction was read from — carried on every ledger record
#: that reads it, so "declared undirected" and "aliased undirected" never look alike.
SOURCE_DIRECTION = "direction"
SOURCE_ALIAS = "symmetric_alias"
SOURCE_ABSENT = "absent_default_directed"

#: The deprecation line, emitted once per artifact load that leans on the alias.
ALIAS_DEPRECATION = (
    "DEPRECATED: relationships.<REL>.symmetric is the one-version alias of "
    "relationships.<REL>.direction (schema 6.3.27); it is "
    "refused from 6.3.28. Write `direction: undirected` (symmetric: true) or "
    "`direction: directed` (symmetric: false)")

_ALIAS_MAP = {True: UNDIRECTED, False: DIRECTED}


class DirectionDefect(ValueError):
    """A predicate's direction declaration that cannot be read (bad value,
    non-boolean alias, or ``direction`` and ``symmetric`` disagreeing)."""


def declared_direction(spec: Mapping[str, Any]) -> Tuple[str, str]:
    """``(direction, source)`` of one predicate's compiled spec.

    ``direction`` wins when present; the ``symmetric`` alias is read only when
    ``direction`` is absent; neither is ``directed`` (the pre-6.3.27 reading).
    Refuses — never coerces — a value outside the enum, a non-boolean alias, and
    a ``direction`` the alias beside it contradicts: an undirected predicate is
    written once in canonical order, so a guessed value changes which edges exist.
    """
    has_dir, has_alias = DIRECTION_KEY in spec, ALIAS_KEY in spec
    value, alias = spec.get(DIRECTION_KEY), spec.get(ALIAS_KEY)
    if has_alias and not isinstance(alias, bool):
        raise DirectionDefect(
            f"`{ALIAS_KEY}` is {alias!r}; the deprecated alias is a boolean "
            f"(true -> {UNDIRECTED}, false -> {DIRECTED})")
    if has_dir:
        if not (isinstance(value, str) and value in VALUES):
            raise DirectionDefect(
                f"`{DIRECTION_KEY}` is {value!r}; the schema declares exactly {list(VALUES)}")
        if has_alias and _ALIAS_MAP[alias] != value:
            raise DirectionDefect(
                f"`{DIRECTION_KEY}: {value}` and `{ALIAS_KEY}: {str(alias).lower()}` "
                f"(which means `{DIRECTION_KEY}: {_ALIAS_MAP[alias]}`) disagree; one "
                f"predicate has one direction")
        return value, SOURCE_DIRECTION
    if has_alias:
        return _ALIAS_MAP[alias], SOURCE_ALIAS
    return DIRECTED, SOURCE_ABSENT


def endpoint_sort_key(identity_id: Any, surface: Optional[str] = None) -> Tuple[bytes, bytes]:
    """The canonical sort key of one endpoint: ``(id UTF-8 bytes, NFC surface UTF-8 bytes)``."""
    return (str(identity_id).encode("utf-8"),
            unicodedata.normalize("NFC", str(surface or "")).encode("utf-8"))


def canonical_pair(a: Tuple[Any, Optional[str]], b: Tuple[Any, Optional[str]]
                   ) -> Tuple[Tuple[Any, Optional[str]], Tuple[Any, Optional[str]], bool]:
    """Place two ``(identity_id, surface)`` endpoints in canonical order.

    Returns ``(first, second, swapped)``; ``swapped`` is True when ``b`` sorts
    strictly before ``a``. Whenever the two sort keys differ,
    ``canonical_pair(x, y)`` and ``canonical_pair(y, x)`` return the same
    ``(first, second)``. Equal keys (one identity id, one NFC surface) keep the
    given order — the two endpoints are then indistinguishable by everything
    the order is defined on, and the edge written (identity ids) is the same.
    """
    if endpoint_sort_key(*b) < endpoint_sort_key(*a):
        return b, a, True
    return a, b, False


def undirected_predicates(bundle: Any) -> frozenset:
    """The predicates a ``NativeBundle`` declares undirected — read from the artifact
    through its ``relationships`` view, never listed in code."""
    return frozenset(str(name) for name, rel in bundle.relationships.items()
                     if rel.direction == UNDIRECTED)


def undirected_in_artifact(artifact: Mapping[str, Any]) -> frozenset:
    """The same set from a plain compiled-artifact mapping (``{"relationships": {name:
    spec}}``) — the form a scorer or a consumer holds without loading core's bundle.
    One reading (:func:`declared_direction`), so both forms always agree."""
    return frozenset(str(name) for name, spec in artifact["relationships"].items()
                     if declared_direction(spec)[0] == UNDIRECTED)


def edge_key(predicate: str, subject: Any, obj: Any, undirected: Iterable[str] = ()) -> str:
    """The edge's identity: ``predicate|subject|object``, endpoints canonical-ordered
    (by identity id bytes) when ``predicate`` is undirected. Both orders of an
    undirected proposal have ONE key — the dedupe key."""
    s, o = str(subject), str(obj)
    if predicate in set(undirected):
        (s, _), (o, _), _ = canonical_pair((s, None), (o, None))
    return f"{predicate}|{s}|{o}"


def unordered_key(subject: Any, predicate: str, obj: Any,
                  undirected: Iterable[str] = ()) -> Tuple[Any, str, Any]:
    """A ``(subject, predicate, object)`` key that compares an undirected fact as an
    UNORDERED pair (gold and scorers key undirected facts by the sorted
    pair); a directed fact keeps its order."""
    if predicate in set(undirected):
        (subject, _), (obj, _), _ = canonical_pair((subject, None), (obj, None))
    return subject, predicate, obj
