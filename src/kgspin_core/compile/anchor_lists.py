"""Which list an anchor entry came from: told by CONTENT, never by the ``source`` string alone (BUG-967, BUG-968).

WHY. A compiled bundle that REFERENCES a list inlines it at the anchor site with the provenance string
``source: linguistic/vocabulary/<list>`` (the list layer). A bundle that INLINES its lists in the bundle
source (lorem v31) writes the same tokens with ``source: literal``. Every reader that asked "is this the legal-form
anchor?" or "whose ``adjacency_requires`` applies here?" through the source string went blind on the second kind.
The answer is the same for both when the list is told by its VALUE, as the list layer itself identifies an inlined
site: the site carries the referenced list WHOLE (every enabled spelling, each once), so an entry came from a list
exactly when its tokens, as a set, are that list's spellings.

THE RULE (:func:`anchor_lists`).

* A ``source`` that names a list (a compiled reference ``linguistic/vocabulary/<...>/<list>``, or a reference
  ``<file>@<X.Y.Z>#<list>``) answers by its name: the fast path, the same answer the readers gave before.
* Otherwise, by value: every candidate list whose spellings, as a set, equal the entry's tokens. A strict subset is
  not the list ("corp" alone is not the legal-form list; one honorific is not the honorifics list): an inlined site
  never carries part of a list.
* The caller passes the candidate lists it asks about, so this module holds no list name and reads no bundle. A
  list with no list field (the cue words, retired as a field) can be told only by its name.

Pure: no bundle, no I/O; the same inputs give the same answer.
"""
from __future__ import annotations

from typing import Any, FrozenSet, Iterable, List, Mapping

#: the provenance prefix the list layer writes at an inlined site (``compile.list_layer.COMPILED_REF_PREFIX``'s root)
_COMPILED_SOURCE_ROOT = "linguistic/"

__all__ = ["anchor_lists", "legal_form_spellings", "source_list"]


def source_list(source: Any) -> str:
    """The list an anchor's ``source`` NAMES, or ``""`` when it names none (``literal``, absent, anything else).

    A reference names the list after ``#``; a compiled reference names it by its last path segment
    (``linguistic/vocabulary/honorifics/suffixes`` -> ``suffixes``)."""
    text = str(source or "").strip()
    if "#" in text:
        return text.rsplit("#", 1)[-1]
    if text.startswith(_COMPILED_SOURCE_ROOT):
        return text.rsplit("/", 1)[-1]
    return ""


def legal_form_spellings(raw: Any) -> List[str]:
    """The spellings a legal-form list inlines at a site (the list layer's order rule): each ENABLED entry's form,
    then its aliases, each spelling once. ``raw`` is the compiled field value (a list of entries); a parsed
    ``LegalForms`` (``spellings()``) or a plain list of spellings is taken as it is."""
    spellings = getattr(raw, "spellings", None)
    if callable(spellings):
        return [str(s) for s in spellings()]
    out: List[str] = []
    for e in raw or ():
        if isinstance(e, str):
            out.append(e)
        elif isinstance(e, Mapping) and e.get("enabled", True) is True:
            out += [s for s in [e.get("form"), *(e.get("aliases") or ())] if isinstance(s, str) and s]
    return list(dict.fromkeys(out))


def _token_set(tokens: Iterable[Any]) -> FrozenSet[str]:
    return frozenset(t.strip() for t in tokens if isinstance(t, str) and t.strip())


def anchor_lists(entry: Any, lists: Mapping[str, Iterable[Any]]) -> FrozenSet[str]:
    """The list(s) the anchor ``entry`` came from: the one its ``source`` names, else (by value) every list in
    ``lists`` (``{name: spellings}``) whose spellings, as a set, are the entry's tokens. Empty when none."""
    if not isinstance(entry, Mapping):
        return frozenset()
    named = source_list(entry.get("source"))
    if named:
        return frozenset({named})
    tokens = entry.get("tokens")
    have = _token_set([tokens] if isinstance(tokens, str) else (tokens or ()))
    if not have:
        return frozenset()
    return frozenset(str(name) for name, values in (lists or {}).items()
                     if _token_set(values or ()) == have)
