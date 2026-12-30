"""Where a compiled bundle's kind lists sit:, extending I52.

THE RULE. The kind lists that carry origin records (``<list>__origins`` / ``<list>__removed`` beside the list) are
exactly the lists the bundle's own ``entry_effects`` header names: every ``kinds[].paths`` entry of every kind. A
kind a later schema adds is covered with no change here. This module holds no kind name and no field name.

THE ONE TRANSLATION. ``entry_effects`` paths are written in the bundle SOURCE's terms. They map to the compiled
bundle one to one, with one structural exception the compiled form makes: the source's type hierarchy
(``ontology.<SPACY_TYPE>.<kind>``, ``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.<kind>``) is flattened into
``ontology.effective_lists.<TYPE>.<kind>``, one entry per type. Every other path is the compiled path, each
``<PLACEHOLDER>`` segment standing for every key of the mapping at that level
(``relationships.<REL_NAME>.cues.tokens``, ``ontology.suppress``, ``protagonist.self_reference``).

EVERY LIST OF A TYPE OR A RELATIONSHIP. Beyond the kinds the header names, every
list value directly under ``ontology.effective_lists.<TYPE>`` and ``relationships.<REL_NAME>`` carries origin records
too (``negation``, ``negative_examples``, ``positive_examples`` …): F9 reads the record of any list a proposal can
target. Those sites carry the kind ``list``. A key is a list by its VALUE, so no key name is written here either.

Pure: no I/O; the same bundle gives the same sites, in document order.
"""
from __future__ import annotations

from typing import Any, Iterator, List, Mapping, Optional, Tuple

#: the compiled parent of every per-type kind list (the source's type hierarchy, flattened)
EFFECTIVE_LISTS = ("ontology", "effective_lists")
#: I62: the parents whose children (types, relationships) carry origin records beside EVERY list they hold
EVERY_LIST_PARENTS = (EFFECTIVE_LISTS, ("relationships",))
#: the kind of a site that I62 adds (a list no entry_effects kind names)
EVERY_LIST_KIND = "list"
_SUFFIXES = ("__origins", "__removed")


def _is_placeholder(segment: str) -> bool:
    return len(segment) > 2 and segment.startswith("<") and segment.endswith(">")


class EntryEffectsMalformed(ValueError):
    """The bundle's ``entry_effects`` header is not ``{kinds: [{kind, paths: [str, ...]}, ...]}``."""


def compiled_patterns(entry_effects: Any) -> List[Tuple[str, Tuple[str, ...]]]:
    """``[(kind, compiled path segments)]`` for every path of every kind, in header order, de-duplicated. A
    placeholder segment stays a placeholder (it matches any key). Raises :class:`EntryEffectsMalformed`."""
    if not isinstance(entry_effects, Mapping) or not isinstance(entry_effects.get("kinds"), list):
        raise EntryEffectsMalformed(f"entry_effects must be {{kinds: [...]}}, got {type(entry_effects).__name__}")
    out: List[Tuple[str, Tuple[str, ...]]] = []
    for i, kind in enumerate(entry_effects["kinds"]):
        if not isinstance(kind, Mapping) or not isinstance(kind.get("kind"), str) \
                or not isinstance(kind.get("paths"), list) or not all(isinstance(p, str) for p in kind["paths"]):
            raise EntryEffectsMalformed(f"entry_effects.kinds[{i}] must be {{kind: str, paths: [str, ...]}}")
        for path in kind["paths"]:
            parts = tuple(path.split("."))
            if len(parts) >= 3 and parts[0] == EFFECTIVE_LISTS[0] and _is_placeholder(parts[1]):
                tail = parts[3:] if _is_placeholder(parts[2]) else parts[2:]        # the list, or a list inside a block
                parts = EFFECTIVE_LISTS + ("<TYPE>",) + tail
            pair = (kind["kind"], parts)
            if pair not in out:
                out.append(pair)
    return out


def kind_parents(compiled: Mapping[str, Any], entry_effects: Optional[Any] = None
                 ) -> Iterator[Tuple[str, Tuple[str, ...], Mapping[str, Any], str]]:
    """``(kind, parent path, parent mapping, list key)`` for every mapping a kind path reaches, whether or not the
    list key is present in it. ``entry_effects`` defaults to the bundle's own header. Header then document order."""
    effects = compiled.get("entry_effects") if entry_effects is None else entry_effects
    for kind, parts in compiled_patterns(effects):
        *parents, leaf = parts
        frontier: List[Tuple[Tuple[str, ...], Any]] = [((), compiled)]
        for seg in parents:
            nxt: List[Tuple[Tuple[str, ...], Any]] = []
            for path, node in frontier:
                if _is_placeholder(seg):
                    nxt += [(path + (str(k),), v) for k, v in node.items() if isinstance(v, Mapping)]
                elif isinstance(node.get(seg), Mapping):
                    nxt.append((path + (seg,), node[seg]))
            frontier = nxt
        for path, node in frontier:
            yield kind, path, node, leaf
    # I62: every list directly under each type and relationship (in document order)
    for base in EVERY_LIST_PARENTS:
        node: Any = compiled
        for seg in base:
            node = node.get(seg) if isinstance(node, Mapping) else None
        if not isinstance(node, Mapping):
            continue
        for name, spec in node.items():
            if not isinstance(spec, Mapping):
                continue
            for key, value in spec.items():
                if isinstance(key, str) and isinstance(value, list) and not key.endswith(_SUFFIXES):
                    yield EVERY_LIST_KIND, base + (str(name),), spec, key


def kind_list_sites(compiled: Mapping[str, Any],
                    entry_effects: Optional[Any] = None) -> Iterator[Tuple[str, Tuple[str, ...], Mapping[str, Any], str]]:
    """The :func:`kind_parents` whose list is PRESENT (a list value, possibly empty; an absent key or ``null`` is no
    list), each site once."""
    seen = set()
    for kind, path, node, leaf in kind_parents(compiled, entry_effects):
        if isinstance(node.get(leaf), list) and (path, leaf) not in seen:
            seen.add((path, leaf))
            yield kind, path, node, leaf


def kind_list_keys(compiled: Mapping[str, Any], entry_effects: Optional[Any] = None) -> List[str]:
    """The dotted path of every kind list present (``relationships.offers.cues.tokens``): what a comparator treats as
    a list carrier, with its ``__origins`` / ``__removed`` beside it."""
    return [".".join(path + (leaf,)) for _, path, _, leaf in kind_list_sites(compiled, entry_effects)]


__all__ = ["EntryEffectsMalformed", "compiled_patterns", "kind_parents", "kind_list_sites", "kind_list_keys"]
