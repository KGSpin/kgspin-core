"""The list layer of a compile at schema >= 6.3.47 (FLEET-ADR-114).

WHAT IT IS. A compile is two stages, one path. Blueprint's compiler builds every non-list leaf of the
compiled bundle and reads no pack; it then makes ONE admitted call into :func:`build_list_layer`, which
adds the list layer and returns the finished compiled bundle. This module holds no field name, no domain word and no
schema knowledge: the caller passes the schema's field table (``field_types``), exactly as for
:func:`kgspin_core.compile.includes.resolve`, which this function calls.

WHAT IT WRITES (the compiled shape core reads, ``kgspin_core.flow.list_fields``):

* ``list_fields.<F>`` for every resolved field under ``vocabulary.`` — keyed by the BARE field name,
  with ``<F>__origins`` and, when a ``{not}`` removed something, ``<F>__removed`` beside it.
* A resolved field outside ``vocabulary.`` at its own dotted path (``ner_models.dependency_roles`` at schema
  6.3.48), with its origins record beside it under the same parent.
* ``compile_provenance.list_fields``: ``{files, includes, resolver}`` (the resolver record; every file with its
  sha256).
* Every INLINED site of the non-list leaves re-exploded. An inlined site is a mapping whose ``tokens``
  is a reference record ``{ref: <file>@<X.Y.Z>#<list>}`` (anchors, stoplists, negation, suppress — wherever the
  caller left one). It becomes ``{tokens: [...], source: "linguistic/vocabulary/<list path>", <adornments>}``, the
  shape and source string today's compiled bundles carry. A cue entry ``{ref: <file>@<X.Y.Z>#<list>, ...}`` (an
  element of a ``tokens`` array) keeps its keys and gets the compiled reference ``linguistic/vocabulary/<list>``
  that the cue reader resolves against ``list_fields`` at load.

TOKEN ORDER AT AN INLINED SITE. One rule, no per-site exception: a words list inlines in the
referenced list's entry order (the data carries its order: blueprint restates a list in the authored order its
inlined sites carry, I40); a legal-form list inlines each enabled entry's form then its aliases, in entry order, each
spelling once (the order today's compiled bundles carry).

KIND-LIST ORIGIN RECORDS. Beside every kind list the bundle's own ``entry_effects`` header names
(``compile.kind_lists``: today ``anchors``, ``keywords`` and ``stoplist`` of each type
(``ontology.effective_lists.<T>``) and relationship, ``relationships.<R>.cues.tokens``, ``ontology.suppress`` and
``protagonist.self_reference``; a kind a later schema adds is covered with no change), and beside EVERY list directly
under a type or a relationship (``negation``, ``positive_examples``, ``negative_examples`` …), the layer writes
``<list>__origins`` and ``<list>__removed`` in the I19 shape: one origin record ``{source, removed_by_not: false}``
per entry, parallel to the list (``source`` is the reference the bundle source wrote at an inlined site or a cue
entry, else ``inline``), and ``[]`` removed (a kind list carries no ``{not}``); an empty list gets ``[]`` and ``[]``.
Core's loader checks them as it checks a declared field's two keys (I20) and drops them before any reader
(``flow.list_fields.strip_kind_origins``), so extraction never reads them.

WHAT IT REFUSES (``ListLayerRefused``): a compiled input that still carries a pack block or a ``vocabulary``/
``list_fields`` leaf (the pack read is retired at >= 6.3.47 and this function owns the list layer); an inlined
reference to a list that is not words or legal_form; a compiled input that already carries a kind-list origin
key, or no ``entry_effects`` header. Resolver refusals (``IncludeRefused``) pass through unchanged.

Pure: no network, no clock, no environment; the same inputs give the same output.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Tuple

from kgspin_core.compile import includes as _includes
from kgspin_core.compile.kind_lists import EntryEffectsMalformed, kind_list_sites
from kgspin_core.compile.includes import (
    ORIGINS_SUFFIX,
    REMOVED_SUFFIX,
    CrossChecks,
    EntryKind,
    FieldType,
    IncludeRefused,
    _Files,
    _default_locate,
    _ref_list,
    resolve,
)

LIST_LAYER_VERSION = "1.0.0"
VOCABULARY_PREFIX = "vocabulary."
LIST_FIELDS_KEY = "list_fields"
PROVENANCE_KEY = "compile_provenance"
COMPILED_REF_PREFIX = "linguistic/vocabulary/"
#: compiled leaves the list layer owns; a caller that still writes one has read a pack (I36)
_OWNED = ("linguistic_packs", "linguistic_pack", "vocabulary", LIST_FIELDS_KEY)


class ListLayerRefused(ValueError):
    """A compiled input the list layer will not build on."""


def compiled_ref(list_name: str) -> str:
    """The compiled reference string for a referenced list: ``honorifics.titles`` ->
    ``linguistic/vocabulary/honorifics/titles`` (the source string today's compiled bundles carry)."""
    return COMPILED_REF_PREFIX + list_name.replace(".", "/")


def _list_name(ref: str) -> str:
    return ref.rsplit("#", 1)[-1]


def _inline_tokens(ref: str, files: _Files, *, where: str) -> List[str]:
    """The spellings a reference inlines at a site, in the order rule above."""
    ref, rec = _ref_list(ref, files, field=where)
    entries = rec.get("entries")
    if rec["type"] == EntryKind.WORDS.value and isinstance(entries, list):
        out = [e for e in entries if isinstance(e, str)]
    elif rec["type"] == EntryKind.LEGAL_FORM.value and isinstance(entries, list):
        out = []
        for e in entries:
            if not isinstance(e, Mapping) or e.get("enabled", True) is not True:
                continue
            out += [str(s) for s in [e.get("form"), *(e.get("aliases") or ())] if isinstance(s, str) and s]
    else:
        raise ListLayerRefused(f"{where}: {ref} is a {rec['type']} list; an inlined site takes words or legal_form")
    return list(dict.fromkeys(out))


def _is_ref_record(x: Any) -> bool:
    return isinstance(x, Mapping) and set(x) == {"ref"} and isinstance(x["ref"], str)


def _entry_source(entry: Any) -> str:
    """The reference the bundle source wrote for one kind-list entry: an inlined site's ``tokens: {ref}``, or a cue
    entry's own ``ref``; else ``inline``."""
    if not isinstance(entry, Mapping):
        return "inline"
    if _is_ref_record(entry.get("tokens")):
        return entry["tokens"]["ref"]
    ref = entry.get("ref")
    return ref if isinstance(ref, str) and "#" in ref else "inline"


def _add_kind_origins(source_compiled: Mapping[str, Any], out: MutableMapping[str, Any]) -> None:
    """Rulings I52 and I57: beside every kind list the bundle's ``entry_effects`` names
    (``compile.kind_lists``), ``<list>__origins`` (one ``{source, removed_by_not: false}`` per entry, from the
    compiled INPUT, so ``source`` is the reference the bundle source wrote) and ``<list>__removed`` (``[]``: a kind
    list carries no ``{not}``). An empty list gets ``[]`` and ``[]``."""
    if "entry_effects" not in source_compiled:
        raise ListLayerRefused("the compiled input carries no entry_effects header: the kind lists that carry origin "
                               "records are the ones it names, and a schema >= 6.3.44 bundle carries it")
    try:
        sites = list(kind_list_sites(source_compiled))
    except EntryEffectsMalformed as exc:
        raise ListLayerRefused(f"entry_effects: {exc}") from exc
    for _kind, path, parent, leaf in sites:
        where = ".".join(path + (leaf,))
        for suffix in (ORIGINS_SUFFIX, REMOVED_SUFFIX):
            if leaf + suffix in parent:
                raise ListLayerRefused(f"{where}{suffix}: the compiled input already carries a kind-list origin key; "
                                       "the list layer writes them")
        target: Any = out
        for seg in path:
            target = target[seg]
        target[leaf + ORIGINS_SUFFIX] = [{"source": _entry_source(e), "removed_by_not": False} for e in parent[leaf]]
        target[leaf + REMOVED_SUFFIX] = []


def _reexplode(node: Any, files: _Files, path: str) -> Any:
    if isinstance(node, list):
        out = []
        for i, item in enumerate(node):
            at = f"{path}[{i}]"
            if (path.endswith(".tokens") and isinstance(item, Mapping) and isinstance(item.get("ref"), str)
                    and "#" in item["ref"]):
                _ref_list(item["ref"], files, field=at)         # the cue's list must exist
                out.append({k: (compiled_ref(_list_name(v)) if k == "ref" else copy.deepcopy(v))
                            for k, v in item.items()})
            else:
                out.append(_reexplode(item, files, at))
        return out
    if not isinstance(node, Mapping):
        return copy.deepcopy(node)
    if _is_ref_record(node.get("tokens")):
        ref = node["tokens"]["ref"]
        source = compiled_ref(_list_name(ref))
        tokens = _inline_tokens(ref, files, where=path)
        rest = {k: copy.deepcopy(v) for k, v in node.items() if k not in ("tokens", "source")}
        return {"tokens": tokens, "source": source, **rest}
    return {k: _reexplode(v, files, f"{path}.{k}" if path else str(k)) for k, v in node.items()}


def _place(doc: MutableMapping[str, Any], dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    node = doc
    for part in parents:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        if not isinstance(child, MutableMapping):
            raise ListLayerRefused(f"compiled `{part}` (parent of `{dotted}`) is not a mapping")
        node = child
    node[leaf] = value


def build_list_layer(source: Mapping[str, Any], compiled: Mapping[str, Any], *, root: Path,
                     field_types: Mapping[str, FieldType], cross_checks: CrossChecks,
                     anchor_types: Optional[Mapping[str, Any]] = None,
                     expected_hashes: Optional[Mapping[str, str]] = None,
                     locate: Optional[Callable[[str, str], str]] = None) -> Dict[str, Any]:
    """The compiled bundle: ``compiled`` (every non-list leaf, from blueprint's compiler) plus the list layer
    resolved from ``source`` (the bundle source). See the module docstring. Raises :class:`ListLayerRefused` or
    :class:`IncludeRefused`; never mutates its inputs."""
    if not isinstance(compiled, Mapping):
        raise ListLayerRefused(f"the compiled input is a mapping, got {type(compiled).__name__}")
    owned = [k for k in _OWNED if k in compiled]
    if owned:
        raise ListLayerRefused(f"the compiled input carries {owned}: at schema >= 6.3.47 the compiler reads no pack "
                               "and the list layer is this function's")
    if isinstance(compiled.get(PROVENANCE_KEY), Mapping) and LIST_FIELDS_KEY in compiled[PROVENANCE_KEY]:
        raise ListLayerRefused(f"the compiled input already carries {PROVENANCE_KEY}.{LIST_FIELDS_KEY}")
    resolved = resolve(source, root=root, field_types=field_types, cross_checks=cross_checks,
                       anchor_types=anchor_types, expected_hashes=expected_hashes, locate=locate)
    files = _Files(Path(root), locate or _default_locate, expected_hashes)
    out: Dict[str, Any] = _reexplode(compiled, files, "")
    _add_kind_origins(compiled, out)
    lists: Dict[str, Any] = {}
    for name, value in resolved.fields.items():
        bare = name[len(VOCABULARY_PREFIX):] if name.startswith(VOCABULARY_PREFIX) else None
        if bare is not None:
            lists[bare] = value
            lists[bare + ORIGINS_SUFFIX] = resolved.origins[name]
            if name in resolved.removed:
                lists[bare + REMOVED_SUFFIX] = resolved.removed[name]
        else:
            _place(out, name, value)
            _place(out, name + ORIGINS_SUFFIX, resolved.origins[name])
            if name in resolved.removed:
                _place(out, name + REMOVED_SUFFIX, resolved.removed[name])
    out[LIST_FIELDS_KEY] = lists
    prov = out.setdefault(PROVENANCE_KEY, {})
    if not isinstance(prov, MutableMapping):
        raise ListLayerRefused(f"compiled `{PROVENANCE_KEY}` is not a mapping")
    files_read = dict(resolved.files)
    for ident, rec in files.read.items():
        files_read.setdefault(ident, rec)
    prov[LIST_FIELDS_KEY] = {"files": {k: files_read[k] for k in sorted(files_read)},
                             "includes": list(resolved.includes),
                             "resolver": resolved_record()}
    return out


def resolved_record() -> Dict[str, str]:
    """The resolver record's ``resolver`` entry: which core code built the layer."""
    return {"module": _includes.__name__, "version": _includes.RESOLVER_VERSION, "list_layer": LIST_LAYER_VERSION}


def inline_sites(compiled: Mapping[str, Any]) -> List[Tuple[str, str, List[str]]]:
    """``[(path, source, tokens)]`` for every inlined site of a compiled bundle (today's or the list layer's),
    for the I30 parity check."""
    out: List[Tuple[str, str, List[str]]] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, f"{path}[{i}]")
        elif isinstance(node, Mapping):
            src = node.get("source")
            if (isinstance(src, str) and src.startswith(COMPILED_REF_PREFIX) and isinstance(node.get("tokens"), list)
                    and not path.startswith(("linguistic_pack", PROVENANCE_KEY, LIST_FIELDS_KEY))):
                out.append((path, src, [t for t in node["tokens"] if isinstance(t, str)]))
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else str(k))
    walk(compiled, "")
    return out


__all__ = ["build_list_layer", "inline_sites", "compiled_ref", "ListLayerRefused", "IncludeRefused",
           "LIST_LAYER_VERSION"]
