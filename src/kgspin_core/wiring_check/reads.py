"""Which keys of a bundle the engine asks for, seen while it loads one and runs on it.

``recording`` wraps every mapping of a bundle as the loader builds it, so that each ``get``, ``[...]`` and ``in`` leaves
the schema path it asked for. A key the schema does not declare is an engine read no bundle can answer; a schema field
nobody asks for is a setting no code reads. What a reader copies before it looks is seen for the copy's inner mappings
and not for its own keys.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Set, Tuple

from kgspin_core.capabilities import declared_keys

Path = Tuple[str, ...]


@dataclass
class Reads:
    #: the path of every declared key that was asked for, a chosen name as ``*``
    declared: Set[Path] = field(default_factory=set)
    #: the path of every key that was asked for and nothing declares
    undeclared: Set[Path] = field(default_factory=set)

    def slots(self, slots: Iterable[str]) -> Set[str]:
        """The schema fields among ``slots`` that were asked for."""
        by_path = {tuple("*" if part.startswith("<") else part for part in slot.split("/")): slot for slot in slots}
        return {by_path[p] for p in self.declared if p in by_path}


class _Seen(dict):
    """A mapping that notes each key it is asked for, at its own schema path."""

    __slots__ = ("_at", "_node", "_reads")

    def _note(self, key: Any) -> None:
        if not isinstance(key, str):
            return
        node = self._node
        if key in node:
            self._reads.declared.add((*self._at, key))
        elif "*" in node:
            self._reads.declared.add((*self._at, "*"))
        elif not key.endswith(("__origins", "__removed")):
            self._reads.undeclared.add((*self._at, key))

    def get(self, key: Any, default: Any = None) -> Any:
        self._note(key)
        return dict.get(self, key, default)

    def __getitem__(self, key: Any) -> Any:
        self._note(key)
        return dict.__getitem__(self, key)

    def __contains__(self, key: Any) -> bool:
        self._note(key)
        return dict.__contains__(self, key)

    def __deepcopy__(self, memo: Dict[int, Any]) -> "_Seen":
        return _wrap(dict(self), self._node, self._at, self._reads)

    def __reduce__(self):
        return dict, (dict(self),)


def _wrap(value: Any, node: Any, at: Path, reads: Reads) -> Any:
    if not isinstance(node, Mapping):
        return value
    if isinstance(value, list):
        return [_wrap(item, node, at, reads) for item in value]
    if not isinstance(value, dict):
        return value
    out = _Seen()
    out._at, out._node, out._reads = at, node, reads
    for key, child in dict.items(value):
        inner, name = (node[key], key) if key in node else (node.get("*"), "*")
        dict.__setitem__(out, key, _wrap(child, inner, (*at, name), reads))
    return out


def _loaded_shape() -> Dict[str, Any]:
    """The declared keys in the shape the loader gives them: a type's settings under ``ontology.types``."""
    keys = declared_keys.compiled_keys()
    of_type = {**keys["ontology"]["effective_lists"]["*"], "evidence_weights": keys["evidence_weights"]["*"]}
    provenance = dict.fromkeys(("artifact", "artifact_format", "bundle_schema_version", "evidence_weights_basis"))
    return {**keys, "ontology": {"types": {"*": of_type}, "tiers": None, "suppress": keys["ontology"]["suppress"]},
            "compile_provenance": None, **provenance}


#: where the two shapes the engine reads a bundle in write a schema path another way
_AS_SCHEMA = (
    (("ontology", "types", "*"), ("ontology", "*", "*")),
    (("ontology", "effective_lists", "*"), ("ontology", "*", "*")),
    (("evidence_weights", "*"), ("ontology", "*", "*", "evidence_weights")),
    (("list_fields",), ("vocabulary",)),
)


def _schema_path(path: Path) -> Path:
    for ours, schemas in _AS_SCHEMA:
        if path[:len(ours)] == ours:
            return (*schemas, *path[len(ours):])
    return path


@contextmanager
def recording(reads: Optional[Reads] = None) -> Iterator[Reads]:
    """Every bundle loaded inside notes what the engine asks it for; the paths are the schema's when it ends."""
    from kgspin_core.flow import native_bundle

    seen, out = Reads(), reads if reads is not None else Reads()
    stripped, shape = native_bundle.strip_kind_origins, native_bundle._token_lists

    def compiled(node: Any) -> Any:
        return _wrap(stripped(node), declared_keys.compiled_keys(), (), seen)

    def shaped(node: Any) -> Any:
        # the function calls itself by its name: only the whole bundle is wrapped
        native_bundle._token_lists = shape
        try:
            return _wrap(shape(node), _loaded_shape(), (), seen)
        finally:
            native_bundle._token_lists = shaped

    native_bundle.strip_kind_origins, native_bundle._token_lists = compiled, shaped
    try:
        yield out
    finally:
        native_bundle.strip_kind_origins, native_bundle._token_lists = stripped, shape
        out.declared |= {_schema_path(p) for p in seen.declared}
        out.undeclared |= {_schema_path(p) for p in seen.undeclared}


def asked_at_load(compiled: Any) -> Reads:
    """What the engine asks a compiled bundle for when it loads it and every view of it is read once. No model runs."""
    import json
    from pathlib import Path as File

    from kgspin_core.flow.native_bundle import NativeBundle

    with recording() as reads:
        bundle = NativeBundle(json.loads(File(compiled).read_text(encoding="utf-8")))
        for view in (bundle, bundle.protagonist, *bundle.ontology.values(), *bundle.relationships.values()):
            for name in dir(type(view)):
                if not name.startswith("_") and isinstance(getattr(type(view), name, None), property):
                    getattr(view, name)
    return reads
