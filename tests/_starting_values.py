"""A compiled bundle built by hand, with every setting a bundle must write.

The engine refuses a bundle that leaves out a setting it reads. A test names the settings it is about; the rest come
from ``fixtures/starting_values.json``: one value for each row of ``capabilities/required_settings.ROWS``, each the one
that keeps the mechanism as quiet as a bundle that says nothing about it (a type's share of its parser label is 0, so
the parser's label is no vote for it). A list, a language list too, is written empty; a language fact that is no list
is the 2Wiki fixture bundle's.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

from kgspin_core.capabilities import required_settings
from kgspin_core.flow import list_fields
from kgspin_core.flow.native_bundle import NativeBundle
from kgspin_core.tools.relation_model import WRITTEN_KEYS

_FILE = Path(__file__).resolve().parent / "fixtures" / "starting_values.json"
_PARENT, _FLOOR, _WEIGHTS = "<SPACY_TYPE>", "confidence_floor", "evidence_weights"


@lru_cache(maxsize=1)
def _values() -> Dict[str, Any]:
    return json.loads(_FILE.read_text(encoding="utf-8"))


def value(row: str) -> Any:
    """The starting value of one row, by its schema path."""
    return copy.deepcopy(_values()[row])


def _row(path: Tuple[Any, ...]) -> str:
    keys = [k for k in path if not isinstance(k, int)]
    if keys[0] == "ontology" and len(keys) > 2:
        keys[1:3] = [_PARENT, "<DOMAIN_TYPE>"]
    elif keys[0] == "relationships":
        keys[1] = "<REL_NAME>"
    return "/".join(keys)


def _put(node: Any, path: Tuple[Any, ...], value: Any) -> bool:
    """Write ``value``; False where a block on the way is of another shape, which is what a test may be about."""
    for key in path[:-1]:
        if isinstance(node, dict) and node.get(key) is None:
            node[key] = {}
        elif isinstance(node, dict) and type(node[key]) in (int, float):      # a weight written as its number
            node[key] = {"value": node[key]}
        if not isinstance(node, (dict, list)):
            return False
        node = node[key]
    if not isinstance(node, dict):
        return False
    node[path[-1]] = copy.deepcopy(value)
    return True


def _types(data: Dict[str, Any]) -> Iterator[Tuple[Tuple[str, ...], Dict[str, Any]]]:
    """Each type as the loader reads it: its lists, and the weights that stand beside them in the compiled form."""
    weights = data.get(_WEIGHTS) or {}
    lists = (data.get("ontology") or {}).get("effective_lists") or {}
    for name in {**lists, **weights}:
        body = lists.get(name)
        yield ("ontology", _PARENT, name), {**(body if isinstance(body, dict) else {}), **(
            {_WEIGHTS: weights[name]} if name in weights else {})}


def with_starting_values(data: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of the compiled bundle ``data`` with a starting value for every setting it leaves out."""
    out = copy.deepcopy(dict(data))
    for spec in (out.get("relationships") or {}).values():
        if spec.get("symmetric") and "direction" not in spec:
            spec["direction"] = "undirected"
        if _FLOOR not in spec and _WEIGHTS in spec:
            spec[_FLOOR] = {"mass": 0.2}
        elif isinstance(spec.get(_FLOOR), dict) and set(spec[_FLOOR]) == {"mass"} and _WEIGHTS not in spec:
            spec[_WEIGHTS] = copy.deepcopy(_values()["relationships/<REL_NAME>/evidence_weights"])
    wrote = True
    while wrote and (left := required_settings.missing(out, list(_types(out)))):
        wrote = False
        for path in left:
            row = _row(path)
            value = _values()[row] if row in _values() else [] if dict(required_settings.ROWS)[row].get("list") else {}
            if path[0] != "ontology" or len(path) == 2:
                wrote |= _put(out, path, value)
            elif path[3] == _WEIGHTS:
                out.setdefault(_WEIGHTS, {}).setdefault(path[2], {})
                wrote |= _put(out[_WEIGHTS][path[2]], path[4:], value)
            else:
                out["ontology"].setdefault("effective_lists", {}).setdefault(path[2], {})
                wrote |= _put(out["ontology"]["effective_lists"][path[2]], path[3:], value)
    for path in list_fields.unwritten(out):
        at = path if path[0] != "vocabulary" else (list_fields.NEW_SHAPE_KEY, *path[1:])
        _put(out, at, _language_facts().get(path[-1], []))
    return out


@lru_cache(maxsize=1)
def _language_facts() -> Dict[str, Any]:
    """The 2Wiki fixture bundle's language facts that are not lists (the word order, the maps of parser roles)."""
    from tests._round import round_bundle
    bundle = round_bundle("twowiki")
    lists = {**bundle["list_fields"], "dependency_roles": bundle["ner_models"]["dependency_roles"]}
    return {name: v for name, v in lists.items() if not isinstance(v, list)}


def write_precision(data: Dict[str, Any], name: str, precision: Dict[str, Any]) -> Dict[str, Any]:
    """Write ``precision`` into the bundle ``data``, each key at its own level: a key the schema lets a relationship write
    on the relationship ``name``, any other once for every relationship."""
    own = {row for row, _ in required_settings.ROWS if row.startswith("relationships/<REL_NAME>/precision/")}
    for lever, body in precision.items():
        for key, written in body.items():
            at = ("relationships", name) if f"relationships/<REL_NAME>/precision/{lever}/{key}" in own else (
                "relationship_defaults",)
            _put(data, (*at, "precision", lever, key), written)
    return data


def relation_model(**block: Any) -> Dict[str, Any]:
    """A bundle's ``relation_model`` block: what the test names, beside the settings every bundle writes."""
    return {**{key: value(f"relation_model/{key}") for key in WRITTEN_KEYS}, **block}


def complete_bundle(data: Dict[str, Any], **kw: Any) -> NativeBundle:
    """The bundle the engine loads from ``data`` once every setting is written."""
    return NativeBundle(with_starting_values(data), **kw)
