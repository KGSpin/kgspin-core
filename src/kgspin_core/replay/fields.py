"""Replay phase 1 — which flow step a BUNDLE CHANGE reaches first.

``docs/architecture/contracts/field-step-map.json`` (generated with the read-site
registry, derived-artifact gate) says which steps read each registry key. This module turns a
change between two compiled bundles into the set of steps it touches and, for a
compiled flow, the earliest of them — so :func:`kgspin_core.replay.apply` can resume
from the latest cut no touched step precedes. The generator classifies the flows of
record with these same functions, so the published table and the runtime decision
are one computation.

DELTAS are taken over the bundle's YAML leaves (:func:`yaml_leaves`: the compiled
artifact read through ``COMPILED_TO_YAML``, lists as leaves). A leaf present in only
one bundle is a VALUE delta (absent <-> declared) — unless it is a domain type, a
parent tier, a predicate or a top-level section appearing or disappearing: that is
STRUCTURAL, and a structural delta touches every step (a full rerun). Placement-only
sources and container iterations are touched by structural deltas only, so a value
delta skips them.

MATCHING is over schema-form patterns (``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.…``,
``relationships.<REL_NAME>.…``): a concrete path is canonicalised first, then two
patterns are related when one is a segment-wise prefix of the other (a wildcard
equals any wildcard, a literal only itself).

Domain-agnostic: type, tier and predicate names are read from the bundle itself.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

__all__ = [
    "FIELD_STEP_MAP", "FieldMapUnavailable", "Delta", "load_field_step_map", "yaml_leaves",
    "deltas", "canonical", "tiers_of", "touched_steps", "earliest_index", "classify_delta_paths",
    "STRUCTURAL", "VALUE",
]

#: the generated map, relative to the repository root
FIELD_STEP_MAP = Path("docs") / "architecture" / "contracts" / "field-step-map.json"

VALUE = "value"
STRUCTURAL = "structural"
#: every step (a structural delta, or a field no map entry covers)
ALL_STEPS = "*"


class FieldMapUnavailable(RuntimeError):
    """The field -> step map could not be read; no replay decision is possible."""


def load_field_step_map(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path is not None else Path(__file__).resolve().parents[3] / FIELD_STEP_MAP
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FieldMapUnavailable(
            f"cannot read the field -> step map at {p} ({type(exc).__name__}: {exc}); "
            f"regenerate it with scripts/contracts/generate_bundle_flag_registry.py --write"
        ) from None


# ------------------------------------------------------------------ leaves

def yaml_leaves(compiled: Mapping[str, Any]) -> Dict[str, Any]:
    """Every leaf of a compiled bundle at its YAML path. Dicts recurse; anything
    else (lists included) is one leaf."""
    from kgspin_core.flow.native_bundle import _yaml_shape

    y = _yaml_shape(compiled)
    out: Dict[str, Any] = {}

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, Mapping) and value:
            for k, v in value.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        else:
            out[prefix] = value

    tiers = y["ontology"].get("tiers") or {}
    parent_of = {str(c): str(p) for p, cs in tiers.items() for c in (cs or ())}
    for t, spec in (y["ontology"].get("types") or {}).items():
        walk(f"ontology.{parent_of.get(str(t), '_')}.{t}", spec)
    for p, cs in tiers.items():
        out[f"ontology.{p}"] = list(cs or ())
    walk("ontology.suppress", y["ontology"].get("suppress"))
    for key, value in y.items():
        if key in ("ontology", "compile_provenance"):
            continue
        walk(key, value)
    return out


def tiers_of(compiled: Mapping[str, Any]) -> Set[str]:
    """The bundle's parent-tier names (``ontology.<SPACY_TYPE>``)."""
    from kgspin_core.flow.native_bundle import _yaml_shape

    return {str(p) for p in (_yaml_shape(compiled)["ontology"].get("tiers") or {})}


def _schema_segments(path: str) -> List[str]:
    return [s for s in (path.replace("<TYPE>", "<SPACY_TYPE>.<DOMAIN_TYPE>")
                        .replace("<REL>", "<REL_NAME>")).split(".") if s]


def canonical(path: str, *, tiers: Iterable[str]) -> List[str]:
    """A concrete YAML path as schema-form segments (instance names -> wildcards)."""
    segs = path.split(".")
    tiers = set(tiers) | {"_"}
    if segs[0] == "ontology" and len(segs) >= 2 and segs[1] in tiers:
        return ["ontology", "<SPACY_TYPE>"] + (["<DOMAIN_TYPE>"] + segs[3:] if len(segs) >= 3 else [])
    if segs[0] == "relationships" and len(segs) >= 2:
        return ["relationships", "<REL_NAME>"] + segs[2:]
    return segs


def _compiled_to_yaml_segments(segs: Sequence[str]) -> List[str]:
    """A COMPILED-form type-keyed path (``evidence_weights.<T>.…``,
    ``ontology.effective_lists.<T>.…``) in its YAML schema form, by the generated
    ``COMPILED_TO_YAML`` rows; any other path unchanged.

    A consumer naming a cell by the
    compiled artifact's path — the tuning workflow's eligibility read names
    ``evidence_weights.<T>.embedded_master.value`` — matched no key, because the
    map is keyed by the YAML paths the views read; every family cell resolved to
    no reading step. The row says where the compiled name lives in the schema,
    so the cell resolves to the steps that read ``ontology.<TYPE>.evidence_weights``.
    """
    from kgspin_core.flow._compiled_shape import COMPILED_TO_YAML

    for compiled, yaml_path, _core, _cite in COMPILED_TO_YAML:
        parts = compiled.split(".")
        if not parts or parts[-1] != "<TYPE>":
            continue
        prefix = parts[:-1]
        if (len(segs) > len(prefix) and list(segs[:len(prefix)]) == prefix
                and not str(segs[len(prefix)]).startswith("<")):
            return _schema_segments(yaml_path) + list(segs[len(prefix) + 1:])
    return list(segs)


def _seg_eq(a: str, b: str) -> bool:
    return a == b or (a.startswith("<") and b.startswith("<"))


def related(a: Sequence[str], b: Sequence[str]) -> bool:
    """One pattern is a segment-wise prefix of the other."""
    return all(_seg_eq(x, y) for x, y in zip(a, b))


# ------------------------------------------------------------------ deltas

@dataclass(frozen=True)
class Delta:
    path: str
    kind: str          # VALUE | STRUCTURAL
    segments: Tuple[str, ...]


def _owner(path: str, tiers: Set[str]) -> Optional[str]:
    """The node a leaf belongs to whose appearance is STRUCTURAL: a domain type
    (``ontology.<P>.<T>``), a predicate (``relationships.<R>``) or a top-level section."""
    segs = path.split(".")
    if segs[0] == "ontology" and len(segs) >= 3 and segs[1] in (tiers | {"_"}):
        return ".".join(segs[:3])
    if segs[0] == "relationships" and len(segs) >= 2:
        return ".".join(segs[:2])
    return segs[0]


def _owners(leaves: Mapping[str, Any], tiers: Set[str]) -> Set[str]:
    return {o for o in (_owner(p, tiers) for p in leaves) if o}


def deltas(base: Mapping[str, Any], new: Mapping[str, Any]) -> List[Delta]:
    """The leaves that differ between two compiled bundles (sorted by path)."""
    a, b = yaml_leaves(base), yaml_leaves(new)
    tiers = tiers_of(base) | tiers_of(new)
    owners_a, owners_b = _owners(a, tiers), _owners(b, tiers)
    out: List[Delta] = []
    for path in sorted(set(a) | set(b)):
        if path in a and path in b and json.dumps(a[path], sort_keys=True, default=repr) == \
                json.dumps(b[path], sort_keys=True, default=repr):
            continue
        tier_leaf = path.startswith("ontology.") and len(path.split(".")) == 2 \
            and path.split(".")[1] in tiers
        owner = _owner(path, tiers)
        # a type, a predicate or a section that exists in only one of the two
        owner_moved = owner is not None and ((owner in owners_a) != (owner in owners_b))
        kind = STRUCTURAL if tier_leaf or owner_moved else VALUE
        out.append(Delta(path, kind, tuple(canonical(path, tiers=tiers))))
    return out


# ------------------------------------------------------------------ matching

def _site_touched(site: Mapping[str, Any], key_segs: Sequence[str], d: Sequence[str]) -> bool:
    mode = site.get("mode")
    if mode in ("iteration", "keys"):
        return False
    if mode == "cells":
        rem = list(d[len(key_segs):])
        if not rem:
            return True
        return any(related(_schema_segments(c), rem) for c in site.get("cells") or ())
    return True


def touched_steps(delta_list: Sequence[Delta], fmap: Mapping[str, Any]
                  ) -> Dict[str, List[Dict[str, str]]]:
    """step -> the (delta, key, seam) triples that touch it. A structural delta, or a
    value delta no registry key covers in any way, touches ``ALL_STEPS``."""
    fields = fmap["fields"]
    narrow = {(n["key_path"], n["source"]): tuple(n["cells"])
              for n in fmap.get("source_narrowings") or ()}
    out: Dict[str, List[Dict[str, str]]] = {}
    for d in delta_list:
        if d.kind == STRUCTURAL:
            out.setdefault(ALL_STEPS, []).append({"delta": d.path, "why": STRUCTURAL})
            continue
        d = Delta(d.path, d.kind, tuple(_compiled_to_yaml_segments(d.segments)))
        for key, f in fields.items():
            key_segs = _schema_segments(key)
            for source in f["schema_paths"]:
                s = _schema_segments(source)
                if not related(s, d.segments):
                    continue
                if source in (f.get("placement_sources") or ()):
                    continue
                cells = narrow.get((key, source))
                if cells is not None and len(d.segments) > len(s) and \
                        not any(related(_schema_segments(c), list(d.segments[len(s):])) for c in cells):
                    continue
                for site in f["sites"]:
                    # a site's cells are declared relative to its KEY
                    if _site_touched(site, key_segs, d.segments):
                        for step in site["steps"]:
                            out.setdefault(step, []).append(
                                {"delta": d.path, "key": key, "seam": site["seam"]})
    return out


def earliest_index(touched: Mapping[str, Any], flow_steps: Sequence[str]) -> Optional[int]:
    """The index of the earliest flow step a delta touches; 0 for ``ALL_STEPS``;
    ``None`` when the delta touches no step of this flow."""
    if ALL_STEPS in touched:
        return 0
    idx = [i for i, name in enumerate(flow_steps) if name in touched]
    return min(idx) if idx else None


def classify_delta_paths(paths: Sequence[str], fmap: Mapping[str, Any],
                         flow_steps: Sequence[str], cuts: Mapping[str, Optional[int]]) -> str:
    """``replay@<cut>`` | ``rerun:<step>`` | ``not_read`` for VALUE deltas at schema-form
    ``paths`` (the generator's per-key classification uses this)."""
    ds = [Delta(p, VALUE, tuple(_schema_segments(p))) for p in paths]
    first = earliest_index(touched_steps(ds, fmap), flow_steps)
    if first is None:
        return "not_read"
    usable = [(i, n) for n, i in cuts.items() if i is not None and i <= first]
    if usable:
        return f"replay@{max(usable)[1]}"
    return f"rerun:{flow_steps[first]}"
