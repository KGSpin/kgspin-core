"""The canonical graph of one extraction, and the exact comparison of two of them.

:func:`canonical_graph` reduces the extractor's ``<doc>-output.json`` to what the wiring check compares: the
admitted entities (name, type, character span; ``verdict`` is ``typed:<TYPE>``, and an admitted entity carries no
confidence of its own, so ``confidence`` is kept only when the output gives one) and the admitted relationships
(subject name, predicate, object name, confidence, support, formation, and the evidence that formed it: the
``evidence_source`` and the ``producers`` families). Run metadata that changes on every run (timings, paths,
the run's own id) is dropped. Confidence values are rounded to :data:`CONFIDENCE_DP` places, because two CPUs may
differ in the last bits of a float and that is not a change of behaviour.

:func:`diff_graphs` compares two canonical graphs exactly and lists every difference: an entity or relationship
added or removed, and a type or a rounded confidence that moved. Any difference is shown; whether it is accepted is
the reviewer's decision, recorded by re-recording the baseline.

EXPERIMENTAL (schema 6.3.49). A relationship whose stating sentence carries relationship fields keeps them as
``fields`` (``field``, ``value`` when parsed, ``raw``, ``status``, ``by``, in the interface's order); a run that wrote a
mentions record keeps its labelled mentions as the graph's ``mentions`` (``label``, ``text``, ``span``). Both keys are
present only when non-empty, so a graph without either is byte-identical to one recorded before them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .score import norm_name

GRAPH_FORMAT = "kgspin-wiring-graph/1"
CONFIDENCE_DP = 4
#: the key the runner puts a passage's mentions record under, beside its extractor output (experimental)
MENTIONS_KEY = "_mentions_record"


def _fields(rel: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for e in rel.get("fields") or ():
        if isinstance(e, dict):
            out.append({k: e[k] for k in ("field", "value", "raw", "status", "by") if k in e})
    return out


def _mentions(output: Dict[str, Any]) -> List[Dict[str, Any]]:
    rec = output.get(MENTIONS_KEY) or {}
    out = []
    for m in rec.get("mentions") or ():
        span = m.get("span") or {}
        out.append({"label": m.get("label"), "text": m.get("text"),
                    "span": [span.get("char_start"), span.get("char_end")]})
    return out


def _r(x: Any) -> Optional[float]:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return round(float(x), CONFIDENCE_DP)
    return None


def _first(d: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return None


def _entity_type(e: Dict[str, Any]) -> Optional[str]:
    v = e.get("verdict")
    if isinstance(v, dict):
        return _first(v, "type", "resolved_type", "label")
    if isinstance(v, str):
        state, _, typ = v.partition(":")
        return typ if state == "typed" and typ else v
    return _first(e, "type", "entity_type")


def _entity_conf(e: Dict[str, Any]) -> Optional[float]:
    v = e.get("verdict")
    if isinstance(v, dict):
        return _r(_first(v, "confidence", "mass", "score"))
    return _r(_first(e, "confidence", "score"))


def canonical_graph(output: Dict[str, Any]) -> Dict[str, Any]:
    """The canonical graph of one ``-output.json`` document."""
    ents = output.get("admitted_entities") or []
    by_id: Dict[str, str] = {}
    entities = []
    for e in ents:
        name = str(e.get("surface") or "")
        if e.get("object_id"):
            by_id[str(e["object_id"])] = name
        span = e.get("span")
        entities.append({"name": name, "type": _entity_type(e), "confidence": _entity_conf(e),
                         "span": list(span) if isinstance(span, (list, tuple)) else None,
                         **({"aliases": list(e["aliases"])} if e.get("aliases") else {}),
                         # the name was put together from the slots of a merged name and is written nowhere
                         **({"written_surface": str(e["written_surface"])} if e.get("written_surface") else {})})

    def endpoint(rel: Dict[str, Any], seat: str) -> str:
        val = rel.get(seat)
        if isinstance(val, dict):
            val = _first(val, "surface", "name", "object_id", "id")
        val = str(val or "")
        return by_id.get(val, _first(rel, f"{seat}_surface", f"{seat}_name") or val)

    rels = []
    for r in output.get("relationships") or []:
        if not isinstance(r, dict):
            continue
        sources = set()
        for k in ("evidence_source", "producer"):
            if isinstance(r.get(k), str) and r[k]:
                sources.add(r[k])
        if isinstance(r.get("producers"), dict):
            sources |= {str(k) for k in r["producers"]}
        if isinstance(r.get("sources"), (list, tuple)):
            sources |= {str(x) for x in r["sources"]}
        row = {"subject": endpoint(r, "subject"), "predicate": str(r.get("predicate") or ""),
               "object": endpoint(r, "object"), "confidence": _r(_first(r, "confidence", "score", "mass")),
               "sources": sorted(sources)}
        if r.get("support") is not None:
            row["support"] = r["support"]
        if r.get("formation"):
            row["formation"] = str(r["formation"])
        if _fields(r):
            row["fields"] = _fields(r)
        rels.append(row)
    entities.sort(key=lambda e: (e["name"], str(e["type"]), e["confidence"] if e["confidence"] is not None else -1))
    rels.sort(key=lambda r: (r["subject"], r["predicate"], r["object"], r["confidence"] if r["confidence"] is not None else -1))
    graph = {"format": GRAPH_FORMAT, "entities": entities, "relationships": rels}
    if _mentions(output):
        graph["mentions"] = _mentions(output)
    return graph


def missing_readings(output: Dict[str, Any], readings: Iterable[Dict[str, str]], flow: str) -> List[str]:
    """EXPERIMENTAL. The passage's ``readings`` on ``flow`` the extraction does not show: a relationship that is not
    there, or none of whose ``formations`` records carries the reason named. One line each."""
    surface = {str(e.get("object_id")): norm_name(e.get("surface")) for e in output.get("admitted_entities") or ()}
    made: Dict[Tuple[str, str, str], set] = {}
    for r in output.get("relationships") or ():
        ends = [surface.get(str(r.get(s)), norm_name(r.get(s))) for s in ("subject", "object")]
        made.setdefault((ends[0], str(r.get("predicate")), ends[1]), set()).update(
            f["formation_reason"]["reason"] for f in r.get("formations") or ())
    out = []
    for want in readings:
        if want["flow"] != flow:
            continue
        got = made.get((norm_name(want["subject"]), want["predicate"], norm_name(want["object"])))
        if got is None or want["reason"] not in got:
            out.append(f"{want['subject']} -{want['predicate']}-> {want['object']} by {want['reason']}: "
                       + ("no such relationship" if got is None else f"formed by {sorted(got)}"))
    return out


@dataclass
class GraphDiff:
    added_entities: List[Dict[str, Any]] = field(default_factory=list)
    removed_entities: List[Dict[str, Any]] = field(default_factory=list)
    changed_entities: List[Tuple[Dict[str, Any], Dict[str, Any]]] = field(default_factory=list)
    added_relationships: List[Dict[str, Any]] = field(default_factory=list)
    removed_relationships: List[Dict[str, Any]] = field(default_factory=list)
    changed_relationships: List[Tuple[Dict[str, Any], Dict[str, Any]]] = field(default_factory=list)
    added_mentions: List[Dict[str, Any]] = field(default_factory=list)
    removed_mentions: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not any(self.__dict__.values())

    def count(self) -> int:
        return sum(len(v) for v in self.__dict__.values())

    def lines(self) -> List[str]:
        def e(x): return f"{x['name']} ({x['type']}, span {x.get('span')}, {x['confidence']})"
        def r(x):
            fields = "; ".join(f"{f['field']}={f.get('value', f.get('raw'))!s}" for f in x.get("fields") or ())
            return (f"{x['subject']} -{x['predicate']}-> {x['object']} ({x['confidence']}, "
                    f"{','.join(x.get('sources') or [])})" + (f" [{fields}]" if fields else ""))

        def m(x): return f"{x['label']} {x['text']!r} {x['span']}"
        out = [f"+ entity {e(x)}" for x in self.added_entities]
        out += [f"- entity {e(x)}" for x in self.removed_entities]
        out += [f"~ entity {e(a)} -> {e(b)}" for a, b in self.changed_entities]
        out += [f"+ relationship {r(x)}" for x in self.added_relationships]
        out += [f"- relationship {r(x)}" for x in self.removed_relationships]
        out += [f"~ relationship {r(a)} -> {r(b)}" for a, b in self.changed_relationships]
        out += [f"+ mention {m(x)}" for x in self.added_mentions]
        out += [f"- mention {m(x)}" for x in self.removed_mentions]
        return out

    def as_dict(self) -> Dict[str, Any]:
        return {"count": self.count(), "lines": self.lines()}


def _pair(old: Iterable[Dict[str, Any]], new: Iterable[Dict[str, Any]], key) -> Tuple[list, list, list]:
    """Match rows by key (multiset), then report rows only in one side and matched rows that differ."""
    olds: Dict[Any, List[Dict[str, Any]]] = {}
    for x in old:
        olds.setdefault(key(x), []).append(x)
    added, changed = [], []
    for x in new:
        bucket = olds.get(key(x))
        if bucket:
            y = bucket.pop(0)
            if y != x:
                changed.append((y, x))
        else:
            added.append(x)
    removed = [x for b in olds.values() for x in b]
    return added, removed, changed


def diff_graphs(baseline: Dict[str, Any], current: Dict[str, Any]) -> GraphDiff:
    d = GraphDiff()
    d.added_entities, d.removed_entities, d.changed_entities = _pair(
        baseline.get("entities") or [], current.get("entities") or [], key=lambda e: e["name"])
    d.added_relationships, d.removed_relationships, d.changed_relationships = _pair(
        baseline.get("relationships") or [], current.get("relationships") or [],
        key=lambda r: (r["subject"], r["predicate"], r["object"]))
    d.added_mentions, d.removed_mentions, _same = _pair(
        baseline.get("mentions") or [], current.get("mentions") or [],
        key=lambda m: (m["label"], m["text"], tuple(m["span"])))
    return d
