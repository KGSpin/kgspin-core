"""Score a canonical graph against a passage's ideal graph (format ``kgspin-lorem-ideal/2``).

An ideal graph states facts, and the score is how many of them the graph satisfies:

* each ``entities`` row: an admitted entity with that name and that type;
* an ``entities`` row's ``aliases``: each is one fact, the entity carries that other spelling; and one more fact, it
  carries no other (``aliases: []`` says it has one spelling). A row without ``aliases`` grades none;
* each ``relationships`` row: an admitted relationship with that subject, predicate and object;
* each ``absent_entities`` row: no admitted entity with that ``name``;
* each ``absent_relationships`` row: no such relationship;
* ``no_other_relationships`` (an object holding the passages it is read from): one fact, the graph has no
  relationship beyond the ``relationships`` rows.
* EXPERIMENTAL, a ``relationships`` row's ``fields`` list: each item is one fact, the relationship's fields (over
  every graph row of that relationship, as the fact's roll-up reads them) hold it: ``{field, value}`` for a parsed
  value, ``{field, status: "unparsed", raw}`` for one kept as written; and one more fact, they hold nothing else
  (``fields: []`` says the relationship carries no field). A row without ``fields`` grades none.
* EXPERIMENTAL, ``mentions``: each ``{label, text}`` is one fact, the run's mentions record lists that mention.

Every item names the passages it is read from (``passages``); :func:`score_graph` refuses an ideal whose items do
not (:func:`~.bed.check_ideal`, the loader's own check), and the graph scored is the graph of those passages.

An entity whose name the engine put together from several spellings (its row carries ``written_surface``: naming rule
``fullest_tokens``) is written nowhere by that name, so an ideal row that names it by any of its aliases finds it, and a
relationship row does too. An entity whose name is a written one is found by that name alone.

Names match after :func:`norm_name` (case, spacing, a leading "the", and the ™ ® © ℠ marks are ignored); an ideal
row may list other accepted spellings under ``also``. The score never fails a run by itself; it is reported
before and after a change, with every missed fact listed, and the reviewer decides.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Set, Tuple

from .bed import check_ideal

_MARKS = re.compile(r"[™®©℠]|\((?:tm|r|sm)\)", re.I)


def norm_name(name: str) -> str:
    s = _MARKS.sub("", str(name or ""))  # before NFKC, which spells ™ as "TM"
    s = unicodedata.normalize("NFKC", s).replace("’", "'")
    s = " ".join(s.split()).strip(" .,;:").casefold()
    return s[4:] if s.startswith("the ") else s


def norm_alias(name: str) -> str:
    """An alias as it is written, spacing and case aside: "the X" and "X" are two spellings."""
    return " ".join(str(name or "").split()).casefold()


def _names(row: Dict[str, Any], key: str = "name") -> Set[str]:
    return {norm_name(row[key]), *(norm_name(a) for a in row.get("also") or ())}


@dataclass(frozen=True)
class Score:
    satisfied: int
    total: int
    misses: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def ratio(self) -> float:
        return self.satisfied / self.total if self.total else 1.0

    def as_dict(self) -> Dict[str, Any]:
        return {"satisfied": self.satisfied, "total": self.total, "misses": list(self.misses)}


def _found_by(e: Dict[str, Any]) -> Set[str]:
    """The names a graph's entity is found by: its own, and its aliases too where its own is written nowhere."""
    return {norm_name(e.get("name")), *(norm_name(a) for a in (e.get("aliases") or ()) if e.get("written_surface"))}


def _by_alias(graph: Dict[str, Any], names: Set[str]) -> Set[str]:
    """``names``, and the name of every entity one of them finds by an alias."""
    return names | {norm_name(e.get("name")) for e in graph.get("entities") or () if _found_by(e) & names}


def _ent_index(graph: Dict[str, Any]) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for e in graph.get("entities") or ():
        out.setdefault(norm_name(e.get("name")), set()).add(str(e.get("type")))
    return out


def _rel_set(graph: Dict[str, Any]) -> Set[Tuple[str, str, str]]:
    return {(norm_name(r.get("subject")), str(r.get("predicate")), norm_name(r.get("object")))
            for r in graph.get("relationships") or ()}


def _alias_of(ideal: Dict[str, Any], graph: Dict[str, Any]) -> Dict[str, Set[str]]:
    """Every accepted spelling of an ideal entity -> all its spellings, so a relationship row may name any; and every
    alias of an entity whose name is written nowhere -> that name."""
    out: Dict[str, Set[str]] = {}
    for e in graph.get("entities") or ():
        for n in _found_by(e) - {norm_name(e.get("name"))}:
            out.setdefault(n, {n}).add(norm_name(e.get("name")))
    for e in ideal.get("entities") or ():
        names = _names(e)
        for n in names:
            out[n] = _by_alias(graph, names)
    return out


def _rel_hit(row: Dict[str, Any], rels: Set[Tuple[str, str, str]], alias: Dict[str, Set[str]]) -> bool:
    subj = alias.get(norm_name(row["subject"]), {norm_name(row["subject"])})
    obj = alias.get(norm_name(row["object"]), {norm_name(row["object"])})
    return any((s, row["predicate"], o) in rels for s in subj for o in obj)


def _field_key(item: Dict[str, Any]) -> Tuple[str, str]:
    if item.get("status") == "unparsed":
        return str(item["field"]), "unparsed:" + str(item.get("raw"))
    return str(item["field"]), json.dumps(item.get("value"), sort_keys=True)


def _rel_fields(row: Dict[str, Any], graph: Dict[str, Any], alias: Dict[str, Set[str]]) -> Set[Tuple[str, str]]:
    subj = alias.get(norm_name(row["subject"]), {norm_name(row["subject"])})
    obj = alias.get(norm_name(row["object"]), {norm_name(row["object"])})
    out: Set[Tuple[str, str]] = set()
    for r in graph.get("relationships") or ():
        if (norm_name(r.get("subject")) in subj and str(r.get("predicate")) == row["predicate"]
                and norm_name(r.get("object")) in obj):
            out |= {_field_key(f) for f in r.get("fields") or ()}
    return out


def score_graph(graph: Dict[str, Any], ideal: Dict[str, Any]) -> Score:
    """Score a canonical graph (:func:`kgspin_core.wiring_check.graph.canonical_graph`) against an ideal graph. An ideal
    that is not format ``kgspin-lorem-ideal/2`` with every item naming its passages is refused
    (:class:`~.bed.BedError`), never half-scored."""
    check_ideal(ideal)
    ents, rels, alias = _ent_index(graph), _rel_set(graph), _alias_of(ideal, graph)
    ok, total, misses = 0, 0, []

    def tally(hit: bool, what: str) -> None:
        nonlocal ok, total
        total += 1
        if hit:
            ok += 1
        else:
            misses.append(what)

    for e in ideal.get("entities") or ():
        named = _by_alias(graph, _names(e))
        types: Set[str] = set().union(*(ents.get(n, set()) for n in named))
        tally(e["type"] in types, f"entity {e['name']} ({e['type']})" + (f": found as {sorted(types)}" if types else ": not found"))
        if "aliases" in e:
            rows = [g for g in graph.get("entities") or () if norm_name(g.get("name")) in named]
            got = {norm_alias(a) for g in rows for a in g.get("aliases") or ()}
            # found by an alias: that alias is the row's name, not another spelling of it
            got -= {norm_alias(e["name"])} if all(norm_name(g.get("name")) not in _names(e) for g in rows) else set()
            for a in e["aliases"]:
                tally(norm_alias(a) in got, f"alias {a!r} of {e['name']}: not carried")
            extra = sorted(got - {norm_alias(a) for a in e["aliases"]})
            # an entity that is not there carries no wrong alias, and does not earn the fact either
            tally(bool(rows) and not extra, f"no other alias of {e['name']}: " + ("; ".join(extra) if rows else "no entity"))
    for r in ideal.get("relationships") or ():
        present = _rel_hit(r, rels, alias)
        tally(present, f"relationship {r['subject']} -{r['predicate']}-> {r['object']}: not found")
        if "fields" in r:
            got = _rel_fields(r, graph, alias)
            want = [_field_key(f) for f in r["fields"]]
            edge = f"{r['subject']} -{r['predicate']}-> {r['object']}"
            for key in want:
                tally(key in got, f"field {key[0]}={key[1]} on {edge}: not written")
            extra = sorted(got - set(want))
            # an edge that is not there writes no wrong field, and does not earn the fact either
            tally(present and not extra, f"no other field on {edge}: "
                  + ("; ".join(f"{f}={v}" for f, v in extra) if present else "the edge is missing"))
    found = {(m.get("label"), m.get("text")) for m in graph.get("mentions") or ()}
    for m in ideal.get("mentions") or ():
        tally((m["label"], m["text"]) in found, f"mention {m['label']} {m['text']!r}: not in the mentions record")
    for row in ideal.get("absent_entities") or ():
        name = row["name"]
        tally(norm_name(name) not in ents, f"absent entity {name}: admitted")
    for r in ideal.get("absent_relationships") or ():
        tally(not _rel_hit(r, rels, alias), f"absent relationship {r['subject']} -{r['predicate']}-> {r['object']}: admitted")
    if ideal.get("no_other_relationships"):
        wanted = {(s, r["predicate"], o) for r in ideal.get("relationships") or ()
                  for s in alias.get(norm_name(r["subject"]), {norm_name(r["subject"])})
                  for o in alias.get(norm_name(r["object"]), {norm_name(r["object"])})}
        extra = sorted(rels - wanted)
        tally(not extra, "no other relationship: " + "; ".join(f"{s} -{p}-> {o}" for s, p, o in extra))
    return Score(ok, total, tuple(misses))


def total_score(scores: Iterable[Score]) -> Score:
    scores = list(scores)
    return Score(sum(s.satisfied for s in scores), sum(s.total for s in scores), ())
