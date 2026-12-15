"""Score a canonical graph against a passage's ideal graph (format ``kgspin-lorem-ideal/1``).

An ideal graph states facts, and the score is how many of them the graph satisfies:

* each ``entities`` row: an admitted entity with that name and that type;
* each ``relationships`` row: an admitted relationship with that subject, predicate and object;
* each ``absent_entities`` name: no admitted entity with that name;
* each ``absent_relationships`` row: no such relationship;
* ``no_other_relationships: true``: one fact, the graph has no relationship beyond the ``relationships`` rows.

Names match after :func:`norm_name` (case, spacing, a leading "the", and the ™ ® © ℠ marks are ignored); an
ideal row may list other accepted spellings under ``also``. The score never fails a run by itself; it is reported
before and after a change, with every missed fact listed, and the reviewer decides.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Set, Tuple

_MARKS = re.compile(r"[™®©℠]|\((?:tm|r|sm)\)", re.I)


def norm_name(name: str) -> str:
    s = _MARKS.sub("", str(name or ""))  # before NFKC, which spells ™ as "TM"
    s = unicodedata.normalize("NFKC", s).replace("’", "'")
    s = " ".join(s.split()).strip(" .,;:").casefold()
    return s[4:] if s.startswith("the ") else s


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


def _ent_index(graph: Dict[str, Any]) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for e in graph.get("entities") or ():
        out.setdefault(norm_name(e.get("name")), set()).add(str(e.get("type")))
    return out


def _rel_set(graph: Dict[str, Any]) -> Set[Tuple[str, str, str]]:
    return {(norm_name(r.get("subject")), str(r.get("predicate")), norm_name(r.get("object")))
            for r in graph.get("relationships") or ()}


def _alias_of(ideal: Dict[str, Any]) -> Dict[str, Set[str]]:
    """Every accepted spelling of an ideal entity -> all its spellings, so a relationship row may name any."""
    out: Dict[str, Set[str]] = {}
    for e in ideal.get("entities") or ():
        names = _names(e)
        for n in names:
            out[n] = names
    return out


def _rel_hit(row: Dict[str, Any], rels: Set[Tuple[str, str, str]], alias: Dict[str, Set[str]]) -> bool:
    subj = alias.get(norm_name(row["subject"]), {norm_name(row["subject"])})
    obj = alias.get(norm_name(row["object"]), {norm_name(row["object"])})
    return any((s, row["predicate"], o) in rels for s in subj for o in obj)


def score_graph(graph: Dict[str, Any], ideal: Dict[str, Any]) -> Score:
    """Score a canonical graph (:func:`kgspin_core.contract.graph.canonical_graph`) against an ideal graph."""
    ents, rels, alias = _ent_index(graph), _rel_set(graph), _alias_of(ideal)
    ok, total, misses = 0, 0, []

    def tally(hit: bool, what: str) -> None:
        nonlocal ok, total
        total += 1
        if hit:
            ok += 1
        else:
            misses.append(what)

    for e in ideal.get("entities") or ():
        types: Set[str] = set().union(*(ents.get(n, set()) for n in _names(e)))
        tally(e["type"] in types, f"entity {e['name']} ({e['type']})" + (f": found as {sorted(types)}" if types else ": not found"))
    for r in ideal.get("relationships") or ():
        tally(_rel_hit(r, rels, alias), f"relationship {r['subject']} -{r['predicate']}-> {r['object']}: not found")
    for name in ideal.get("absent_entities") or ():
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
