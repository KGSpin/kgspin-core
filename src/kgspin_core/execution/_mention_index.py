"""The positional mention index — one per document, over character offsets.

The design rule: *a global position space per document; any tagged token, however
tagged, is reachable by position; the collection of potential entities at a
position is one lookup; sentence grouping is metadata, not a key.*

Until this module, every detector hit attached to a candidate by
``by_surface.get(_normalize(text))``. Positions were computed by every producer
(spaCy ``start/end_char``, GLiNER ``start/end``, anchors, evidence offsets) and
thrown away at attachment, so "Dr. X" / "X, CEO" / "Dr. X, CEO"
bounded three ways by three producers were three candidates, each with one
family's vote.

THE RULE (layer 1, this module):

* a MENTION is a tagged span ``[start, end)`` in document coordinates;
* two mentions OVERLAP when they share at least one character;
* a CLUSTER is a connected component of the overlap relation — ONE object;
* the cluster's CANONICAL variant is chosen by :func:`canonical_variant`
  (capitalisation shape only — no word list, no gazetteer: the core is
  domain-agnostic);
* a mention that SPANS SEVERAL MENTIONS (it strictly contains two or more
  pairwise-disjoint other mentions — "<A> and <B>" read as one span) is a span
  over several things, not a boundary variant of one, and joins no cluster. A
  compound name whose own lead and remainder are the mentions inside it is not
  one (``linked``, ``execution/_name_readings``).

WHAT OVERLAP DOES NOT DO (layer 2, ``identity_resolution``): two DISJOINT
mentions are never merged here, whatever their strings. That two disjoint
mentions of one string name one object is the flow's declared identity rule
(``normalized_surface_and_section``), applied to the cluster's canonical
surface by the caller — not a positional fact.

Pure, stdlib only, deterministic: iteration order is ``(start, end, seq)``
where ``seq`` is insertion order.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: ledger mechanism / reason codes (one place, so a reader cannot drift)
MENTION_CLUSTER = "mention_cluster"
CLUSTER_MERGED = "cluster_merged_variants"
SPANS_SEVERAL = "mention_spans_several"
VOTE_PLACED_BY_POSITION = "vote_placed_by_position"
VOTE_UNPLACED = "vote_unplaced_no_overlap"

#: the producer name of a span the caller indexes only so votes can be PLACED
#: on it (a candidate's recorded inventory) — it never founds or joins a cluster
INVENTORY = "inventory"

#: ``meta`` flag of a span a DECLARED mechanism claims as ONE name over its parts
#: (the embedded-master host): it is never "a span
#: over several mentions" — the claim is exactly that its parts are one name.
CLAIMED_RUN = "claimed_run"


@dataclass(frozen=True)
class Mention:
    """One tagged span. ``meta`` is the caller's (opaque to the index)."""

    start: int
    end: int
    producer: str
    label: Optional[str] = None
    score: Optional[float] = None
    seq: int = 0
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def span(self) -> Tuple[int, int]:
        return (self.start, self.end)

    def overlaps(self, start: int, end: int) -> bool:
        return self.start < end and start < self.end

    def contains(self, other: "Mention") -> bool:
        return self.start <= other.start and other.end <= self.end and self.span != other.span


#: ``(a mention, the spans inside it) -> are those its own lead and remainder?``
Linked = Callable[[Mention, Sequence[Tuple[int, int]]], bool]


@dataclass(frozen=True)
class Cluster:
    """A connected component of overlapping mentions — one object."""

    mentions: Tuple[Mention, ...]

    @property
    def start(self) -> int:
        return min(m.start for m in self.mentions)

    @property
    def end(self) -> int:
        return max(m.end for m in self.mentions)

    @property
    def producers(self) -> Tuple[str, ...]:
        return tuple(sorted({m.producer for m in self.mentions}))


class MentionIndex:
    """A per-document interval index: sorted intervals + bisect.

    ``overlapping`` scans back from the first interval starting at or after
    the query end, bounded by the longest interval indexed, so a lookup is
    ``O(log n + k)`` for the short spans names are.
    """

    def __init__(self, linked: Optional[Linked] = None) -> None:
        #: are the spans inside a mention its own two parts? (``execution/_name_readings.parts_written``)
        self.linked = linked
        self._items: List[Mention] = []
        self._keys: List[Tuple[int, int, int]] = []
        self._max_len = 0
        self._seq = 0

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def add(self, start: int, end: int, producer: str, label: Optional[str] = None,
            score: Optional[float] = None, meta: Optional[Mapping[str, Any]] = None) -> Mention:
        start, end = int(start), int(end)
        if end <= start:
            raise ValueError(f"empty or inverted span [{start}, {end})")
        m = Mention(start, end, str(producer), label, score, self._seq, dict(meta or {}))
        self._seq += 1
        key = (start, end, m.seq)
        i = bisect.bisect_right(self._keys, key)
        self._keys.insert(i, key)
        self._items.insert(i, m)
        self._max_len = max(self._max_len, end - start)
        return m

    def overlapping(self, start: int, end: int,
                    where: Optional[Callable[[Mention], bool]] = None) -> List[Mention]:
        """Every mention sharing a character with ``[start, end)``, in index order."""
        hi = bisect.bisect_left(self._keys, (end, -1, -1))
        out: List[Mention] = []
        i = hi - 1
        floor = start - self._max_len
        while i >= 0 and self._items[i].start >= floor:
            m = self._items[i]
            if m.overlaps(start, end) and (where is None or where(m)):
                out.append(m)
            i -= 1
        out.reverse()
        return out

    def at(self, pos: int) -> List[Mention]:
        """Every mention covering the character at ``pos``."""
        return self.overlapping(pos, pos + 1)

    def clusters(self, where: Optional[Callable[[Mention], bool]] = None) -> List[Cluster]:
        """The connected components of the overlap relation, in document order.

        Mentions failing ``where``, inventory spans, and mentions that span
        several mentions are excluded — each of the last is returned as a
        singleton cluster so the caller still sees it.
        """
        pool = [m for m in self._items if m.producer != INVENTORY and (where is None or where(m))]
        several = spans_several(pool, self.linked)
        out: List[Cluster] = []
        cur: List[Mention] = []
        cur_end = -1
        for m in pool:
            if m.seq in several:
                continue
            if cur and m.start < cur_end:
                cur.append(m)
                cur_end = max(cur_end, m.end)
                continue
            if cur:
                out.append(Cluster(tuple(cur)))
            cur, cur_end = [m], m.end
        if cur:
            out.append(Cluster(tuple(cur)))
        out.extend(Cluster((m,)) for m in pool if m.seq in several)
        out.sort(key=lambda c: (c.start, c.end, c.mentions[0].seq))
        return out


def _text_of(m: Mention) -> Optional[str]:
    t = m.meta.get("surface") if m.meta else None
    if t is None and m.meta:
        t = m.meta.get("text")
    return " ".join(str(t).casefold().split()) if t is not None else None


def spans_several(mentions: Sequence[Mention], linked: Optional[Linked] = None) -> set:
    """``seq`` of every mention that strictly contains two or more pairwise-
    disjoint OTHER mentions of DIFFERENT names — a span over several things.

    Two disjoint inner mentions of ONE name ("Johnson & Johnson" over two
    "Johnson") are a name built from a repeated word, not a list (freeze 6). Nor is a mention whose own lead and
    remainder are both among them (``linked``): those are readings of one written name."""
    out = set()
    for m in mentions:
        if m.meta.get(CLAIMED_RUN):
            continue
        inner = sorted((o for o in mentions if o.seq != m.seq and m.contains(o)),
                       key=lambda o: (o.end, o.start))
        # greedy interval scheduling over the disjoint inner spans
        picked: List[Mention] = []
        last_end = -1
        for o in inner:
            if o.start >= last_end:
                picked.append(o)
                last_end = o.end
        names = {_text_of(o) or f"#{o.seq}" for o in picked}
        if len(picked) >= 2 and len(names) >= 2 and not (linked and linked(m, [o.span for o in inner])):
            out.add(m.seq)
    return out


# ------------------------------------------------------------------ canonical surface

def _name_shaped(token: str) -> bool:
    """Capitalisation SHAPE of one token: it opens upper-case, carries a digit,
    or carries an internal capital ("iPhone", "5800X3D", "U.S."). No list."""
    core = token.strip(".,;:()[]\"'’”“")
    if not core:
        return False
    if core[0].isupper() or core[0].isdigit():
        return True
    return any(ch.isupper() or ch.isdigit() for ch in core[1:])


def proper_shape(text: str) -> bool:
    """Both edge tokens of ``text`` are name-shaped — the span is a maximal
    proper-noun run as written, not a name plus a lower-case phrase."""
    toks = text.split()
    return bool(toks) and _name_shaped(toks[0]) and _name_shaped(toks[-1])


def canonical_variant(variants: Iterable[Tuple[str, Tuple[int, int]]]) -> Tuple[str, Tuple[int, int], str]:
    """``(text, span, basis)`` of the cluster's canonical variant.

    The SIMPLE rule (a decomposition rule —
    decorations stripped to a name core, scored by producer boundary votes —
    is the declared next step): the longest variant whose edge tokens
    are name-shaped; else the longest variant. Ties: the earlier span, then
    the text. ``basis`` names which arm decided.
    """
    vs = sorted(set(variants), key=lambda v: (v[1][0], v[1][1], v[0]))
    if not vs:
        raise ValueError("a cluster has at least one variant")
    shaped = [v for v in vs if proper_shape(v[0])]
    pool, basis = (shaped, "maximal_proper_span") if shaped else (vs, "longest_span")
    best = max(pool, key=lambda v: (len(v[0].strip()), -v[1][0], -v[1][1]))
    if len(vs) == 1:
        basis = "single_variant"
    return best[0], best[1], basis


def resolve(clusters: Sequence[Cluster], key_of: Callable[[Mention], Any],
            text_of: Callable[[Mention], str]) -> Dict[int, Any]:
    """``{mention seq: canonical key}`` — the object every mention belongs to.

    ``key_of`` names a mention's own declared-identity key (the caller's
    normalized surface + section); a mention whose key differs from its
    cluster's canonical key is a boundary VARIANT of that object.
    """
    out: Dict[int, Any] = {}
    for c in clusters:
        text, span, _basis = canonical_variant((text_of(m), m.span) for m in c.mentions)
        canon = next(key_of(m) for m in c.mentions if m.span == span and text_of(m) == text)
        for m in c.mentions:
            out[m.seq] = canon
    return out


def place(index: MentionIndex, start: int, end: int,
          where: Optional[Callable[[Mention], bool]] = None) -> Optional[Mention]:
    """The ONE indexed mention a vote cast on ``[start, end)`` belongs to, or None.

    Exact span first; else the largest overlap; ties to the longer mention,
    then the earlier one. Position decides, never the vote's string.
    """
    hits = index.overlapping(start, end, where)
    if not hits:
        return None
    exact = [m for m in hits if m.span == (start, end)]
    if exact:
        return exact[0]
    return max(hits, key=lambda m: (min(m.end, end) - max(m.start, start),
                                    m.end - m.start, -m.start, -m.seq))


def names_cluster(own: str, own_span: Tuple[int, int], other: str, other_span: Tuple[int, int]) -> bool:
    """Is ``other`` the CANONICAL variant of the two-mention cluster it forms
    with ``own``? (D4 applied pairwise: the rule that names the object.)"""
    text, span, _basis = canonical_variant([(own, tuple(own_span)), (other, tuple(other_span))])
    return tuple(span) == tuple(other_span) and text == other


def place_on_canonical(index: MentionIndex, start: int, end: int, text: str,
                       text_of: Callable[[Mention], str],
                       where: Optional[Callable[[Mention], bool]] = None) -> Optional[Mention]:
    """:func:`place`, restricted to the mentions that NAME the cluster the vote
    joins. A vote cast on a span LONGER than an indexed mention ("<A> <B>"
    over a born "<B>") is the maximal span — another name — and is never
    pooled onto the shorter variant."""
    def ok(m: Mention) -> bool:
        return (where is None or where(m)) and names_cluster(text, (start, end), text_of(m), m.span)
    return place(index, start, end, where=ok)

