"""Mention projection — every written occurrence of a KNOWN object is its mention.

The design rule:
*one global position space per document; any known entity is reachable at every
position it appears.*

Until this module a candidate was placed only where a detector fired on it. The
measurement frame showed what that costs: 344 of 635 gold tech relations
have both endpoints detected AND both surfaces written in the evidence sentence,
but only 113 have a candidate SPAN placed there — 231 facts invisible to every
span-reading formation path.

THE RULE. After typing has settled, each TYPED object's written forms (its
canonical surface and the surfaces doc aliases resolved onto it) are looked up
over the whole document with one token-trie scan. Every word-bounded occurrence
not already one of its recorded mentions becomes a PROJECTED mention of that
object (``projected_from`` = the recorded mention it was copied from). A lookup,
not a detector re-run.

THE GUARDS (structural; no word list — the core is domain-agnostic):

Length never refuses by itself —
a one-token name ("NVIDIA") projects. A FORM projects iff

* its object is TYPED (untyped objects are still OWNERS and BLOCKERS below);
* it is the object's canonical surface or a recorded doc alias;
* :data:`REFUSED_SHARED` — it is NOT also a form of a different object;
* :data:`REFUSED_UNDETECTED` — it was itself the surface of at least one of the
  object's recorded (detector) mentions;
* :data:`REFUSED_FORM_SHAPE` — at least one such recorded writing is proper-noun
  shaped (both edge tokens capitalised / mixed case / digit-bearing) and, for a
  one-token form, not only because it opens a sentence: a one-token writing at a
  sentence start counts only when its shape survives there (an internal capital
  or digit — "NVIDIA", "iPhone", "H100").

One-token generic words are excluded by shape and the other-object test, not by
length. Then, per OCCURRENCE:
* :data:`REFUSED_NESTED` — an occurrence inside (or partly over) another
  object's recorded mention or a longer projected occurrence (the mention index's nested
  name: "<Maker>" inside "<Maker> <Product>" is not the maker's mention there).
  An occurrence that strictly CONTAINS another object's recorded mention is the
  longer name and projects; the inner mention stays;
* :data:`REFUSED_UNSHAPED` — an occurrence not written name-shaped (both edge
  tokens, ``_mention_index.proper_shape``) and not case-identical to a recorded
  written form; for a ONE-token form only the case-identical writing projects.

Word boundaries are structural: the document and every form are cut by ONE
tokenizer (``[\\w+]`` runs, dotted abbreviations kept whole as ``_normalize``
keeps them), and a match is a run of whole tokens, so a form never matches
inside a longer word.

A projected mention CASTS NO TYPING VOTE: it is the same object, and its votes
were cast where the detectors fired. This module never sees a marker.

Pure, stdlib only, deterministic: output order is document order, then object
order as given.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.execution._mention_index import MentionIndex, proper_shape

#: ledger mechanism + the attribute a projected mention is recorded under
MENTION_PROJECTION = "mention_projection"
PROJECTED_SPANS = "projected_spans"
#: the decision word every refusal event carries
PROJECTION_REFUSED = "projection_refused"

#: refusal reason codes (one place, so a reader cannot drift)
REFUSED_SHARED = "surface_of_several_objects"
REFUSED_UNDETECTED = "form_never_detected"
REFUSED_FORM_SHAPE = "not_proper_noun_shaped"
REFUSED_NESTED = "inside_other_mention"
REFUSED_UNSHAPED = "not_name_shaped_as_written"
REFUSAL_REASONS = (REFUSED_SHARED, REFUSED_UNDETECTED, REFUSED_FORM_SHAPE,
                   REFUSED_NESTED, REFUSED_UNSHAPED)
#: the reasons decided once per FORM (the rest per occurrence)
FORM_REASONS = (REFUSED_SHARED, REFUSED_UNDETECTED, REFUSED_FORM_SHAPE)

#: The ONE tokenizer. A dotted abbreviation ("U.S.", "e.g.") is one token, as
#: ``_normalize`` keeps it; otherwise a token is a run of word characters and
#: ``+`` (``_normalize`` keeps ``+`` as part of the name it closes). Every other
#: character — space, dash, apostrophe, ampersand, punctuation — separates.
_TOKEN = re.compile(r"(?<![\w.])(?:[A-Za-z]{1,2}\.)+[A-Za-z]{1,2}\.?(?![\w])|[\w+]+")


def tokens(text: str) -> List[Tuple[int, int, str]]:
    """``(start, end, norm)`` per token; ``norm`` is case-folded, a dotted
    abbreviation without its closing dot (``u.s``)."""
    out = []
    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        norm = tok.rstrip(".").casefold() if "." in tok else tok.casefold()
        out.append((m.start(), m.end(), norm))
    return out


def form_key(surface: str) -> Tuple[str, ...]:
    """A written form's identity under the tokenizer: its token norms."""
    return tuple(t[2] for t in tokens(surface))


@dataclass(frozen=True)
class Known:
    """One object as projection sees it.

    ``forms`` are written forms (surface first); ``spans`` its recorded mentions
    (its own and those of mentions resolved onto it), document coordinates.
    """

    key: str
    typed: bool
    forms: Tuple[str, ...]
    spans: Tuple[Tuple[int, int], ...]


@dataclass
class Projection:
    """What one document's projection did."""

    #: object key -> [(start, end, written text, projected_from span)]
    placed: Dict[str, List[Tuple[int, int, str, Tuple[int, int]]]] = field(default_factory=dict)
    #: (object key, reason) -> refused occurrences (or forms, for form-level reasons)
    refused: Dict[Tuple[str, str], int] = field(default_factory=dict)
    #: (object key, reason) -> the forms that reason refused, for the ledger
    refused_forms: Dict[Tuple[str, str], List[str]] = field(default_factory=dict)
    #: occurrences that ARE a recorded mention of the object already
    already_placed: int = 0
    untyped: int = 0

    def total_placed(self) -> int:
        return sum(len(v) for v in self.placed.values())

    def by_reason(self) -> Dict[str, int]:
        out = {r: 0 for r in REFUSAL_REASONS}
        for (_k, r), n in self.refused.items():
            out[r] += n
        return out


def _refuse(p: Projection, key: str, reason: str, form: str) -> None:
    p.refused[(key, reason)] = p.refused.get((key, reason), 0) + 1
    forms = p.refused_forms.setdefault((key, reason), [])
    if form not in forms:
        forms.append(form)


def _strictly_contains(outer: Tuple[int, int], inner: Tuple[int, int]) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1] and outer != inner


def _strong_shape(token: str) -> bool:
    """A token whose name shape does not depend on its first letter: an internal
    capital or a digit ("NVIDIA", "iPhone", "H100"). Position-proof."""
    core = token.strip(".,;:()[]\"'’”“")
    return any(ch.isupper() or ch.isdigit() for ch in core[1:]) or (bool(core) and core[0].isdigit())


def project(text: str, objects: Sequence[Known],
            sentence_starts: Sequence[int] = ()) -> Projection:
    """Place every projectable occurrence of every typed object's forms.

    ``sentence_starts`` (document offsets) say where a sentence opens, so a
    one-token writing capitalised only because it opens one is not shape
    evidence; the document start always opens one."""
    p = Projection()
    toks = tokens(text)
    # the first token of every sentence: the positions where capitalisation is
    # orthography, not evidence
    import bisect
    tok_starts = [t[0] for t in toks]
    initial = set()
    for s0 in sorted(set(sentence_starts) | {0}):
        i = bisect.bisect_left(tok_starts, int(s0))
        if i < len(toks):
            initial.add(toks[i][0])

    def shape_evidence(a: int, b: int) -> bool:
        w = text[a:b].strip()
        if not proper_shape(w):
            return False
        ws = w.split()
        return len(ws) > 1 or a not in initial or _strong_shape(ws[0])
    # --- every object's written forms as the document writes them ---------
    written: Dict[str, set] = {}
    for o in objects:
        w = written.setdefault(o.key, set())
        w.update(f.strip() for f in o.forms if f.strip())
        for a, b in o.spans:
            if 0 <= a < b <= len(text):
                w.add(text[a:b].strip())
    # --- form owners over ALL objects (typed or not) -----------------------
    owners: Dict[Tuple[str, ...], set] = {}
    for o in objects:
        for f in o.forms:
            k = form_key(f)
            if k:
                owners.setdefault(k, set()).add(o.key)
    # --- the projectable forms, refused at form level where they must be ---
    trie: Dict[str, dict] = {}
    for o in objects:
        if not o.typed:
            p.untyped += 1
            continue
        seen = set()
        for f in o.forms:
            k = form_key(f)
            if not k or k in seen:
                continue
            seen.add(k)
            if len(owners.get(k, ())) > 1:
                _refuse(p, o.key, REFUSED_SHARED, f)
                continue
            detected = [(a, b) for a, b in o.spans
                        if 0 <= a < b <= len(text) and form_key(text[a:b]) == k]
            if not detected:
                _refuse(p, o.key, REFUSED_UNDETECTED, f)
                continue
            if not any(shape_evidence(a, b) for a, b in detected):
                _refuse(p, o.key, REFUSED_FORM_SHAPE, f)
                continue
            node = trie
            for t in k:
                node = node.setdefault(t, {})
            node.setdefault("\x00", []).append((o.key, f))
    if not trie:
        return p
    # --- one scan: every match of every form at every token ----------------
    matches: List[Tuple[int, int, str, str, int]] = []  # (start, end, key, form, ntok)
    for i in range(len(toks)):
        node = trie
        j = i
        while j < len(toks) and toks[j][2] in node:
            node = node[toks[j][2]]
            j += 1
            for key, form in node.get("\x00", ()):
                matches.append((toks[i][0], toks[j - 1][1], key, form, j - i))
    # --- recorded mentions, by owner ----------------------------------------
    recorded = MentionIndex()
    for o in objects:
        for a, b in o.spans:
            if b > a:
                recorded.add(a, b, "recorded", meta={"key": o.key})
    accepted = MentionIndex()
    order = {o.key: n for n, o in enumerate(objects)}
    by_key = {o.key: o for o in objects}
    # longest first, so a nested shorter name meets the longer occurrence
    matches.sort(key=lambda m: (-(m[1] - m[0]), m[0], order[m[2]]))
    for start, end, key, form, ntok in matches:
        span = (start, end)
        hits = recorded.overlapping(start, end)
        if any(m.meta["key"] == key for m in hits):
            p.already_placed += 1
            continue
        if any(not _strictly_contains(span, m.span) for m in hits):
            _refuse(p, key, REFUSED_NESTED, form)
            continue
        clash = accepted.overlapping(start, end)
        if clash:
            # a shorter form of the SAME object inside its longer occurrence
            # adds nothing; inside another object's, it is that object's name
            if any(m.meta["key"] != key for m in clash):
                _refuse(p, key, REFUSED_NESTED, form)
            continue
        as_written = text[start:end]
        exact = as_written.strip() in written[key]
        if not exact and (ntok == 1 or not proper_shape(as_written)):
            _refuse(p, key, REFUSED_UNSHAPED, form)
            continue
        accepted.add(start, end, "projected", meta={"key": key})
        src = _source_span(by_key[key], form, text)
        p.placed.setdefault(key, []).append((start, end, as_written, src))
    for key in p.placed:
        p.placed[key].sort(key=lambda t: (t[0], t[1]))
    return p


def _source_span(o: Known, form: str, text: str) -> Tuple[int, int]:
    """The recorded mention a projected one is copied from: the first that
    writes the same form, else the object's first recorded mention."""
    k = form_key(form)
    for a, b in sorted(o.spans):
        if 0 <= a < b <= len(text) and form_key(text[a:b]) == k:
            return (a, b)
    return tuple(sorted(o.spans)[0]) if o.spans else (-1, -1)


def projected_spans(attributes: Mapping[str, object]) -> List[Tuple[int, int]]:
    """The projected mentions an object's attributes record, as spans."""
    out = []
    for rec in attributes.get(PROJECTED_SPANS) or ():  # type: ignore[union-attr]
        try:
            a, b = rec["span"]  # type: ignore[index]
            out.append((int(a), int(b)))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def as_records(placed: Sequence[Tuple[int, int, str, Tuple[int, int]]]) -> List[Dict[str, object]]:
    """The attribute value: one record per projected mention."""
    return [{"span": (a, b), "surface": t, "projected": True,
             "projected_from": tuple(src)} for a, b, t, src in placed]


def sentence_of(starts: Sequence[int], sentences: Sequence[Mapping[str, object]],
                pos: int) -> Optional[Mapping[str, object]]:
    """The sentence holding document offset ``pos`` (``starts`` sorted)."""
    import bisect
    i = bisect.bisect_right(starts, pos) - 1
    if i < 0:
        return None
    s = sentences[i]
    return s if int(s["start"]) <= pos < int(s["end"]) else None  # type: ignore[arg-type]
