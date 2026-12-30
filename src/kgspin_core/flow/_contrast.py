"""A contrast phrase denies the words it introduces, and nothing else.

The phrases are a relationship's ``precision.licensing_cue.inversion_cues`` ("rather than", "instead of", "without").
The words a phrase introduces are read from the sentence's parse (:func:`introduced`). A reading of the relationship is
denied when its parts, its two names and its relationship word, stand on both sides of them: it takes what the text
sets aside for a party, or for the word, of the main statement. A reading wholly inside states a fact of its own, one
wholly outside is not touched, and both keep what they are worth.

* "Orvik Corporation acquired Harvell Corporation rather than Pellam Corporation": a purchase of Pellam reads
  "acquired" outside and Pellam inside.
* "Orvik Corporation divested, instead of acquired, Harvell Corporation": a purchase of Harvell reads both names outside
  and "acquired" inside; the sale has no part inside.
* "... rather than Orvik Corporation's parent Pellam Corporation": that Pellam is the parent stands inside.

It is asked of every reading, whichever producer formed it, at admission (:mod:`._reading_worth`). A flow that does not
parse gives it nothing to read; the licensing window's own count of words before a trigger word
stays there, for the trigger word alone.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

Span = Tuple[int, int]
SEATS = ("subject", "object")


def _sb() -> Any:
    from kgspin_core.flow import spine_bindings
    return spine_bindings


def _dep(group: str) -> Any:
    from kgspin_core.surface.parser_facts import active
    return active(reader="flow._contrast").dep[group]


# ------------------------------------------------------------------ the words a phrase introduces


class Introduced(NamedTuple):
    """One phrase of a sentence and the words it introduces; every span is sentence-relative."""

    phrase: str
    at: Span
    spans: Tuple[Span, ...]
    #: A possessive pronoun stands among them ("its").
    possessive: bool
    #: The word that heads the subject of the statement the phrase belongs to; None where the parse gives none.
    subject: Optional[Span]

    def holds(self, span: Sequence[int]) -> bool:
        return any(a <= int(span[0]) < b for a, b in self.spans)


def introduced(doc: Any, text: str, phrases: Sequence[str]) -> List[Introduced]:
    """Each declared phrase in the sentence with the words it introduces, by the parse, in reading order:

    * what depends on the phrase and stands after it ("than <Orvik Corporation>"), a statement joined to it aside;
    * else the word it hangs on, where that follows ("<build its own plant>" in "rather than build its own plant");
    * else the word joined to the one it hangs on ("leased, rather than <acquired>, Harvell");
    * else the constituent that begins right behind it (:func:`_begins`), where the parse hangs neither on the other.

    A verb contrasted with a main verb that has no object of its own before the phrase shares its object with it: in
    "leased, rather than acquired, Harvell" both are about Harvell, which is outside. The parse may instead hang such a
    verb on the noun behind the comma, as if it described it; it is read the same. A phrase the parse gives no words
    introduces nothing."""
    from kgspin_core.execution._word_edges import lower_in_place, search_whole
    out: List[Introduced] = []
    if doc is None:
        return out
    low = lower_in_place(text)
    verbal = _dep("verb_tags") | _dep("auxiliary_tags")
    for phrase in sorted(phrases, key=len, reverse=True):
        at = 0
        while (found := search_whole(low[at:], phrase)) is not None:
            a, b = at + found.start(), at + found.end()
            at = b
            own = [t for t in doc if a <= t.idx < b]
            if not own or any(g.at[0] <= a and b <= g.at[1] for g in out):      # a longer phrase holds this one
                continue
            inside, last = {t.i for t in own}, own[-1].i
            tops = [t.head for t in own if t.head.i not in inside]
            heads = [c for t in own for c in t.children if c.i > last and not _joined(c)]
            if not heads:
                heads = [h for h in tops if h.i > last]
            if not heads:
                heads = [c for h in tops for c in h.children if c.i > last and c.dep_ in _dep("conjunct")][:1]
            if not heads:
                heads = _begins(doc, last + 1, inside)
            bare = bool(tops) and tops[0].i < own[0].i and not _complements(tops[0], tops[0].i, own[0].i)
            if bare:
                heads = [next((v for v in h.children if last < v.i < h.i and v.pos_ in verbal and doc[v.i + 1].text == ","
                               ), h) for h in heads]
            held = {t.i for h in heads for t in h.subtree} - inside
            for h in heads:
                if bare and h.pos_ in verbal:
                    held -= {t.i for c in _complements(h, h.i, len(doc)) for t in c.subtree}
            tokens = [t for t in doc if t.i in held and t.i > last]
            spans: List[Span] = []
            for prev, t in zip([None, *tokens], tokens):
                end = t.idx + len(t.text)
                if prev is not None and prev.i == t.i - 1:
                    spans[-1] = (spans[-1][0], end)
                else:
                    spans.append((t.idx, end))
            if spans:
                subject = _subject(tops[0] if tops else None, held | inside)
                out.append(Introduced(
                    phrase, (a, b), tuple(spans),
                    any(t.pos_ in _dep("pronoun_tags") and t.dep_ in _dep("possessor") for t in tokens),
                    subject and (subject.idx, subject.idx + len(subject.text))))
    return sorted(out, key=lambda g: g.at)


def _begins(doc: Any, at: int, inside: set) -> List[Any]:
    """The head of the largest constituent whose first word is ``doc[at]``, the words ``inside`` not among it."""
    if at >= len(doc) or _joined(doc[at]):
        return []
    top = doc[at]
    while top.head.i != top.i and top.head.i not in inside:
        words = {t.i for t in top.head.subtree}
        if min(words) != at or words & inside:
            break
        top = top.head
    return [top]


def _joined(token: Any) -> bool:
    """Does it stand beside a word without depending on what it says: punctuation, "and", what "and" joins on?"""
    return any(token.dep_ in _dep(group) for group in ("punctuation", "coordinator", "conjunct"))


def _complements(verb: Any, after: int, before: int) -> List[Any]:
    """The verb's own dependents that stand between two tokens, punctuation and coordination aside."""
    return [c for c in verb.children if after < c.i < before and not _joined(c)]


def _subject(top: Any, held: set) -> Any:
    """The subject nearest above ``top`` in the parse, outside the words ``held``."""
    while top is not None:
        for c in top.children:
            if c.dep_ in _dep("subject") and c.i not in held:
                return c
        top = top.head if top.head.i != top.i else None
    return None


# ------------------------------------------------------------------ the reading


class Contrasts:
    """Asks of one reading at a time whether a contrast denies it; each sentence is parsed once."""

    def __init__(self, at: Any, parses: bool) -> None:
        #: ``at``: the text the readings stand in (:class:`._reading_worth.Text`).
        self.at, self.parses = at, parses
        self._read: Dict[Tuple[int, Tuple[str, ...]], Optional[List[Introduced]]] = {}
        self._names: Dict[int, List[Tuple[Span, str]]] = {}
        #: Relationships whose phrase stands in a sentence with no parse to read it by.
        self.unread: set = set()

    def in_sentence(self, sentence: Mapping[str, Any], predicate: str) -> Optional[List[Introduced]]:
        """The relationship's phrases in the sentence; None where one stands there and nothing parses it."""
        from kgspin_core.execution._word_edges import lower_in_place, search_whole
        policy = self.at.policy(predicate)
        if not policy.enabled or not policy.inversion_markers:
            return []
        key = (int(sentence["index"]), policy.inversion_markers)
        if key not in self._read:
            text = str(sentence.get("text") or "")
            low = lower_in_place(text)
            here = [p for p in policy.inversion_markers if search_whole(low, p) is not None]    # no phrase, no parse
            doc = _sb()._seat_parse(text) if here and self.parses else None
            self._read[key] = [] if not here else None if doc is None else introduced(doc, text, here)
        if self._read[key] is None:
            self.unread.add(predicate)
        return self._read[key]

    def reads(self, reading: Mapping[str, Any], predicate: str) -> bool:
        """Is every phrase in the reading's sentences read by a parse?"""
        return all(self.in_sentence(s, predicate) is not None for s in self.at.sentences_of(reading))

    def denies(self, rel: Mapping[str, Any], reading: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """The contrast the reading stands across, or None: the phrase, the words it introduces, and the reading's own
        words on each side of them (spans in document offsets)."""
        predicate = str(rel.get("predicate") or "")
        for sentence in self.at.sentences_of(reading):
            for g in self.in_sentence(sentence, predicate) or ():
                inside, outside = self._sides(rel, reading, sentence, g)
                if inside and outside:
                    s0 = int(sentence["start"])
                    return {"phrase": g.phrase, "introduces": [[s0 + a, s0 + b] for a, b in g.spans],
                            "sentence_index": int(sentence["index"]),
                            "inside": [self.at.text[a:b] for a, b in inside],
                            "outside": [self.at.text[a:b] for a, b in outside]}
        return None

    def _sides(self, rel: Mapping[str, Any], reading: Mapping[str, Any], sentence: Mapping[str, Any], g: Introduced
               ) -> Tuple[List[Span], List[Span]]:
        """The reading's parts inside the words ``g`` introduces and outside them."""
        s0 = int(sentence["start"])

        def held(span: Sequence[int]) -> bool:
            return g.holds((int(span[0]) - s0, int(span[1]) - s0))
        seats = {s: reading["endpoint_spans"][s] for s in SEATS if reading["endpoint_spans"][s]}
        words = [tuple(w) for w in (reading["element"] or {}).get("spans") or ()]
        inside = [tuple(v) for v in seats.values() if held(v)]
        outside = [tuple(v) for s, v in seats.items() if not held(v) and not (
            g.possessive and self._subject_is(sentence, g, str(rel.get(s))))]
        if not words and len(inside) < len(seats):
            words = self._word_of(str(rel.get("predicate") or ""), sentence, g, sorted(map(tuple, seats.values())),
                                  bool(inside))
        among, beside = [w for w in words if held(w)], [w for w in words if not held(w)]
        if inside and not outside and among:            # one word on the side its names stand on is enough
            beside = []
        elif outside and not inside and beside:
            among = []
        return inside + among, outside + beside

    def _word_of(self, predicate: str, sentence: Mapping[str, Any], g: Introduced, names: Sequence[Span],
                 one_inside: bool) -> List[Span]:
        """The relationship word a reading that names none rests on: the declared word between its names nearest the
        later one; else a word outside the contrast, where one of its names is inside; else a word inside it, where
        the contrast names nobody and holds every such word of the sentence."""
        s0 = int(sentence["start"])
        words = self.declared(predicate, sentence)
        between = [w for w in words if len(names) > 1 and names[0][1] <= w[0] and w[1] <= names[-1][0]]
        out = [w for w in words if not g.holds((w[0] - s0, w[1] - s0))]
        if one_inside:
            return between[-1:] or out[:1]
        if any(g.holds(at) for at, _who in self._named(sentence)):
            return []
        return between[-1:] or ([] if out else words[:1])

    def declared(self, predicate: str, sentence: Mapping[str, Any]) -> List[Span]:
        """The relationship's declared words written in the sentence, in document offsets."""
        s0, out = int(sentence["start"]), set()
        for hit in self.at.state.get("rel_signal") if self.at.state.has("rel_signal") else ():
            if str(hit.predicate) == predicate and int(hit.sentence_index) == int(sentence["index"]):
                a = s0 + int(hit.anchor_start)
                out.add((a, a + len(str(hit.anchor_span or ""))))
        return sorted(out)

    def _named(self, sentence: Mapping[str, Any]) -> List[Tuple[Span, str]]:
        """Every candidate's mention in the sentence, sentence-relative, with the identity it names."""
        key = int(sentence["index"])
        if key not in self._names:
            sb = _sb()
            self._names[key] = sorted((sp, sb.identity_of(o)) for o in self.at.state.get("entity_candidate")
                                      for sp in sb._mention_spans(sentence, o))
        return self._names[key]

    def _subject_is(self, sentence: Mapping[str, Any], g: Introduced, who: str) -> bool:
        """Does the subject of the statement the phrase belongs to name ``who``?"""
        return g.subject is not None and any(
            a <= g.subject[0] < b and name == who for (a, b), name in self._named(sentence))


__all__: Sequence[str] = ("Contrasts", "Introduced", "introduced")
