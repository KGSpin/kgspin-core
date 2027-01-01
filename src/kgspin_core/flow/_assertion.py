"""Is the statement a reading rests on made as a fact, or does its sentence deny it or only suppose it?

A sentence can say that something is not so ("did not acquire", "failed to acquire") or that it might be ("may
acquire"). Both are read from the parse, one sentence at a time, so a marker never reaches the sentence or the list
after its own. What a marker attaches to is the STATEMENT of the reading (:func:`statement`):

* the word that relates the reading's two names (:func:`relating`) and the words that join it to them in the parse
  (:func:`._contradictors.chain`), names aside. What lies beyond a name, or beyond a verb that hangs on another as
  anything but its complement, is another statement: "O did not pay a dividend after acquiring H", "O acquired, and did
  not lease, H", "O would be small without H, which it acquired";
* and what that statement hangs from, up to ``statement_links`` steps: the verb it completes ("it is not true that
  <...>"), or the verb its noun is the subject of ("the <divestiture> of O by B did not occur"), where that verb has no
  object of its own and no name is said of the noun ("the director, <name>, did not attend").

A marker is the parser's own mark of negation, or a phrase the bundle lists. It counts where it is a word of the
statement or hangs on one by at most ``marker_links`` links, with no other verb between. A word that opens a clause
("if") speaks for that clause and, counting its links from there, for the statement the clause is a condition of ("if
approved, O will acquire H"). A listed verb ("denied") counts only as a word of the statement, and a listed word written as a name or a noun
("in May") is not that word.

A mark on a name denies what stands behind it: in "O, not H, acquired C" the parser hangs "not" on O, and the words set
aside are H's. The reading is denied where its parts stand on both sides of them, as for a contrast phrase
(:mod:`._contrast`), so in "O competes with H and P, but not C" only C is denied. A listed word on a name ("neither H nor
C") denies the readings with that name.

A denial that is itself denied states the fact: a denying verb ("did not fail to acquire"), or a marked verb whose
statement hangs on another marked verb ("it is not true that O never acquired H"). Marks on one verb, or on verbs joined
side by side ("did not and never will"), say one denial. A mark on a name is no second denial: in "O did not acquire H,
not even P" nothing is acquired.

A reading that rests on several words is read with the one that frees it. Past and future are not asked here: they
leave the fact and mark it (:mod:`kgspin_core.relationship_fields.fillers`, ``tense``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from kgspin_core.flow._contradictors import _named, _top, _up, _within, chain
from kgspin_core.flow import _formations as _FM
from kgspin_core.flow._contrast import _begins

Span = Tuple[int, int]
DENIAL = "denial"
SPECULATION = "speculation"
#: The block of ``relationship_defaults.precision`` these settings stand in.
BLOCK = "assertion"


class Policy(NamedTuple):
    """The ``assertion`` settings a relationship reads."""

    denial_words: Tuple[str, ...] = ()
    denial_weight: float = 0.0
    speculation_words: Tuple[str, ...] = ()
    speculation_weight: float = 0.0
    marker_links: int = 0
    statement_links: int = 0

    @property
    def asks(self) -> bool:
        """Can what a sentence says cost a reading anything? Where it cannot, nothing is asked and nothing parsed."""
        return bool(self.denial_weight or self.speculation_weight)


class Marker(NamedTuple):
    """What a sentence says against a reading: ``denial`` or ``speculation``, the word, and where it stands."""

    kind: str
    word: str
    at: Span


def policy_from_bundle(bundle: Any, predicate: str) -> Policy:
    """The settings the relationship reads, as the bundle writes them (the load refuses a missing one by name)."""
    from kgspin_core.execution._native_precision import edge_precision_block
    block = edge_precision_block(bundle, predicate, BLOCK)
    if not block:
        return Policy()                              # a predicate the bundle does not hold

    def words(key: str) -> Tuple[str, ...]:
        return tuple(sorted({str(w).strip().lower() for w in block[key]}, key=lambda w: (-len(w), w)))

    def number(key: str, whole: bool) -> Any:
        value = block[key]
        if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) or not 0 <= value < float("inf"):
            raise ValueError(f"{bundle.precision_key(predicate, f'{BLOCK}.{key}')} is {value!r}; it is a "
                             f"{'whole ' if whole else ''}number of 0 or more")
        return value
    return Policy(words("denial_words"), number("denial_weight", False), words("speculation_words"),
                  number("speculation_weight", False), number("marker_links", True), number("statement_links", True))


def _dep(group: str) -> Any:
    from kgspin_core.surface.parser_facts import active
    return active(reader="flow._assertion").dep[group]


def _verbal(token: Any) -> bool:
    return token.pos_ in _dep("verb_tags") | _dep("auxiliary_tags")


def _above(token: Any, held: Set[int]) -> Optional[Any]:
    """The word the statement headed by ``token`` hangs from as a statement, or None (module docstring)."""
    if token.head.i == token.i or token.i in held:
        return None
    if token.dep_ in _dep("statement_complement"):
        return token.head
    if token.pos_ in _dep("noun_tags") and token.dep_ in _dep("subject") and not any(
            c.dep_ in _dep("object") for c in token.head.children):
        return token.head
    return None


def relating(doc: Any, names: Sequence[Sequence[int]], own: Sequence[Sequence[int]], declared: Sequence[Sequence[int]]
             ) -> List[Sequence[int]]:
    """The words that may relate ``names``, one span each: the lowest declared word, or word of the reading's ``own``, among
    those that join the names or stand above them (a noun that has not both names below it only where no other joins them: in
    "following the divestiture of O, H has not divested" the verb speaks of H); else the reading's own words, wherever they stand; else, for a
    reading that names none (a model's), the lowest verb that joins the names. Empty where there is none."""
    joined = chain(doc, names) or set()
    above = {t.i for i in joined for t in _up(doc[i])} - {t.i for n in names for t in _within(doc, n)}
    heads = [_up(_top(held)) for n in names for held in [_within(doc, n)] if held]

    def whole(top: Any) -> bool:
        return top.pos_ not in _dep("noun_tags") or all(any(t.i == top.i for t in up) for up in heads)
    placed = [(top, w) for w in dict.fromkeys(map(tuple, [*own, *declared]))
              for held in [_within(doc, w)] if held for top in [_top(held)] if top.i in above]
    if any(top.i in joined and whole(top) for top, _w in placed):
        placed = [(top, w) for top, w in placed if whole(top)]
    if placed:
        return [max(placed, key=lambda p: (len(_up(p[0])), -p[0].i))[1]]
    if own:
        return list(own)
    verbs = [(len(_up(doc[i])), -i) for i in joined & above if _verbal(doc[i])]
    if not verbs:
        return []
    lowest = doc[-max(verbs)[1]]
    return [(lowest.idx, lowest.idx + len(lowest.text))]


def _own_statement(token: Any) -> bool:
    """Is it a verb that hangs on another word as anything but its complement, and so states something of its own?"""
    return _verbal(token) and token.head.i != token.i and token.dep_ not in (
        _dep("statement_complement") | _dep("auxiliary"))


def statement(doc: Any, names: Sequence[Sequence[int]], word: Optional[Sequence[int]], links: int) -> Set[int]:
    """The words of the statement that relates ``names`` by ``word`` (module docstring); empty where the parse joins
    nothing."""
    joined = chain(doc, [*names, word] if word else names)
    if joined is None:
        return set()
    named = {t.i for n in names for t in _within(doc, n)}
    said = {t.i for t in _within(doc, word)} - named if word else joined - named
    joined = joined | said
    todo = list(said) if word else []
    while todo:
        t = doc[todo.pop()]
        near = [c for c in t.children if not _own_statement(c)] + ([] if _own_statement(t) else [t.head])
        for n in near:
            if n.i in joined and n.i not in said | named:
                said.add(n.i)
                todo.append(n.i)
    held = _named(doc, names)
    for top in [doc[i] for i in said if doc[i].head.i == i or doc[i].head.i not in said]:
        for _ in range(links):
            top = _above(top, held)
            if top is None:
                break
            said.add(top.i)
    return said


def _written(doc: Any, text: str, phrases: Sequence[str]) -> List[Tuple[str, List[Any]]]:
    """Every listed phrase written in the text with its tokens; a longer phrase holds the shorter ones inside it."""
    from kgspin_core.execution._word_edges import lower_in_place, search_whole
    low, out, taken = lower_in_place(text), [], []
    for phrase in phrases:
        at = 0
        while (found := search_whole(low[at:], phrase)) is not None:
            a, b = at + found.start(), at + found.end()
            at = b
            own = [t for t in doc if a <= t.idx < b]
            if own and not any(x <= a and b <= y for x, y in taken):
                taken.append((a, b))
                out.append((phrase, own))
    return out


def _attached(own: Sequence[Any], said: Set[int], names: Set[int], links: int) -> Optional[int]:
    """The word of the statement (or of a name) the marker's tokens hang on, or None."""
    top = _top(own)
    if top.pos_ in _dep("noun_tags"):
        return None                                  # another word of the same spelling ("May")
    if _verbal(top) and top.dep_ not in _dep("auxiliary"):
        return None                                  # a verb of another statement
    if top.dep_ in _dep("clause_opener"):
        top = top.head                               # it speaks for the clause it opens
        if top.i in said:
            return top.i
    for _ in range(links):
        if top.head.i == top.i:
            return None
        top = top.head
        if top.i in said | names:
            return top.i
        if _verbal(top):
            return None
    return None


def _set_aside(doc: Any, mark: Any, parts: Sequence[Sequence[int]]) -> bool:
    """Do the reading's parts stand on both sides of the words right behind a mark that hangs on a noun?"""
    top = _begins(doc, mark.i + 1, {mark.i})
    behind = {t.i for h in top for t in h.subtree if t.i > mark.i}
    inside = [any(t.i in behind for t in _within(doc, p)) for p in parts]
    return any(inside) and not all(inside)


def _marked_verb(token: Any) -> int:
    """The verb a mark that hangs on ``token`` denies: past the auxiliaries and the words joined to the first of a list."""
    aside = _dep("auxiliary") | _dep("conjunct")
    while token.head.i != token.i and (token.dep_ in aside or not _verbal(token)):
        token = token.head
    return token.i


def _read(doc: Any, text: str, names: Sequence[Sequence[int]], word: Optional[Sequence[int]], policy: Policy
          ) -> Optional[Marker]:
    said = statement(doc, names, word, policy.statement_links)
    parts = [*names, word] if word else names
    held = {t.i for n in names for t in _within(doc, n)}

    def found(kind: str, word: str, own: Sequence[Any]) -> Marker:
        return Marker(kind, word, (own[0].idx, own[-1].idx + len(own[-1].text)))
    marks: List[Marker] = []
    marked: Set[int] = set()                         # the verbs the marks deny
    verbs: List[Marker] = []
    listed = _written(doc, text, policy.denial_words)
    for phrase, own in listed:
        if said & {t.i for t in own}:
            verbs.append(found(DENIAL, phrase, own))
        elif (on := _attached(own, said, held, policy.marker_links)) is not None:
            marks.append(found(DENIAL, phrase, own))
            marked |= set() if on in held else {_marked_verb(doc[on])}
    in_phrase = {t.i for _p, own in listed for t in own}
    for t in doc:
        if t.dep_ not in _dep("negation") or t.i in in_phrase:
            continue
        if t.head.pos_ in _dep("noun_tags"):
            if policy.marker_links and _set_aside(doc, t, parts):
                marks.append(found(DENIAL, t.text, [t]))
        elif (on := _attached([t], said, set(), policy.marker_links)) is not None:
            marks.append(found(DENIAL, t.text, [t]))
            marked.add(_marked_verb(doc[on]))
    if ((len(marked) or bool(marks)) + len(verbs)) % 2:
        return (marks or verbs)[0]
    for phrase, own in _written(doc, text, policy.speculation_words):
        if said & {t.i for t in own} or _attached(own, said, set(), policy.marker_links) is not None:
            return found(SPECULATION, phrase, own)
    return None


def against(doc: Any, text: str, names: Sequence[Sequence[int]], own: Sequence[Sequence[int]], policy: Policy,
            declared: Sequence[Sequence[int]] = ()) -> Optional[Marker]:
    """What the sentence says against a reading of ``names`` resting on its ``own`` words (spans of the text), or None.
    ``declared``: the relationship's words written in the sentence."""
    if doc is None or not policy.asks:
        return None
    first: Optional[Marker] = None
    for word in relating(doc, names, own, declared) or [None]:
        here = _read(doc, text, names, word, policy)
        if here is None:
            return None
        first = first or here
    return first


class Assertions:
    """Asks of one reading at a time what its sentence says against it (:func:`against`)."""

    def __init__(self, contrasts: Any, bundle: Any) -> None:
        #: ``contrasts``: the contrast reader of the same step (:class:`._contrast.Contrasts`): the text, whether the flow
        #: parses, and the declared words of a sentence.
        self.contrasts, self.at, self.bundle = contrasts, contrasts.at, bundle
        self._policies: Dict[str, Policy] = {}

    def policy(self, predicate: str) -> Policy:
        if predicate not in self._policies:
            self._policies[predicate] = policy_from_bundle(self.bundle, predicate)
        return self._policies[predicate]

    def against(self, rel: Mapping[str, Any], reading: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """The marker that speaks against the reading, or None. Asked in the sentence that holds a word it rests on beside
        one of its names, or both its names. A list member is asked only in its own sentence: what a header denies says
        nothing of the list behind it."""
        names = [s for s in reading["endpoint_spans"].values() if s]
        own = (reading["element"] or {}).get("spans") or ()
        listed = reading.get(_FM.LIST_CUE_AT) is not None
        for sentence in self.at.sentences_of(reading):
            s0, s1 = int(sentence["start"]), int(sentence["end"])

            def held(spans: Any) -> List[Span]:
                return [(int(s[0]) - s0, int(s[1]) - s0) for s in spans if s0 <= int(s[0]) < s1]
            here, words = held(names), held(own)
            if not here or (len(here) < 2 and (listed or not words)):
                continue
            found = self.said(sentence, str(rel.get("predicate") or ""), here, words)
            if found is not None:
                return {"kind": found.kind, "word": found.word, "sentence_index": int(sentence["index"]),
                        "at": [s0 + found.at[0], s0 + found.at[1]]}
        return None

    def said(self, sentence: Mapping[str, Any], predicate: str, names: Sequence[Span], own: Sequence[Span]
             ) -> Optional[Marker]:
        """:func:`against` for spans of one sentence."""
        policy = self.policy(predicate)
        if not policy.asks or not self.contrasts.parses:
            return None
        from kgspin_core.flow.spine_bindings import _seat_parse
        text, s0 = str(sentence.get("text") or ""), int(sentence["start"])
        declared = [(a - s0, b - s0) for a, b in self.contrasts.declared(predicate, sentence)]
        return against(_seat_parse(text), text, names, own, policy, declared)


__all__: Sequence[str] = ("Assertions", "BLOCK", "DENIAL", "SPECULATION", "Marker", "Policy", "against", "policy_from_bundle", "relating",
                          "statement")
