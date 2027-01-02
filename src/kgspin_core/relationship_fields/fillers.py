"""The deterministic relationship-field readers (EXPERIMENTAL): one stating sentence in, field entries out.

Each reader first finds every candidate in the sentence (all discovery before any selection), then keeps the
candidates that belong to the relationship. No reader calls a model; the sentence parse is the run's pinned
``syntax`` model's, already loaded. Every list and pattern is data (:class:`~.data.FieldsData`, the bundle's
``office_titles``, the pack's parser facts); no word is written here.

THE RELATIONSHIP'S FRAME. The tokens on the dependency path between the subject's and the object's head tokens
(the head of a span is its token whose parent lies outside it): the path says which
words relate the two ("the divestiture of Y by X" runs through its noun). The frame's **governing verb** is the
deepest token of the frame tagged as a verb or an auxiliary (the pack's ``dependency_roles.verb_tags`` /
``auxiliary_tags``), except a SEE-THROUGH participle: a word of the data's ``membership_participles`` ("including",
"comprising") in a modifier role (its dependency label, or for a conjunct the label of the word it is conjoined to,
one of the pack's ``clausal_modifier`` or ``preposition`` labels) whose own object is an endpoint ("acquired several
units in 2019, including X"). It names a member of what the verb above it is about, so the nearest verb above it
governs. Every other participle in a modifier role ("excluding", "following", "regarding", "acquiring", "as and if
declared by") stays the governing verb where the path runs through it: the role labels cannot tell another event or a
thing left out from a member, so a value beyond it is not read, and its own form gives no tense. A reduced relative
("X, acquired by Y in 2019, ...") is the clause that states the relationship and is read as one. The noun a
see-through participle hangs from is a GROUP noun ("revenue of $90 million in 2021, including X"): a value that reaches
the frame there is the group's, not the relationship's. An edge whose path runs through a see-through participle is a
MEMBER's edge, wherever the parse hangs the participle: the verb's values are the group's, so it reads only a single
date (a ``date_forms`` or year match, never a range, an open range or an unparsed time) and the tense that date gives
against the document's date; never an amount ("acquired several units for $90 million in 2019, including X": X gets
2019 only). A date written in the member's own phrase (below the participle: "including X in 2018") is the member's
and replaces the group's; when such a date is refused for any reason, the member's date is unknown and none is
written. The participle is not a clause boundary for rule 4. A frame with no other verb is a nominal statement ("X,
director of Y"). An **auxiliary** of the governing
verb is a child of it tagged as an auxiliary that has no dependent of its own (a tagged child with dependents heads a
clause of its own: "..., and the manual is due").

THE FRAME STATES THE RELATIONSHIP, OR NO VALUE IS READ. The path runs through whatever verb joins the two names, and
that verb may say something else: in "A paid $5 million in 2021 to B, which it acquired in 2019" it is "paid", while the
relationship stands in the clause on B. The relationship's own cues, where the sentence writes them, tell the two apart
(``StatingSentence.cues``). A cue belongs to the verb above it (itself, when it is one), or to the path where it stands in
the phrase of a word on it ("Chairman A of B", "A's majority-owned unit is B"). Where a cue belongs to the path, the path is
the frame. Else, where its verb stands in a relative clause on one of the names, and that clause speaks of both
(its relative pronoun stands for the one, its one other pronoun in a subject's or an object's place for the other), the
frame is the path between those two pronouns, and the clause's verb governs. A cue in any other clause leaves no
frame, as does a clause that speaks of both names where neither it nor the path holds a cue: nothing ties a verb to the
relationship, and no value is written. A cue whose statement names somebody else says nothing of this relationship ("A
bought B in 2019 and acquired C in 2021"). A sentence that writes no cue, and a relationship that declares none, is read
from the path.

THE ATTACHMENT RULE (one rule, read by ``when``, ``amount`` and the tense markers). A span belongs to the
relationship when every head token of it reaches the frame by its parents, and:

1. the walk passes no verb, auxiliary or noun outside the span (the pack's ``verb_tags``, ``auxiliary_tags``,
   ``noun_tags``): a value in another clause ("which was founded in 1998") or under another noun ("after its merger
   in 2019", "a $3 billion company") is not the relationship's. An amount's walk may pass one noun of the data's
   ``price_nouns`` that hangs from one of the data's ``relationship_prepositions``, when the amount reaches it
   directly (inside its phrase, a pack ``name_part`` label: "in a $40 million deal") or through one ``price_links``
   preposition ("for a purchase price of $40 million", "for total consideration of EUR 12.5 million"), and no
   ``amount_rates`` word hangs from it ("a price per share of $40"): the noun names the relationship's own price. Any
   other noun, any other way to it ("a price above $40 million", "a price twice the $40 million paid by ..."), stops
   the walk ("an impairment charge of $8.9 million");
2. a preposition the walk enters the frame through (a token of the pack's ``dependency_roles.preposition`` outside
   the span) is one of the data's ``relationship_prepositions`` (those that introduce a deal's price or date: "for",
   "in", ...): "A acquired B, with $3 billion in assets" gives no amount. An amount the parse hangs directly on a
   frame word (no word between; for an amount on the path itself, its parent) is the relationship's price only when
   that word is the governing verb and one of the
   data's ``payment_verbs`` ("paid $40 million for X"); on any other frame word it is not ("acquired X for a price
   twice the $40 million paid by ...", where the parser makes the amount the object of "acquired");
3. the frame token it reaches is not an endpoint's own token, except the object's when the walk enters it through
   such a preposition (the parser hangs "for EUR 12.5 million" on the verb or on the object alike): a value that
   modifies the subject ("A, with $3 billion in revenue, acquired B") or modifies an endpoint through an apposition
   is the endpoint's, not the relationship's;
4. with a governing verb, the frame path from the token it reaches to that verb holds no other verb or auxiliary:
   every other verb on the subject-to-object path is a clause boundary ("A said in 2020 that it acquired B").

A WRONG VALUE IS WORSE THAN NONE. When two or more distinct values of one field attach to one edge, none is written
and the run record notes the field ``ambiguous`` (the interface has no status for it). A value is tied to its own
conjunct only through the parse; where the parser hangs every conjunct's date on the one verb ("acquired X in 2019
and Y in 2021"), nothing ties them, and both edges are left without a date.

ONE RULE PER FIELD.

* ``when``: a date, a range or an open range (``fields.yaml`` ``range_forms``, ``date_forms``; a year on its own only
  after a ``year_leads`` word) or a time with no calendar value (``unparsed_date_forms``, written ``unparsed``) that
  attaches. A date joined to another date by an ``alternative_conjunctions`` word ("in 2019 or 2020") is not written
  (``alternative_dates``).
* ``amount``: a money amount (``money_forms``: a currency symbol, code or word and a number with an optional
  ``magnitudes`` word) that attaches; ``approximate`` when an ``approximate_markers`` word is written directly before it
  (the raw text then starts at that word). An amount written directly after an ``amount_limits`` phrase ("less than",
  "up to") or directly before an ``amount_limits_after`` phrase ("or more", "or less") is a bound, and one written
  directly before an ``amount_rates`` phrase ("per share") is a rate: neither is written (``amount_limit``,
  ``amount_rate``). A bound is not approximate, so ``approximate_markers`` is not reused.
* ``title``: an ``office_titles`` entry of the bundle written in the sentence (longest first) whose head token is a
  frame token that is not an endpoint's, or a direct child of one, outside both endpoints' spans ("A, chief executive
  officer of B, joined C" gives C's edge no title: the title hangs from the subject); or, in a frame with no verb,
  one written directly before an endpoint's name that it modifies ("Chairman A of B").
* ``version``: a ``version_forms`` match inside an endpoint's span or separated from it by whitespace only. A number
  alone is never a version.
* ``tense`` is the state of the relationship at the document's date. A governing verb conjoined with verbs of other
  times that share its complement ("who is, was or will be a member of X", "acquired and will integrate X") states
  several times at once: no tense from its form or its auxiliaries. The one mix that is read is a past and a present
  joined as facts that both hold, not by an ``alternative_conjunctions`` word ("offered and still offers X": it held
  and holds); a conjunct whose form has no time adds none. Otherwise, first rule that decides: an auxiliary of the
  governing verb in ``future_auxiliaries`` (future); a ``past_markers`` phrase that attaches, so only within its own
  conjunct ("previously offered X and now offers Y" marks X only; a phrase that is the verb of another clause marks nothing here),
  or that is the verb the governing verb completes ("ceased to
  compete", "used to offer") (past); an infinitive that a verb takes ("plans to acquire", "has agreed to acquire") or
  that says what a noun is for ("an agreement to acquire"), unless the verb is one of ``realised_infinitives``
  ("continues to offer") (future); a present finite verb form (the morphology
  feature ``tense_morphology`` names, on the first auxiliary of the governing verb, else the verb itself, when
  ``finite_morphology`` marks it finite), except a present-tense ``perfect_auxiliaries`` auxiliary, which leaves the
  tense open ("has served" may still hold) (present); else the relationship's own parsed ``when`` against the
  document's date (before it: past; after it: future; containing it: present); else an ``end_markers`` word that attaches to a past verb form ("was a member of
  X until the merger") (past). A past verb form alone decides nothing: "A joined B" begins a role that holds. No document date, or dates that disagree or touch the document
  date only at a coarser precision: no entry. Telling an event relationship ("acquired", over once it happened) from
  a state relationship ("holds a position", which holds until it ends) needs a bundle fact that does not exist yet,
  so an event with a past date is read as past like a state that ended.

A rule that cannot decide writes no entry. A value the interface refuses is kept as written (``unparsed``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import regex

from kgspin_interface.relationship_fields import RelationshipFieldEntry

from kgspin_core.relationship_fields.data import FieldsData

__all__ = ["Tok", "Grammar", "StatingSentence", "Frame", "FillResult", "tokens_of", "frame_of", "fill",
           "auxiliaries_of", "attaches", "span_heads", "PriceWords"]

Span = Tuple[int, int]
_PREV_WORD = regex.compile(r"([\p{L}\p{N}']+)\s+$")


@dataclass(frozen=True)
class Tok:
    """One parsed token in document offsets: its index in the sentence, its parent's index (itself at the root), its
    coarse tag, its dependency label and its morphology features."""
    i: int
    start: int
    end: int
    text: str
    pos: str
    dep: str
    head: int
    morph: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Grammar:
    """The pack's parser facts the frame reads (``ner_models.dependency_roles``)."""
    verb_tags: FrozenSet[str]
    auxiliary_tags: FrozenSet[str]
    noun_tags: FrozenSet[str]
    preposition_labels: FrozenSet[str]
    #: the dependency labels of a verb that modifies rather than states (``clausal_modifier`` and ``preposition``)
    modifier_labels: FrozenSet[str]
    #: the labels of a conjunct, read in the role of the word it is conjoined to (``conjunct``)
    conjunct_labels: FrozenSet[str]
    #: the labels of a word that modifies a noun inside its phrase (``name_part``: compound, number modifier, ...)
    noun_part_labels: FrozenSet[str]
    #: the labels of a clause's subject (``subject``)
    subject_labels: FrozenSet[str]
    #: the labels of a verb that completes the statement of another ("ceased to <compete>": ``statement_complement``)
    complement_labels: FrozenSet[str]
    #: the labels of a verb's object (``object``) and of the word that holds a passive's agent (``passive_agent``)
    object_labels: FrozenSet[str]
    agent_labels: FrozenSet[str]
    #: the labels of a relative clause's verb (``relative_clause``)
    relative_clause_labels: FrozenSet[str]
    pronoun_tags: FrozenSet[str]
    adposition_tags: FrozenSet[str]
    #: what the morphology writes on a relative pronoun (the pack's ``relative_pronoun``: feature -> values)
    relative_pronoun: Mapping[str, FrozenSet[str]]

    @property
    def clause_tags(self) -> FrozenSet[str]:
        return self.verb_tags | self.auxiliary_tags


@dataclass(frozen=True)
class StatingSentence:
    """One admitted relationship's stating sentence: its text, where it starts in the document, and the spans of the
    subject and the object in document offsets (``None`` when the edge carries none). ``cues``: where the document writes
    the relationship's cues, in document offsets; ``None`` for a relationship that declares no cue."""
    predicate: str
    text: str
    start: int
    subject: Optional[Span]
    object: Optional[Span]
    cues: Optional[Tuple[Span, ...]] = None

    @property
    def end(self) -> int:
        return self.start + len(self.text)


def tokens_of(doc: Any, offset: int, source: str) -> Tuple[Tok, ...]:
    """The :class:`Tok` view of a spaCy ``Doc`` parsed from ``source``, the text that starts at document offset
    ``offset``. A token's text is what ``source`` writes (the parser reads one form of an apostrophe)."""
    out = []
    for t in doc:
        morph = {}
        for feat in str(t.morph).split("|") if str(t.morph) else ():
            name, _, value = feat.partition("=")
            morph[name] = value
        end = t.idx + len(t.text)
        out.append(Tok(i=t.i, start=offset + t.idx, end=offset + end, text=source[t.idx:end], pos=t.pos_,
                       dep=t.dep_, head=t.head.i, morph=morph))
    return tuple(out)


# ---------------------------------------------------------------------------------------------------------------------
# The frame
# ---------------------------------------------------------------------------------------------------------------------


def _chain(toks: Sequence[Tok], i: int) -> List[int]:
    """``i`` and its ancestors up to the root."""
    out, seen = [i], {i}
    while toks[out[-1]].head != out[-1] and toks[out[-1]].head not in seen:
        out.append(toks[out[-1]].head)
        seen.add(out[-1])
    return out


def _depth(toks: Sequence[Tok], i: int) -> int:
    return len(_chain(toks, i)) - 1


def span_heads(toks: Sequence[Tok], span: Span) -> List[int]:
    """The head tokens of a span: its tokens whose parent lies outside it (or that are the root)."""
    inside = [t.i for t in toks if t.start < span[1] and t.end > span[0]]
    members = set(inside)
    return [i for i in inside if toks[i].head == i or toks[i].head not in members]


def _span_root(toks: Sequence[Tok], span: Optional[Span]) -> Optional[int]:
    if span is None:
        return None
    heads = span_heads(toks, span)
    return min(heads, key=lambda i: (_depth(toks, i), i)) if heads else None


def _path(toks: Sequence[Tok], a: int, b: int) -> List[int]:
    ca, cb = _chain(toks, a), _chain(toks, b)
    common = set(cb)
    lca = next((x for x in ca if x in common), None)
    if lca is None:
        return []
    return ca[:ca.index(lca) + 1] + cb[:cb.index(lca)]


@dataclass(frozen=True)
class Frame:
    """The relationship's frame (module docstring): its tokens, its governing verb (``None``: nominal), its group
    nouns (a frame noun a see-through participle hangs from: "several acquisitions, including X"), and whether the
    see-through participles on its path (``members``: the edge is then a member's, ``through_member``)."""
    tokens: FrozenSet[int]
    verb: Optional[int]
    groups: FrozenSet[int] = frozenset()
    members: FrozenSet[int] = frozenset()

    @property
    def through_member(self) -> bool:
        return bool(self.members)


def frame_of(toks: Sequence[Tok], sentence: StatingSentence, grammar: Grammar,
             see_through: FrozenSet[str]) -> Optional[Frame]:
    """The frame, or ``None`` when an endpoint is not in the parsed sentence, the two are not connected, or no verb can be
    tied to the relationship (the module docstring).
    ``see_through``: the data's ``membership_participles``, case-folded (the module docstring)."""
    s, o = _span_root(toks, sentence.subject), _span_root(toks, sentence.object)
    if s is None or o is None:
        return None
    ends = _tokens_in(toks, sentence.subject) | _tokens_in(toks, sentence.object)
    frame = _frame_on(toks, _path(toks, s, o), ends, grammar, see_through)
    if frame is None or sentence.cues is None:
        return frame
    written = [held for held in (_tokens_in(toks, c) - ends for c in sentence.cues) if held]
    if any(_belongs(toks, cue, frame, grammar) for cue in written):
        return frame
    untied, elsewhere = False, set()
    for cue in written:
        if _names_another(toks, cue, ends, grammar):
            continue
        verb = _verb_above(toks, min(cue, key=lambda i: (_depth(toks, i), i)), grammar)
        clause = None if verb is None else _clause_on_a_name(toks, verb, ends, grammar)
        clause_frame = clause and _frame_on(toks, _path(toks, *clause), ends, grammar, see_through)
        if clause_frame and _belongs(toks, cue, clause_frame, grammar):
            elsewhere.add(clause_frame)
        else:
            untied = True
    if untied or elsewhere:
        return elsewhere.pop() if len(elsewhere) == 1 and not untied else None
    for t in toks:      # no cue says which of the two states it: the path, or a clause that speaks of both names
        if t.pos in grammar.clause_tags and t.i not in frame.tokens and _clause_on_a_name(toks, t.i, ends, grammar):
            return None
    return frame


def _verb_above(toks: Sequence[Tok], i: int, grammar: Grammar) -> Optional[int]:
    """The verb (or auxiliary) the token belongs to: itself, or the nearest above it. A participle inside a noun's phrase
    ("majority-owned unit") is none."""
    return next((a for a in _chain(toks, i) if _heads_a_clause(toks[a], grammar)), None)


def _heads_a_clause(t: Tok, grammar: Grammar) -> bool:
    return t.pos in grammar.clause_tags and t.dep not in grammar.noun_part_labels


def _belongs(toks: Sequence[Tok], cue: FrozenSet[int], frame: Frame, grammar: Grammar) -> bool:
    """Climbing from a token of the cue, is a token of the frame reached before the verb of a clause outside it?"""
    return any(next((a for a in _chain(toks, i) if a in frame.tokens or _heads_a_clause(toks[a], grammar)), None)
               in frame.tokens for i in cue)


def _names_another(toks: Sequence[Tok], cue: FrozenSet[int], ends: FrozenSet[int], grammar: Grammar) -> bool:
    """Does the statement the cue makes name somebody who is neither endpoint: in its verb's subject, object or agent,
    or in what the cue itself governs ("the acquisition of <C>")?"""
    from kgspin_core.execution._cue_claim import is_proper_noun_shaped
    known = {toks[i].text.casefold() for i in ends}
    verbs = {_verb_above(toks, i, grammar) for i in cue}
    agents = {t.i for t in toks if t.head in verbs and t.dep in grammar.agent_labels}
    places = {t.i for t in toks if t.i not in cue and t.i not in verbs and (
        t.head in cue and toks[t.head].pos in grammar.adposition_tags or t.head in agents
        or t.head in verbs and t.dep in grammar.subject_labels | grammar.object_labels)}
    return any(places & set(_chain(toks, t.i)) and t.pos in grammar.noun_tags and t.text.casefold() not in known
               and is_proper_noun_shaped(t.text) for t in toks)


def _clause_on_a_name(toks: Sequence[Tok], verb: int, ends: FrozenSet[int], grammar: Grammar
                      ) -> Optional[Tuple[int, int]]:
    """``(relative pronoun, other pronoun)`` where ``verb`` stands in a relative clause on an endpoint that speaks of
    both names (module docstring), else ``None``. The relative pronoun opens the clause, behind a preposition at most."""
    chain = _chain(toks, verb)
    head = next((i for i in chain if toks[i].dep in grammar.relative_clause_labels), None)
    if head is None or toks[head].head not in ends:
        return None
    clause = [t for t in toks if head in _chain(toks, t.i)]
    opening = next((t for t in clause if t.pos not in grammar.adposition_tags), None)
    if opening is None or opening.pos not in grammar.pronoun_tags:
        return None
    if any(name in opening.morph and opening.morph[name] not in values      # silent morphology: the place decides
           for name, values in grammar.relative_pronoun.items()):
        return None
    others = [t.i for t in clause if t.head == verb and t.i != opening.i and t.pos in grammar.pronoun_tags
              and t.dep in grammar.subject_labels | grammar.object_labels]
    return (opening.i, others[0]) if len(others) == 1 else None


def _frame_on(toks: Sequence[Tok], path: Sequence[int], ends: FrozenSet[int], grammar: Grammar,
              see_through: FrozenSet[str]) -> Optional[Frame]:
    """The frame of the tokens on ``path``; ``None`` for an empty one."""
    if not path:
        return None
    members = set(path)
    members_named = {i for i in members if toks[i].pos in grammar.clause_tags
                     and _names_a_member(toks, i, grammar, see_through, ends)}
    verbs = [i for i in members if toks[i].pos in grammar.clause_tags and i not in members_named]
    verb = max(verbs, key=lambda i: (_depth(toks, i), -i)) if verbs else None
    groups = frozenset(toks[i].head for i in members_named
                       if toks[i].head in members and toks[toks[i].head].pos in grammar.noun_tags)
    return Frame(tokens=frozenset(members), verb=verb, groups=groups, members=frozenset(members_named))


def _modifies(toks: Sequence[Tok], i: int, grammar: Grammar) -> bool:
    """A verb in a modifier role: its own dependency label, or, for a conjunct, the label of the word it is conjoined
    to, is a ``clausal_modifier`` or ``preposition`` label."""
    seen = {i}
    while toks[i].dep in grammar.conjunct_labels and toks[i].head not in seen:
        i = toks[i].head
        seen.add(i)
    return toks[i].dep in grammar.modifier_labels


def _names_a_member(toks: Sequence[Tok], i: int, grammar: Grammar, see_through: FrozenSet[str],
                    ends: FrozenSet[int]) -> bool:
    """A see-through participle (module docstring): a ``membership_participles`` word in a modifier role whose own
    object is an endpoint ("several units, including X"); the governing verb is then the nearest verb above it."""
    if toks[i].text.casefold() not in see_through or not _modifies(toks, i, grammar):
        return False
    return any(t.head == i and t.i != i and t.i in ends for t in toks)


def auxiliaries_of(toks: Sequence[Tok], verb: int, grammar: Grammar) -> List[int]:
    """The governing verb's auxiliaries, in text order (module docstring)."""
    parents = {t.head for t in toks if t.head != t.i}
    return sorted(t.i for t in toks if t.head == verb and t.i != verb and t.pos in grammar.auxiliary_tags
                  and t.i not in parents)


def _tokens_in(toks: Sequence[Tok], span: Optional[Span]) -> FrozenSet[int]:
    if span is None:
        return frozenset()
    return frozenset(t.i for t in toks if t.start < span[1] and t.end > span[0])


@dataclass(frozen=True)
class PriceWords:
    """The data's words an amount's walk reads, case-folded: at a price noun ``price_nouns``, ``price_links`` and
    ``amount_rates`` (module docstring, rule 1); at the governing verb ``payment_verbs`` (rule 2)."""
    nouns: FrozenSet[str]
    links: FrozenSet[str]
    rates: FrozenSet[str]
    payment_verbs: FrozenSet[str] = frozenset()


def attaches(toks: Sequence[Tok], frame: Frame, span: Span, grammar: Grammar, sentence: StatingSentence,
             prepositions: FrozenSet[str], price: Optional[PriceWords]) -> Optional[str]:
    """``None`` when the span belongs to the relationship (the attachment rule of the module docstring), else the
    reason it does not: ``another_clause``, ``another_noun``, ``another_preposition``, ``endpoint_modifier`` or
    ``unconnected``. ``prepositions``: the data's ``relationship_prepositions``, case-folded; ``price``: the price
    words, which only the amount reader passes (``None`` for any other span)."""
    heads = span_heads(toks, span)
    if not heads:
        return "unconnected"
    inside = _tokens_in(toks, span)
    subject, obj = _tokens_in(toks, sentence.subject), _tokens_in(toks, sentence.object)
    for h in heads:
        t, prev, walked = h, None, [h]
        while t not in frame.tokens:
            if t not in inside:
                if toks[t].pos in grammar.clause_tags:
                    return "another_clause"
                if toks[t].pos in grammar.noun_tags and not (
                        price is not None and _price_noun(toks, t, walked, inside, grammar, prepositions, price)):
                    return "another_noun"
            if toks[t].head == t:
                return "unconnected"
            prev, t = t, toks[t].head
            walked.append(t)
        through_preposition = (prev is not None and prev not in inside
                               and toks[prev].dep in grammar.preposition_labels)
        if through_preposition and toks[prev].text.casefold() not in prepositions:
            return "another_preposition"
        on = t if prev is not None else toks[h].head     # the word the amount hangs on (itself on the path: its parent)
        if price is not None and (prev is None or prev in inside) and not (
                on == frame.verb and toks[on].text.casefold() in price.payment_verbs):
            # an amount the parse hangs directly on a frame word, with no preposition or other word between, is the
            # relationship's price only on a governing payment verb ("paid $40 million for X"); on any other frame
            # word it is not ("acquired X for a price twice the $40 million paid by ...": "acquired" is no payment)
            return "another_preposition"
        if t in subject or t in obj:
            if not (t in obj and t not in subject and through_preposition):
                return "endpoint_modifier"
        if t in frame.groups:
            # a value of the group the member is named in ("revenue of $90 million in 2021, including X")
            return "another_noun"
        if frame.verb is not None and t != frame.verb:
            if any(i != frame.verb and i not in frame.members and toks[i].pos in grammar.clause_tags
                   for i in _path(toks, t, frame.verb)):
                return "another_clause"
    return None


def _price_noun(toks: Sequence[Tok], t: int, walked: Sequence[int], inside: FrozenSet[int], grammar: Grammar,
                prepositions: FrozenSet[str], price: PriceWords) -> bool:
    """A noun an amount's walk may pass (module docstring, rule 1): a ``price_nouns`` word whose parent is a
    ``relationship_prepositions`` preposition, reached from the amount directly (the amount's head modifies it inside
    its phrase, a pack ``name_part`` label) or through one ``price_links`` preposition, and with no ``amount_rates``
    word hanging from it ("a price per share of $40")."""
    head = toks[t].head
    if not (toks[t].text.casefold() in price.nouns and head != t and toks[head].dep in grammar.preposition_labels
            and toks[head].text.casefold() in prepositions):
        return False
    if any(c.head == t and c.i != t and c.text.casefold() in price.rates for c in toks):
        return False
    below = [i for i in walked[:-1] if i not in inside]          # the tokens between the amount and the noun
    if not below:
        return walked[-2] in inside and toks[walked[-2]].dep in grammar.noun_part_labels
    return (len(below) == 1 and toks[below[0]].dep in grammar.preposition_labels
            and toks[below[0]].text.casefold() in price.links)


# ---------------------------------------------------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Found:
    """One candidate: its span in the sentence (sentence offsets), the form that found it and its match."""
    start: int
    end: int
    form: str
    match: Any


def _scan(text: str, forms: Iterable[Any], taken: List[Span]) -> List[Found]:
    """Every match of every form, then the leftmost-longest non-overlapping set (earlier form on a tie), outside the
    spans already taken. All candidates are listed before any is chosen."""
    order = list(forms)
    hits = [(m.start(), -(m.end() - m.start()), k, f.key, m)
            for k, f in enumerate(order) for m in f.pattern.finditer(text, overlapped=True)
            if m.end() > m.start()]
    out: List[Found] = []
    for start, neg_len, _k, key, m in sorted(hits, key=lambda h: (h[0], h[1], h[2])):
        end = start - neg_len
        if any(start < b and end > a for a, b in taken):
            continue
        taken.append((start, end))
        out.append(Found(start=start, end=end, form=key, match=m))
    return out


def _partial_date(groups: Mapping[str, Optional[str]], prefix: str, months: Mapping[str, Any]) -> Optional[str]:
    def g(name: str) -> Optional[str]:
        return groups.get(prefix + name)
    year = g("year")
    if not year:
        return None
    month: Optional[int] = None
    if g("month"):
        month = int(months[str(g("month")).casefold().rstrip(".")])
    elif g("month_number"):
        month = int(str(g("month_number")))
    day = int(str(g("day"))) if g("day") else None
    if month is None:
        return f"{int(year):04d}"
    if day is None:
        return f"{int(year):04d}-{month:02d}"
    return f"{int(year):04d}-{month:02d}-{day:02d}"


def _groups(m: Any) -> Dict[str, Optional[str]]:
    """Named groups that matched (a name repeated across alternatives keeps the one that matched)."""
    out: Dict[str, Optional[str]] = {}
    for name in m.re.groupindex:
        value = m.group(name)
        if value is not None:
            out[name] = value
    return out


@dataclass(frozen=True)
class Candidate:
    field: str
    start: int            # sentence offsets
    end: int
    value: Any            # None: unparsed
    form: str


def discover_when(text: str, data: FieldsData) -> List[Candidate]:
    months = data.folded_mapping("months")
    taken: List[Span] = []
    out: List[Candidate] = []
    for f in _scan(text, data.forms("range_forms"), taken):
        g = _groups(f.match)
        value: Dict[str, str] = {}
        for slot in ("start", "end", "on"):
            d = _partial_date(g, slot + "_", months)
            if d:
                value[slot] = d
        out.append(Candidate("when", f.start, f.end, value or None, f.form))
    for f in _scan(text, data.forms("date_forms"), taken):
        d = _partial_date(_groups(f.match), "", months)
        out.append(Candidate("when", f.start, f.end, {"on": d} if d else None, f.form))
    leads = data.folded_words("year_leads")
    for f in [f for f in _scan(text, data.forms("year_form"), [])
              if not any(f.start < b and f.end > a for a, b in taken)]:
        prev = _PREV_WORD.search(text[:f.start])
        if prev is None or prev.group(1).casefold() not in leads:
            continue
        taken.append((f.start, f.end))
        out.append(Candidate("when", f.start, f.end, {"on": _partial_date(_groups(f.match), "", months)}, f.form))
    for f in _scan(text, data.forms("unparsed_date_forms"), taken):
        out.append(Candidate("when", f.start, f.end, None, f.form))
    return sorted(out, key=lambda c: (c.start, c.end))


def _decimal_text(number: str, exponent: int, separators: Sequence[str]) -> Optional[str]:
    for sep in separators:
        number = number.replace(sep, "")
    try:
        d = Decimal(number).scaleb(exponent)
    except InvalidOperation:
        return None
    text = format(d.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def discover_amount(text: str, data: FieldsData) -> List[Candidate]:
    symbols, words = data.mapping("currency_symbols"), data.folded_mapping("currency_words")
    codes = {c.casefold(): c for c in data.words("currency_codes")}
    magnitudes = data.folded_mapping("magnitudes")
    markers = data.folded_words("approximate_markers")
    out: List[Candidate] = []
    for f in _scan(text, data.forms("money_forms"), []):
        g = _groups(f.match)
        if g.get("symbol"):
            currency = symbols.get(g["symbol"])
        elif g.get("code"):
            currency = codes.get(g["code"].casefold())
        else:
            currency = words.get(str(g.get("word") or "").casefold())
        exponent = int(magnitudes.get(str(g.get("magnitude") or "").casefold(), 0))
        value = _decimal_text(str(g.get("number") or ""), exponent, data.words("thousands_separators"))
        if not currency or value is None:
            continue
        start = f.start
        prev = _PREV_WORD.search(text[:f.start])
        approximate = prev is not None and prev.group(1).casefold() in markers
        if approximate:
            start = prev.start(1)
        out.append(Candidate("amount", start, f.end,
                             {"value": value, "currency": currency, "approximate": approximate}, f.form))
    return out


def discover_phrases(text: str, phrases: Sequence[str], fld: str) -> List[Candidate]:
    """Every written phrase of a word list (whole words, case-insensitive, longest first), as written."""
    forms = [_Literal(t) for t in sorted({t for t in phrases if t.strip()}, key=lambda t: (-len(t), t))]
    return [Candidate(fld, f.start, f.end, text[f.start:f.end], f.form) for f in _scan(text, forms, [])]


def discover_titles(text: str, titles: Sequence[str]) -> List[Candidate]:
    return discover_phrases(text, titles, "title")


@dataclass(frozen=True)
class _Literal:
    """A title written as a word list entry, matched as a whole phrase, case-insensitive."""
    text: str

    @property
    def key(self) -> str:
        return self.text

    @property
    def pattern(self) -> Any:
        return regex.compile(r"(?<![\p{L}\p{N}])" + regex.escape(self.text) + r"(?![\p{L}\p{N}])", regex.IGNORECASE)


def discover_versions(text: str, data: FieldsData) -> List[Candidate]:
    out = []
    for f in _scan(text, data.forms("version_forms"), []):
        g = _groups(f.match)
        value = g.get("value") or text[f.start:f.end]
        out.append(Candidate("version", f.start, f.end, value, f.form))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Selection and the entries
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class FillResult:
    """The entries one sentence carries for one relationship, and what each reader found and refused."""
    entries: List[RelationshipFieldEntry] = field(default_factory=list)
    notes: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def note(self, fld: str, what: str, n: int = 1) -> None:
        self.notes.setdefault(fld, {})
        self.notes[fld][what] = self.notes[fld].get(what, 0) + n


def _overlaps(a: Span, b: Optional[Span]) -> bool:
    return b is not None and a[0] < b[1] and a[1] > b[0]


def _entry(result: FillResult, sentence: StatingSentence, c: Candidate, *, by: str, experimental: bool,
           raw_span: Optional[Span] = None) -> Optional[RelationshipFieldEntry]:
    a, b = raw_span or (sentence.start + c.start, sentence.start + c.end)
    raw = sentence.text[a - sentence.start:b - sentence.start]
    try:
        entry = RelationshipFieldEntry.model_validate({
            "field": c.field, "value": c.value, "raw": raw, "span": {"char_start": a, "char_end": b},
            "status": "parsed" if c.value is not None else "unparsed", "by": by, "experimental": experimental})
    except ValueError:
        if c.value is None:
            result.note(c.field, "refused_by_interface")
            return None
        # a value the interface refuses (a calendar error, a range that ends before it starts) is kept as written
        return _entry(result, sentence, Candidate(c.field, c.start, c.end, None, c.form), by=by,
                      experimental=experimental, raw_span=raw_span)
    result.entries.append(entry)
    result.note(c.field, "written")
    return entry


def _attached(toks: Sequence[Tok], frame: Frame, sentence: StatingSentence, cands: Sequence[Candidate],
              grammar: Grammar, data: FieldsData, result: FillResult) -> List[Candidate]:
    kept = []
    own = _members_own(toks, frame, sentence, cands)
    for c in cands:
        span = (sentence.start + c.start, sentence.start + c.end)
        if _overlaps(span, sentence.subject) or _overlaps(span, sentence.object):
            result.note(c.field, "inside_an_endpoint")
            continue
        if own and c not in own:
            # the member's own phrase dates it; the group's date is not read beside it
            result.note(c.field, "group_date")
            continue
        if c.field == "when" and _alternative_date(sentence.text, c, data):
            result.note(c.field, "alternative_dates")
            if c in own:
                return _refuse_all(own, result)
            continue
        if frame.through_member and (c.field == "amount" or not (isinstance(c.value, dict) and set(c.value) == {"on"})):
            # the edge is a member's, named through a see-through participle: only a single date is read for it
            result.note(c.field, "through_member")
            if c in own:
                return _refuse_all(own, result)
            continue
        if c.field == "amount":
            limit = _bounded(sentence.text, c, data)
            if limit is not None:
                result.note(c.field, limit)
                continue
        why = attaches(toks, frame, span, grammar, sentence, data.folded_words("relationship_prepositions"),
                       PriceWords(nouns=data.folded_words("price_nouns"), links=data.folded_words("price_links"),
                                  rates=data.folded_words("amount_rates"),
                                  payment_verbs=data.folded_words("payment_verbs")) if c.field == "amount" else None)
        if why is None:
            kept.append(c)
        elif c in own:
            # a date in the member's own phrase that is refused leaves the member's date unknown
            result.note(c.field, why)
            return _refuse_all(own, result)
        else:
            result.note(c.field, why)
    return kept


def _members_own(toks: Sequence[Tok], frame: Frame, sentence: StatingSentence,
                 cands: Sequence[Candidate]) -> List[Candidate]:
    """On a member's edge, the ``when`` candidates written in the member's own phrase (a head token below a
    see-through participle: "including X in 2018"); empty for any other edge or field."""
    if not frame.through_member:
        return []
    out = []
    for c in cands:
        heads = span_heads(toks, (sentence.start + c.start, sentence.start + c.end))
        if c.field == "when" and heads and any(frame.members & set(_chain(toks, h)) for h in heads):
            out.append(c)
    return out


def _refuse_all(own: Sequence[Candidate], result: FillResult) -> List[Candidate]:
    for c in own:
        result.note(c.field, "member_date_unknown")
    return []


def _alternative_date(text: str, c: Candidate, data: FieldsData) -> bool:
    """A date joined to another date by an ``alternative_conjunctions`` word ("in 2019 or 2020"): the sentence
    offers alternatives, so neither is the relationship's date."""
    alternatives = data.folded_words("alternative_conjunctions")
    forms = list(data.forms("date_forms")) + list(data.forms("year_form"))
    after = regex.match(r"\s+([\p{L}]+)\s+", text[c.end:])
    if after is not None and after.group(1).casefold() in alternatives:
        at = c.end + after.end()
        if any(f.pattern.match(text, at) for f in forms):
            return True
    before = regex.search(r"\s+([\p{L}]+)\s+$", text[:c.start])
    if before is not None and before.group(1).casefold() in alternatives:
        return any(m.end() == before.start() for f in forms for m in f.pattern.finditer(text[:before.start()]))
    return False


def _bounded(text: str, c: Candidate, data: FieldsData) -> Optional[str]:
    """``amount_limit`` when an ``amount_limits`` phrase is written directly before the amount ("less than $40
    million", "up to $40 million") or an ``amount_limits_after`` phrase directly after it ("$40 million or more"),
    ``amount_rate`` when an ``amount_rates`` phrase is written directly after it ("$12 per share"), else ``None``: a
    bound or a rate is not the relationship's amount."""
    before = " ".join(text[:c.start].split()).casefold()
    after = " ".join(text[c.end:].split()).casefold()
    if any(before == w or before.endswith(" " + w) for w in data.folded_words("amount_limits")):
        return "amount_limit"
    if any(regex.match(regex.escape(w) + r"(?![\p{L}\p{N}])", after) for w in data.folded_words("amount_limits_after")):
        return "amount_limit"
    if any(regex.match(regex.escape(w) + r"(?![\p{L}\p{N}])", after) for w in data.folded_words("amount_rates")):
        return "amount_rate"
    return None


def _one_value(cands: Sequence[Candidate], sentence: StatingSentence, result: FillResult) -> List[Candidate]:
    """The candidates of one field that attach, or none when they give two or more distinct values (module
    docstring: a wrong value is worse than none)."""
    keys = {json.dumps(c.value, sort_keys=True) if c.value is not None
            else "raw:" + sentence.text[c.start:c.end] for c in cands}
    if len(keys) > 1:
        for c in cands:
            result.note(c.field, "ambiguous")
        return []
    return list(cands)[:1]


def _bounds(value: Mapping[str, str]) -> Tuple[Optional[str], Optional[str]]:
    if "on" in value:
        return value["on"], value["on"]
    return value.get("start"), value.get("end")


def _cmp(date: str, document_date: str) -> int:
    """-1 / 0 / 1: ``date`` before, at (at its own precision, or the document's when that is coarser), after."""
    n = min(len(date), len(document_date))
    a, b = date[:n], document_date[:n]
    return (a > b) - (a < b)


def _tense_by_date(whens: Sequence[RelationshipFieldEntry], document_date: Optional[str]
                   ) -> Optional[Tuple[str, RelationshipFieldEntry]]:
    if not document_date:
        return None
    verdicts = set()
    for w in whens:
        if w.value is None:
            continue
        lo, hi = _bounds(w.value.model_dump(mode="json"))
        if hi is not None and _cmp(hi, document_date) < 0:
            verdicts.add("past")
        elif lo is not None and _cmp(lo, document_date) > 0:
            verdicts.add("future")
        elif (lo is None or _cmp(lo, document_date) < 0) and (hi is None or _cmp(hi, document_date) > 0):
            verdicts.add("present")
        else:
            verdicts.add(None)
    parsed = [w for w in whens if w.value is not None]
    if len(verdicts) != 1 or None in verdicts or not parsed:
        return None
    return verdicts.pop(), parsed[0]


def _matches(morph: Mapping[str, str], wanted: Mapping[str, Sequence[str]]) -> bool:
    return all(morph.get(name) in set(values) for name, values in wanted.items())


def _tense(toks: Sequence[Tok], frame: Frame, data: FieldsData, grammar: Grammar, sentence: StatingSentence,
           whens: Sequence[RelationshipFieldEntry], document_date: Optional[str]
           ) -> Optional[Tuple[str, Tuple[int, int], str]]:
    """``(tense, raw span, rule)`` or ``None``; the rule order of the module docstring."""
    def at(i: int) -> Tuple[int, int]:
        return toks[i].start, toks[i].end
    if frame.through_member:
        # a member's edge: only the tense its own single date gives (the verb's form is the group's)
        dated = _tense_by_date(whens, document_date)
        if dated is None:
            return None
        return dated[0], (dated[1].span.char_start, dated[1].span.char_end), "document_date"
    auxiliaries = auxiliaries_of(toks, frame.verb, grammar) if frame.verb is not None else []
    if frame.verb is not None and _several_times(toks, frame.verb, data, grammar):
        return None
    if frame.verb is not None:
        future = data.folded_words("future_auxiliaries")
        for i in auxiliaries:
            if toks[i].text.casefold() in future:
                return "future", at(i), "future_auxiliary"
    above = _completed(toks, frame.verb, grammar) if frame.verb is not None else frozenset()

    def marked(name: str) -> Optional[Span]:
        """The first phrase of the list ``name`` that belongs to the relationship."""
        for c in discover_phrases(sentence.text, data.words(name), "tense"):
            span = (sentence.start + c.start, sentence.start + c.end)
            if _overlaps(span, sentence.subject) or _overlaps(span, sentence.object):
                continue
            if _states_another(toks, span, frame, above, grammar):
                continue
            if above & _tokens_in(toks, span) or attaches(
                    toks, frame, span, grammar, sentence, data.folded_words("relationship_prepositions"), None) is None:
                return span
        return None
    past = marked("past_markers")
    if past is not None:
        return "past", past, "past_marker"
    governor = _infinitive_governor(toks, frame.verb, data, grammar) if frame.verb is not None else None
    if governor is not None:
        return "future", at(governor), "infinitive"
    if frame.verb is not None:
        finite_wanted = data.mapping("finite_morphology")
        finite = next((i for i in auxiliaries + [frame.verb] if _matches(toks[i].morph, finite_wanted)), None)
        if finite is not None:
            (feature, by_tense), = data.mapping("tense_morphology").items()
            tense = next((name for name, values in by_tense.items()
                          if toks[finite].morph.get(feature) in set(values)), None)
            perfect = data.folded_words("perfect_auxiliaries")
            # a past verb form alone says the statement was made of a past event, not that the relationship has
            # ended ("joined" begins a role that holds): it writes no tense; past comes from a marker or the dates
            if tense == "present" and toks[finite].text.casefold() not in perfect:
                return tense, at(finite), "finite_verb"
    dated = _tense_by_date(whens, document_date)
    if dated is not None:
        w = dated[1]
        return dated[0], (w.span.char_start, w.span.char_end), "document_date"
    if frame.verb is not None and _verb_time(toks, frame.verb, data, grammar) == "past":
        ended = marked("end_markers")
        if ended is not None:
            return "past", ended, "end_marker"
    return None


def _states_another(toks: Sequence[Tok], span: Span, frame: Frame, above: FrozenSet[int], grammar: Grammar) -> bool:
    """Is the phrase the verb of another clause of the sentence ("A sells X, while B <discontinued> Y" for A and X)?"""
    return any(toks[h].pos in grammar.verb_tags and h not in frame.tokens | above
               and toks[toks[h].head].pos in grammar.clause_tags for h in span_heads(toks, span))


def _completed(toks: Sequence[Tok], verb: int, grammar: Grammar) -> FrozenSet[int]:
    """The verbs whose statement ``verb`` completes, from the nearest up."""
    out: List[int] = []
    while toks[verb].dep in grammar.complement_labels and toks[verb].head not in (verb, *out):
        verb = toks[verb].head
        out.append(verb)
    return frozenset(out)


def _infinitive_governor(toks: Sequence[Tok], verb: int, data: FieldsData, grammar: Grammar) -> Optional[int]:
    """The word whose infinitive the governing verb is, where that puts it in the future (module docstring); a verb
    conjoined to an infinitive is read as one."""
    if not _matches(toks[verb].morph, data.mapping("infinitive_morphology")):
        return None
    seen = {verb}
    while toks[verb].dep in grammar.conjunct_labels and toks[verb].head not in seen:
        verb = toks[verb].head
        seen.add(verb)
    markers, head = data.folded_words("infinitive_markers"), toks[verb].head
    if head == verb or not any(t.head == verb and t.text.casefold() in markers for t in toks):
        return None
    if toks[verb].dep in grammar.complement_labels:
        taken = toks[head].pos in grammar.verb_tags and toks[head].text.casefold() not in data.folded_words(
            "realised_infinitives")
    else:
        taken = toks[verb].dep in grammar.modifier_labels and toks[head].pos in grammar.noun_tags
    return head if taken else None


def _verb_time(toks: Sequence[Tok], verb: int, data: FieldsData, grammar: Grammar) -> Optional[str]:
    """``future`` (a ``future_auxiliaries`` auxiliary), else the tense name (``tense_morphology``) of the finite form
    of its first auxiliary or itself."""
    auxiliaries = auxiliaries_of(toks, verb, grammar)
    if any(toks[i].text.casefold() in data.folded_words("future_auxiliaries") for i in auxiliaries):
        return "future"
    finite = next((i for i in auxiliaries + [verb] if _matches(toks[i].morph, data.mapping("finite_morphology"))),
                  None)
    if finite is None:
        return None
    (feature, by_tense), = data.mapping("tense_morphology").items()
    return next((name for name, values in by_tense.items() if toks[finite].morph.get(feature) in set(values)), None)


def _several_times(toks: Sequence[Tok], verb: int, data: FieldsData, grammar: Grammar) -> bool:
    """The governing verb shares its complement with conjoined verbs of other times ("who is, was or will be a
    member of X", "acquired and will integrate X"): the statement covers several times at once, so the verb's form
    gives no tense. The one mix that decides is a past and a present joined as facts that both hold ("offered and
    still offers X": it held and holds), not as alternatives (an ``alternative_conjunctions`` word: "is or was"). A
    conjunct with a complement of its own ("previously offered X and now offers Y") states its own relationship and
    is not read."""
    root = verb
    while toks[root].dep in grammar.conjunct_labels and toks[root].head != root:
        root = toks[root].head
    group, todo = {root}, [root]
    while todo:
        i = todo.pop()
        for t in toks:
            if t.head == i and t.i != i and t.dep in grammar.conjunct_labels and t.pos in grammar.clause_tags:
                group.add(t.i)
                todo.append(t.i)
    if len(group) < 2:
        return False
    def bare(i: int) -> bool:
        # no complement of its own: no noun, verb or preposition below it but the subject the conjuncts share
        return not any(t.i not in group and t.dep not in grammar.subject_labels
                       and (t.pos in grammar.noun_tags or t.pos in grammar.verb_tags
                            or t.dep in grammar.preposition_labels)
                       for t in toks if t.head == i and t.i != i)

    shared = [i for i in group if i == verb or bare(i)]
    times = {_verb_time(toks, i, data, grammar) for i in shared} - {None}   # a form with no time adds none
    if len(shared) < 2 or len(times) < 2:
        return False
    alternatives = data.folded_words("alternative_conjunctions")
    joined_as_facts = not any(t.head in group and t.i not in group and t.text.casefold() in alternatives for t in toks)
    return not (times == {"past", "present"} and joined_as_facts)


def fill(sentence: StatingSentence, toks: Sequence[Tok], *, declared: Mapping[str, bool], data: FieldsData,
         grammar: Grammar, office_titles: Sequence[str] = (), document_date: Optional[str] = None) -> FillResult:
    """The entries of every declared field this sentence states for the relationship (module docstring).
    ``declared``: field -> its experimental marker, as the compiled bundle declares it for the predicate."""
    result = FillResult()
    if not declared:
        return result
    frame = frame_of(toks, sentence, grammar, data.folded_words("membership_participles"))
    if frame is None:
        result.note("*", "no_frame")
        return result
    by = data.producer
    text = sentence.text
    found: Dict[str, List[Candidate]] = {}
    if "when" in declared:
        found["when"] = _attached(toks, frame, sentence, discover_when(text, data), grammar, data, result)
    if "amount" in declared:
        found["amount"] = _attached(toks, frame, sentence, discover_amount(text, data), grammar, data, result)
    if "title" in declared:
        ends = _tokens_in(toks, sentence.subject) | _tokens_in(toks, sentence.object)
        own = frame.tokens - ends
        found["title"] = []
        for c in discover_titles(text, office_titles):
            span = (sentence.start + c.start, sentence.start + c.end)
            heads = span_heads(toks, span)
            if _overlaps(span, sentence.subject) or _overlaps(span, sentence.object):
                result.note("title", "inside_an_endpoint")
            elif heads and all(i in own or toks[i].head in own for i in heads):
                found["title"].append(c)
            elif heads and frame.verb is None and any(
                    e is not None and not text[span[1] - sentence.start:e[0] - sentence.start].strip()
                    and e[0] >= span[1] and all(toks[i].head in _tokens_in(toks, e) for i in heads)
                    for e in (sentence.subject, sentence.object)):
                found["title"].append(c)   # written right before a name it modifies, no verb between the names
            else:
                result.note("title", "outside_the_frame")
    if "version" in declared:
        found["version"] = []
        for c in discover_versions(text, data):
            span = (sentence.start + c.start, sentence.start + c.end)
            if any(e is not None and (_overlaps(span, e) or not text[min(span[1], e[1]) - sentence.start:
                                                                     max(span[0], e[0]) - sentence.start].strip())
                   for e in (sentence.subject, sentence.object)):
                found["version"].append(c)
            else:
                result.note("version", "not_beside_an_endpoint")
    for fld, cands in found.items():   # every candidate found and kept or refused; only then are values chosen
        for c in _one_value(cands, sentence, result):
            _entry(result, sentence, c, by=by, experimental=declared[fld])
    if "tense" in declared:
        whens = [e for e in result.entries if e.field == "when"]
        decided = _tense(toks, frame, data, grammar, sentence, whens, document_date)
        if decided is None:
            result.note("tense", "undecided")
        else:
            tense, (a, b), rule = decided
            result.note("tense", "rule:" + rule)
            _entry(result, sentence, Candidate("tense", a - sentence.start, b - sentence.start, tense, rule),
                   by=by, experimental=declared["tense"])
    result.entries.sort(key=RelationshipFieldEntry.sort_key)
    return result
