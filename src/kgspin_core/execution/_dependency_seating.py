"""WHO a trigger's parse says stands in each seat.

The default binder seated
the RIGHTMOST typed candidate before a trigger as its subject and the FIRST
after it as its object (the legacy ``RelationshipRule.evaluate`` rule). Measured
on the finance calibration bed, that rule turns dense, CORRECT typing into
wrong edges: a counterparty, a bank or a prior employer standing between the
grammatical subject and the verb takes the subject seat. The parse that typed
those mentions has already said which one is the subject; this module reads it.

PRECEDENCE (D1), implemented by the caller with this module's answers:

1. **The parse.** The trigger's verb frame names a role per seat (below). A
   candidate of the seat's types inside the role's phrase takes the seat; a
   WRITTEN role holding no such candidate leaves the seat EMPTY — the parse has
   said who stands there, and it is not the nearest typed name.
2. **The protagonist fills an EMPTY seat**, through the arms that already exist
   (the caller's; this module never seats the registrant).
3. **Linear position** is the fallback ONLY when the parse yields no role for
   the seat: no verb frame (a nominal or copular trigger, a list unit, a table
   row), a verb without the relation, or no parse at all.

THE ROLES. Subject: ``nsubj`` of the verb; in a passive, the ``pobj`` of its
``agent``; an ``xcomp`` / ``conj`` verb with no subject of its own inherits its
governor's; a relative pronoun subject of a ``relcl`` verb is its antecedent; a
present-participle ``acl`` modifies its subject. Object: ``dobj``; else the
``pobj`` of a ``prep`` the verb governs; in a passive, the ``nsubjpass``; a
past-participle ``acl`` modifies its object; a relative pronoun object is its
antecedent.

A ROLE IS A PHRASE. A candidate fills it when its occurrence overlaps the
role head's NAME PHRASE (the head plus ``compound`` / ``flat`` / ``amod`` /
``nummod`` dependents); failing that the walk tries one ``appos`` of the head,
then a ``prep -> pobj`` chain of at most :data:`MAX_PREP_LINKS` links
("affiliates of <X>", "all of the outstanding shares of <X>"), and on the
object side a ``poss`` ("acquired <X>'s business"). A coordinated subject seats
its LAST conjunct holding a candidate, so the caller's coordination walk (C6)
reaches the others exactly as it did from the rightmost candidate; a
coordinated object seats its FIRST.

WHAT THIS READS. A dependency parse through a duck-typed token interface
(``i``, ``idx``, ``text``, ``dep_``, ``pos_``, ``head``, ``children``, optional
``morph``) — the same contract as :mod:`execution._clause_seating` — so every
rule is testable with hand-built token graphs and no model. Labels and coarse
POS only (spaCy's English labels beside their UD v2 spellings); core names no
auxiliary, no preposition, no predicate, no word.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

__all__ = [
    "SEAT_BASIS",
    "ROLE_WITHOUT_CANDIDATE",
    "AGENTLESS_PASSIVE",
    "NO_VERB_FRAME",
    "NO_ROLE",
    "PARSE_UNAVAILABLE",
    "POSITION_SUBJECT",
    "POSITION_OBJECT",
    "PROTAGONIST_EMPTY_SEAT",
    "MAX_PREP_LINKS",
    "Frame",
    "Role",
    "SeatPick",
    "verb_frame",
    "seat_by_role",
    "relative_clause_antecedent",
]

#: The R10 mechanism every seat's basis is ledgered under.
SEAT_BASIS = "seat_basis"
#: Reason codes: a written role held no candidate of the seat's types; a passive
#: wrote no agent (the subject seat is empty by the parse).
ROLE_WITHOUT_CANDIDATE = "role_without_candidate"
AGENTLESS_PASSIVE = "agentless_passive"
#: Why a seat fell back to position.
NO_VERB_FRAME = "no_verb_frame"
NO_ROLE = "no_role"
PARSE_UNAVAILABLE = "parse_unavailable"
#: The fallback bases and the protagonist's.
POSITION_SUBJECT = "position:rightmost"
POSITION_OBJECT = "position:first_after"
PROTAGONIST_EMPTY_SEAT = "protagonist:empty_seat"

#: How many ``prep -> pobj`` links the phrase walk descends. "all of the
#: outstanding shares of <X>" is two; three leaves one link of slack and stops
#: a walk from wandering down a long prepositional tail into another clause.
MAX_PREP_LINKS = 3

# The parser's part-of-speech tags and dependency labels are the language pack's
# (`dependency_roles`; ``surface/parser_facts``), read at the call - no label is written in this module. ``nmod`` in
# ``name_part``: the parse splits a legal name at its comma ("<X> Bancorp, Inc." is ``Inc.`` with ``Bancorp`` its
# ``nmod``), found on the 80-doc finance bed - the reason it is listed in the pack's group.


def _L(group: str) -> frozenset:
    """A dependency-label group of the bound pack (`dependency_roles.<group>`); ``active_subject`` is the pack's
    ``subject`` less its ``passive_subject``."""
    from kgspin_core.surface.parser_facts import active
    f = active(reader="execution._dependency_seating")
    return f.active_subject if group == "active_subject" else f.dep[group]


def _P(group: str) -> frozenset:
    """A part-of-speech group of the bound pack (`dependency_roles.<group>_tags`)."""
    from kgspin_core.surface.parser_facts import active
    return active(reader="execution._dependency_seating").dep[f"{group}_tags"]


#: How far an inheriting verb climbs for its governor's subject.
_MAX_INHERIT = 3


@dataclass(frozen=True)
class Role:
    """One seat's role in the frame: the dependency label that put it there,
    the role head token(s) in coordination order, and how it was reached."""

    label: str
    heads: Tuple[Any, ...]
    via: str = ""


@dataclass(frozen=True)
class Frame:
    """The trigger's verb frame. ``verb`` None: no frame (position decides).

    ``subject`` / ``object`` None with an empty ``*_empty`` reason: the verb has
    no such relation (position decides that seat). A non-empty ``*_empty``
    reason: the parse says the seat is EMPTY (an agentless passive)."""

    verb: Optional[Any] = None
    subject: Optional[Role] = None
    object: Optional[Role] = None
    subject_empty: str = ""


@dataclass(frozen=True)
class SeatPick:
    """What the parse put in one seat.

    ``status``: ``seated`` (``obj`` at ``span``), ``empty`` (a written role
    holding no candidate, or an agentless passive — ``reason`` says which), or
    ``no_role`` (the parse is silent on this seat; position decides)."""

    status: str
    label: str = ""
    obj: Any = None
    span: Tuple[int, int] = (-1, -1)
    reason: str = ""
    #: The role head's noun phrase (determiner and name dependents), for the
    #: caller's self-reference test; and its whole subtree, for a scope.
    phrase: Tuple[int, int] = (-1, -1)
    scope: Tuple[int, int] = (-1, -1)
    via: str = ""

    @property
    def basis(self) -> str:
        return f"dep:{self.label}" if self.label else ""


def _children(tok: Any, deps: frozenset) -> List[Any]:
    return [c for c in getattr(tok, "children", ()) if getattr(c, "dep_", "") in deps]


def _is_passive(verb: Any) -> bool:
    return any(c.dep_ in _L("auxiliary_passive") | _L("passive_subject") | _L("passive_agent") for c in verb.children)


def _past_participle(verb: Any) -> bool:
    """A participle the parse marks past (``Y, acquired by X``). Read from the
    token's morphology when the parse carries one; an ``agent`` child is proof
    enough without it."""
    if _children(verb, _L("passive_agent")):
        return True
    morph = getattr(verb, "morph", None)
    get = getattr(morph, "get", None)
    if get is None:
        return False
    # The features and values that mark a past participle are the pack's (`past_participle`)
    from kgspin_core.surface.parser_facts import active
    features = active(reader="execution._dependency_seating._past_participle").past_participle
    try:
        return all(bool(set(get(feat)) & values) for feat, values in features.items())
    # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
    except Exception:                                  # a foreign morph object
        return False


def _conjuncts(tok: Any) -> Tuple[Any, ...]:
    """``tok`` and every conjunct coordinated under it, in sentence order."""
    out, todo = [], [tok]
    while todo:
        t = todo.pop(0)
        if t in out:
            continue
        out.append(t)
        todo.extend(_children(t, _L("conjunct")))
    return tuple(sorted(out, key=lambda t: t.i))


def _relative_by_morphology(get: Any) -> Optional[bool]:
    """What the token's morphology says about a RELATIVE pronoun, by the pack's `relative_pronoun`
    features (``{PronType: [Rel]}``): None where the morphology names none of those features (it is silent), else
    whether it carries one of the values for every feature it names."""
    from kgspin_core.surface.parser_facts import active
    features = active(reader="execution._dependency_seating: relative pronoun").relative_pronoun
    named = False
    for feat, values in features.items():
        try:
            kinds = list(get(feat))
        # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
        except Exception:                              # a foreign morph object
            kinds = []
        if kinds:
            named = True
            if not set(kinds) & values:
                return False
    return True if named else None


def _is_relativizer(verb: Any, tok: Any) -> bool:
    """Is ``tok`` the RELATIVE pronoun of the ``relcl`` clause ``verb`` heads?

    The parse's own morphology says so when the model carries it
    (``PronType=Rel``); otherwise the relativizer is the pronoun that OPENS the
    clause. Any other pronoun inside the clause ("which **it** spun off") is an
    ordinary argument and never stands for the antecedent — found on a held-out
    finance fixture, where "it" was read as the antecedent and seated the
    spun-off company as the divestor."""
    if getattr(tok, "pos_", "") not in _P("pronoun"):
        return False
    morph = getattr(tok, "morph", None)
    get = getattr(morph, "get", None)
    if get is not None:
        verdict = _relative_by_morphology(get)
        if verdict is not None:
            return verdict
    sub = list(getattr(verb, "subtree", ()) or ())
    return bool(sub) and min(t.i for t in sub) == tok.i


def _antecedent(verb: Any, tok: Any) -> Tuple[Any, str]:
    """A relative pronoun argument of a ``relcl`` verb stands for the clause's
    antecedent (the verb's head)."""
    if verb.dep_ in _L("relative_clause") and _is_relativizer(verb, tok):
        return verb.head, "relcl"
    return tok, ""


def _frame_verb(doc: Sequence[Any], start: int, end: int) -> Optional[Any]:
    toks = [t for t in doc if start <= t.idx < end and str(t.text).strip()]
    if not toks:
        return None
    first = toks[0]
    if first.pos_ in _P("verb"):
        return first
    if first.pos_ in _P("auxiliary"):
        return next((t for t in toks if t.pos_ in _P("verb")), None)
    return None


def _root_predicate(verb: Any) -> bool:
    """A participle ``acl`` with no agent hanging off a NON-VERBAL
    sentence ROOT is that sentence's predicate: the parse found no finite verb
    and made the subject the root ("<date>, the Company disposed of <X>": the
    Company/ROOT, disposed/acl). Its head is then its SUBJECT and it reads in
    the active voice."""
    head = verb.head
    return (verb.dep_ in _L("clausal_modifier") and head is not verb and head.head.i == head.i
            and head.pos_ not in (_P("verb") | _P("auxiliary")) and not _children(verb, _L("passive_agent")))


def _subject_role(verb: Any, hops: int = 0) -> Tuple[Optional[Role], str]:
    if _root_predicate(verb):
        return Role("nsubj", (verb.head,), "root_acl"), ""
    if verb.dep_ in _L("clausal_modifier") and not _is_passive(verb) and not _past_participle(verb):
        return Role("nsubj", (verb.head,), "acl"), ""
    if _is_passive(verb) or (verb.dep_ in _L("clausal_modifier") and _past_participle(verb)):
        agents = [p for a in _children(verb, _L("passive_agent")) for p in _children(a, _L("prepositional_object"))]
        if agents:
            return Role("agent", tuple(c for a in agents for c in _conjuncts(a))), ""
        return None, AGENTLESS_PASSIVE
    subj = _children(verb, _L("active_subject"))
    if subj:
        head, via = _antecedent(verb, subj[0])
        return Role("nsubj", _conjuncts(head), via), ""
    if verb.dep_ in _L("inherits_subject") and verb.head is not verb and verb.head.pos_ in (_P("verb") | _P("auxiliary")) \
            and hops < _MAX_INHERIT:
        role, empty = _subject_role(verb.head, hops + 1)
        if role is not None:
            return Role(role.label, role.heads, verb.dep_), ""
        return None, empty
    return None, ""


def _object_role(verb: Any) -> Optional[Role]:
    if not _root_predicate(verb) and (
            _is_passive(verb) or (verb.dep_ in _L("clausal_modifier") and _past_participle(verb))):
        sp = _children(verb, _L("passive_subject"))
        if sp:
            head, via = _antecedent(verb, sp[0])
            return Role("nsubjpass", _conjuncts(head), via)
        if verb.dep_ in _L("clausal_modifier"):
            return Role("acl", (verb.head,), "acl")
        return None
    dobj = _children(verb, _L("object"))
    if dobj:
        head, via = _antecedent(verb, dobj[0])
        return Role("dobj", _conjuncts(head), via)
    pobjs = [p for pr in _children(verb, _L("preposition")) for p in _children(pr, _L("prepositional_object"))]
    if pobjs:
        return Role("pobj", tuple(pobjs))
    return None


def verb_frame(doc: Optional[Sequence[Any]], start: int, end: int) -> Frame:
    """The verb frame of the trigger spanning ``[start, end)`` (sentence-relative).

    The frame verb is the trigger's FIRST token when the parse tags it a verb
    (the rule ``_nominal_seating.is_nominal_trigger`` already uses: "completed
    the acquisition of" opens on a verb), or — a trigger opening on an
    auxiliary ("was acquired by") — the first verb inside the span. A trigger
    opening on a noun, an adjective or a copula has no frame."""
    if not doc:
        return Frame()
    verb = _frame_verb(doc, start, end)
    if verb is None:
        return Frame()
    subject, empty = _subject_role(verb)
    return Frame(verb=verb, subject=subject, object=_object_role(verb), subject_empty=empty)


Occurrence = Tuple[int, int, Any]


def _name_span(tok: Any) -> Tuple[int, int]:
    toks, todo = [], [tok]
    while todo:
        t = todo.pop()
        toks.append(t)
        todo.extend(_children(t, _L("name_part")))
    return (min(t.idx for t in toks), max(t.idx + len(t.text) for t in toks))


def _np_span(tok: Any) -> Tuple[int, int]:
    lo, hi = _name_span(tok)
    for d in _children(tok, _L("determiner")):
        lo = min(lo, d.idx)
    return lo, hi


def _subtree_span(tok: Any) -> Tuple[int, int]:
    sub = list(getattr(tok, "subtree", ()) or ()) or [tok]
    return (min(t.idx for t in sub), max(t.idx + len(t.text) for t in sub))


def _in_name(tok: Any, occ: Sequence[Occurrence]) -> Optional[Occurrence]:
    lo, hi = _name_span(tok)
    hits = [o for o in occ if o[0] < hi and lo < o[1]]
    if not hits:
        return None
    covering = [o for o in hits if o[0] <= tok.idx < o[1]]
    pool = covering or hits
    return max(pool, key=lambda o: (o[1] - o[0], o[0]))


def _walk(tok: Any, occ: Sequence[Occurrence], *, seat: str,
          links: int = MAX_PREP_LINKS) -> Optional[Occurrence]:
    found = _in_name(tok, occ)
    if found is not None:
        return found
    for ap in _children(tok, _L("apposition"))[:1]:
        found = _in_name(ap, occ)
        if found is not None:
            return found
    if links > 0:
        for pr in _children(tok, _L("preposition")):
            for po in _children(pr, _L("prepositional_object")):
                found = _walk(po, occ, seat=seat, links=links - 1)
                if found is not None:
                    return found
    if seat == "object":
        for ps in _children(tok, _L("possessor")):
            found = _in_name(ps, occ)
            if found is not None:
                return found
    return None


def seat_by_role(frame: Frame, seat: str, occurrences: Sequence[Occurrence], *,
                 exclude: Callable[[Any], bool] = lambda _o: False) -> SeatPick:
    """Resolve one seat from the frame against the seat's candidate occurrences.

    ``occurrences``: ``(start, end, candidate)``, sentence-relative, every
    word-bounded occurrence of every candidate whose settled type the seat
    admits. ``exclude``: a candidate barred from this seat (the identity the
    other seat already holds)."""
    if frame.verb is None:
        return SeatPick("no_role", reason=NO_VERB_FRAME)
    occ = [o for o in occurrences if not exclude(o[2])
           and not (o[0] <= frame.verb.idx < o[1])]
    if seat == "subject":
        role = frame.subject
        if role is None:
            if frame.subject_empty:
                return SeatPick("empty", label="agent", reason=frame.subject_empty)
            return SeatPick("no_role", reason=NO_ROLE)
    else:
        role = frame.object
        if role is None:
            return SeatPick("no_role", reason=NO_ROLE)
    heads = list(role.heads)
    order = list(reversed(heads)) if seat == "subject" else heads
    for head in order:
        found = _walk(head, occ, seat=seat)
        if found is not None:
            return SeatPick("seated", label=role.label, obj=found[2],
                            span=(found[0], found[1]), via=role.via,
                            phrase=_np_span(head), scope=_subtree_span(head))
    if role.label == "dobj":
        # RIGHT-NODE RAISING. "<X> acquired certain assets and assumed certain
        # liabilities of <Y>": the of-phrase completes BOTH coordinated objects
        # and the parse attaches it to the last one. When the trigger verb's own
        # object holds no candidate, the prepositional chain of a coordinated
        # verb's object (a verb sharing the subject: no subject of its own) is
        # read — the chain only, never that object's own head. Found on the JPM
        # finance fixture (a TRUE acquisition edge the role walk dropped).
        for conj in _children(frame.verb, _L("conjunct")):
            if conj.pos_ not in _P("verb") or _children(conj, _L("active_subject") | _L("passive_subject")):
                continue
            for cobj in _children(conj, _L("object")):
                for pr in _children(cobj, _L("preposition")):
                    for po in _children(pr, _L("prepositional_object")):
                        found = _walk(po, occ, seat=seat, links=MAX_PREP_LINKS - 1)
                        if found is not None:
                            return SeatPick("seated", label=role.label, obj=found[2],
                                            span=(found[0], found[1]), via="conj_shared_prep",
                                            phrase=_np_span(cobj), scope=_subtree_span(cobj))
    if role.label == "pobj":
        # A preposition the verb governs is only a role when it HOLDS a
        # candidate: "acquired in 2020" names a time, not an object.
        return SeatPick("no_role", reason=NO_ROLE)
    nps = [_np_span(h) for h in heads]
    subs = [_subtree_span(h) for h in heads]
    return SeatPick("empty", label=role.label, reason=ROLE_WITHOUT_CANDIDATE,
                    via=role.via,
                    phrase=(min(s[0] for s in nps), max(s[1] for s in nps)),
                    scope=(min(s[0] for s in subs), max(s[1] for s in subs)))


def _opening_relativizer(verb: Any) -> Optional[Any]:
    """The relative pronoun that OPENS the ``relcl`` clause ``verb`` heads,
    a pied-piped preposition allowed in front of it ("<X>, of which …").

    ``_is_relativizer`` asks whether a given argument is the relativizer; this
    finds it when the pronoun is not a direct argument of the verb (the object
    of a fronted preposition). Read from coarse POS and the parse's own
    morphology only: the clause's leading ``ADP`` tokens are skipped, the next
    token must be a ``PRON``, and a morphology that names ``PronType`` must name
    ``Rel``."""
    sub = sorted(getattr(verb, "subtree", ()) or (), key=lambda t: t.i)
    lead = [t for t in sub if str(t.text).strip()]
    i = 0
    while i < len(lead) and getattr(lead[i], "pos_", "") in _P("adposition"):
        i += 1
    if i >= len(lead) or getattr(lead[i], "pos_", "") not in _P("pronoun"):
        return None
    tok = lead[i]
    get = getattr(getattr(tok, "morph", None), "get", None)
    if get is not None and _relative_by_morphology(get) is False:
        return None
    return tok


def relative_clause_antecedent(doc: Optional[Sequence[Any]], start: int, end: int
                               ) -> Optional[Tuple[Tuple[int, int], str]]:
    """The antecedent a trigger's relative clause names as its OBJECT.

    "<X>, of which <Y> is a subsidiary, …": the trigger ``[start, end)`` sits
    inside a ``relcl`` clause attached to ``<X>``, and the clause's relative
    pronoun stands for ``<X>`` in a NON-subject role (here the object of a
    fronted preposition). The relation the clause states then has ``<X>`` as its
    object, written BEFORE the trigger where the positional rule never looks.

    Returns the antecedent head's NAME PHRASE (sentence-relative) and the
    relativizer's dependency label, or None when: there is no parse; no token of
    the trigger has a ``relcl`` ancestor (the trigger's own token included);
    the clause has no opening relative pronoun; the pronoun is the clause's
    SUBJECT ("<X>, which is a subsidiary of …" — there ``<X>`` is the subject,
    and the subject rule already reads it); or the antecedent does not stand
    before the trigger. The walk up from the trigger stops at the first verb or
    auxiliary that is not the ``relcl`` head, so a trigger in a clause NESTED
    under a relative clause ("<X>, which said that <Y> acquired <Z>") is not
    read as the relative clause's own relation. Labels and coarse POS only; no word is named."""
    if not doc:
        return None
    toks = [t for t in doc if start <= t.idx < end and str(t.text).strip()]
    if not toks:
        return None
    verb, cur = None, toks[0]
    for _ in range(len(doc)):
        if getattr(cur, "dep_", "") in _L("relative_clause"):
            verb = cur
            break
        up = getattr(cur, "head", None)     # a token double may carry no head
        if getattr(cur, "pos_", "") in (_P("verb") | _P("auxiliary")) or up is None or up is cur:
            break                    # the head of another clause: not this one's
        cur = up
    if verb is None:
        return None
    rel = _opening_relativizer(verb)
    if rel is None or getattr(rel, "dep_", "") in _L("active_subject") | _L("passive_subject"):
        return None
    head = getattr(verb, "head", None)
    if head is None or head is verb or head.idx >= start:
        return None
    return _name_span(head), str(rel.dep_)
