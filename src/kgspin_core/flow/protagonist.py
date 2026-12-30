"""The run's protagonist: ONE resolution, shared by every spine.

The run names its protagonist in services — ``main_entity`` (a string), and
optionally ``main_entity_aliases`` (strings) and ``main_entity_identity`` (an
opaque id). Core never interprets the identity or the aliases beyond matching
an alias as a surface: they are the caller's master data, carried through to
the output so downstream dedup keys on them instead of re-deriving them from a
surface; they resolve during de-duplication, on the master-data matching side.

The protagonist is a PLACEHOLDER, never a lookup key that must occur in the
text (self-reference is a run-time placeholder). Before
this module both spines looked ``main_entity`` up among the candidates and, on
a miss, lost every filer edge: a filing run with the placeholder name
"Registrant" admitted 0 entities and 0 relationships where the as-filed legal
name admits 18 and 17 (the sprint's AC1 filing).

RESOLUTION ORDER (:func:`match`). A candidate that is the MAIN name
(``main_entity``) outranks one that is only an alias; within each:

1. an ANCHORED candidate — one whose surface carries declared decoration (a
   ``surface: strip`` token, e.g. a legal suffix) — matching a name exactly,
   then by its stripped form;
2. an unanchored candidate matching a name EXACTLY (the name as given);
3. for the main name only, a candidate that is the name WITH A DECLARED TITLE in
   front of it ("Dr. <Given> <Surname>" where a type keeps titles in its names);
4. otherwise no candidate: the caller first looks for the declared names
   WRITTEN IN THE TEXT (:func:`find_in_text`, below) and, where one is,
   births a candidate on those spans and matches again; only when the text
   does not write a declared name does it create a placeholder
   (:func:`placeholder`) typed by the bundle's protagonist declaration.

A DECLARED PROTAGONIST PRESENT VERBATIM IN THE TEXT IS A CANDIDATE.
Before it, seating depended on
which detector a flow ran: discovery_rapid is spaCy-only, spaCy does not
propose a coined name such as a spin-off's working name, and the run fell to a
placeholder that no self-reference attested — so the registrant written in the
text was never in the graph. The candidate is BORN by its own source,
:data:`PROTAGONIST_DECLARATION` (an attribute and a ledger mechanism, not a
typing family: it casts no vote — observation types it from the evidence every
candidate gets, and the protagonist declaration marker ``register_doc_aliases``
layers onto it, exactly as for a matched or placeholder protagonist). Nothing is
force-typed or force-admitted. The search is LITERAL and compiles nothing: the
declared names are caller input, so no regular expression is ever built from
them. The text's whitespace and case are folded once, each folded name is
found with ``str.find``, and word boundaries are checked by character class.
Its guards, each a ledger event: a name shorter than the minimum is not
searched; an occurrence inside (or overlapping) an existing candidate's span is
not a second candidate; an all-lower-case occurrence of a name declared with
capitals is a common word, not the name.

THE SHORT-NAME RULE is tiers 1-2 together. A short name (the legal name
without its suffix) that is also written bare in the document used to pick the bare, unanchored mention,
which admission then refused as ambiguous. An anchored form of the same name
now outranks it; an unanchored candidate that matches only after stripping (a
bare short form of a declared full name) is never taken over a placeholder.

A surface that is itself a declared self-reference ("the Company", "we") is a
MENTION of the protagonist, never the protagonist — unless it exactly equals a
declared name. That exception keeps a bundle that declares the registrant's own
name a self-reference working (the referent is the candidate, and
`evidence_anchors` refuses to resolve it onto itself), and it means a run that
names its protagonist "Registrant" matches a document candidate written exactly
"registrant" when there is one, rather than creating a placeholder.

Resolution runs before observation, so it cannot consult a candidate's type
verdict; the matched candidate or the placeholder receives the protagonist
declaration marker (``register_doc_aliases``) and the observation adjudicates
the type, as it always has.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.algebra import MarkerArray, TypedObject

#: The run services this module reads. ``main_entity`` is spine_bindings.MAIN_ENTITY.
MAIN_ENTITY = "main_entity"
MAIN_ENTITY_ALIASES = "main_entity_aliases"
MAIN_ENTITY_IDENTITY = "main_entity_identity"

#: The run-level ledger event: one per run, at the step that resolves.
PROTAGONIST_RESOLUTION = "protagonist_resolution"
MATCHED_CANDIDATE = "matched_candidate"
PLACEHOLDER_CREATED = "placeholder_created"
NONE_DECLARED = "none_declared"

#: The object-id namespace of a placeholder. It is also the synthetic id a
#: self-reference used to collapse onto when the protagonist was absent, so a
#: reader grouping by that prefix finds the same thing it always did — except
#: that it is now an admitted entity.
PLACEHOLDER_PREFIX = "protagonist:"

#: THE CANDIDATE SOURCE of a declared name written in the text: the value of a
#: born candidate's ``born_by`` attribute, and the ledger mechanism that reports
#: the search and every guard (once per run, per outcome).
PROTAGONIST_DECLARATION = "protagonist_declaration"
#: ``protagonist_declaration`` reason codes.
DECLARED_NAME_BORN = "declared_name_born"
DECLARED_NAME_NOT_IN_TEXT = "declared_name_not_in_text"
#: the text writes a declared name, but every occurrence was refused by a guard
NO_ADMISSIBLE_OCCURRENCE = "no_admissible_occurrence"
NAME_BELOW_MINIMUM_LENGTH = "name_below_minimum_length"
OCCURRENCE_INSIDE_CANDIDATE = "occurrence_inside_candidate"
OCCURRENCE_LOWER_CASE = "occurrence_lower_case"
OCCURRENCE_NOT_SCANNED = "occurrence_not_scanned"
DECLARED_NAME_REMOVED_EARLIER = "declared_name_removed_earlier"
#: The SECOND source of the same mechanism: when
#: the text does not write a declared name, the bundle's
#: ``protagonist.self_reference`` tokens written in the text ATTEST the
#: placeholder — mention candidates are born on them and resolve onto it.
SELF_REFERENCE_ATTESTED = "self_reference_attested"
#: the bundle declares no self-reference token, so nothing can attest the placeholder
NO_SELF_REFERENCE_DECLARED = "no_self_reference_declared"
SELF_REFERENCE_NOT_IN_TEXT = "self_reference_not_in_text"
#: the text writes a declared token, and every occurrence was refused by a guard
NO_ADMISSIBLE_SELF_REFERENCE = "no_admissible_self_reference"
#: the mention surface (the token with the determiner or capitalized word
#: written before it) does not qualify under the head-noun anchor rule
SELF_REFERENCE_UNQUALIFIED = "self_reference_unqualified"
#: the sentence names a DIFFERENT entity of the protagonist's declared type
#: before the token: the declared protagonist is the only self-reference
#: referent, so this occurrence attests nothing
SELF_REFERENCE_OTHER_SUBJECT = "self_reference_other_subject"
#: the value of a mention candidate's ``attested_by`` attribute
SELF_REFERENCE_SOURCE = "self_reference"
#: a mention candidate with this identity is already on the wire (a detector
#: proposed it): the resolution judges that candidate, and no second is born
SELF_REFERENCE_IDENTITY_ON_WIRE = "self_reference_identity_on_wire"

#: The minimum length, in characters of the NORMALIZED name, of a declared name
#: the text search looks for. READ FROM THE INSTANCE since schema 6.3.27
#: (`protagonist.declared_name_min_chars`) by
#: `ProtagonistView.declared_name_min_chars`. A one-character "name" is an initial or a list marker,
#: never a name the text can be searched for.
def declared_name_min_chars(bundle: Any) -> Tuple[int, str]:
    """``(floor, basis)`` for the declared-name text search: the instance's
    ``protagonist.declared_name_min_chars``."""
    return bundle.protagonist.declared_name_min_chars


def _sb():
    # the spine helpers, imported lazily: spine_bindings imports this module
    from kgspin_core.flow import spine_bindings as sb
    return sb


@dataclass(frozen=True)
class Declaration:
    """What the run said about its protagonist. Empty ``name`` = none declared."""

    name: str
    aliases: Tuple[str, ...] = ()
    identity: Optional[str] = None

    @property
    def declared(self) -> bool:
        return bool(self.name)

    @property
    def names(self) -> Tuple[str, ...]:
        """``name`` then each alias, first occurrence kept, blanks dropped."""
        out: List[str] = []
        for n in (self.name,) + self.aliases:
            if n and n not in out:
                out.append(n)
        return tuple(out)


def declaration(services: Mapping[str, Any]) -> Declaration:
    """Read the declaration from run services. Aliases and identity are opaque."""
    name = str(services.get(MAIN_ENTITY) or "").strip()
    raw = services.get(MAIN_ENTITY_ALIASES) or ()
    if isinstance(raw, str):
        raw = (raw,)
    aliases = tuple(a for a in (str(x).strip() for x in raw) if a and a != name)
    identity = services.get(MAIN_ENTITY_IDENTITY)
    identity = str(identity).strip() if identity not in (None, "") else None
    return Declaration(name=name, aliases=aliases, identity=identity or None)


@dataclass(frozen=True)
class Match:
    """The candidate :func:`match` chose, and why."""

    index: int
    surface: str
    #: the declared name it matched (``main_entity`` or an alias)
    name: str
    #: ``exact`` (normalized surface), ``stripped`` (declared decoration removed) or ``untitled`` (the title in
    #: front of the name removed)
    basis: str
    anchored: bool
    #: how many candidates matched at all — >1 is an order-dependence
    competitors: int


#: :attr:`Match.basis` of a candidate that is the main name with a declared title in front of it.
UNTITLED = "untitled"
_BASIS_RANK = {"exact": 0, "stripped": 1, UNTITLED: 2}


def match(surfaces: Sequence[str], decl: Declaration, lead: frozenset, trail: frozenset,
          is_self_reference: Optional[Callable[[str], bool]] = None, *,
          without_title: Callable[[str], Optional[str]]) -> Optional[Match]:
    """The candidate surface that IS the protagonist, or None (see the module doc).

    ``without_title`` gives the name in a surface that opens on a declared title, else None
    (``spine_bindings._title_remover``); it is compared with the main name only, never with an alias.

    ``is_self_reference`` names the surfaces that are MENTIONS of the protagonist
    (never matched); absent, no surface is one.
    """
    if not decl.declared:
        return None
    sb = _sb()
    exact = {sb._normalize(n): n for n in reversed(decl.names)}
    stripped = {sb._stripped_form(n, lead, trail): n for n in reversed(decl.names)}
    exact.pop("", None)
    stripped.pop("", None)
    main, main_stripped = sb._normalize(decl.name), sb._stripped_form(decl.name, lead, trail)
    ranked: List[Tuple[Tuple[int, int, int, int], Match]] = []
    for i, surface in enumerate(surfaces):
        if not surface:
            continue
        norm = sb._normalize(surface)
        if norm not in exact and is_self_reference is not None and is_self_reference(surface):
            # a mention of the protagonist, never the protagonist — unless it IS a
            # declared name (a bundle may declare the registrant's own name a
            # self-reference; the referent is then the candidate, not a copy of it)
            continue
        key = sb._stripped_form(surface, lead, trail)
        anchored = key != norm
        untitled = bool(main) and norm != main and sb._normalize(without_title(surface) or "") == main
        is_main = bool(main) and (norm == main or untitled or (anchored and key == main_stripped))
        if norm in exact:
            name, basis = exact[norm], "exact"
        elif key in stripped:
            name, basis = stripped[key], "stripped"
        elif untitled:
            name, basis = decl.name, UNTITLED
        else:
            continue
        if not anchored and basis == "stripped":
            # a bare short form of a declared full name: never over a placeholder
            continue
        ranked.append(((0 if is_main else 1, 0 if anchored else 1, _BASIS_RANK[basis], i),
                       Match(i, surface, name, basis, anchored, 0)))
    if not ranked:
        return None
    ranked.sort(key=lambda r: r[0])
    best = ranked[0][1]
    return Match(best.index, best.surface, best.name, best.basis, best.anchored, len(ranked))


@dataclass(frozen=True)
class Occurrence:
    """One word-bounded occurrence of a declared name in the text."""

    start: int
    end: int
    #: as the text writes it
    surface: str
    #: the declared name it is (``main_entity`` or an alias)
    name: str


def searchable_names(decl: Declaration, min_chars: int) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """``(searched, too_short)``: the declared names split by the minimum length guard."""
    sb = _sb()
    searched = tuple(n for n in decl.names if len(sb._normalize(n)) >= min_chars)
    return searched, tuple(n for n in decl.names if n not in searched)


def _fold_char(c: str) -> str:
    # lower-case one character, unless lowering changes its length (e.g. "İ"):
    # folded and original positions must stay one-to-one
    low = c.lower()
    return low if len(low) == 1 else c


def _fold(text: str) -> Tuple[str, List[int]]:
    """``(folded, pos)``: ``text`` lower-cased with every whitespace run made one
    space, and ``pos[k]`` = the index in ``text`` of folded character ``k``."""
    chars: List[str] = []
    pos: List[int] = []
    in_space = False
    for i, c in enumerate(text):
        if c.isspace():
            if not in_space:
                chars.append(" ")
                pos.append(i)
            in_space = True
        else:
            chars.append(_fold_char(c))
            pos.append(i)
            in_space = False
    return "".join(chars), pos


def _is_word_char(c: str) -> bool:
    return c.isalnum() or c == "_"


def _next_bounded(folded: str, key: str, frm: int) -> int:
    """The first word-bounded occurrence of ``key`` in ``folded`` at or after
    ``frm``, or -1. ``str.find`` only: nothing is compiled from ``key``."""
    n = len(folded)
    while True:
        i = folded.find(key, frm)
        if i < 0:
            return -1
        j = i + len(key)
        if (i == 0 or not _is_word_char(folded[i - 1])) and (j == n or not _is_word_char(folded[j])):
            return i
        # a bounded occurrence starting after i follows a non-word character at
        # or after i; skip to it (each character is stepped over once per name)
        k = i
        while k < n and _is_word_char(folded[k]):
            k += 1
        if k >= n:
            return -1
        frm = k + 1


def find_in_text(text: str, names: Sequence[str]) -> List[Occurrence]:
    """Every word-bounded occurrence of a declared name in ``text``, in order.

    The identity is :func:`match`'s: one declared name per ``_normalize`` form
    (the first declared wins), found where the text writes it up to case and
    whitespace. The match is LITERAL and compiles nothing: a declared name is
    caller input. The text is folded once (lower case, each whitespace run one
    space, so a name the document wraps across a line still matches), each
    folded name is found with ``str.find``, and a hit counts only when the
    characters on both sides are not word characters (letter, digit,
    underscore). Overlapping hits resolve leftmost first, then longest, then in
    declaration order, so a name that is a prefix of another never shadows it.

    No guard is applied here — :func:`admissible` does that — so the harness
    can ask the plain question "does the text write the registrant?" with the
    same matcher the engine uses.
    """
    sb = _sb()
    by_norm = {sb._normalize(n): n for n in reversed(list(names))}
    by_norm.pop("", None)
    keys: List[Tuple[str, str]] = []
    for name in reversed(list(by_norm.values())):       # declaration order
        key, _ = _fold(" ".join(name.split()))
        if key:
            keys.append((key, name))
    if not keys or not text:
        return []
    folded, pos = _fold(text)
    nxt = [_next_bounded(folded, key, 0) for key, _ in keys]
    out: List[Occurrence] = []
    cursor = 0
    while True:
        best: Optional[Tuple[int, int, int]] = None
        for k, (key, _) in enumerate(keys):
            if 0 <= nxt[k] < cursor:
                nxt[k] = _next_bounded(folded, key, cursor)
            if nxt[k] >= 0 and (best is None or (nxt[k], -len(key), k) < best):
                best = (nxt[k], -len(key), k)
        if best is None:
            return out
        i, _, k = best
        key, name = keys[k]
        j = i + len(key)
        start, end = pos[i], pos[j - 1] + 1
        out.append(Occurrence(start, end, text[start:end], name))
        cursor = j
        nxt[k] = _next_bounded(folded, key, cursor)


def _lower_case_form_of_a_capitalized_name(occ: Occurrence) -> bool:
    return occ.surface == occ.surface.lower() and occ.name != occ.name.lower()


def admissible(occurrences: Sequence[Occurrence], candidate_spans: Sequence[Tuple[int, int, str]]
               ) -> Tuple[List[Occurrence], Dict[str, List[Dict[str, Any]]]]:
    """The occurrences that may be born, and the refused ones by guard reason code.

    ``candidate_spans`` are ``(start, end, object_id)`` of the candidates
    already on the wire. An occurrence that shares ANY character with one of
    them is refused (:data:`OCCURRENCE_INSIDE_CANDIDATE`): either a longer
    candidate contains it ("SpinCo" inside "SpinCo Holdings Ltd"), which is a
    name of its own that :func:`match` already judged, or the two overlap,
    and a second candidate would split one stretch of text into two. Spans are
    half-open, so a candidate ending exactly where the occurrence starts does
    not touch it. One sort and a binary search per occurrence.
    """
    ordered = sorted((int(a), int(b), oid) for a, b, oid in candidate_spans if b > a)
    starts = [a for a, _b, _o in ordered]
    # running max of `end` over the sorted spans, with the span that holds it
    reach: List[Tuple[int, int]] = []
    best = (-1, -1)
    for i, (_a, b, _o) in enumerate(ordered):
        if b > best[0]:
            best = (b, i)
        reach.append(best)
    keep: List[Occurrence] = []
    refused: Dict[str, List[Dict[str, Any]]] = {}
    for occ in occurrences:
        if _lower_case_form_of_a_capitalized_name(occ):
            refused.setdefault(OCCURRENCE_LOWER_CASE, []).append(
                {"span": [occ.start, occ.end], "surface": occ.surface, "name": occ.name})
            continue
        k = bisect_right(starts, occ.end - 1)        # spans starting before occ.end
        if k and reach[k - 1][0] > occ.start:         # ...and one of them ends after occ.start
            a, b, oid = ordered[reach[k - 1][1]]
            refused.setdefault(OCCURRENCE_INSIDE_CANDIDATE, []).append(
                {"span": [occ.start, occ.end], "surface": occ.surface, "name": occ.name,
                 "candidate": oid, "candidate_span": [a, b],
                 "contained": a <= occ.start and occ.end <= b})
            continue
        keep.append(occ)
    return keep, refused


def born_candidate(occurrences: Sequence[Occurrence], section_id: str) -> TypedObject:
    """ONE candidate over the admitted occurrences, born by :data:`PROTAGONIST_DECLARATION`.

    It carries NO marker: the source is a birth, not a typing vote. Its surface
    is the first occurrence written exactly as declared, else the first
    occurrence, as written; every written form is kept.
    """
    sb = _sb()
    spans = sorted({(o.start, o.end) for o in occurrences})
    forms = sorted({o.surface for o in occurrences})
    ordered = sorted(occurrences, key=lambda o: o.start)
    first = next((o for o in ordered if o.surface == o.name), ordered[0])
    surface = first.surface
    attrs: Dict[str, Any] = {"surface": surface, "span": spans[0], "section_id": section_id,
                             "mentions": len(spans), "all_spans": spans,
                             "born_by": PROTAGONIST_DECLARATION}
    if len(forms) > 1:
        attrs["written_forms"] = forms
    return TypedObject(object_id=f"{section_id}:{sb._normalize(surface)}",
                       markers=MarkerArray(), attributes=attrs)


#: How a spine PLACES the occurrences :func:`find_in_text` found:
#: ``locate(found) -> (located, not_scanned)`` — each located occurrence with the
#: section id it is born in, and each refused one as ``{"span", "surface", "why"}``.
Locator = Callable[[Sequence[Occurrence]], Tuple[List[Tuple[Occurrence, str]], List[Dict[str, Any]]]]


def whole_text(section_id: str = "default") -> Locator:
    """The locator of a spine whose model reads the WHOLE layout text (the agentic
    spine: every prompt window is a substring of it, no sentence or section is
    withheld): every occurrence is located, in ``section_id`` — the section every
    agentic candidate carries (``enforce_schema``'s ``default:<identity>`` ids)."""
    def locate(found: Sequence[Occurrence]):
        return [(occ, section_id) for occ in found], []
    return locate


def birth_declared(state: Any, step: Any, bundle: Any, decl: Declaration,
                   cands: Sequence[Any], locate: Locator, *,
                   typed_by: str = "no marker: observation types it like any candidate"
                   ) -> Optional[TypedObject]:
    """THE declared-name search, its guards and the birth — one helper, every spine.

    Called
    by a spine only when no candidate matched the declared protagonist, BEFORE any
    placeholder is created: ``evidence_anchors`` (the deterministic spines),
    ``resolve_self_reference`` (the agentic spine) and ``detect_entities``' birth-time
    resolution (on a flow that runs no ``evidence_anchors``). Searches the layout text
    for the declared names (:func:`find_in_text`: literal, word-bounded, ``_normalize``
    identity), places each occurrence with the caller's ``locate`` (its reading scope),
    applies the guards (:func:`admissible`) and REGISTERS ONE candidate on what survives
    (:func:`born_candidate`: no marker). The caller puts it on the wire. Every outcome
    and every guard that refused something is a ``protagonist_declaration`` event, the
    same events on every spine. ``None`` = the placeholder path follows. ``typed_by``
    is the born event's words for what types the candidate on the caller's spine.
    """
    mark = _sb()._mark
    layout = state.one("layout_document") if state.has("layout_document") else {}
    text = str(layout.get("text") or "")
    # schema 6.3.27 `protagonist.declared_name_min_chars` (BOOTSTRAP_ONLY): the
    # instance's value, else the schema's `bootstrap:`
    min_chars, min_chars_basis = declared_name_min_chars(bundle)
    searched, too_short = searchable_names(decl, min_chars)
    if too_short:
        mark(state, step, PROTAGONIST_DECLARATION, "refused",
             f"declared name(s) {list(too_short)} are shorter than {min_chars} "
             f"normalized character(s) and were not searched for in the text",
             reason_code=NAME_BELOW_MINIMUM_LENGTH, names=list(too_short),
             min_chars=min_chars, min_chars_basis=min_chars_basis)
    found = find_in_text(text, searched)
    located, not_scanned = locate(found)
    if not_scanned:
        mark(state, step, PROTAGONIST_DECLARATION, "refused",
             f"{len(not_scanned)} occurrence(s) of a declared name lie where this step "
             f"does not read (across a sentence boundary, before the start signal, or "
             f"in an excluded section) and were not born",
             reason_code=OCCURRENCE_NOT_SCANNED, occurrences=not_scanned[:20],
             count=len(not_scanned))
    spans = [(int(a), int(b), o.object_id) for o in cands
             for a, b in (o.attributes.get("all_spans") or
                          ([o.attributes["span"]] if o.attributes.get("span") else []))]
    keep, refused = admissible([occ for occ, _sec in located], spans)
    for code, items in sorted(refused.items()):
        mark(state, step, PROTAGONIST_DECLARATION, "refused",
             (f"{len(items)} occurrence(s) of a declared name share characters with "
              f"a candidate already on the wire (e.g. {items[0]['candidate']!r}); that "
              f"candidate was judged by the match and a second one is not born"
              if code == OCCURRENCE_INSIDE_CANDIDATE else
              f"{len(items)} all-lower-case occurrence(s) of a name declared with "
              f"capitals are a common word, not the name, and were not born"),
             reason_code=code, occurrences=items[:20], count=len(items))
    if not keep:
        mark(state, step, PROTAGONIST_DECLARATION, "no_op",
             (f"the declared name(s) {list(decl.names)} are written in the text "
              f"{len(found)} time(s), and every occurrence was refused by a guard "
              f"above: the placeholder path follows"
              if found else
              f"the declared name(s) {list(searched)} are not written in the text: "
              f"the placeholder path follows"),
             reason_code=NO_ADMISSIBLE_OCCURRENCE if found else DECLARED_NAME_NOT_IN_TEXT,
             names=list(decl.names), searched=list(searched), found=len(found))
        return None
    first_section = dict(located)[min(keep, key=lambda o: o.start)]
    born = born_candidate(keep, first_section)
    if born.object_id in state.objects:
        # a candidate with this identity was born and REMOVED by an earlier step
        # (a sieve): its removal stands — this source never re-births it
        mark(state, step, PROTAGONIST_DECLARATION, "refused",
             f"{born.object_id!r} was born earlier in this run and removed by an earlier "
             f"step; the declared name does not re-birth it",
             reason_code=DECLARED_NAME_REMOVED_EARLIER, object_id=born.object_id)
        return None
    state.register(born)
    mark(state, step, PROTAGONIST_DECLARATION, "applied",
         f"no detector proposed the declared protagonist; it is WRITTEN in the text "
         f"{len(keep)} time(s), so a candidate {born.attributes['surface']!r} is born on "
         f"those spans ({typed_by})",
         reason_code=DECLARED_NAME_BORN, object_id=born.object_id,
         surface=born.attributes["surface"], spans=[list(sp) for sp in born.attributes["all_spans"]][:50],
         names=sorted({o.name for o in keep}), min_chars=min_chars)
    return born


def mention_candidate(occurrences: Sequence[Occurrence], section_id: str) -> TypedObject:
    """ONE self-reference MENTION candidate over occurrences of one written form.

    Born like :func:`born_candidate` (same source, no marker), and marked
    ``attested_by: self_reference``: it is a mention of the placeholder, never
    an entity. ``evidence_anchors``' own self-reference resolution relabels it
    onto the placeholder, which is what locates and seats the placeholder.
    """
    obj = born_candidate(occurrences, section_id)
    obj.attributes = dict(obj.attributes, attested_by=SELF_REFERENCE_SOURCE)
    return obj


def mention_start(text: str, occ: Occurrence, floor: int, determiners: frozenset) -> int:
    """Where the MENTION a self-reference token heads begins in ``text``.

    The token is a head-noun anchor, so the surface that is
    qualified is the token plus the ONE word written immediately before it
    (whitespace only between them, not before ``floor`` = the sentence start)
    when that word could change what the token refers to: a declared
    determiner of either class ("the Company" qualifies; "a company" is
    refused as indefinite), or a capitalized word before a capitalized token
    ("Aperture Company" names something of its own and is refused). Any other
    word ("In 2024 we") is not part of the mention. Character classes only;
    the determiners are the artifact's.
    """
    k = occ.start
    while k > floor and text[k - 1].isspace():
        k -= 1
    if k == occ.start or k == floor:
        return occ.start
    j = k
    while j > floor and (text[j - 1].isalnum() or text[j - 1] == "_"):
        j -= 1
    word = text[j:k]
    if not word:
        return occ.start
    if word.lower() in determiners:
        return j
    if word[0].isupper() and occ.surface[:1].isupper():
        return j
    return occ.start


def stamp(obj: TypedObject, decl: Declaration, *, placeholder_: bool) -> None:
    """The output fields every protagonist carries (sprint item 3).

    ``is_protagonist`` is the engine's existing marker; ``protagonist`` is the
    output field. ``protagonist_aliases`` is named apart from ``aliases``, which
    already holds the forms the DOCUMENT wrote (all-caps renderings) and is
    read as such by the provenance gate — injected master-data aliases are not
    forms the document wrote.
    """
    attrs: Dict[str, Any] = dict(obj.attributes, is_protagonist=True, protagonist=True,
                                 placeholder=placeholder_,
                                 protagonist_aliases=list(decl.aliases))
    if decl.identity:
        attrs["identity"] = decl.identity
    obj.attributes = attrs


def placeholder(decl: Declaration) -> TypedObject:
    """A protagonist that no candidate is: surface = the declared name.

    It carries no span of its own; its evidence is its resolved self-reference
    mentions (counted in ``mentions``) and the bundle's protagonist declaration
    marker, which ``register_doc_aliases`` layers onto whatever carries
    ``is_protagonist``. Admission admits it on those mentions (the provenance
    gate's placeholder basis).
    """
    sb = _sb()
    obj = TypedObject(
        object_id=f"{PLACEHOLDER_PREFIX}{sb._normalize(decl.name)}",
        markers=MarkerArray(),
        attributes={"surface": decl.name, "span": None, "section_id": "default",
                    "mentions": 0, "all_spans": []},
    )
    stamp(obj, decl, placeholder_=True)
    return obj


#: A placeholder no self-reference mention resolved onto: nothing attests it.
PLACEHOLDER_WITHOUT_MENTIONS = "protagonist_placeholder_without_mentions"


def first_mention_span(candidates: Sequence[Any], protagonist_id: str) -> Optional[Tuple[int, int]]:
    """The earliest span of a mention resolved onto ``protagonist_id`` — what locates a placeholder."""
    spans = [tuple(o.attributes["span"]) for o in candidates
             if o.attributes.get("resolves_to") == protagonist_id and o.attributes.get("span")]
    return min(spans) if spans else None


def is_placeholder(obj: Any) -> bool:
    attrs = getattr(obj, "attributes", None) or {}
    return bool(attrs.get("placeholder")) and bool(attrs.get("is_protagonist"))


def record(state: Any, step: Any, decl: Declaration, *, outcome: str,
           chosen: Optional[Match] = None, protagonist_id: Optional[str] = None,
           candidates: int = 0, born_by: Optional[str] = None) -> None:
    """THE run-level event: how this run's protagonist was resolved. Once per run."""
    sb = _sb()
    inputs: Dict[str, Any] = {
        "reason_code": outcome, "main_entity": decl.name,
        "aliases": list(decl.aliases), "identity": decl.identity,
        "protagonist": protagonist_id, "candidates": candidates,
    }
    if outcome == MATCHED_CANDIDATE and chosen is not None:
        reason = (f"the declared protagonist {decl.name!r} matched the candidate "
                  f"{chosen.surface!r} ({chosen.basis} match on {chosen.name!r}, "
                  f"{'anchored' if chosen.anchored else 'unanchored'}; "
                  f"{chosen.competitors} candidate(s) matched) — it keeps its own evidence")
        inputs.update(matched_surface=chosen.surface, matched_name=chosen.name,
                      basis=chosen.basis, anchored=chosen.anchored,
                      competitors=chosen.competitors)
        if born_by:
            reason += (f"; the candidate was BORN by {born_by!r} on the declared name "
                       f"written in the text, no detector having proposed it")
            inputs["born_by"] = born_by
        verdict = "applied"
    elif outcome == PLACEHOLDER_CREATED:
        reason = (f"no candidate is the declared protagonist {decl.name!r} "
                  f"(names tried: {list(decl.names)}), so a PLACEHOLDER protagonist "
                  f"was created: its surface is the declared name, its type the "
                  f"bundle's protagonist declaration, its evidence the self-reference "
                  f"mentions that resolve onto it")
        if born_by:
            reason += (f"; its mention candidates were BORN by {born_by!r} on the "
                       f"declared self-reference tokens written in the text")
            inputs["attested_by"] = SELF_REFERENCE_SOURCE
            inputs["born_by"] = born_by
        verdict = "applied"
    else:
        reason = ("NO PROTAGONIST DECLARED for this run: the `main_entity` service is "
                  "empty, so there is nothing to match and no placeholder to create")
        verdict = "no_op"
    sb._mark(state, step, PROTAGONIST_RESOLUTION, verdict, reason, **inputs)
