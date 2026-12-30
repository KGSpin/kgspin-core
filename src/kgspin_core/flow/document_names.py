"""One name written several ways inside one document: the record that says which spellings are one entity.

``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.document_name_matching`` lists the KEY STEPS of a type and how a merged entity is
named. A type without the record merges nothing: every spelling is its own entity. A per-genre record replaces the base
one whole. A step is a general rule. Its words and patterns are the language pack's (``vocabulary.*``), its numbers the
record's, never this module's. An entity is built in PASSES, safest first.

**Same tokens.** Two names are one entity when their words are equal after the listed spelling steps:

* ``strip_article``: a leading definite determiner is set aside;
* ``strip_titles``: a leading title (``name_titles``) is set aside;
* ``strip_legal_suffix``: a closing legal form (``corporate_legal_forms``) is set aside. Two DIFFERENT legal forms on one
  name are two entities, and the name without one, which could be either, joins neither;
* ``fold_accents``: letters compare without their accents;
* ``fold_case``: letters compare without their case;
* ``split_initials``: initials written as one word (``joined_initials_patterns``) are one word each.

**Tokens in order** (``ordered_tokens``). An entity keeps SLOTS: the words of its longest written name, each the fullest word
seen at that place. A shorter name joins the entity whose slots hold all its words in the same order. An initial
(``initial_patterns``) stands for a word that opens on its letter, on either side. The record writes how many words must
match (``min_matched_tokens``) and how many of those must be whole words on both sides (``min_full_words``). A name that fits
two entities joins none, and two names that would put different words in one slot join neither.

**One token** (``lone_token``). A name of one word joins the ONE entity of the document that carries the word. With two or more
carriers, of whatever type, it joins none; behind a title only the names of its own record count.

A closing generation word (``generation_suffixes``: "Jr.", "III") must be the same on both sides for ``ordered_tokens``, and a
lone name that has one joins nothing. A lone initial never joins.

**A list is not one name.** Neither pass joins a name to a longer one that writes a list word (``list_delimiters``) the
shorter does not: "<A> and <B>" is no longer form of "<B>", the reading ``cut_form`` has of the same text.

**The document's own statements**: ``defined_term``, a short form the document itself defines for a name; ``cut_form``, a form
the document writes only inside one longer name.

The step runs before typing, so a name is under a type's record when it has a vote for the type, or for the type's
parent. A name nothing has voted on yet (a short form often is one) can join a name that is under the record, and
nothing else; a name whose votes are all for other types cannot. Types that write the same record are matched together. Nothing is carried from one document to the next, and no
master data is read.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

STRIP_ARTICLE = "strip_article"
STRIP_TITLES = "strip_titles"
STRIP_LEGAL_SUFFIX = "strip_legal_suffix"
FOLD_ACCENTS = "fold_accents"
FOLD_CASE = "fold_case"
SPLIT_INITIALS = "split_initials"
ORDERED_TOKENS = "ordered_tokens"
LONE_TOKEN = "lone_token"
DEFINED_TERM = "defined_term"
CUT_FORM = "cut_form"
#: The closed vocabulary, in the order the groups stand: steps that read one spelling, passes that compare a name with an
#: entity's slots, steps that read where the document writes a name.
SPELLING_STEPS = (STRIP_ARTICLE, STRIP_TITLES, STRIP_LEGAL_SUFFIX, FOLD_ACCENTS, FOLD_CASE, SPLIT_INITIALS)
TOKEN_STEPS = (ORDERED_TOKENS, LONE_TOKEN)
DOCUMENT_STEPS = (DEFINED_TERM, CUT_FORM)
KEY_STEPS = SPELLING_STEPS + TOKEN_STEPS + DOCUMENT_STEPS

LONGEST_FORM = "longest_form"
FIRST_MENTION = "first_mention"
MOST_FREQUENT = "most_frequent"
FULLEST_TOKENS = "fullest_tokens"
NAMING = (LONGEST_FORM, FIRST_MENTION, MOST_FREQUENT, FULLEST_TOKENS)

#: The numbers a record that lists ``ordered_tokens`` writes, and no other does -> the smallest value each may have.
MIN_MATCHED, MIN_FULL = "min_matched_tokens", "min_full_words"
MINIMUMS = {MIN_MATCHED: 1, MIN_FULL: 0}

SLOT = "document_name_matching"
GENRE_SLOT = "document_name_matching_by_genre"

#: What ``resolved_by`` opens on for a name a step joined to another: ``doc_alias:<step>``.
JOINED_BY = "doc_alias:"

#: Reason codes of the refusals this module records.
KEY_CONFLICT = "name_key_conflict"
FITS_SEVERAL = "name_fits_several"
SLOT_CONTESTED = "name_slot_contested"
TOO_FEW_MATCHED = "name_too_few_matched"
GENERATION_DIFFERS = "name_generation_differs"
ACROSS_LIST_WORD = "name_across_list_word"
TOKEN_SHARED = "name_token_shared"

#: On a merged entity whose name is put together from its slots and stands in the document nowhere: that name.
SHOWN_NAME = "shown_name"

READER = "register_doc_aliases"


def name_of(obj: Any) -> str:
    """The name an entity is shown by: put together from its slots where no spelling is that name, else its surface."""
    return str(obj.attributes.get(SHOWN_NAME) or obj.attributes.get("surface") or "")


def shown(obj: Any) -> Dict[str, str]:
    """An output row's name: ``surface``, and ``written_surface`` beside it only where ``surface`` was put together from
    slots, so that a reader knows the text does not write it."""
    out = {"surface": name_of(obj)}
    return {**out, "written_surface": _written(obj)} if obj.attributes.get(SHOWN_NAME) else out


class DocumentNameMatchingError(ValueError):
    """A record that is not one of the shapes the schema declares."""


@dataclass(frozen=True)
class Recipe:
    """One type's record: its steps in order, and the naming rule of a merged entity."""
    key_steps: Tuple[str, ...]
    naming: Optional[str]
    min_matched_tokens: Optional[int] = None
    min_full_words: Optional[int] = None

    def as_record(self) -> Dict[str, Any]:
        """The record as a bundle writes it."""
        return {"key_steps": list(self.key_steps), "naming": self.naming,
                **{k: getattr(self, k) for k in MINIMUMS if getattr(self, k) is not None}}


def parse_record(raw: Any, where: str) -> Optional[Recipe]:
    """The record as a :class:`Recipe`, or None when there is none. Refused by name: anything the schema does not
    declare, a repeated or misplaced step, a minimum that is missing, and a record that merges without a naming rule."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise DocumentNameMatchingError(f"{where} is {type(raw).__name__}, not a mapping")
    unknown = sorted(set(map(str, raw)) - {"key_steps", "naming", *MINIMUMS})
    if unknown:
        raise DocumentNameMatchingError(f"{where} writes {unknown}, which the record does not declare")
    steps = raw.get("key_steps")
    if not isinstance(steps, (list, tuple)):
        raise DocumentNameMatchingError(f"{where}.key_steps is not written; it lists the steps, [] for none")
    strange = [s for s in steps if s not in KEY_STEPS]
    if strange:
        raise DocumentNameMatchingError(f"{where}.key_steps names {strange}; the steps are {list(KEY_STEPS)}")
    if len(set(steps)) != len(steps):
        raise DocumentNameMatchingError(f"{where}.key_steps names a step twice: {list(steps)}")
    ranks = [next(i for i, group in enumerate((SPELLING_STEPS, (ORDERED_TOKENS,), (LONE_TOKEN,), DOCUMENT_STEPS))
                  if s in group) for s in steps]
    if ranks != sorted(ranks):
        raise DocumentNameMatchingError(f"{where}.key_steps: the steps that read a spelling come first, then "
                                        f"`{ORDERED_TOKENS}`, then `{LONE_TOKEN}`, and {list(DOCUMENT_STEPS)} stand after "
                                        f"them")
    for key, least in MINIMUMS.items():
        value = raw.get(key)
        if ORDERED_TOKENS not in steps and key in raw:
            raise DocumentNameMatchingError(f"{where}.{key} is written and `{ORDERED_TOKENS}`, which reads it, is not "
                                            f"listed")
        if ORDERED_TOKENS in steps and (type(value) is not int or value < least):
            raise DocumentNameMatchingError(f"{where}.{key} is {value!r}; a record that lists `{ORDERED_TOKENS}` writes it, "
                                            f"a whole number of {least} or more")
    naming = raw.get("naming")
    if steps and naming not in NAMING:
        raise DocumentNameMatchingError(f"{where}.naming is {naming!r}; a record that merges names the merged entity by one "
                                        f"of {list(NAMING)}")
    if not steps and naming is not None:
        raise DocumentNameMatchingError(f"{where}.naming is written and `key_steps` is empty: nothing is merged, so "
                                        f"nothing is named")
    if naming == FULLEST_TOKENS and ORDERED_TOKENS not in steps:
        raise DocumentNameMatchingError(f"{where}.naming is `{FULLEST_TOKENS}`, and `{ORDERED_TOKENS}`, which fills an "
                                        f"entity's slots, is not listed")
    return Recipe(tuple(steps), naming, raw.get(MIN_MATCHED), raw.get(MIN_FULL))


def recipe(spec: Mapping[str, Any], genre: Optional[str], where: str) -> Optional[Recipe]:
    """The record of one type for a document of ``genre``: the genre's own when it has one, else the base; None when
    neither merges anything."""
    base = parse_record(spec.get(SLOT), f"{where}.{SLOT}")
    by_genre = spec.get(GENRE_SLOT) or {}
    if not isinstance(by_genre, Mapping):
        raise DocumentNameMatchingError(f"{where}.{GENRE_SLOT} is {type(by_genre).__name__}, not a mapping")
    records = {str(g): parse_record(r, f"{where}.{GENRE_SLOT}.{g}") for g, r in by_genre.items()}
    chosen = records.get(genre, base) if genre is not None else base
    return chosen if chosen is not None and chosen.key_steps else None


def steps_of(bundle: Any, type_name: str, genre: Optional[str]) -> Tuple[str, ...]:
    """The key steps of one entity type; none when the bundle has no such type or no record for it."""
    own = bundle.ontology[type_name].document_name_matching(genre) if type_name in bundle.ontology else None
    return own.key_steps if own is not None else ()


def aliases_of(candidates: Iterable[Any]) -> Dict[str, List[str]]:
    """``{entity object id: its other spellings}`` for every entity its type's record joined another name to: every
    written form of all of them (one with a title or a maker in front among them), sorted, less the entity's own
    name (:func:`name_of`) and what differs from it by punctuation alone."""
    from kgspin_core.flow.spine_bindings import _identity_text
    objects = {o.object_id: o for o in candidates}

    def joined_to(obj: Any) -> Optional[str]:
        attrs = obj.attributes
        return str(attrs["resolves_to"]) if attrs.get("resolves_to") and str(
            attrs.get("resolved_by") or "").startswith(JOINED_BY) else None

    members: Dict[str, List[Any]] = {}
    for obj in objects.values():
        end, seen = joined_to(obj), {obj.object_id}
        while end in objects and end not in seen and joined_to(objects[end]):
            seen.add(end)
            end = joined_to(objects[end])
        if end in objects:
            members.setdefault(str(end), [objects[end]]).append(obj)
    out: Dict[str, List[str]] = {}
    for name, joined in members.items():
        own = _identity_text(name_of(objects[name]))
        forms = {str(f) for o in joined for f in (_written(o), *(o.attributes.get("written_forms") or ()),
                                                  *(o.attributes.get("aliases") or ())) if f}
        out[name] = sorted(f for f in forms if _identity_text(f) != own)
    return {name: forms for name, forms in out.items() if forms}


@dataclass(frozen=True)
class Token:
    """One word of a written name."""
    word: str               #: what is compared: the identity's word, after the listed folds
    text: str               #: as written
    initial: bool = False   #: does it stand for a word by its first letter?
    gap: str = " "          #: what the name writes between it and the next word


@dataclass
class Reading:
    """One written name under a recipe: its words after the spelling steps, what was set aside, and its key at each step."""
    obj: Any
    tokens: Tuple[Token, ...]
    #: the closing words of the name that say which generation it is; not among ``tokens``
    generation: Tuple[Token, ...] = ()
    legal: Tuple[str, ...] = ()
    #: does the spelling itself open on an article or a title that was set aside?
    led: bool = False
    title: Tuple[str, ...] = ()
    history: List[Tuple[str, ...]] = field(default_factory=list)

    @property
    def words(self) -> Tuple[str, ...]:
        return tuple(t.word for t in (*self.tokens, *self.generation))


@dataclass(eq=False)
class _Unit:
    """The readings one key made one entity so far."""
    readings: List[Reading]

    @property
    def words(self) -> Tuple[str, ...]:
        return self.readings[0].words

    @cached_property
    def tokens(self) -> Tuple[Token, ...]:
        """The words of the reading written longest, each an initial where any reading writes it as one."""
        best = min(self.readings, key=lambda r: (-_letters(r.obj), _first_mention(r.obj)))
        return tuple(replace(t, initial=any(r.tokens[i].initial for r in self.readings)) for i, t in enumerate(best.tokens))

    @cached_property
    def generation(self) -> Tuple[str, ...]:
        return tuple(t.word.lower() for t in self.readings[0].generation)

    @property
    def objs(self) -> List[Any]:
        return [r.obj for r in self.readings]


def _match(a: Token, b: Token) -> Optional[bool]:
    """Can two words stand for one word of a name? True: the same whole word; False: by an initial; None: no."""
    if a.word == b.word:
        return not (a.initial or b.initial)
    if (a.initial and b.word.startswith(a.word)) or (b.initial and a.word.startswith(b.word)):
        return False
    return None


def fit(name: Sequence[Token], slots: Sequence[Token]) -> Optional[Tuple[int, ...]]:
    """The slot of every word of ``name``, in order, or None where one has none. Of several ways, the one with the most
    whole words, then the leftmost."""
    after: List[Optional[Tuple[int, Tuple[int, ...]]]] = [(0, ())] * (len(slots) + 1)
    for word in reversed(name):
        here: List[Optional[Tuple[int, Tuple[int, ...]]]] = [None] * (len(slots) + 1)
        for j in range(len(slots) - 1, -1, -1):
            here[j] = here[j + 1]
            same, rest = _match(word, slots[j]), after[j + 1]
            if same is not None and rest is not None and (here[j] is None or rest[0] + same >= here[j][0]):
                here[j] = (rest[0] + same, (j, *rest[1]))
        after = here
    return after[0][1] if after[0] is not None else None


def _filled(slots: Sequence[Token], name: Sequence[Token], at: Sequence[int]) -> Tuple[Token, ...]:
    """The slots with every initial the name spells out replaced by its whole word."""
    out = list(slots)
    for i, (word, j) in enumerate(zip(name, at)):
        if out[j].initial and not word.initial:
            beside = i + 1 < len(at) and at[i + 1] == j + 1
            out[j] = replace(word, gap=word.gap if beside else out[j].gap)
    return tuple(out)


def spelled(tokens: Sequence[Token]) -> str:
    """The words written as one name. Initials keep the way they were written together; a whole word stands apart."""
    out = ""
    for t, following in zip(tokens, (*tokens[1:], None)):
        out += t.text
        if following is not None:
            out += t.gap or ("" if t.initial and following.initial else " ")
    return out


@dataclass(eq=False)
class _Entity:
    """The names one pass after another made one entity, and the fullest word seen at each place of its name."""
    units: List[_Unit]
    slots: Tuple[Token, ...]
    generation: Tuple[str, ...]
    #: its first name fits several entities, so it could be any of them: no name joins it
    unclear: bool = False

    @property
    def objs(self) -> List[Any]:
        return [o for u in self.units for o in u.objs]

    def carries(self, word: str) -> bool:
        return any(t.word == word and not t.initial for ts in (self.slots, *(u.tokens for u in self.units)) for t in ts)


def _first_mention(obj: Any) -> int:
    spans = obj.attributes.get("all_spans") or ([obj.attributes["span"]] if obj.attributes.get("span") else ())
    return min((int(s[0]) for s in spans), default=1 << 62)


def _written(obj: Any) -> str:
    return str(obj.attributes.get("surface") or "")


def _letters(obj: Any) -> int:
    return sum(ch.isalnum() for ch in _written(obj))


def named_by(rule: str, members: Sequence[Any], led: Callable[[Any], bool] = lambda _o: False) -> Any:
    """The member whose spelling names the merged entity. The main entity always names its own.

    ``longest_form``: the spelling with the most letters and digits; one that opens on an article or a title the recipe
    set aside only when every spelling does. ``first_mention``: the one written first. ``most_frequent``: the one written
    most often. ``fullest_tokens``: as ``longest_form``, by the name each is shown by (the slots are
    :meth:`Matcher._name`'s). Every tie goes to the one written first, then to the identity's order."""
    main = next((o for o in members if o.attributes.get("is_protagonist")), None)
    if main is not None:
        return main
    pool = list(members)
    if rule in (LONGEST_FORM, FULLEST_TOKENS):
        pool = [o for o in pool if not led(o)] or pool

        def measure(o: Any) -> int:
            return sum(ch.isalnum() for ch in name_of(o))
    elif rule == MOST_FREQUENT:
        def measure(o: Any) -> int:
            return len(o.attributes.get("all_spans") or ())
    else:
        def measure(_o: Any) -> int:
            return 0
    return min(pool, key=lambda o: (-measure(o), _first_mention(o), o.object_id))


class Matcher:
    """The recipes of one run's bundle over one document's candidates."""

    def __init__(self, state: Any, step: Any, bundle: Any, genre: Optional[str], candidates: Sequence[Any],
                 names_something: Callable[[str], Tuple[bool, List[str]]]) -> None:
        from kgspin_core.flow import spine_bindings as sb
        self.sb, self.state, self.step, self.bundle = sb, state, step, bundle
        self.candidates, self.names_something = candidates, names_something
        self.pools: Dict[Recipe, set] = {}
        for name, spec in bundle.ontology.items():
            own = spec.document_name_matching(genre)
            if own is not None:
                self.pools.setdefault(own, set()).update({str(name), *([str(spec.parent)] if spec.parent else [])})
        self._lists: Dict[str, Any] = {}
        self._readings: Dict[Tuple[Recipe, str], Reading] = {}
        self._carried: Dict[Tuple[Recipe, str], FrozenSet[str]] = {}

    # -- what the bundle declares ------------------------------------------------------------------------------------

    def _words(self, name: str) -> FrozenSet[str]:
        if name not in self._lists:
            self._lists[name] = frozenset(self.sb._normalize(w) for w in
                                          self.bundle.lists.require(name, reader=READER) or ()) - {""}
        return self._lists[name]

    def _legal_forms(self) -> FrozenSet[str]:
        if "legal" not in self._lists:
            self._lists["legal"] = frozenset(self.sb._legal_strip_tokens(self.bundle, self.sb._normalize))
        return self._lists["legal"]

    def types_of(self, obj: Any) -> set:
        """The types a candidate has a vote for; the main entity has its declaration's."""
        out = {str(m.type_name) for m in obj.markers.live()}
        if obj.attributes.get("is_protagonist"):
            declared = self.bundle.protagonist.declaration_type
            if declared:
                out.add(str(declared))
        return out

    def members(self, own: Recipe) -> List[Any]:
        """The names under the record, and the ones nothing has voted on, which can only join those."""
        return [o for o in self.candidates if not (types := self.types_of(o)) or types & self.pools[own]]

    def under(self, own: Recipe, *objs: Any) -> bool:
        """Is one of these names under the record by a vote of its own?"""
        return any(self.types_of(o) & self.pools[own] for o in objs)

    def listing(self, step: str) -> List[Tuple[Recipe, List[Any], Callable[[Any, Any], bool]]]:
        """``(record, its names, may these two be joined)`` for each record that lists ``step``."""
        def pair(own: Recipe, members: List[Any]) -> Callable[[Any, Any], bool]:
            ids = {o.object_id for o in members}
            return lambda a, b: {a.object_id, b.object_id} <= ids and self.under(own, a, b)
        return [(own, m := self.members(own), pair(own, m)) for own in self.pools if step in own.key_steps]

    def names_of(self, obj: Any) -> Optional[Any]:
        """The entity on the wire that ``obj``, a name not on it, is another spelling of: the one whose key equals its
        key under a record they are both read by. None when there is none, or more than one."""
        found: Dict[str, Any] = {}
        for own in self.pools:
            words = self.read(own, obj).words
            for o in self.members(own) if words else ():
                if o is not obj and not o.attributes.get(self.sb.IDENTITY_REFUSED) and self.under(own, o) \
                        and self.read(own, o).words == words:
                    found[self.sb.identity_of(o)] = o
        return next(iter(found.values())) if len(found) == 1 else None

    # -- one name's key ----------------------------------------------------------------------------------------------

    def read(self, own: Recipe, obj: Any) -> Reading:
        key = (own, obj.object_id)
        if key in self._readings:
            return self._readings[key]
        sb, tokens, steps = self.sb, self._tokens(own, _written(obj)), own.key_steps
        out = Reading(obj, ())
        for name in steps:
            if name == STRIP_ARTICLE:
                while len(tokens) > 1 and tokens[0].word.lower() in self._words("definite_determiners"):
                    del tokens[0]
                    out.led = True
            elif name == STRIP_TITLES:
                while len(tokens) > 1 and tokens[0].word.lower() in self._words("name_titles"):
                    out.title += (tokens.pop(0).word.lower(),)
                    out.led = True
                out.title = out.title or self._always_titled(obj)
            elif name == STRIP_LEGAL_SUFFIX:
                while len(tokens) > 1:
                    n = sb._form_tail([t.word.lower() for t in tokens], self._legal_forms())
                    if not 0 < n < len(tokens):
                        break
                    out.legal = tuple(t.word.lower() for t in tokens[-n:]) + out.legal
                    del tokens[-n:]
            elif name in (FOLD_ACCENTS, FOLD_CASE):
                tokens = [replace(t, word=self._folded(name, t.word)) for t in tokens]
            elif name == SPLIT_INITIALS:
                tokens = [part for t in tokens for part in self._apart(own, t)]
            out.history.append(tuple(t.word for t in tokens))
        cut = len(tokens)
        if set(TOKEN_STEPS) & set(steps):
            while cut > 1 and not tokens[cut - 1].initial and tokens[cut - 1].word.lower() in self._words(
                    "generation_suffixes"):
                cut -= 1
        out.tokens, out.generation = tuple(tokens[:cut]), tuple(tokens[cut:])
        self._readings[key] = out
        return out

    def _listed(self, tokens: Iterable[Token]) -> List[List[Token]]:
        """The words of a name, parted at the pack's list words (``list_delimiters``): one part where it writes none."""
        parts: List[List[Token]] = [[]]
        for t in tokens:
            if not t.initial and t.word.lower() in self._words("list_delimiters"):
                parts.append([])
            else:
                parts[-1].append(t)
        return parts

    def _initial(self, text: str) -> bool:
        from kgspin_core.surface.patterns import matches
        return matches(self.bundle.lists.require("initial_patterns", reader=READER), text)

    def _tokens(self, own: Recipe, written: str) -> List[Token]:
        """The words of the name's identity, each with the text that writes it. A dash parts two words, as it does in the
        identity; where the text does not divide as the identity does, the identity's words stand for it."""
        sb = self.sb
        initials = bool({SPLIT_INITIALS, *TOKEN_STEPS} & set(own.key_steps))
        out: List[Token] = []
        for raw in written.split():
            piece, pieces = "", []
            for ch in raw:
                if ord(ch) in sb._DASH_TO_SPACE:
                    pieces.append((piece, ch))
                    piece = ""
                else:
                    piece += ch
            for text, gap in (*pieces, (piece, " ")):
                word = sb._identity_text(text)
                if word:
                    out.append(Token(word, text, initials and self._initial(text), gap))
                elif text and out:                   # a sign that is no word ("&") stands between two
                    out[-1] = replace(out[-1], gap=f"{out[-1].gap}{text}{gap}")
        words = sb._identity_text(written).split()
        return out if [t.word for t in out] == words else [Token(w, w) for w in words]

    @staticmethod
    def _folded(step: str, word: str) -> str:
        if step == FOLD_CASE:
            return word.lower()
        return unicodedata.normalize("NFC", "".join(
            ch for ch in unicodedata.normalize("NFD", word) if unicodedata.category(ch) != "Mn"))

    def _folds(self, own: Recipe, word: str) -> str:
        """A word of any name of the document, as the record compares words."""
        for step in own.key_steps:
            if step in (FOLD_ACCENTS, FOLD_CASE):
                word = self._folded(step, word)
        return word

    def _all_words(self, own: Recipe, obj: Any) -> FrozenSet[str]:
        """Every word of a candidate's name, whatever its type, as the record compares words."""
        key = (own, obj.object_id)
        if key not in self._carried:
            self._carried[key] = frozenset(self._folds(own, w) for w in self.sb._identity_text(_written(obj)).split())
        return self._carried[key]

    def _apart(self, own: Recipe, token: Token) -> List[Token]:
        """The initials of one written word (``joined_initials_patterns``), or the word itself."""
        from kgspin_core.surface.patterns import matches
        if not matches(self.bundle.lists.require("joined_initials_patterns", reader=READER), token.text):
            return [token]
        parts, at = [], 0
        for end in range(1, len(token.text) + 1):
            if self._initial(token.text[at:end]):
                parts.append(token.text[at:end])
                at = end
        if at != len(token.text):
            return [token]
        return [Token(self._folds(own, self.sb._identity_text(p)), p, True, "" if i + 1 < len(parts) else token.gap)
                for i, p in enumerate(parts)]

    def _always_titled(self, obj: Any) -> Tuple[str, ...]:
        """The title of a name whose surface already stands without one (``surface_policy: core``), when every place that
        writes it writes a title in front; () otherwise."""
        forms = [(tuple(map(int, f["span"])), str(f["surface"])) for f in obj.attributes.get("titled_forms") or ()]
        spans = obj.attributes.get("all_spans") or ([obj.attributes["span"]] if obj.attributes.get("span") else ())
        if not forms or not all(any(a <= int(s[0]) and int(s[1]) <= b for (a, b), _f in forms) for s in spans):
            return ()
        return tuple(w for w in self.sb._normalize(forms[0][1]).split() if w in self._words("name_titles"))

    # -- the merge ---------------------------------------------------------------------------------------------------

    def match_spellings(self, aliases: List[Dict[str, Any]]) -> int:
        """Every step that reads the spelling, over every record. Returns the number of names that joined another."""
        return sum(self._match_names(own, aliases) for own in self.pools)

    def _name(self, own: Recipe, objs: Sequence[Any], entity: Optional[_Entity] = None) -> Any:
        """The object that carries the merged entity: the one its record's rule names it by. Under ``fullest_tokens`` that
        is the spelling that fills the most slots, and has the fewest initials."""
        if entity is None or own.naming != FULLEST_TOKENS or any(o.attributes.get("is_protagonist") for o in objs):
            return named_by(str(own.naming), objs, lambda o: self.read(own, o).led)

        def rank(o: Any) -> Tuple[Any, ...]:
            r = self.read(own, o)
            return (tuple(t.word.lower() for t in r.generation) != entity.generation, -len(r.tokens),
                    sum(t.initial for t in r.tokens), r.led,
                    -_letters(o), _first_mention(o), o.object_id)
        return min(objs, key=rank)

    def _show(self, own: Recipe, name: Any, entity: _Entity) -> None:
        """Name the entity by its slots, where the record says so and no spelling is that name."""
        if own.naming != FULLEST_TOKENS or name.attributes.get("is_protagonist"):
            return
        r = self.read(own, name)
        attrs = {k: v for k, v in name.attributes.items() if k != SHOWN_NAME}
        if r.led or tuple(t.word for t in r.tokens) != tuple(t.word for t in entity.slots):
            attrs[SHOWN_NAME] = spelled((*entity.slots, *r.generation))
        name.attributes = attrs

    def _join(self, own: Recipe, objs: Sequence[Any], aliases: List[Dict[str, Any]],
              entity: Optional[_Entity] = None) -> int:
        """Make the still unresolved ``objs`` one entity, under the name the record's rule gives it."""
        live = [o for o in objs if not o.attributes.get(self.sb.RESOLVES_TO)]
        if len(live) < 2 or not self.under(own, *objs):
            return 0
        name, n = self._name(own, live, entity), 0
        for o in live:
            if o is not name:
                n += self.sb._register_carrying_mentions(self.state, self.step, self.candidates, name, o,
                                                         self._made_equal(own, name, o), aliases)
        if entity is not None and n:
            self._show(own, name, entity)
        return n

    def _made_equal(self, own: Recipe, a: Any, b: Any) -> str:
        """The step after which the two keys are equal, or the pass that joined names whose keys are not."""
        x, y = self.read(own, a), self.read(own, b)
        if x.words == y.words:
            return next(s for s, p, q in zip(own.key_steps, x.history, y.history) if p == q)
        lone = LONE_TOKEN in own.key_steps and 1 in (len(x.tokens), len(y.tokens))
        return LONE_TOKEN if lone else ORDERED_TOKENS

    def _match_names(self, own: Recipe, aliases: List[Dict[str, Any]]) -> int:
        sb = self.sb
        members = [o for o in self.members(own) if not o.attributes.get(sb.RESOLVES_TO)]
        groups: Dict[Tuple[str, ...], List[Reading]] = {}
        for o in members:
            r = self.read(own, o)
            if r.words:
                groups.setdefault(r.words, []).append(r)
        joined, units, bare = 0, [], []
        for words, readings in groups.items():
            if len(readings) > 1 and not (self.under(own, *(r.obj for r in readings))
                                          and self._names_something(words, readings)):
                units += [_Unit([r]) for r in readings]
                continue
            legal, plain = [r for r in readings if r.legal], [r for r in readings if not r.legal]
            classes = self._designations(words, legal, plain)
            for same in classes:
                joined += self._join(own, [r.obj for r in same], aliases)
            units += [_Unit(same) for same in classes]
            if len(classes) == 1:
                bare.append((units[-1], plain))
            elif plain:
                units.append(_Unit(plain))
        if STRIP_LEGAL_SUFFIX in own.key_steps:
            by_norm = {sb._normalize(_written(o)): o for o in members}
            sb._mark_binding_ambiguities(self.state, self.step, members, by_norm, self._legal_forms())
        for unit, plain in bare:
            free = [r for r in plain if not r.obj.attributes.get(sb.IDENTITY_REFUSED)]
            unit.readings += free
            kept = [r for r in plain if r not in free]
            if kept:
                units.append(_Unit(kept))
        if set(TOKEN_STEPS) & set(own.key_steps):
            return joined + self._match_tokens(own, units, aliases)
        return joined + sum(self._join(own, unit.objs, aliases) for unit in units)

    def _names_something(self, words: Tuple[str, ...], readings: Sequence[Reading]) -> bool:
        """Is anything left that names? A remainder that is only closed-class words or legal forms names nothing."""
        ok, residue = self.names_something(" ".join(words))
        if not ok:
            self.sb._mark(self.state, self.step, "doc_alias_registration", "refused",
                          f"{' '.join(words)!r} is what the record's steps leave of {len(readings)} name(s), and it names "
                          f"nothing: every word of it is a declared determiner, function word or legal form ({residue})",
                          alias=" ".join(words), alias_kind=STRIP_LEGAL_SUFFIX, residue=residue,
                          reason_code=self.sb.ALIAS_REMAINDER_NOT_A_NAME)
        return ok

    def _designations(self, words: Tuple[str, ...], legal: List[Reading],
                      plain: List[Reading]) -> List[List[Reading]]:
        """The names with a legal form, one list for each legal form they are written with. With two or more, the name
        without a legal form could be any of them: it is marked, and no later step joins it."""
        sb = self.sb
        if not legal:
            return []
        by_id = {r.obj.object_id: r for r in legal}
        classes, unclear = sb._designation_classes([r.obj for r in legal], {i: r.legal for i, r in by_id.items()})
        for o in unclear:
            sb._mark(self.state, self.step, "doc_alias_registration", "refused",
                     f"{_written(o)!r} is one legal form with names of SEVERAL different ones: it could be any of them, so "
                     f"it joins none", object_id=o.object_id, alias=_written(o), alias_kind=STRIP_LEGAL_SUFFIX,
                     reason_code=sb.ALIAS_DESIGNATION_AMBIGUOUS)
        if len(classes) > 1:
            forms = [max((" ".join(by_id[o.object_id].legal) for o in c), key=lambda s: (len(s), s)) for c in classes]
            sb._mark(self.state, self.step, "doc_alias_registration", "refused",
                     f"{' '.join(words)!r} is written with {len(classes)} DIFFERENT legal forms ({'; '.join(forms)}): those "
                     f"are different legal entities, and the name without one could be any of them, so it joins none",
                     alias=" ".join(words), alias_kind=STRIP_LEGAL_SUFFIX, establishers=len(classes),
                     designations=[{"forms": sorted(_written(o) for o in c), "designation": f}
                                   for c, f in zip(classes, forms)],
                     reason_code=sb.ALIAS_DISTINCT_DESIGNATIONS)
            for r in plain:
                r.obj.attributes = dict(r.obj.attributes, **{sb.DESIGNATION_REFUSED: {
                    "reason_code": sb.ALIAS_DISTINCT_DESIGNATIONS, "designations": forms}})
        return [[by_id[o.object_id] for o in c] for c in classes] + [[by_id[o.object_id]] for o in unclear]

    # -- the passes that compare a name with an entity's slots ----------------------------------------------------------

    def _match_tokens(self, own: Recipe, units: List[_Unit], aliases: List[Dict[str, Any]]) -> int:
        alone = [u for u in units if len(u.tokens) == 1]
        longer = [u for u in units if len(u.tokens) > 1]
        if ORDERED_TOKENS in own.key_steps:
            tried = [u for u in alone if own.min_matched_tokens == 1 and not u.tokens[0].initial]
            entities = self._ordered(own, longer + tried)
            alone = [u for u in alone if not any(u in e.units for e in entities if len(e.slots) > 1)]
            entities = [e for e in entities if len(e.slots) > 1]
        else:
            entities = [_Entity([u], u.tokens, u.generation) for u in longer]
        joined = sum(self._join(own, e.objs, aliases, e) for e in entities)
        # one word and a generation word ("George III") is longer than the word alone
        carriers = entities + [_Entity([u], u.tokens, u.generation) for u in alone if u.generation]
        for u in alone:
            if u.tokens[0].initial:
                continue                             # an initial on its own names nobody
            joined += (self._match_lone(own, u, carriers, aliases) if LONE_TOKEN in own.key_steps
                       else self._join(own, u.objs, aliases))
        return joined

    def _fit(self, own: Recipe, unit: _Unit, slots: Sequence[Token],
             generation: Tuple[str, ...]) -> Tuple[Optional[Tuple[int, ...]], Optional[str]]:
        """``(the slot of each word, None)`` where the name fits the slots, ``(None, why)`` where only its generation word, a
        list word it does not write or a minimum keeps it out, ``(None, None)`` where its words do not stand there in order."""
        tokens = unit.tokens
        at = fit(tokens, slots)
        if at is None or (len(tokens) == len(slots) and all(t.word == s.word for t, s in zip(tokens, slots))
                          and unit.generation == generation):
            return None, None                        # equal names are the first pass's, and it kept these apart
        if unit.generation != generation:
            return None, GENERATION_DIFFERS
        if len(self._listed(tokens)) != len(self._listed(slots)):
            return None, ACROSS_LIST_WORD
        whole = sum(bool(_match(t, slots[j])) for t, j in zip(tokens, at))
        if len(tokens) < own.min_matched_tokens or whole < own.min_full_words:
            return None, TOO_FEW_MATCHED
        return at, None

    def _ordered(self, own: Recipe, units: Sequence[_Unit]) -> List[_Entity]:
        """The entities of the names of two or more words: the longest first, each shorter one tested against the slots."""
        order = sorted(units, key=lambda u: (-len(u.tokens), sum(t.initial for t in u.tokens), -max(map(_letters, u.objs)),
                                             min(map(_first_mention, u.objs)), u.words))
        #: names that share a whole word; without that minimum any two may fit
        sharing: Dict[str, List[int]] = {}
        for i, u in enumerate(order):
            for word in {t.word for t in u.tokens if not t.initial}:
                sharing.setdefault(word, []).append(i)
        everyone = range(len(order))

        def near(*of: _Unit) -> Iterable[int]:
            if not own.min_full_words:
                return everyone
            return sorted({i for u in of for t in u.tokens if not t.initial for i in sharing.get(t.word, ())})

        home: Dict[int, _Entity] = {}
        entities: List[_Entity] = []
        for n, u in enumerate(order):
            fits: List[Tuple[_Entity, Tuple[int, ...]]] = []
            kept_out: Dict[str, _Entity] = {}
            for e in {id(home[i]): home[i] for i in near(u) if i in home}.values():
                if self.under(own, *u.objs, *e.objs):
                    at, why = self._fit(own, u, e.slots, e.generation)
                    if at is not None:
                        fits.append((e, at))
                    elif why:
                        kept_out.setdefault(why, e)
            if len(fits) == 1 and not fits[0][0].unclear:
                e, at = fits[0]
                filled = _filled(e.slots, u.tokens, at)
                rivals = [(i, order[i]) for i in near(u, *e.units) if i != n and home.get(i) is not e
                          and self.under(own, *order[i].objs, *e.objs)]
                #: names as long as this one, still to come, that it fits too and that are not this entity's
                either = [v for i, v in rivals if i > n and self._fit(own, u, v.tokens, v.generation)[0]
                          and not self._fit(own, v, e.slots, e.generation)[0]]
                #: names that fit the entity as well, and could not once this one is in it
                contested = [v for _i, v in rivals if self._fit(own, v, e.slots, e.generation)[0]
                             and not self._fit(own, v, filled, e.generation)[0]
                             and tuple(t.word for t in v.tokens) != tuple(t.word for t in filled)]
                if not either and not contested:
                    e.units.append(u)
                    e.slots, home[n] = filled, e
                    continue
                if either:
                    fits += [(_Entity([v], v.tokens, v.generation), ()) for v in either]
                else:
                    self._refuse(ORDERED_TOKENS, SLOT_CONTESTED, u, [e.objs[0], *(v.objs[0] for v in contested)],
                                 "is one of several names that would put different words in one place of")
            home[n] = own_entity = _Entity([u], u.tokens, u.generation, unclear=len(fits) > 1 or any(
                e.unclear for e, _at in fits))
            entities.append(own_entity)
            if own_entity.unclear:
                self._refuse(ORDERED_TOKENS, FITS_SEVERAL, u, [e.objs[0] for e, _at in fits],
                             "could be a short form of any of")
            elif not fits:
                for why, e in kept_out.items():
                    self._refuse(ORDERED_TOKENS, why, u, [e.objs[0]], {
                        GENERATION_DIFFERS: "has another generation word, or none, beside",
                        ACROSS_LIST_WORD: "stands beside a list word in",
                        TOO_FEW_MATCHED: f"matches fewer than {own.min_matched_tokens} words, or fewer than "
                                         f"{own.min_full_words} whole ones, of"}[why])
        return entities

    def _match_lone(self, own: Recipe, alone: _Unit, entities: Sequence[_Entity], aliases: List[Dict[str, Any]]) -> int:
        """A name of one word, or of one word behind a title. Alone it joins the ONE entity of the document that carries the
        word, whatever that entity's type. Behind a title only the names of this record count."""
        sb, word = self.sb, alone.tokens[0].word
        mine = {o.object_id for o in alone.objs}
        carrying = [e for e in entities if alone not in e.units and e.carries(word) and len(self._listed(e.slots)) == 1]
        others = {sb.identity_of(o) for o in self.candidates
                  if o.object_id not in mine and not o.attributes.get(sb.RESOLVES_TO) and not sb._hard_vetoed(o)
                  and word in self._all_words(own, o) and not self._lists_only(own, o, word, carrying)}
        others |= {sb.identity_of(o) for e in carrying for o in e.objs}
        if carrying and alone.generation:
            self._refuse(LONE_TOKEN, GENERATION_DIFFERS, alone, [e.objs[0] for e in carrying],
                         "is one word and a generation word, which says it is not merely a short form of")
            carrying, others = [], set()
        plain, titled = [r for r in alone.readings if not r.title], [r for r in alone.readings if r.title]
        if not others and not carrying:
            if len({r.title for r in titled}) > 1:
                self._refuse_key([_Unit([r]) for r in alone.readings], STRIP_TITLES)
                return 0
            return self._join(own, alone.objs, aliases)
        joined = 0
        for readings, one in ((plain, len(others) == 1 and len(carrying) == 1), (titled, len(carrying) == 1)):
            if readings and one:
                joined += self._join(own, [*carrying[0].objs, *(r.obj for r in readings)], aliases, carrying[0])
            elif readings:
                sb._mark(self.state, self.step, "doc_alias_registration", "refused",
                         f"{_written(readings[0].obj)!r}: a name of one word joins the one entity that carries it, and "
                         f"{len(others)} name(s) in the document carry {word!r}; it joins none",
                         alias=_written(readings[0].obj), alias_kind=LONE_TOKEN, establishers=len(others),
                         reason_code=TOKEN_SHARED)
        return joined

    def _lists_only(self, own: Recipe, obj: Any, word: str, carrying: Sequence[_Entity]) -> bool:
        """Is ``obj`` a list ("<A> and <B>") that writes ``word`` only in names ``carrying`` already holds, or alone? Then it
        is no further name with the word."""
        parts = self._listed(self.read(own, obj).tokens)
        return len(parts) > 1 and all(len(p) == 1 or any(fit(u.tokens, p) for e in carrying for u in e.units)
                                      for p in parts if any(t.word == word for t in p))

    def _refuse(self, step: str, code: str, unit: _Unit, others: Sequence[Any], why: str) -> None:
        names = sorted({_written(o) for o in others})
        self.sb._mark(self.state, self.step, "doc_alias_registration", "refused",
                      f"{_written(unit.objs[0])!r} {why} {', '.join(map(repr, names))}: it joins none",
                      alias=_written(unit.objs[0]), alias_kind=step, establishers=len(names), names=names, reason_code=code)

    def _refuse_key(self, units: Iterable[_Unit], kind: str) -> None:
        names = sorted({_written(r.obj) for u in units for r in u.readings})
        self.sb._mark(self.state, self.step, "doc_alias_registration", "refused",
                      f"{', '.join(map(repr, names))} have one key and cannot all be one name: nothing is joined under it",
                      alias=names[0], alias_kind=kind, establishers=len(names), names=names, reason_code=KEY_CONFLICT)
