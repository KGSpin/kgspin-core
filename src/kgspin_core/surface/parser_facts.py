"""The language's PARSER FACTS, read from four blocks of the language pack.

The engine reads a dependency parse and the written text, but which dependency labels mean "subject", which punctuation
closes a clause, how a possessive is written and on which side of its verb a subject stands are facts of ONE language
(and one parser's label set). They are pack content (blueprint b1, linguistic/en@7.0.0), read here and nowhere else:

* ``dependency_roles``   — named groups of the parser's labels (``subject``, ``passive_subject``, ``object``,
  ``passive_agent``, ``prepositional_object``, ``preposition``, ``aside_seat_choice``, ``conjunct``, ``possessor``,
  ``copula_complement``, ...) and the two seat groups ``subject_seat`` / ``object_seat`` (the seat a ROLE label speaks
  for);
* ``clause_punctuation`` — named lists of characters (``candidate_gap``, ``clause_licence``, ...);
* ``possessive_clitics`` — the written clitics (``'s``, ``’s``, ``’S``, ``'S``): an apostrophe and the clitic letters;
  the first one listed with given letters is the form the local models read;
* ``word_order``         — the basic order (``SVO``): the subject's side of its verb;
* ``past_participle``    — the morphology features that mark a past participle (``{Tense: [Past], VerbForm: [Part]}``;
  the pack's ``morphology.past_participle``, blueprint b3);
* ``relative_pronoun``   — the morphology features that mark a relative pronoun (``{PronType: [Rel]}``; the pack's
  ``morphology.relative_pronoun``, blueprint b5).

Registered, with one line of meaning each, in :data:`kgspin_core.surface.patterns.PACK_BLOCKS` - the schema of record
for language-pack blocks.

A reader deep in a step reads the facts of the pack the RUN is bound to, as the pattern blocks are bound
(``flow.executor``); a library caller binds one with :func:`bound`. Nothing bound, a block absent, or a group a reader
asks for that the block does not carry, is a :class:`ParserFactsRefusal` naming it: there is no fallback literal in
the engine. :func:`facts_from_blocks` is the ONE place the blocks' shape is read.
"""
from __future__ import annotations

import contextlib
import re
import unicodedata
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterator, List, Mapping, Optional, Tuple

from kgspin_core.surface.legal_forms import PackShapeRefusal

__all__ = ["PARSER_FACT_BLOCKS", "ParserFacts", "ParserFactsRefusal", "active", "as_read", "as_written", "binding", "bound",
           "facts_from_blocks", "one_apostrophe"]

#: The six blocks, registered with their meanings in ``patterns.PACK_BLOCKS``
PARSER_FACT_BLOCKS = ("dependency_roles", "clause_punctuation", "possessive_clitics", "word_order", "past_participle",
                      "relative_pronoun")
#: the two seat groups of ``dependency_roles`` (b1): a role label in one speaks for that seat
SEAT_GROUPS = {"subject_seat": "subject", "object_seat": "object"}


class ParserFactsRefusal(PackShapeRefusal):
    """A parser-fact block is absent, not bound, or cannot be read. The message starts with ``[p]`` and names the
    block (and the group)."""


def _refuse(msg: str) -> ParserFactsRefusal:
    return ParserFactsRefusal(f"[p] {msg}")


class _Groups(dict):
    """``{group: value}`` of one block; reading a group the block does not carry is a :class:`ParserFactsRefusal`
    naming it (core holds no list of group names and no fallback value)."""

    def __init__(self, where: str, groups: Mapping[str, Any]) -> None:
        super().__init__(groups)
        self._where = where

    def __missing__(self, key: str) -> Any:
        raise _refuse(f"{self._where}.{key}: group absent from the language pack; a reader reads it by name and core "
                      f"holds no fallback")


@dataclass(frozen=True)
class ParserFacts:
    """The four blocks, read once per pack. ``dep[group]``: a frozenset of parser labels; ``role_seat``:
    ``{label: seat}`` from the seat groups; ``punct[group]``: a string of characters; the clitic patterns compiled
    from the written clitics; ``subject_side``: ``before`` / ``after`` (from the word order); ``past_participle``:
    ``{feature: frozenset(values)}`` - a token is a past participle when its morphology carries one of the values for
    EVERY feature; ``relative_pronoun``: the same shape, for a relative pronoun."""

    dep: Mapping[str, FrozenSet[str]]
    role_seat: Mapping[str, str]
    punct: Mapping[str, str]
    apostrophes: str
    clitics: Tuple[str, ...]                # as written, in the pack's order (:meth:`as_read`)
    subject_side: str
    past_participle: Mapping[str, FrozenSet[str]]
    relative_pronoun: Mapping[str, FrozenSet[str]]
    _rx: Dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def active_subject(self) -> FrozenSet[str]:
        """The subject labels of an ACTIVE clause: ``subject`` less ``passive_subject``."""
        return self.dep["subject"] - self.dep["passive_subject"]

    def one_mark(self, text: str) -> str:
        """``text`` with every written apostrophe as the pack's first one; every other character, and so every offset,
        is unchanged."""
        for mark in self.apostrophes[1:]:
            text = text.replace(mark, self.apostrophes[0])
        return text

    def as_read(self, text: str) -> str:
        """``text`` as a model reads it: each possessive clitic in the FIRST form the pack lists with its letters, and
        every other apostrophe as the pack's first; offsets are unchanged. The letters are as written, so the pack
        may list the clitic in capitals under another first form. A clitic in a case it does not list stays as the
        source writes it."""
        if "as_read" not in self._rx:
            letters = "|".join(sorted({re.escape(c[1:]) for c in self.clitics}))
            self._rx["as_read"] = re.compile(
                f"[{re.escape(self.apostrophes)}]((?<=[\\w.].)(?i:{letters})(?!\\w))?", re.DOTALL)
        first: Dict[str, str] = {}
        for c in self.clitics:
            first.setdefault(c[1:], c)
        return self._rx["as_read"].sub(
            lambda m: first.get(m.group(1), m.group()) if m.group(1) else self.apostrophes[0], text)

    @property
    def _quote_marks(self) -> str:
        """The marks that open a quotation an apostrophe can close: a right-hand mark's left-hand twin (Unicode names
        them), and a mark with no hand itself."""
        if "quote_marks" not in self._rx:
            names = [unicodedata.name(mark, "") for mark in self.apostrophes]
            self._rx["quote_marks"] = "".join(
                unicodedata.lookup(name.replace("RIGHT", "LEFT", 1)) if name.startswith("RIGHT ") else mark
                for mark, name in zip(self.apostrophes, names))
        return self._rx["quote_marks"]

    def quotations(self, text: str) -> List[Tuple[int, int]]:
        """Where ``text`` opens and closes a quotation in single marks: ``(opening mark, closing mark)`` offsets.

        One character closes a quotation and writes a possessive. It closes one when a quotation is open: a mark
        standing before a word with none before it opened it, and the first mark after that with no word character
        behind it closes it. With none open the mark is an apostrophe ("<X> Holdings' <Y>")."""
        out: List[Tuple[int, int]] = []
        opened = None
        for m in re.finditer(f"[{re.escape(self._quote_marks + self.apostrophes)}]", text):
            i, mark = m.start(), m.group()
            before, after = text[max(0, i - 1):i], text[i + 1:i + 2]
            if after.isalnum():
                if mark in self._quote_marks and not before.isalnum():
                    opened = i
            elif opened is not None and mark in self.apostrophes and before.strip():
                out.append((opened, i))
                opened = None
        return out

    # the clitic shapes the readers use, compiled once from the written clitics (no apostrophe or letter is written
    # here): every written clitic is an apostrophe followed by the clitic letters, and a reader may let the letters drop
    # (the plural possessive "Holdings'")
    def _compile(self, name: str, build: Any) -> Any:
        rx = self._rx.get(name)
        if rx is None:
            forms = list(dict.fromkeys(re.escape(c[1:]) for c in self.clitics))
            letters = forms[0] if len(forms) == 1 else f"(?:{'|'.join(forms)})"
            rx = re.compile(build(f"[{re.escape(self.apostrophes)}]", letters))
            self._rx[name] = rx
        return rx

    @property
    def clitic_tail(self) -> Any:
        """A possessive clitic ending a token: apostrophe, optionally the clitic letters, end."""
        return self._compile("clitic_tail", lambda a, s: f"{a}{s}?$")

    @property
    def clitic_gap(self) -> Any:
        """A possessive clitic not followed by a word character (letters / digits; ``_`` counts as not a word)."""
        return self._compile("clitic_gap", lambda a, s: f"{a}{s}?(?![^\\W_])")

    @property
    def clitic_written(self) -> Any:
        """A possessive clitic written with its letters at a word end; the bare apostrophe of "Holdings'" is not one."""
        return self._compile("clitic_written", lambda a, s: f"{a}{s}\\b")

    @property
    def clause_ends(self) -> str:
        """The characters that keep what follows out of the phrase before it: the clause breaks (``clause_licence``)
        and the insertion's delimiter (``clause_insertion``)."""
        return self.punct["clause_licence"] + self.punct["clause_insertion"]

    @property
    def clitic_mid(self) -> Any:
        """A possessive clitic INSIDE a span, followed by whitespace and more text: after a word character or an
        abbreviation's period ("<X> Inc.'s <Y>"), or the apostrophe alone after a word that ends in the clitic's own
        letters ("<X> Holdings' <Y>")."""
        return self._compile("clitic_mid", lambda a, s: f"(?:(?<=[\\w.]){a}{s}|(?<=\\w{s}){a})\\s+(?=\\S)")

    @property
    def clitic_space(self) -> Any:
        """A possessive clitic followed by whitespace - the whole gap between a possessor and the name it possesses
        ("X's Y"; read with ``fullmatch`` / at a gap's end)."""
        return self._compile("clitic_space", lambda a, s: f"{a}{s}?\\s+")

    @property
    def clitic_any(self) -> Any:
        """A possessive written anywhere: apostrophe + clitic letters at a word end, a bare apostrophe not inside a
        word, or a final apostrophe."""
        return self._compile("clitic_any", lambda a, s: f"{a}{s}\\b|{a}\\B|{a}$")


def _labels(where: str, raw: Any) -> FrozenSet[str]:
    if not isinstance(raw, (list, tuple)) or not all(isinstance(x, str) and x for x in raw):
        raise _refuse(f"{where}: a list of labels, got {raw!r}")
    return frozenset(raw)


def _features(vocabulary: Mapping[str, Any], block: str) -> Dict[str, FrozenSet[str]]:
    """A morphology block: ``{feature: [values]}`` (non-empty)."""
    raw = vocabulary[block]
    raw = raw.get("values") if isinstance(raw, Mapping) and isinstance(raw.get("values"), Mapping) else raw
    if not isinstance(raw, Mapping) or not raw:
        raise _refuse(f"{block}: a non-empty mapping {{feature: [values]}}, got {raw!r}")
    return {str(k): _labels(f"{block}.{k}", v) for k, v in raw.items()}


def facts_from_blocks(vocabulary: Mapping[str, Any]) -> ParserFacts:
    """The ONE reader of the four blocks' shape (blueprint b1). ``vocabulary``: the pack's blocks (or any mapping
    holding the four). An absent block, or one that cannot be read, is refused by name."""
    for name in PARSER_FACT_BLOCKS:
        if name not in vocabulary:
            raise _refuse(f"{name}: block absent from the language pack; core reads it and holds no fallback")
    dr = vocabulary["dependency_roles"]
    if not isinstance(dr, Mapping):
        raise _refuse(f"dependency_roles: a mapping of named label groups, got {type(dr).__name__}")
    dep = _Groups("dependency_roles", {str(g): _labels(f"dependency_roles.{g}", v) for g, v in dr.items()})
    role_seat: Dict[str, str] = {}
    for group, seat in SEAT_GROUPS.items():
        for label in dep[group]:
            if role_seat.setdefault(label, seat) != seat:
                raise _refuse(f"dependency_roles: {label!r} is in both seat groups ({', '.join(SEAT_GROUPS)})")
    cp = vocabulary["clause_punctuation"]
    if not isinstance(cp, Mapping):
        raise _refuse(f"clause_punctuation: a mapping of named character lists, got {type(cp).__name__}")
    punct: Dict[str, str] = {}
    for g, v in cp.items():
        if not isinstance(v, (list, tuple)) or not v or not all(isinstance(c, str) and len(c) == 1 for c in v):
            raise _refuse(f"clause_punctuation.{g}: a non-empty list of single characters, got {v!r}")
        punct[str(g)] = "".join(v)
    pc = vocabulary["possessive_clitics"]
    pc = pc.get("values") if isinstance(pc, Mapping) and "values" in pc else pc
    if not isinstance(pc, (list, tuple)) or not pc or not all(isinstance(c, str) and len(c) >= 2 for c in pc):
        raise _refuse(f"possessive_clitics: a non-empty list of written clitics (an apostrophe and its letters), got "
                      f"{pc!r}")
    if len({c[1:].lower() for c in pc}) != 1:
        raise _refuse(f"possessive_clitics: every clitic carries the same letters after its apostrophe, in either case, "
                      f"got {pc!r}")
    apostrophes = "".join(dict.fromkeys(c[0] for c in pc))
    wo = vocabulary["word_order"]
    wo = wo.get("values") if isinstance(wo, Mapping) and "values" in wo else wo
    order = wo[0] if isinstance(wo, (list, tuple)) and len(wo) == 1 else None
    if not isinstance(order, str) or sorted(order) != ["O", "S", "V"]:
        raise _refuse(f"word_order: one basic order of S, V and O (e.g. [SVO]), got {wo!r}")
    features, relative = (_features(vocabulary, b) for b in ("past_participle", "relative_pronoun"))
    return ParserFacts(dep=dep, role_seat=role_seat, punct=_Groups("clause_punctuation", punct),
                       apostrophes=apostrophes, clitics=tuple(pc),
                       subject_side="before" if order.index("S") < order.index("V") else "after",
                       past_participle=features, relative_pronoun=relative)


# -- the run's parser facts ------------------------------------------------------------------------------------------

_BOUND: ContextVar[Optional[ParserFacts]] = ContextVar("kgspin_parser_facts", default=None)


@contextlib.contextmanager
def bound(facts: Optional[ParserFacts]) -> Iterator[None]:
    """Bind ``facts`` for the enclosed reads."""
    token = _BOUND.set(facts)
    try:
        yield
    finally:
        _BOUND.reset(token)


def binding(services: Optional[Mapping[str, Any]]) -> Any:
    """The executor's binding for one run: the parser facts of the services' bundle's language pack. A run with no
    bundle, or a bundle that is not a v6.3 artifact (a partial test double), binds nothing - a reader then refuses by
    name. A v6.3 artifact whose pack lacks a block is refused HERE, before the first document."""
    bundle = (services or {}).get("bundle")
    if bundle is None:
        return contextlib.nullcontext()
    try:
        lists = bundle.lists
    except AttributeError:
        return contextlib.nullcontext()
    reader = getattr(lists, "parser_facts", None)
    if reader is None:
        return contextlib.nullcontext()
    # the six fields through the list-field view (flow/list_fields), read whole at run entry
    return bound(reader())


def active(*, reader: str) -> ParserFacts:
    """The bound run's parser facts. Refuses ``[p]`` when none is bound."""
    f = _BOUND.get()
    if f is None:
        raise _refuse(f"parser facts (read by {reader}): no language pack is bound to this run; the dependency "
                      f"labels, clause punctuation, possessive clitics and word order are pack content, and core holds "
                      f"no fallback")
    return f


def one_apostrophe(text: str) -> str:
    """``text`` with its apostrophes in the pack's first written form, for an engine rule whose pattern writes one.
    Outside a run no pack is bound and no mark is known: the text is read as written."""
    facts = _BOUND.get()
    return text if facts is None else facts.one_mark(text)


def as_read(text: str) -> str:
    """``text`` as every local model reads it (:meth:`ParserFacts.as_read`).

    A model reads "X's Y" and "X\u2019s Y" differently, so how a source types its apostrophes would decide which names
    it holds. Offsets are the original's, and what the engine stores is the original's own characters at them. Outside
    a run the text is read as written."""
    facts = _BOUND.get()
    return text if facts is None else facts.as_read(text)


def as_written(source: str, start: Any, end: Any, read: Any) -> Any:
    """What a model returned (``read``), in the characters ``source`` writes at its offsets, when it is that stretch of
    :func:`as_read`; anything else the model returned is passed on as it is."""
    if not (isinstance(start, int) and isinstance(end, int) and isinstance(read, str)):
        return read
    own = source[start:end]
    return own if one_apostrophe(own) == one_apostrophe(read) else read
