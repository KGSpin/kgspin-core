"""The language's PARSER FACTS, read from four blocks of the language pack.

The engine reads a dependency parse and the written text, but which dependency labels mean "subject", which punctuation
closes a clause, how a possessive is written and on which side of its verb a subject stands are facts of ONE language
(and one parser's label set). They are pack content (blueprint b1, linguistic/en@7.0.0), read here and nowhere else:

* ``dependency_roles``   — named groups of the parser's labels (``subject``, ``passive_subject``, ``object``,
  ``passive_agent``, ``prepositional_object``, ``preposition``, ``aside_seat_choice``, ``conjunct``, ``possessor``,
  ``copula_complement``, ...) and the two seat groups ``subject_seat`` / ``object_seat`` (the seat a ROLE label speaks
  for);
* ``clause_punctuation`` — named lists of characters (``candidate_gap``, ``clause_licence``, ...);
* ``possessive_clitics`` — the written clitics (``'s``, ``’s``): an apostrophe and the clitic letters;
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
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterator, Mapping, Optional

from kgspin_core.surface.legal_forms import PackShapeRefusal

__all__ = ["PARSER_FACT_BLOCKS", "ParserFacts", "ParserFactsRefusal", "active", "binding", "bound",
           "facts_from_blocks"]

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
    clitic_letters: str
    subject_side: str
    past_participle: Mapping[str, FrozenSet[str]]
    relative_pronoun: Mapping[str, FrozenSet[str]]
    _rx: Dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def active_subject(self) -> FrozenSet[str]:
        """The subject labels of an ACTIVE clause: ``subject`` less ``passive_subject``."""
        return self.dep["subject"] - self.dep["passive_subject"]

    # the clitic shapes the readers use, compiled once from the written clitics (no apostrophe or letter is written
    # here): every written clitic is an apostrophe followed by the clitic letters, and a reader may let the letters drop
    # (the plural possessive "Holdings'")
    def _compile(self, name: str, build: Any) -> Any:
        rx = self._rx.get(name)
        if rx is None:
            rx = re.compile(build(f"[{re.escape(self.apostrophes)}]", re.escape(self.clitic_letters)))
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
    def clitic_mid(self) -> Any:
        """A possessive clitic INSIDE a span, after a word character and followed by whitespace and more text."""
        return self._compile("clitic_mid", lambda a, s: f"(?<=\\w){a}{s}\\s+(?=\\S)")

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
    letters = {c[1:] for c in pc}
    if len(letters) != 1:
        raise _refuse(f"possessive_clitics: every clitic carries the same letters after its apostrophe, got {pc!r}")
    apostrophes = "".join(dict.fromkeys(c[0] for c in pc))
    wo = vocabulary["word_order"]
    wo = wo.get("values") if isinstance(wo, Mapping) and "values" in wo else wo
    order = wo[0] if isinstance(wo, (list, tuple)) and len(wo) == 1 else None
    if not isinstance(order, str) or sorted(order) != ["O", "S", "V"]:
        raise _refuse(f"word_order: one basic order of S, V and O (e.g. [SVO]), got {wo!r}")
    features, relative = (_features(vocabulary, b) for b in ("past_participle", "relative_pronoun"))
    return ParserFacts(dep=dep, role_seat=role_seat, punct=_Groups("clause_punctuation", punct),
                       apostrophes=apostrophes, clitic_letters=letters.pop(),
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
    # FLEET-ADR-114: the six fields through the list-field view (flow/list_fields), read whole at run entry
    return bound(reader())


def active(*, reader: str) -> ParserFacts:
    """The bound run's parser facts. Refuses ``[p]`` when none is bound."""
    f = _BOUND.get()
    if f is None:
        raise _refuse(f"parser facts (read by {reader}): no language pack is bound to this run; the dependency "
                      f"labels, clause punctuation, possessive clitics and word order are pack content, and core holds "
                      f"no fallback")
    return f
