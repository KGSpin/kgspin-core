"""Pattern blocks of the language pack, and the ONE reader of them.

A pattern block is a block of the language pack (``linguistic/en`` now) named for what a match MEANS:

* ``proper_noun_patterns`` — a token that matches is written as a name;
* ``all_capitals_patterns`` — a token that matches is written wholly in capitals, so its case says nothing about
  whether it is a name;
* ``non_terminal_period_patterns`` — a period right after a token that matches does not end a sentence;
* ``name_token_patterns`` — a token that matches can be a token of a name written in capitals (F12a).

Each entry is ``{key, pattern, meaning, enabled}``. ``pattern`` is a regular expression compiled with the
third-party ``regex`` module (Unicode classes ``\\p{Lu}``, ``\\p{Ll}``, ``\\p{L}``; declared and pinned in core's
dependencies; blueprint's conformance gate compiles with the same module). A pattern carries its own anchors.

**How code reads a block:** :func:`matches` asks whether ANY enabled entry matches — the block whole. Code names no
entry key and holds no capital test of its own on document text. An empty block (a language written without
capitals) is legal: nothing matches. It is pack content, set once; not a tunable. The span codes NAMECUT and
OVERRUN never call this module (containment only).

Pure; no lexical literal lives here. Every refusal is a :class:`PatternBlockRefusal` naming the block (and the entry),
raised when the block is read (bundle load), never at the first document.
"""
from __future__ import annotations

import contextlib
import json
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Tuple

import regex

from kgspin_core.surface.legal_forms import PackShapeRefusal

__all__ = ["PATTERN_BLOCKS", "PatternBlock", "PatternBlockRefusal", "PatternEntry", "active_block", "binding", "bound",
           "matches"]

#: The pattern blocks core reads (F5.1). Which reader requires one is ``flow/list_fields.LIST_FIELDS``'s to say.
PATTERN_BLOCKS = ("proper_noun_patterns", "all_capitals_patterns", "non_terminal_period_patterns",
                  # a token of a capitals name run (letters and ' - . &, no digits)
                  "name_token_patterns",
                  # the shape of a person's written name, of an initial in one, and of several written as one word
                  "person_name_patterns", "initial_patterns", "joined_initials_patterns")

#: THE SCHEMA OF RECORD for the language-pack blocks core reads by name (the registry in code that
#: validates pack blocks is the schema of record for them) - one line of meaning per block. The pattern blocks are
#: read by this module; the parser-fact blocks by ``surface/parser_facts``.
PACK_BLOCKS = {
    "proper_noun_patterns": "a token that matches is written as a name",
    "all_capitals_patterns": "a token that matches is written wholly in capitals, so its case says nothing about "
                             "whether it is a name",
    "non_terminal_period_patterns": "a period right after a token that matches does not end a sentence",
    "name_token_patterns": "a token that matches can be a token of a name written in capitals",
    "person_name_patterns": "a written name that matches has the shape of a person's name; without the block no name is "
                            "refused for its shape",
    "initial_patterns": "a word of a person's name that matches is an initial and stands for a given name",
    "joined_initials_patterns": "a word of a person's name that matches is several initials written as one word",
    "generation_suffixes": "a word that closes a name and says which generation of it is meant",
    "family_name_position": "where a person's family name stands in the written name: last or first",
    "dependency_roles": "the parser's dependency labels and part-of-speech tags, grouped by the role core reads them "
                        "for, and the seat each role label speaks for",
    "clause_punctuation": "the characters that close a clause or break a run of names, each set named for its use",
    "possessive_clitics": "how a possessive is written after a name: the apostrophes and the clitic letters",
    "word_order": "which side of its cue a subject stands on (the position signal's direction)",
    "past_participle": "the morphology features (and values) that mark a token as a past participle",
    "relative_pronoun": "the morphology features (and values) that mark a pronoun as a relative pronoun",
}

_ENTRY_KEYS = ("key", "pattern", "meaning", "enabled")


class PatternBlockRefusal(PackShapeRefusal):
    """A pattern block is absent or cannot be read as F1 states. The message starts with ``[l]`` (the pack-list
    refusal letter for pattern blocks) and names the block and, where there is one, the entry."""


def _refuse(msg: str) -> PatternBlockRefusal:
    return PatternBlockRefusal(f"[l] {msg}")


@dataclass(frozen=True)
class PatternEntry:
    key: str
    pattern: str
    meaning: str
    enabled: bool


class PatternBlock:
    """One pattern block, validated and compiled once. Read it with :func:`matches`."""

    def __init__(self, name: str, entries: Tuple[PatternEntry, ...]) -> None:
        self.name = name
        self.entries = tuple(entries)
        self._compiled = tuple(regex.compile(e.pattern) for e in self.entries if e.enabled)

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def from_entries(cls, name: str, raw: Any) -> "PatternBlock":
        """Validate a block's raw entry list. Refuses: not a list; an entry that is not a mapping; a missing,
        extra or wrongly typed field; an empty key, pattern or meaning; a duplicate key; a pattern that does not
        compile. An empty list is a valid block."""
        if not isinstance(raw, (list, tuple)):
            raise _refuse(f"{name}: must be a list of entries, got {type(raw).__name__}")
        entries, seen = [], set()
        for i, e in enumerate(raw):
            where = f"{name}[{i}]"
            if not isinstance(e, Mapping):
                raise _refuse(f"{where}: an entry must be a mapping, got {type(e).__name__}")
            if set(e) != set(_ENTRY_KEYS):
                raise _refuse(f"{where}: an entry has exactly the fields {list(_ENTRY_KEYS)}, got {sorted(e)}")
            for f in ("key", "pattern", "meaning"):
                if not isinstance(e[f], str) or not e[f].strip():
                    raise _refuse(f"{where}: '{f}' must be a non-empty string, got {e[f]!r}")
            if not isinstance(e["enabled"], bool):
                raise _refuse(f"{where} {e['key']!r}: 'enabled' must be a bool, got {e['enabled']!r}")
            if e["key"] in seen:
                raise _refuse(f"{where}: duplicate key {e['key']!r}")
            seen.add(e["key"])
            try:
                regex.compile(e["pattern"])
            except regex.error as exc:
                raise _refuse(f"{where} {e['key']!r}: pattern {e['pattern']!r} does not compile: {exc}") from None
            entries.append(PatternEntry(e["key"], e["pattern"], e["meaning"], e["enabled"]))
        return cls(name, tuple(entries))

    @classmethod
    def from_pack(cls, bundle: Any, name: str) -> "PatternBlock":
        """The pattern field ``name`` of a COMPILED artifact (``list_fields.<name>``), for a caller outside a flow.

        ``bundle`` is the parsed artifact or a path to its ``bundle.json``. It is read by the one list reader
        (``flow/list_fields.read_declared_lists``: the retired pack shape is refused, naming its key). A field the
        artifact does not carry is refused by name (``[m]``), never read as empty."""
        from kgspin_core.flow.list_fields import ListFieldMissing, read_declared_lists
        if name not in PATTERN_BLOCKS:
            raise _refuse(f"{name}: not a pattern block core reads (it reads {list(PATTERN_BLOCKS)})")
        compiled: Any = bundle
        if isinstance(compiled, (str, Path)):
            compiled = json.loads(Path(compiled).read_text(encoding="utf-8"))
        if not isinstance(compiled, Mapping):
            raise TypeError(f"compiled artifact must be a JSON object or a path, got {type(compiled).__name__}")
        read = read_declared_lists(compiled)
        if name not in read.structured:
            raise ListFieldMissing(name, f"{cls.__name__}.from_pack")
        return cls.from_entries(name, read.structured[name])


def matches(block: PatternBlock, text: str) -> bool:
    """Does ``text`` match the block — any ENABLED entry, the block read whole? An empty block matches nothing."""
    if not isinstance(block, PatternBlock):
        raise TypeError(f"matches: block must be a PatternBlock (PatternBlock.from_pack), got {type(block).__name__}")
    s = str(text)
    return any(p.search(s) for p in block._compiled)


# -- the run's pattern blocks (held-row wiring, set 3) -------------------------------------------------------------
#
# A reader deep in a step (``is_proper_noun_shaped`` has 16 callers, none of which holds the bundle) reads the pattern
# blocks of the artifact the RUN is bound to, as the NER model set is bound (``flow.executor``). The executor binds
# the bundle's linguistic pack for every step; a library caller binds one with :func:`bound`. Nothing bound, or the
# block absent, is a refusal by name: a pattern block is never read as empty.

_BOUND: ContextVar[Optional[Any]] = ContextVar("kgspin_pattern_blocks", default=None)


@contextlib.contextmanager
def bound(pack: Any) -> Iterator[None]:
    """Bind ``pack`` (the bundle's ``flow/list_fields.ListFieldsView``: anything with ``require(field, reader=)``) for
    the enclosed reads."""
    token = _BOUND.set(pack)
    try:
        yield
    finally:
        _BOUND.reset(token)


def binding(services: Optional[Mapping[str, Any]]) -> Any:
    """The executor's binding for one run: the services' bundle's list fields (``bundle.lists``), or nothing when the
    run has no bundle (a reader then refuses by name where it reads)."""
    bundle = (services or {}).get("bundle")
    if bundle is None:
        return contextlib.nullcontext()
    try:
        lists = bundle.lists
    except AttributeError:
        # not a v6.3 artifact (a partial test double): nothing is bound, and a pattern reader refuses by name
        return contextlib.nullcontext()
    return bound(lists)


def active_block(name: str, *, reader: str) -> PatternBlock:
    """The bound run's block ``name``. Refuses ``[l]`` when no artifact is bound or the artifact lacks the block."""
    pack = _BOUND.get()
    if pack is None:
        raise _refuse(f"{name} (read by {reader}): no artifact is bound to this run, so there is no pattern block to "
                      f"read; core never reads a pattern block as empty")
    if name not in PATTERN_BLOCKS:
        raise _refuse(f"{name}: not a pattern block core reads (it reads {list(PATTERN_BLOCKS)})")
    return pack.require(name, reader=reader)
