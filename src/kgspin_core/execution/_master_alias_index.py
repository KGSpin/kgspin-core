"""The master alias index — longest-alias, token-bounded, O(1) per token.

The embedded-master claim needs to know,
at every token of a sentence, whether a MASTER ALIAS starts there and how far the
longest one runs. A scan of every alias against every sentence is
``O(|aliases| × |text|)``; the EDGAR master alone has tens of thousands of
aliases. This index is a TOKEN TRIE over the normalized aliases: the first word
is one dict lookup, and the walk past it is bounded by the longest alias in
tokens, so the cost per token is constant in the size of the master.

THE IDENTITY RULE IS THE CALLER'S
---------------------------------
The records arrive as ``ctx.services["master_data"]``, keyed by their producer's
precomputation of the engine's identity rule (``_normalize`` in
``flow/spine_bindings.py``, the rule ``identity_snap`` and
``_decoration_context`` read). This module does not reimplement that rule — it
takes it as ``normalize`` — so an alias the index matches is an alias
``identity_snap`` would snap, by construction. A record is found under its key
AND under its own ``surface`` (the written key wins).

TOKEN-BOUNDED
-------------
A match consumes whole whitespace tokens: ``Arm`` never matches inside
``Army`` because ``army`` is one word and not ``arm``. A token's trailing
punctuation and a trailing possessive clitic are outside the match, so the
caller sees the head end exactly where the name ends ("<Head>'s" → the head is
``<Head>``; the clitic is the caller's to judge).

Pure and stdlib. No type name, no alias, no word of any domain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

__all__ = ["AliasHit", "MAX_ALIAS_TOKENS", "MasterAliasIndex", "alias_index_for"]

#: Trimmed from a token's edges before it is normalized: the punctuation a
#: writer puts AROUND a name — ``_cue_claim``'s set plus the DASHES. A dash glued
#: to a name ("APU) -ARM Cortex-A72", a list or separator dash) is outside it,
#: exactly as the run's own edge trim (``_cue_claim._trim_edges``, any
#: non-alphanumeric) has it; kept in, the head began one character before the run
#: and the claim's head came out empty (found in W1 on arXiv 2308.02749). A dash
#: INSIDE a token ("ARM-based") is not an edge and is untouched.
_EDGE_PUNCT = " \t\r\n.,;:!?()[]{}\"'‘’“”®™℠©*†‡-‐‑‒–—"

#: A trailing possessive clitic on a token ("<Head>'s", "<Heads>'").
# The possessive clitic is the pack's `possessive_clitics` (``_clitic()``)


def _clitic() -> Any:
    from kgspin_core.surface.parser_facts import active
    return active(reader="execution._master_alias_index").clitic_tail

#: THE BOUND. An alias longer than this many words is not
#: indexed (counted in ``skipped_long``), so the walk from any token visits at
#: most ``MAX_ALIAS_TOKENS`` word tokens — plus as many punctuation-only tokens
#: ("&"), which normalize away — whatever the master holds: O(k) per token with
#: k <= 16. Measured on the EDGAR MasterSet export: the longest name/legal-name
#: alias is 12 words.
MAX_ALIAS_TOKENS = 16

#: The trie's terminal marker. Not a string, so no normalized word can collide.
_END = object()


@dataclass(frozen=True)
class AliasHit:
    """One longest-alias match: where, which master, and what the record says."""

    start: int
    end: int
    id: Any
    type: str
    alias: str
    #: ``alias.common`` as the record carries it; ``None`` when unreported.
    common: Optional[bool]
    tokens: int
    record: Mapping[str, Any]


def _tokens(text: str):
    """``(start, end)`` of every whitespace-delimited token."""
    for m in re.finditer(r"\S+", text):
        yield m.start(), m.end()


def _core(text: str, start: int, end: int) -> Tuple[int, int]:
    """The token's name core: edge punctuation and a trailing clitic trimmed."""
    while start < end and text[start] in _EDGE_PUNCT:
        start += 1
    while end > start and text[end - 1] in _EDGE_PUNCT:
        end -= 1
    m = _clitic().search(text[start:end])
    if m is not None and m.start() > 0:
        end = start + m.start()
        while end > start and text[end - 1] in _EDGE_PUNCT:
            end -= 1
    return start, end


class MasterAliasIndex:
    """A token trie over every master alias (key and ``surface``), normalized."""

    def __init__(self, records: Mapping[str, Any], normalize: Callable[[str], str],
                 types: Optional[frozenset] = None):
        """``types``: index only records of these types (None = every type). The
        embedded-master scan passes the flagged seats' mastered types: it resolves a
        mastered MAKER only, so a record
        of another type never shadows a maker's alias."""
        self._normalize = normalize
        self._root: Dict[Any, Any] = {}
        self.aliases = 0
        self.max_tokens = 0
        self.skipped_long = 0
        by_key: Dict[str, Mapping[str, Any]] = {}
        for key, rec in dict(records or {}).items():
            if isinstance(rec, Mapping):
                by_key[normalize(str(key))] = rec
        for rec in list(by_key.values()):
            if rec.get("surface"):
                by_key.setdefault(normalize(str(rec["surface"])), rec)
        for alias, rec in by_key.items():
            words = alias.split()
            if not words or not rec.get("type"):
                continue
            if types is not None and str(rec.get("type")) not in types:
                continue
            if len(words) > MAX_ALIAS_TOKENS:
                self.skipped_long += 1
                continue
            node = self._root
            for word in words:
                node = node.setdefault(word, {})
            node[_END] = (alias, rec)
            self.aliases += 1
            self.max_tokens = max(self.max_tokens, len(words))

    def __len__(self) -> int:
        return self.aliases

    def heads(self, text: str) -> List[AliasHit]:
        """Every longest-alias match in ``text``, left to right, non-overlapping.

        At each token the trie is walked as far as the following tokens allow
        (at most ``max_tokens``); the LONGEST alias ending on a token boundary
        wins, and the scan resumes after it. Offsets cut ``text``.
        """
        if not self._root:
            return []
        toks = [_core(text, a, b) for a, b in _tokens(text)]
        words = [self._normalize(text[a:b]).split() if b > a else [] for a, b in toks]
        out: List[AliasHit] = []
        i = 0
        while i < len(toks):
            best = None
            node: Optional[Dict[Any, Any]] = self._root
            j = i
            while node is not None and j < len(toks) and j - i < 2 * self.max_tokens:
                if not words[j]:
                    # a punctuation-only token ("&") normalizes away, as it does
                    # in the alias key; it never STARTS a match
                    if j == i:
                        break
                    j += 1
                    continue
                for word in words[j]:
                    node = node.get(word) if node is not None else None
                    if node is None:
                        break
                if node is None:
                    break
                if _END in node:
                    best = (j, node[_END])
                # Punctuation inside a name does not end the walk: the TRIE bounds
                # it. "<Name> Holdings, Inc." is one legal-name alias across its
                # comma; stopping at the comma let the shorter alias win and the
                # legal name fire as its own host (false-positive class (i)).
                j += 1
            if best is None:
                i += 1
                continue
            j, (alias, rec) = best
            common = rec.get("common")
            out.append(AliasHit(start=toks[i][0], end=toks[j][1], id=rec.get("id"),
                                type=str(rec.get("type")), alias=alias,
                                common=None if common is None else bool(common),
                                tokens=j - i + 1, record=rec))
            i = j + 1
        return out


#: A small identity cache: the index is built once per master service object,
#: never per document. The service object itself is held, so its ``id`` cannot
#: be reused by another object while the entry lives (the id-reuse trap).
_CACHE: List[Tuple[Any, Callable[[str], str], Optional[frozenset], MasterAliasIndex]] = []
_CACHE_SIZE = 4


def alias_index_for(records: Mapping[str, Any], normalize: Callable[[str], str],
                    types: Optional[frozenset] = None) -> MasterAliasIndex:
    """The index over ``records`` (only ``types``, when given), built once per service
    object and type set (cached by identity)."""
    for held, norm, held_types, index in _CACHE:
        if held is records and norm is normalize and held_types == types:
            return index
    index = MasterAliasIndex(records, normalize, types)
    _CACHE.insert(0, (records, normalize, types, index))
    del _CACHE[_CACHE_SIZE:]
    return index
