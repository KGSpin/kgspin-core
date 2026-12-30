"""Folds: :func:`fold` projects ONE token for the SurfaceIndex posting lists and the Matcher tries.

Folds apply to DERIVED strings only; the layout text is never normalised in place. No lexical
inventory lives here: abbreviations and legal suffixes come from the linguistic pack (empty default = off).

Fold kinds: ``exact`` (the written form) · ``lower`` (casefold) · ``norm`` (NFC, casefold, dash and quote
variants unified, a trailing period kept only on a pack-declared abbreviation) · ``lemma`` (the parser's lemma,
casefolded; the written form casefolded when the parser gives none).
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Tuple

from kgspin_core.surface.legal_forms import legal_forms_of

FOLD_KINDS = ("exact", "lower", "norm", "lemma")
DEFAULT_FOLD = "exact"

#: Unicode dash and quote variants (character classes, not vocabulary): one representative each.
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−﹘﹣－"), "-")
_QUOTES = dict.fromkeys(map(ord, "‘’‚‛′＇"), "'")
_DQUOTES = dict.fromkeys(map(ord, "“”„‟″＂"), '"')


@dataclass(frozen=True)
class FoldSet:
    """A declared fold set, ``exact`` always first, the rest in :data:`FOLD_KINDS` order: each predicate's cue
    fold (``relationships.<P>.cue_fold``), and the index's union of every fold the pass declares."""

    kinds: Tuple[str, ...] = (DEFAULT_FOLD,)

    @classmethod
    def parse(cls, declared: Any, what: str = "fold") -> "FoldSet":
        if declared is None or declared == "" or declared == []:
            return cls()                         # absent or empty = exact
        raw = [declared] if isinstance(declared, str) else list(declared)
        kinds = set()
        for k in raw:
            k = str(k).strip().lower()
            if k not in FOLD_KINDS:
                raise ValueError(f"{what}: unknown fold {k!r}; the declared folds are {list(FOLD_KINDS)}")
            kinds.add(k)
        kinds.add(DEFAULT_FOLD)                  # the written form is always indexed
        return cls(tuple(k for k in FOLD_KINDS if k in kinds))

    @classmethod
    def union(cls, sets: Iterable["FoldSet"]) -> "FoldSet":
        """Every kind any of ``sets`` declares, in :data:`FOLD_KINDS` order (deterministic keys and output)."""
        kinds = {DEFAULT_FOLD}
        for fs in sets:
            kinds.update(fs.kinds)
        return cls(tuple(k for k in FOLD_KINDS if k in kinds))

    def has(self, kind: str) -> bool:
        return kind in self.kinds


def _pack_set(pack: Optional[Mapping[str, Any]], *blocks: str) -> frozenset:
    out = set()
    for block in blocks:
        for v in (pack or {}).get(block) or ():
            if isinstance(v, str) and v.strip():
                out.add(v.strip())
    return frozenset(out)


def abbreviations(pack: Optional[Mapping[str, Any]]) -> frozenset:
    """Pack-declared abbreviation forms, casefolded and without their final period: the ``abbreviations`` and
    ``honorifics`` blocks, plus EVERY enabled legal form of ``corporate_legal_forms`` (through the one
    matcher). Rule 4 removed the letter-count test that kept a spelled-out form ("Corporation.") out of this set;
    the measurement pass reports what that moves. The set is also the surface layer's
    "never a sentence boundary" set."""
    plain = {a.rstrip(".").casefold() for a in _pack_set(pack, "abbreviations", "honorifics")}
    plain |= {s.rstrip(".").casefold() for s in legal_forms_of(pack).spellings()}
    return frozenset(plain)


def _norm_text(text: str, abbrev: frozenset) -> str:
    t = unicodedata.normalize("NFC", text).translate(_DASHES).translate(_QUOTES).translate(_DQUOTES).casefold()
    if t.endswith(".") and len(t) > 1 and t[:-1] not in abbrev:
        t = t[:-1]
    return t


def fold(kind: str, text: str, *, lemma: Optional[str] = None,
         pack: Optional[Mapping[str, Any]] = None, abbrev: Optional[frozenset] = None) -> str:
    """One token's projection under ``kind``."""
    if kind == "exact":
        return text
    if kind == "lower":
        return text.casefold()
    if kind == "norm":
        return _norm_text(text, abbrev if abbrev is not None else abbreviations(pack))
    if kind == "lemma":
        return (lemma if lemma else text).casefold()
    raise ValueError(f"unknown fold {kind!r}")


def fold_all(kinds: Iterable[str], text: str, *, lemma: Optional[str], abbrev: frozenset) -> dict:
    return {k: fold(k, text, lemma=lemma, abbrev=abbrev) for k in kinds}
