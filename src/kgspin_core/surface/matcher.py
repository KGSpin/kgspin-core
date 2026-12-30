"""One compiled Matcher.

:func:`compile_patterns` runs once per bundle: every declared pattern — relationship anchors and negation,
ontology keywords, stoplists and negation, the protagonist's self-references — becomes a token sequence
(tokenised like the SurfaceIndex: whitespace, then the same sub-token split rules) and is compiled into ONE
multi-pattern trie PER declared fold, keyed by folded token forms. Nothing lexical lives here: an undeclared
block yields no pattern.

:class:`Matcher` scans a document ONCE against its SurfaceIndex: one trie walk per fold from
each token, never across a hard boundary (:data:`index.HARD_CLASSES`). The result is cached; a window query is a
binary search over the cached match intervals, never a rescan. A pattern found under several folds is reported
once, under the most literal fold that matched (``exact`` < ``lower`` < ``norm`` < ``lemma``).

A pattern's ``lemma`` form needs the parser: pass ``nlp`` to :func:`compile_patterns` when ``lemma`` is declared;
without it a pattern token's lemma form is its casefolded written form.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.surface.folds import FOLD_KINDS, FoldSet, abbreviations, fold
from kgspin_core.surface.index import HARD_CLASSES, SurfaceIndex, _split


@dataclass(frozen=True)
class Match:
    start: int
    end: int
    token_span: Tuple[int, int]          # [i, j) token indices
    fold_used: str
    pattern_id: str


class _Node:
    __slots__ = ("children", "ids")

    def __init__(self) -> None:
        self.children: Dict[str, "_Node"] = {}
        self.ids: List[str] = []


@dataclass
class CompiledPatterns:
    foldset: FoldSet
    patterns: Dict[str, Tuple[str, ...]]                 # pattern id -> written tokens
    tries: Dict[str, _Node] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.patterns)


def _entries(block: Any) -> Iterable[str]:
    """Token strings of one declared block: a list of strings, or of ``{tokens: [...] | str}`` entries."""
    for e in block or ():
        if isinstance(e, str):
            if e.strip():
                yield e
        elif isinstance(e, Mapping):
            toks = e.get("tokens")
            for t in ([toks] if isinstance(toks, str) else list(toks or ())):
                if isinstance(t, str) and t.strip():
                    yield t


def declared_patterns(bundle: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """``(pattern_id, text)`` for every declared pattern, the id naming its bundle source."""
    out: List[Tuple[str, str]] = []
    for rel, spec in sorted((bundle.get("relationships") or {}).items()):
        for k, entry in enumerate(spec.get("anchors") or ()):
            out += [(f"relationships.{rel}.anchors[{k}]", t) for t in _entries([entry])]
    lists = ((bundle.get("ontology") or {}).get("effective_lists") or {})
    for typ, spec in sorted(lists.items()):
        if not isinstance(spec, Mapping):
            continue
        lists_of = {"keywords": spec.get("keywords"), "negation": spec.get("negation"),
                    **{f"stoplist.{group}": rows for group, rows in (spec.get("stoplist") or {}).items()}}
        for block, entries in lists_of.items():
            for k, entry in enumerate(entries or ()):
                out += [(f"ontology.{typ}.{block}[{k}]", t) for t in _entries([entry])]
    for k, entry in enumerate(((bundle.get("protagonist") or {}).get("self_reference")) or ()):
        out += [(f"protagonist.self_reference[{k}]", t) for t in _entries([entry])]
    return out


def _tokenise(text: str, abbrev: frozenset) -> List[str]:
    toks: List[str] = []
    for word in text.split():
        toks += [word[a:b] for a, b, _rule in _split(word, abbrev)]
    return toks


def compile_patterns(bundle: Mapping[str, Any], pack: Optional[Mapping[str, Any]], foldset: FoldSet,
                     nlp: Any = None) -> CompiledPatterns:
    """One trie per declared fold over every declared pattern of ``bundle`` (a compiled bundle mapping)."""
    abbrev = abbreviations(pack)
    compiled = CompiledPatterns(foldset, {})
    lemmas: Dict[str, Optional[List[str]]] = {}
    seen: Dict[str, int] = {}
    for pid, text in declared_patterns(bundle):
        toks = _tokenise(text, abbrev)
        if not toks:
            continue
        key = f"{pid}#{seen.get(pid, 0)}"
        seen[pid] = seen.get(pid, 0) + 1
        compiled.patterns[key] = tuple(toks)
        if foldset.has("lemma") and nlp is not None and text not in lemmas:
            doc = list(nlp(" ".join(toks)))
            lemmas[text] = [getattr(t, "lemma_", "") or None for t in doc] if len(doc) == len(toks) else None
        for kind in foldset.kinds:
            pl = lemmas.get(text) if kind == "lemma" else None
            forms = [fold(kind, t, lemma=(pl[n] if pl else None), abbrev=abbrev) for n, t in enumerate(toks)]
            node = compiled.tries.setdefault(kind, _Node())
            for f in forms:
                node = node.children.setdefault(f, _Node())
            node.ids.append(key)
    return compiled


class Matcher:
    """Scans one document once; answers window queries from the cached result."""

    def __init__(self, index: SurfaceIndex, compiled: CompiledPatterns) -> None:
        self.index = index
        self.compiled = compiled
        self._matches: Optional[List[Match]] = None
        self._starts: List[int] = []

    def _hard_between(self, i: int, j: int) -> bool:
        return any(b.cls in HARD_CLASSES for b in self.index.boundary_between(i, j))

    def _scan_document(self) -> List[Match]:
        toks = self.index.tokens
        found: Dict[Tuple[int, int, str], str] = {}
        order = [k for k in FOLD_KINDS if k in self.compiled.tries]
        for kind in order:
            root = self.compiled.tries[kind]
            for i in range(len(toks)):
                node = root.children.get(toks[i].folds[kind])
                j = i + 1
                while node is not None:
                    for pid in node.ids:
                        found.setdefault((i, j, pid), kind)
                    if j >= len(toks) or not node.children or self._hard_between(j - 1, j):
                        break
                    node = node.children.get(toks[j].folds[kind])
                    j += 1
        out = [Match(toks[i].start, toks[j - 1].end, (i, j), kind, pid.split("#")[0])
               for (i, j, pid), kind in found.items()]
        out.sort(key=lambda m: (m.start, m.end, m.pattern_id))
        return out

    def scan(self, within: Optional[Tuple[int, int]] = None) -> List[Match]:
        """Every match in the document, or in the document-offset window ``[lo, hi)``."""
        if self._matches is None:
            self._matches = self._scan_document()
            self._starts = [m.start for m in self._matches]
        if within is None:
            return list(self._matches)
        lo, hi = within
        a = bisect.bisect_left(self._starts, lo)
        b = bisect.bisect_left(self._starts, hi)
        return [m for m in self._matches[a:b] if m.end <= hi]

    def scan_pattern_prefix(self, prefix: str, within: Optional[Tuple[int, int]] = None) -> List[Match]:
        """Matches whose pattern id starts with ``prefix`` (e.g. one relationship's anchors)."""
        return [m for m in self.scan(within) if m.pattern_id.startswith(prefix)]


def pattern_sources(compiled: CompiledPatterns) -> Sequence[str]:
    return sorted({p.split("#")[0] for p in compiled.patterns})
