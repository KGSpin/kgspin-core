"""SurfaceIndex: one token-aligned index per document, in document coordinates.

Built once per document from the layout document (``preprocess_layout`` output) and the parser.
Every token's ``(start, end)`` indexes the RAW layout text,
which is never normalised in place; folds apply to derived strings (:mod:`folds`).

**Sub-token splitting**. The parser's tokens are refined so that every boundary a span or
a match may stop at is a token edge: an intra-token hyphen (``a-b`` → ``a`` ``-`` ``b``), a possessive clitic
(``X's`` → ``X`` ``'s``), an attached bracket or quote (``(X`` → ``(`` ``X``). Each piece records its rule in
``split``. A token the pack declares as an abbreviation is never split at its periods.

**Boundaries** carry a class and a source: ``sentence`` (the layout splitter's records — except a cut right after
a pack-declared abbreviation, which is suppressed and recorded), ``line`` (a single ``\\n``), ``paragraph`` (a
blank line), ``heading`` / ``table_row`` (a ``layout_row`` mark) / ``section_shape`` (a non-prose genre shape, its name the
source) / ``synthetic`` (the layout record's marks), ``bracket``
and ``list_separator`` (pack ``list_delimiters``).

**Postings**: ``postings[(fold_kind, form)]`` is the sorted list of token indices whose fold is
``form``, built only for the folds the flow declares; window queries bisect the sorted token starts.
"""
from __future__ import annotations

import bisect
import enum
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.surface.folds import FoldSet, abbreviations, fold
from kgspin_core.surface.parser_facts import active


class BoundaryClass(str, enum.Enum):
    SENTENCE = "sentence"
    LINE = "line"
    PARAGRAPH = "paragraph"
    HEADING = "heading"
    TABLE_ROW = "table_row"
    LIST_ROW = "list_row"
    SECTION_SHAPE = "section_shape"
    SYNTHETIC = "synthetic"
    BRACKET = "bracket"
    LIST_SEPARATOR = "list_separator"


#: A blank line: the ``paragraph`` boundary (a run of newlines with only spaces or tabs between). A sentence window
#: stops at it too (``flow/spine_bindings._window_break``).
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")

#: Classes a span never crosses (``line`` only where the layout marks no continuation).
HARD_CLASSES = frozenset({BoundaryClass.PARAGRAPH, BoundaryClass.HEADING, BoundaryClass.TABLE_ROW,
                          BoundaryClass.LIST_ROW, BoundaryClass.SECTION_SHAPE, BoundaryClass.SYNTHETIC,
                          BoundaryClass.LINE})


@dataclass(frozen=True)
class Token:
    i: int
    start: int
    end: int
    text: str
    lemma: Optional[str]
    folds: Mapping[str, str]
    sentence: int
    split: Optional[str] = None

    def form(self, kind: str) -> str:
        return self.folds[kind]


@dataclass(frozen=True)
class Boundary:
    offset: int
    cls: BoundaryClass
    source: str


@dataclass
class SurfaceIndex:
    text: str
    foldset: FoldSet
    tokens: List[Token]
    boundaries: List[Boundary]
    suppressed_sentence_cuts: List[int] = field(default_factory=list)
    postings: Dict[Tuple[str, str], List[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._starts = [t.start for t in self.tokens]
        self._ends = [t.end for t in self.tokens]
        self._boff = [b.offset for b in self.boundaries]

    # -- construction --------------------------------------------------------------------------------------

    @classmethod
    def build(cls, layout_document: Mapping[str, Any], nlp: Any, pack: Optional[Mapping[str, Any]],
              foldset: FoldSet, parse: Optional[Any] = None) -> "SurfaceIndex":
        """``parse`` (optional): a callable ``text -> Doc`` — the spine's per-sentence parse cache at the seam
        (B-S1), so no sentence is parsed twice; otherwise one ``nlp.pipe`` over the layout sentences."""
        text = str(layout_document.get("text") or "")
        sentences = list(layout_document.get("sentences") or ())
        abbrev = abbreviations(pack)
        delimiters = frozenset(str(d).casefold() for d in (pack or {}).get("list_delimiters") or ()
                               if str(d).strip())
        pieces: List[Tuple[int, int, Optional[str], int, Optional[str]]] = []
        texts = [str(s.get("text") or "") for s in sentences]
        docs = ([parse(t) for t in texts] if parse is not None else nlp.pipe(texts)) if sentences else []
        for si, (sent, doc) in enumerate(zip(sentences, docs)):
            base = int(sent.get("start") or 0)
            for tok in doc:
                start = base + tok.idx
                end = start + len(tok.text)
                lemma = getattr(tok, "lemma_", "") or None
                for a, b, rule in _split(text[start:end], abbrev):
                    pieces.append((start + a, start + b, lemma if rule is None else None, si, rule))
        pieces = _rejoin_abbreviations(text, pieces, abbrev)
        tokens = []
        for i, (a, b, lemma, si, rule) in enumerate(pieces):
            surf = text[a:b]
            tokens.append(Token(i, a, b, surf, lemma, {k: fold(k, surf, lemma=lemma, abbrev=abbrev)
                                                       for k in foldset.kinds}, si, rule))
        boundaries, suppressed = _boundaries(text, sentences, tokens, abbrev, delimiters)
        postings: Dict[Tuple[str, str], List[int]] = {}
        for t in tokens:
            for k in foldset.kinds:
                postings.setdefault((k, t.folds[k]), []).append(t.i)
        return cls(text, foldset, tokens, boundaries, suppressed, postings)

    # -- queries --------------------------------------------------------------------------------------------

    def token_at(self, offset: int) -> Optional[Token]:
        """The token covering document offset ``offset``, or None (whitespace)."""
        k = bisect.bisect_right(self._starts, offset) - 1
        if k >= 0 and self.tokens[k].start <= offset < self.tokens[k].end:
            return self.tokens[k]
        return None

    def tokens_in(self, start: int, end: int) -> List[Token]:
        """Tokens lying wholly inside ``[start, end)``."""
        lo = bisect.bisect_left(self._starts, start)
        hi = bisect.bisect_right(self._ends, end)
        return [t for t in self.tokens[lo:max(lo, hi)] if t.start >= start and t.end <= end]

    def boundary_between(self, i: int, j: int) -> List[Boundary]:
        """Boundaries lying after token ``i`` ends and at or before token ``j`` starts (``i < j``)."""
        a, b = self.tokens[i].end, self.tokens[j].start
        lo = bisect.bisect_left(self._boff, a)
        hi = bisect.bisect_right(self._boff, b)
        return self.boundaries[lo:hi]

    def sentence_of(self, i: int) -> int:
        return self.tokens[i].sentence

    def lookup(self, kind: str, form: str, lo: int = 0, hi: Optional[int] = None) -> List[int]:
        """Token indices whose ``kind`` fold is ``form``, restricted to document offsets ``[lo, hi)``."""
        idx = self.postings.get((kind, form), [])
        if lo == 0 and hi is None:
            return list(idx)
        starts = [self.tokens[k].start for k in idx]
        a = bisect.bisect_left(starts, lo)
        b = bisect.bisect_left(starts, hi) if hi is not None else len(idx)
        return idx[a:b]


_BRACKETS = "()[]{}\"'“”‘"
_HYPHEN = re.compile(r"(?<=\w)-(?=\w)")


def _split(tok: str, abbrev: frozenset) -> List[Tuple[int, int, Optional[str]]]:
    """``(start, end, rule)`` pieces of one parser token, relative to it. ``rule`` names the cut that produced
    the piece (``bracket``, ``clitic``, ``hyphen`` — the hyphen and the word pieces around it); an unsplit token
    is one piece with rule ``None``."""
    if not tok or tok.rstrip(".").casefold() in abbrev:
        return [(0, len(tok), None)]
    a, b = 0, len(tok)
    lead: List[Tuple[int, int, Optional[str]]] = []
    trail: List[Tuple[int, int, Optional[str]]] = []
    while a < b - 1 and tok[a] in _BRACKETS:
        lead.append((a, a + 1, "bracket"))
        a += 1
    while b - 1 > a and tok[b - 1] in _BRACKETS and tok[b - 1] != "'":
        trail.insert(0, (b - 1, b, "bracket"))
        b -= 1
    clitic: List[Tuple[int, int, Optional[str]]] = []
    m = active(reader="surface.index").clitic_written.search(tok[a:b])
    if m and m.end() == b - a and m.start() > 0:
        clitic = [(a + m.start(), b, "clitic")]
        b = a + m.start()
    core: List[Tuple[int, int, Optional[str]]] = []
    hyphens = list(_HYPHEN.finditer(tok[a:b]))
    if hyphens:
        pos = a
        for hm in hyphens:
            core += [(pos, a + hm.start(), "hyphen"), (a + hm.start(), a + hm.end(), "hyphen")]
            pos = a + hm.end()
        core.append((pos, b, "hyphen"))
    else:
        core = [(a, b, None)]
    pieces = lead + [c for c in core if c[1] > c[0]] + clitic + trail
    if len(pieces) == 1:
        return [(0, len(tok), None)]
    return pieces


def _rejoin_abbreviations(text: str, pieces, abbrev: frozenset):
    """A pack-declared abbreviation keeps its period: the parser splits ``Pte.`` into ``Pte`` ``.`` at a sentence
    end; the two adjacent pieces are one token here."""
    out = []
    for p in pieces:
        if out and p[0] == out[-1][1] and text[p[0]:p[1]] == "." and \
                text[out[-1][0]:out[-1][1]].casefold() in abbrev:
            a, _b, lemma, si, rule = out[-1]
            out[-1] = (a, p[1], lemma, si, rule)
            continue
        out.append(p)
    return out


def _boundaries(text: str, sentences: Sequence[Mapping[str, Any]], tokens: Sequence[Token],
                abbrev: frozenset, delimiters: frozenset) -> Tuple[List[Boundary], List[int]]:
    out: List[Boundary] = []
    suppressed: List[int] = []
    for k, sent in enumerate(sentences):
        start = int(sent.get("start") or 0)
        if k > 0:
            prev = sentences[k - 1]
            prev_text = str(prev.get("text") or "").rstrip()
            last = prev_text.split()[-1] if prev_text.split() else ""
            gap = text[int(prev.get("end") or start):start]
            if "\n" not in gap and last.endswith(".") and last.rstrip(".").casefold() in abbrev:
                suppressed.append(start)          # a cut inside a pack-declared abbreviation run (segmentation)
            else:
                out.append(Boundary(start, BoundaryClass.SENTENCE, "layout_sentence"))
        if sent.get("synthetic"):
            out.append(Boundary(start, BoundaryClass.SYNTHETIC, f"layout:{sent.get('synthetic')}"))
        if sent.get("layout_row"):
            out.append(Boundary(start, BoundaryClass.TABLE_ROW, f"layout_row:{sent.get('layout_row')}"))
        shape = str(sent.get("section_shape") or "prose")
        if shape not in ("prose", ""):
            # the genre names its shapes; the index records which one and does not interpret the name
            out.append(Boundary(start, BoundaryClass.SECTION_SHAPE, f"section_shape:{shape}"))
        title = str(sent.get("section_title") or "").strip()
        if title and title == str(sent.get("text") or "").strip():
            out.append(Boundary(start, BoundaryClass.HEADING, "layout_heading"))
            out.append(Boundary(int(sent.get("end") or start), BoundaryClass.HEADING, "layout_heading_end"))
    for m in re.finditer(PARAGRAPH_BREAK.pattern + r"[\s]*|\n", text):
        cls = BoundaryClass.PARAGRAPH if m.group(0).count("\n") > 1 else BoundaryClass.LINE
        out.append(Boundary(m.start(), cls, "layout_text"))
    for t in tokens:
        if t.split == "bracket" or (t.split is None and t.text in "()[]{}"):
            out.append(Boundary(t.start, BoundaryClass.BRACKET, "token"))
        if t.text.casefold() in delimiters or t.text in (",", ";"):
            out.append(Boundary(t.start, BoundaryClass.LIST_SEPARATOR,
                                "pack:list_delimiters" if t.text.casefold() in delimiters else "punctuation"))
    out.sort(key=lambda b: (b.offset, b.cls.value))
    return out, suppressed


def iter_hard_boundaries(boundaries: Iterable[Boundary]) -> Iterable[Boundary]:
    return (b for b in boundaries if b.cls in HARD_CLASSES)
