"""CONTENT-DEFINED, STRUCTURE-CONSTRAINED CHUNKING.

WHAT WAS WRONG
--------------
The greedy packer filled ``max_chars`` windows from the start of each layout region, so
every boundary was a function of every byte above it. One footer line removed near the top
of a filing moved every boundary below it, and sentences beside a moved boundary were read
with new neighbours — 47 of 55 edge moves on five filings sat in byte-identical sentences.

THE RULE: A BOUNDARY IS A FUNCTION OF LOCAL BYTES
-------------------------------------------------
* **L0 regions** (E8, unchanged): a chunk never straddles a ``layout_region`` or a
  ``before_start_signal`` change.
* **L1 blocks**: sentences group into LINES (no newline between them in the layout text),
  lines into atomic BLOCKS — a ``list`` (a line ending in ``:`` and the list rows under it,
  the formation guard's own row test), a ``table`` (a run of recognised ``layout_row``
  lines), else a ``paragraph`` (lines up to one ending in sentence-final punctuation). A
  candidate cut lies only between two blocks.
* **L2 hash cuts**: a candidate is a cut when a hash of the last ``hash_bytes`` of the block
  it closes, read as a fraction, falls below ``len(that block) / target``. Each character
  carries ``1/target`` of cut probability, so segments average ``target`` characters, and the
  decision reads that one block — nothing else.
* **L3 packing**: each hash segment is packed on its own: over ``max_chars`` it splits at
  its STRONGEST candidate (lowest hash score) and recurses; a block over ``max_chars`` is
  split at lines, then sentences, and a list
  block's later pieces REPEAT ITS HEADER as context (``context`` sentences); a chunk under
  ``min_chars`` merges with the next of its region when the two fit.

Domain-agnostic: newlines, a punctuation class, ``str.isalnum`` and sha256. No vocabulary.
Complexity: one pass over the sentences per layer; O(sentences).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "BLOCK_LIST", "BLOCK_TABLE", "BLOCK_PARAGRAPH",
    "CUT_REGION", "CUT_HASH", "CUT_MAX_PACK", "CUT_OVERSIZED", "CUT_DOCUMENT_END",
    "CUT_RULE", "PlannedChunk", "Block", "lines_of", "blocks_of", "cut_score", "is_hash_cut",
    "plan_chunks",
]

BLOCK_LIST = "list"
BLOCK_TABLE = "table"
BLOCK_PARAGRAPH = "paragraph"

#: why a chunk CLOSES where it does
CUT_REGION = "region"
CUT_HASH = "hash"
CUT_MAX_PACK = "max_pack"
CUT_OVERSIZED = "oversized_block"
CUT_DOCUMENT_END = "document_end"

#: the rule every content-defined boundary is chosen by (the ledger's ``rule``)
CUT_RULE = "structural+hash"

#: sentence-final punctuation, optionally closed by a quote or a bracket
_PROSE_END = re.compile(r"[.!?][\"'”’)\]]*\s*$")

#: the character a chunk joins its sentences with (``_close_chunk``'s)
_JOIN = 1


def _is_list_row(text: str) -> bool:
    """The formation guard's row test (``_anchor_bind._is_list_row``): a row opening on a
    non-alphanumeric character carries a layout marker. One test, two readers."""
    from kgspin_core.execution._anchor_bind import _is_list_row as _row
    return _row(text)


def _region_key(sent: Mapping[str, Any]) -> Tuple[str, bool]:
    return (str(sent.get("layout_region", "") or ""), bool(sent.get("before_start_signal")))


def _len_of(sents: Sequence[Mapping[str, Any]]) -> int:
    """Characters of the chunk text these sentences join into."""
    return sum(len(str(s["text"])) for s in sents) + _JOIN * max(0, len(sents) - 1)


@dataclass
class Line:
    sents: List[Dict[str, Any]]
    #: the layout text the sentences' offsets point into (None: read the sentence texts).
    #: Structure and hashes read the DOCUMENT's bytes, so a heading line a genre consumes
    #: (blanked same-length in the sentence, batch 3 item 6) never moves a boundary.
    src: Optional[str] = None

    def _at(self, s: Mapping[str, Any]) -> str:
        if self.src is not None:
            return self.src[int(s["start"]):int(s["end"])]
        return str(s["text"])

    @property
    def first(self) -> str:
        return self._at(self.sents[0])

    @property
    def last(self) -> str:
        return self._at(self.sents[-1])

    @property
    def is_row(self) -> bool:
        return _is_list_row(self.first)

    @property
    def ends_colon(self) -> bool:
        return self.last.rstrip().endswith(":")

    @property
    def prose_end(self) -> bool:
        return bool(_PROSE_END.search(self.last))

    @property
    def table_row(self) -> bool:
        return any(s.get("layout_row") for s in self.sents)


@dataclass
class Block:
    kind: str
    lines: List[Line]
    #: list blocks: the number of leading lines that are preamble + header (carried)
    header_lines: int = 0

    @property
    def sents(self) -> List[Dict[str, Any]]:
        return [s for ln in self.lines for s in ln.sents]

    @property
    def length(self) -> int:
        return _len_of(self.sents)

    def text(self) -> str:
        src = self.lines[0].src
        if src is not None:
            return src[int(self.sents[0]["start"]):int(self.sents[-1]["end"])]
        return " ".join(str(s["text"]) for s in self.sents)


@dataclass
class PlannedChunk:
    sents: List[Dict[str, Any]]
    cut_rule: str
    block_kind: str
    #: sentence indexes carried as CONTEXT (a list block's repeated header)
    context: List[int] = field(default_factory=list)
    #: the list block whose header this piece carries (its header's first sentence index)
    carried_from: Optional[int] = None
    #: cuts a ``min_chars`` merge removed inside this chunk
    merged: int = 0

    @property
    def length(self) -> int:
        return _len_of(self.sents)


# ------------------------------------------------------------------ L1

def lines_of(sents: Sequence[Dict[str, Any]], text: Optional[str]) -> List[Line]:
    """Consecutive sentences with no newline between them in ``text`` are one line. Without
    the layout text, every sentence is its own line."""
    out: List[Line] = []
    for s in sents:
        if out and text is not None:
            prev = out[-1].sents[-1]
            gap = text[int(prev["end"]):int(s["start"])]
            if "\n" not in gap:
                out[-1].sents.append(s)
                continue
        out.append(Line([s], text))
    return out


def blocks_of(lines: Sequence[Line], max_rows: int = 32) -> List[Block]:
    """Atomic blocks over one region's lines (see the module doc). A list block holds at most
    ``max_rows`` rows — the formation guard's own parser bound (``colon_list_max_rows``): the
    row test is a non-alphanumeric opening character, which a table's ``$`` and ``(`` cells
    also pass, and a walk past the bound has lost the thread of the list (measured: one
    "list" of 1,379 rows and 784 k characters in the corpus sample before the bound)."""
    blocks: List[Block] = []
    pending: List[Line] = []
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if ln.table_row:
            j = i
            while j < n and lines[j].table_row:
                j += 1
            blocks.append(Block(BLOCK_TABLE, pending + list(lines[i:j])))
            pending, i = [], j
            continue
        if ln.ends_colon and i + 1 < n and lines[i + 1].is_row and not lines[i + 1].table_row:
            j = i + 1
            while j < n and j - i <= max_rows and lines[j].is_row and not lines[j].table_row:
                j += 1
            blocks.append(Block(BLOCK_LIST, pending + list(lines[i:j]),
                                header_lines=len(pending) + 1))
            pending, i = [], j
            continue
        pending.append(ln)
        if ln.prose_end:
            blocks.append(Block(BLOCK_PARAGRAPH, pending))
            pending = []
        i += 1
    if pending:
        blocks.append(Block(BLOCK_PARAGRAPH, pending))
    return blocks


# ------------------------------------------------------------------ L2

def cut_score(left: Block, target: float, hash_bytes: int) -> float:
    """The candidate's SCORE: ``hash fraction * target / len(left)``, the hash taken over the
    last ``hash_bytes`` of the block the cut CLOSES. A score below 1 is a hash cut
    (probability ``len(left) / target``); a lower score is a STRONGER cut, which is how an
    oversized segment chooses where to split (the same hash, a looser threshold).

    Reads ``left`` only. The plan's example window was "64 bytes either side"; reading the
    right side too made a cut flip whenever the block AFTER it was edited, and measured on the
    five named filings' footer strip it kept 87.9 % of untouched chunks byte-identical against
    95.7 % for the left-only window (sprint artifacts, census/n5-*)."""
    a = left.text().encode("utf-8")[-hash_bytes:]
    h = hashlib.sha256(a).digest()
    frac = int.from_bytes(h[:8], "big") / float(1 << 64)
    return frac * float(target) / max(1, left.length)


def is_hash_cut(left: Block, target: float, hash_bytes: int) -> bool:
    """Is the candidate closing ``left`` a cut?"""
    return cut_score(left, target, hash_bytes) < 1.0


# ------------------------------------------------------------------ L3

@dataclass(frozen=True)
class _Cfg:
    target: float
    hash_bytes: int
    min_chars: int


def _sub_blocks(block: Block) -> List[Block]:
    """The units an oversized block splits into: its lines, or — a single line — its
    sentences. Each is scored like a block, so a split inside a block is chosen by the same
    local hash as a cut between blocks."""
    if len(block.lines) > 1:
        return [Block(block.kind, [ln]) for ln in block.lines]
    ln = block.lines[0]
    return [Block(block.kind, [Line([s], ln.src)]) for s in ln.sents]


def _split_block(block: Block, max_chars: int, cfg: _Cfg) -> List[PlannedChunk]:
    """An oversized block in pieces, split where the local hashes are strongest. A list block's
    pieces after the first repeat its header LINE as CONTEXT, when the preamble and header
    leave room for a row. A lone sentence over ``max_chars`` stands alone."""
    if len(block.sents) == 1:
        return [PlannedChunk(list(block.sents), CUT_OVERSIZED, block.kind)]
    if block.kind == BLOCK_LIST and block.header_lines and len(block.lines) > block.header_lines:
        head = [s for ln in block.lines[:block.header_lines] for s in ln.sents]
        budget = max_chars - _len_of(head) - _JOIN
        if budget >= max_chars // 2:
            rows = [Block(block.kind, [ln]) for ln in block.lines[block.header_lines:]]
            pieces = _pack_segment(rows, [cut_score(b, cfg.target, cfg.hash_bytes) for b in rows[:-1]],
                                   budget, _Cfg(cfg.target, cfg.hash_bytes,
                                                min(cfg.min_chars, budget // 2)), CUT_OVERSIZED)
            # the first piece holds the preamble and the header as its own text; later pieces
            # carry the HEADER LINE only (the colon line) — preamble cells are not the list's
            colon = list(block.lines[block.header_lines - 1].sents)
            out = [PlannedChunk(head + pieces[0].sents, CUT_OVERSIZED, block.kind)]
            for p in pieces[1:]:
                out.append(PlannedChunk(colon + p.sents, CUT_OVERSIZED, block.kind,
                                        context=[int(s["index"]) for s in colon],
                                        carried_from=int(colon[0]["index"])))
            return out
    subs = _sub_blocks(block)
    return _pack_segment(subs, [cut_score(b, cfg.target, cfg.hash_bytes) for b in subs[:-1]],
                         max_chars, cfg, CUT_OVERSIZED)


def _pack_segment(blocks: Sequence[Block], scores: Sequence[float], max_chars: int,
                  cfg: _Cfg, closing: str) -> List[PlannedChunk]:
    """One hash segment as chunks. Within ``max_chars`` it is one chunk; over it, it is split
    at its STRONGEST candidate (lowest score; one leaving ``min_chars`` on both sides when one
    exists) and each side recursively — every split is chosen by local hashes, never by a
    running count from the segment start. ``scores[i]`` scores the cut between ``blocks[i]``
    and ``blocks[i + 1]``. A lone block over ``max_chars`` is split inside (``_split_block``),
    by the same rule over its lines or sentences."""
    sents = [s for b in blocks for s in b.sents]
    if _len_of(sents) <= max_chars:
        return [PlannedChunk(sents, closing, blocks[-1].kind)]
    if len(blocks) == 1:
        out = _split_block(blocks[0], max_chars, cfg)
        out[-1].cut_rule = closing
        return out
    lens = [b.length for b in blocks]
    total = sum(lens) + _JOIN * (len(lens) - 1)
    left, ok = 0, []
    for i in range(len(blocks) - 1):
        left += lens[i] + (_JOIN if i else 0)
        ok.append(left >= cfg.min_chars and total - left - _JOIN >= cfg.min_chars)
    pool = [i for i in range(len(blocks) - 1) if ok[i]] or list(range(len(blocks) - 1))
    at = min(pool, key=lambda i: (scores[i], i))
    return (_pack_segment(blocks[:at + 1], scores[:at], max_chars, cfg, CUT_MAX_PACK)
            + _pack_segment(blocks[at + 1:], scores[at + 1:], max_chars, cfg, closing))


def _min_merge(chunks: List[PlannedChunk], min_chars: int, max_chars: int) -> List[PlannedChunk]:
    out: List[PlannedChunk] = []
    for c in chunks:
        prev = out[-1] if out else None
        if prev is not None and not c.context and prev.length < min_chars and \
                prev.length + _JOIN + c.length <= max_chars:
            out[-1] = PlannedChunk(prev.sents + c.sents, c.cut_rule, c.block_kind,
                                   context=list(prev.context), carried_from=prev.carried_from,
                                   merged=prev.merged + c.merged + 1)
            continue
        out.append(c)
    return out


def _with_overlap(chunks: List[PlannedChunk], overlap: int) -> List[PlannedChunk]:
    """Whole sentences of at least ``overlap`` characters carried from the previous chunk of
    the region (the greedy packer's rule, unchanged); never a carried header twice."""
    if overlap <= 0:
        return chunks
    out: List[PlannedChunk] = [chunks[0]] if chunks else []
    for prev, c in zip(chunks, chunks[1:]):
        back: List[Dict[str, Any]] = []
        back_len = 0
        ctx = set(prev.context)
        for s in reversed(prev.sents):
            if back_len >= overlap:
                break
            if int(s["index"]) in ctx:
                continue
            back.insert(0, s)
            back_len += len(str(s["text"]))
        have = {int(s["index"]) for s in c.sents}
        merged = sorted([s for s in back if int(s["index"]) not in have] + list(c.sents),
                        key=lambda s: int(s["index"]))
        out.append(PlannedChunk(merged, c.cut_rule, c.block_kind, context=list(c.context),
                                carried_from=c.carried_from, merged=c.merged))
    return out


def plan_chunks(sentences: Sequence[Dict[str, Any]], text: Optional[str], *, max_chars: int,
                min_chars: int, overlap: int, hash_bytes: int,
                list_max_rows: int = 32) -> List[PlannedChunk]:
    """The content-defined chunk plan of one layout document, in document order."""
    target = (min_chars + max_chars) / 2.0
    cfg = _Cfg(target, hash_bytes, min_chars)
    regions: List[List[Dict[str, Any]]] = []
    for s in sentences:
        if regions and _region_key(regions[-1][-1]) == _region_key(s):
            regions[-1].append(s)
        else:
            regions.append([s])
    plan: List[PlannedChunk] = []
    for r, region in enumerate(regions):
        closing_region = CUT_DOCUMENT_END if r == len(regions) - 1 else CUT_REGION
        blocks = blocks_of(lines_of(region, text), list_max_rows)
        scores = [cut_score(b, target, hash_bytes) for b in blocks[:-1]]
        chunks: List[PlannedChunk] = []
        start = 0
        for j in range(len(blocks)):
            if j + 1 < len(blocks) and scores[j] >= 1.0:
                continue
            last = j + 1 == len(blocks)
            chunks.extend(_pack_segment(blocks[start:j + 1], scores[start:j], max_chars,
                                        cfg, closing_region if last else CUT_HASH))
            start = j + 1
        plan.extend(_with_overlap(_min_merge(chunks, min_chars, max_chars), overlap))
    return plan
