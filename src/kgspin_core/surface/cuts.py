"""Which v1 sentence cuts the v2 seam removes.

B1's SurfaceIndex suppresses a boundary after every pack abbreviation; the flow does not take that wholesale. At the B-S1
seam, under ``surface: v2``, a v1 cut directly after a legal form (the compiled ``corporate_legal_forms``
block, read through ``surface/legal_forms.py``) is removed **only when the next token is itself a legal form that closes
the name** — the stacked designation (``Co. Ltd.``, ``Pte. Ltd.``). Every other cut after a form stays a true sentence end
(``…of the Company. Pursuant…``). Each form is matched under its entry's case rule, with the line as the all-caps context.

Pure functions over text and cut offsets; nothing lexical lives here (the forms come from the pack).
"""
from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Optional, Tuple

from kgspin_core.surface.legal_forms import LegalForms, legal_forms_of

#: what may follow the second suffix for it to close the name
_NAME_CLOSERS = ".,;:)]"


def suffix_forms(pack: Optional[Mapping[str, Any]]) -> LegalForms:
    """The pack's legal forms (the one ``corporate_legal_forms`` matcher)."""
    return legal_forms_of(pack)


def _word_before(text: str, end: int) -> Tuple[int, str]:
    """The token ending at ``end`` (exclusive, ``text[end - 1]`` is its period): ``(start, word without period)``."""
    i = end - 1                     # the period
    j = i
    while j > 0 and not text[j - 1].isspace():
        j -= 1
    return j, text[j:i]


def _word_at(text: str, start: int) -> Tuple[str, int]:
    """The word starting at ``start``: ``(word, end)``, the word being letters, digits and inner dots."""
    k = start
    while k < len(text) and (text[k].isalnum() or (text[k] == "." and k + 1 < len(text) and text[k + 1].isalnum())):
        k += 1
    return text[start:k], k


def after_suffix(text: str, cut: int, forms: LegalForms) -> bool:
    """Is the v1 cut at ``cut`` (the next sentence's first character) directly after ``<suffix>.``?"""
    e = cut
    while e > 0 and text[e - 1].isspace():
        e -= 1
    if e == 0 or text[e - 1] != ".":
        return False
    s0, word = _word_before(text, e)
    return forms.is_form(word)


def removed_cut(text: str, cut: int, forms: LegalForms) -> bool:
    """The rule: remove the cut iff it follows a pack suffix AND the next token is a pack suffix closing the name."""
    if not after_suffix(text, cut, forms):
        return False
    word, end = _word_at(text, cut)
    if not word or not forms.is_form(word):
        return False
    return end >= len(text) or text[end] in _NAME_CLOSERS or text[end:].strip() == ""


def cuts_to_remove(text: str, cuts: Iterable[int], pack: Optional[Mapping[str, Any]]) -> List[int]:
    """The subset of ``cuts`` (sentence starts the v1 splitter made) that the v2 seam removes."""
    forms = suffix_forms(pack)
    return [c for c in cuts if removed_cut(text, c, forms)]


def cut_census(text: str, cuts: Iterable[int], pack: Optional[Mapping[str, Any]]) -> Mapping[str, int]:
    """``{"cuts", "after_suffix", "removed"}`` for one document — the B-S1 gate's before/after counts."""
    forms = suffix_forms(pack)
    cuts = list(cuts)
    after = [c for c in cuts if after_suffix(text, c, forms)]
    return {"cuts": len(cuts), "after_suffix": len(after),
            "removed": sum(1 for c in after if removed_cut(text, c, forms))}


def merge_removed_cuts(text: str, sentences: List[Mapping[str, Any]], pack: Optional[Mapping[str, Any]]
                       ) -> Tuple[List[dict], List[int]]:
    """The B-S1 seam over ``preprocess_layout``'s sentences (v2 only): each sentence whose START is a removed cut is
    joined to the one before it — its text re-cut from ``text`` by offsets, so the layout stays exact — and the indexes
    are renumbered. A synthetic sentence (an engine-written clause) is never joined. Returns ``(sentences, removed)``,
    ``removed`` being the document offsets of the cuts taken out."""
    forms = suffix_forms(pack)
    out: List[dict] = []
    removed: List[int] = []
    for sent in sentences:
        start = int(sent["start"])
        if (out and not sent.get("synthetic") and not out[-1].get("synthetic")
                and removed_cut(text, start, forms)):
            prev = out[-1]
            prev["end"] = int(sent["end"])
            prev["text"] = text[int(prev["start"]):prev["end"]]
            removed.append(start)
            continue
        out.append(dict(sent))
    for i, sent in enumerate(out):
        sent["index"] = i
    return out, removed
