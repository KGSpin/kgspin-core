"""A MARK IS A TOKEN OF THE NAME, NEVER THE END OF ONE.

The standing rule: a trademark or service mark (``®``,
``™``, ``℠``, and ``SM`` / ``TM`` written as letters) is a TOKEN inside a
proper-noun run. It never terminates the span it sits in, and it is never a
type cue on its own.

WHAT WAS WRONG, FROM THE AAPL 10-K LEDGER (discovery_deep, core 27be2d2)
------------------------------------------------------------------------
Four shapes, one cause — birth treated the mark as the edge of a capture:

* ``Apple Watch® Series 10``: spaCy stops at the glyph, so the candidate is
  ``Apple Watch®`` and the offers edge lands on ``apple watch``.
* ``Apple Watch SE®``, ``AirPods Pro®``, ``HomePod mini®``: the detector stops
  BEFORE the modifier the mark closes (``Apple Watch``, ``HomePod``), or proposes
  nothing at all; the marked variant has no ledger record of any kind.
* ``iPhone`` / ``AppleCare``: the filing writes a bare HEADING line ("iPhone")
  and then ``iPhone® is the Company's line…``. Discovery's ``first_per_chunk``
  span inventory records the heading and nothing else, so the ® never reaches
  the candidate and the brand-symbol anchor is never evaluated on it.
* ``Apple Fitness+SM``: the ℠ glyph written as the letters ``SM``, glued to the
  name and absorbed into it (identity ``apple fitnesssm``).

WHAT A MARK IS, AND WHERE CORE LEARNS IT
------------------------------------------
Core holds no glyph. A mark is a token of an anchor entry the ARTIFACT declares
``role: delimiter`` (``brand_symbols`` today), in ``position: trailing`` (or no
position). The LETTER RENDERING of a declared mark is its Unicode compatibility
form (NFKC): ``℠`` → ``SM``, ``™`` → ``TM``; ``®`` and ``©`` have none. That is
a property of the character the artifact declared, not a word list — so ``SM``
is a mark exactly when the artifact declares ``℠``, and never otherwise.

A rendering is honoured only where it cannot be part of a word: glued (no space)
to a preceding character that is neither a letter, a digit nor a space
(``Fitness+SM``), and followed by a non-word boundary. ``ATM`` and ``WidgetTM``
are refused — the letters could be the name, and guessing would cut names.

THE RUN A MARK BELONGS TO — ORTHOGRAPHY, NO VOCABULARY
--------------------------------------------------------
From the end of a name occurrence:

1. **The mark adjoins** (``Watch®``) — consumed. Or, when it does not, **the
   variant arm**: exactly ONE following token closed by a mark (``HomePod`` +
   `` mini®``, ``Apple Watch`` + `` SE®``). The writer put the mark on that
   token, so the token is part of the name — lower-case included (``mini``). It
   requires a name-shaped head: a common noun is not extended into a product.
2. **Continuation, only after a mark.** Single-space-separated tokens that are
   name-shaped (a capital, an internal capital, an all-caps word) or are
   digits (a model designation: ``Series 10``, ``Ultra® 2``) — each may itself
   carry a mark — at most :data:`MAX_CONTINUATION_TOKENS`. Anything else ends
   the run: a lower-case word, a comma, a period, a line break, two spaces.

A run with no mark is returned unchanged: this module extends nothing a mark
did not cut. A span the detector did not end at a mark is not this bug.

A MARK NEVER OPENS A NAME
-------------------------
A mark glued to the word before it ("Dirve 500® Index") closes that word. A
detector that splits at the glyph can propose a span that STARTS on the mark
(the glyph alone, which the continuation above then carries to "® Index"): the
head of the name is lost, and the fragment is born as a name of its own.
:func:`marked_run_start` moves such a span's start back to where the run the
mark closes starts: the glued word (a word or a number), then the name-shaped
words before it, one space apart, at most :data:`MAX_CONTINUATION_TOKENS`. The
walk takes only what the mark's own evidence covers, so it stops at:

* a word the caller says never leads a name (the pack's function words);
* a possessive (a word ending in one of the pack's ``possessive_clitics``): the
  owner of "Larkspan's Dirve® Index" is a name of its own, not the index's head;
* the first word of the sentence: capitalisation there is forced by the
  sentence, so it says nothing ("Today Dirve® Index rose."); the glued word is
  taken even there, as the mark itself joins it;
* a number before the glued word: a number belongs to a name only as the word
  the mark is written on ("Dirve 2000®"), so "Item 7 Dirve 2000® Index" starts
  at "Dirve";
* any other gap: a line break, two spaces, a comma, or a word ending in a
  period (a sentence stop, or an abbreviation such as "U.S.").

Two signals widen the walk. A detector span that ends exactly where the glued
word ends (a head the detector found next to the mark) says where the name
starts: the run starts at that span's start, and the sentence-start and number
stops are waived inside it (a table row "Dirve 2000® Index 100 112" is its own
sentence); the possessive and function-word stops still apply. And a word
written straight after opening punctuation (a quote or a bracket) is taken,
and the walk stops there ('"Larkspan Dirve® Index"').

A mark preceded by a space or a line break opens nothing and moves nothing.

A declared mark written in LETTERS (``(R)``, ``(TM)``) matches in any case ("(r)",
"(Tm)"), as its glyph has no case; and a span that ends INSIDE such a mark ("Larkspan(r" of "Larkspan(r)") is read
from the mark's start, so the whole mark adjoins and is consumed rather than its letter fusing onto the name.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Tuple

import regex

__all__ = [
    "MAX_CONTINUATION_TOKENS",
    "MarkSet",
    "compile_marks",
    "declared_marks",
    "mark_at",
    "marked_run_end",
    "marked_run_start",
    "strip_trailing_rendering",
]

#: How many tokens a mark may carry the run past itself. ``Series 10`` is two;
#: four is span completion's own default (``DEFAULT_MAX_EXTENSION_TOKENS``) —
#: the same bound on the same kind of claim, rather than a second constant.
MAX_CONTINUATION_TOKENS = 4

#: The role an anchor entry declares when its tokens MARK a name — the same
#: spelling as ``anchor_match.DELIMITER_ROLE``, kept local so this module does
#: not import the matcher.
_DELIMITER_ROLE = "delimiter"


@dataclass(frozen=True)
class MarkSet:
    """The artifact's declared marks, read once per run.

    ``glyphs`` are the tokens as the artifact writes them, longest first.
    ``renderings`` maps a letter rendering (``SM``) to the declared token it
    renders (``℠``).
    """

    glyphs: Tuple[str, ...] = ()
    renderings: Tuple[Tuple[str, str], ...] = ()

    def __bool__(self) -> bool:
        return bool(self.glyphs)


def declared_marks(type_vocabulary: Mapping[str, Any]) -> MarkSet:
    """Every trailing ``role: delimiter`` token the artifact declares.

    ``type_vocabulary`` is ``{T: bundle.ontology[T] lists}`` (the per-type ``anchors``
    lists). An artifact that declares no delimiter gets an EMPTY set, and every
    caller is then byte-identical to the engine before marks were tokens.
    """
    glyphs: set = set()
    for spec in (type_vocabulary or {}).values():
        if not isinstance(spec, Mapping):
            continue
        for entry in spec.get("anchors") or ():
            if not isinstance(entry, Mapping):
                continue
            if str(entry.get("role", "")).lower() != _DELIMITER_ROLE:
                continue
            if str(entry.get("position", "trailing")).lower() not in ("trailing", ""):
                continue
            tokens = entry.get("tokens") or ()
            tokens = [tokens] if isinstance(tokens, str) else list(tokens)
            for tok in tokens:
                if isinstance(tok, str) and tok.strip():
                    glyphs.add(tok.strip())
    renderings = []
    for glyph in sorted(glyphs):
        compat = unicodedata.normalize("NFKC", glyph)
        # Only a LETTER rendering that differs from the glyph: ``®`` and ``©``
        # have no compatibility form and keep none.
        if compat != glyph and compat.isalpha() and compat not in glyphs:
            renderings.append((compat, glyph))
    return MarkSet(glyphs=tuple(sorted(glyphs, key=lambda g: (-len(g), g))),
                   renderings=tuple(sorted(renderings)))


def compile_marks(symbols: Any) -> Optional["re.Pattern[str]"]:
    """One case-blind pattern over the declared marks that carry a LETTER (``(R)``, ``(TM)``, ``(SM)``),
    longest first; ``None`` when none is declared.

    A mark with no letter or digit (``®``, ``™``, ``℠``, ``©``) is left out on purpose: the identity rule already
    drops every non-word character, so stripping it there would change nothing but where it goes. A mark WITH a
    letter is the one the punctuation rule cannot remove: its parentheses go and its letters stay ("Intel(r)" ->
    ``intelr``). The tokens are the pack's, read as written; core declares none."""
    if isinstance(symbols, str):
        symbols = [symbols]
    toks = sorted({str(t).strip() for t in (symbols or ()) if isinstance(t, str) and str(t).strip()},
                  key=lambda t: (-len(t), t))
    toks = [t for t in toks if any(c.isalnum() for c in t)]
    return re.compile("|".join(re.escape(t) for t in toks), re.IGNORECASE) if toks else None


def _is_word(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _glyph_at(text: str, pos: int, glyph: str) -> bool:
    """Is the declared mark ``glyph`` written at ``text[pos]``?

    A declared mark spelled with LETTERS (``(R)``, ``(TM)``) is the same mark in any case — "(r)",
    "(Tm)" — exactly as the glyph it stands for has no case. A mark with no letter matches as written."""
    if text.startswith(glyph, pos):
        return True
    return any(c.isalpha() for c in glyph) and text[pos:pos + len(glyph)].casefold() == glyph.casefold()


def _cut_inside_mark(text: str, start: int, end: int, marks: MarkSet) -> int:
    """``end`` moved back to the START of a declared mark that the span cuts in two, else ``end``.

    A detector that splits at a parenthesis keeps half a lettered mark ("Larkspan(r" of "Larkspan(r)"): the
    letter then fuses onto the name. The mark is whole in the text, so the span ends where the mark begins and the
    adjoining arm takes the whole mark."""
    for glyph in marks.glyphs:
        for at in range(max(start + 1, end - len(glyph) + 1), end):
            if at + len(glyph) > end and _glyph_at(text, at, glyph):
                return at
    return end


def mark_at(text: str, pos: int, marks: MarkSet) -> Optional[Tuple[int, str]]:
    """The declared mark starting at ``text[pos]``: ``(length, declared token)``.

    A glyph matches as written. A letter rendering matches only glued to a
    preceding non-letter, non-digit, non-space character and followed by a
    non-word boundary (see the module docstring for why ``ATM`` is refused).
    """
    if not marks or pos < 0 or pos >= len(text):
        return None
    for glyph in marks.glyphs:
        if _glyph_at(text, pos, glyph):
            return len(glyph), glyph
    for rendering, declared in marks.renderings:
        if not text.startswith(rendering, pos):
            continue
        before = text[pos - 1] if pos > 0 else ""
        after_at = pos + len(rendering)
        after = text[after_at] if after_at < len(text) else ""
        if before and not _is_word(before) and not before.isspace() \
                and not (after and _is_word(after)):
            return len(rendering), declared
    return None


def _ends_with_mark(text: str, start: int, end: int, marks: MarkSet) -> bool:
    for glyph in marks.glyphs:
        if end - len(glyph) >= start and _glyph_at(text, end - len(glyph), glyph):
            return True
    for rendering, _declared in marks.renderings:
        at = end - len(rendering)
        if at > start and mark_at(text, at, marks) is not None \
                and text.startswith(rendering, at):
            return True
    return False


def _token_core(text: str, pos: int, marks: MarkSet) -> int:
    """End of the name-core token starting at ``pos`` (letters, digits, and the
    in-name characters ``& ' + - .`` that are not a trailing period). A declared
    mark ends the core, so ``Fitness+SM`` reads as the core ``Fitness+``."""
    at = pos
    while at < len(text) and (_is_word(text[at]) or text[at] in "&'’+-."):
        if at > pos and mark_at(text, at, marks) is not None:
            break
        at += 1
    # A trailing period is a sentence stop, never part of the token.
    while at > pos and text[at - 1] == ".":
        at -= 1
    return at


def _name_shaped(token: str) -> bool:
    from kgspin_core.execution._cue_claim import is_proper_noun_shaped

    return is_proper_noun_shaped(token)


def marked_run_end(text: str, start: int, end: int, marks: MarkSet, *,
                   variant_arm: bool = True) -> int:
    """The end of the proper-noun run a mark carries ``text[start:end]`` into.

    Returns ``end`` unchanged when no mark is involved. ``variant_arm=False``
    refuses the one-token-before-a-mark arm (used where the head is not a name).
    """
    if not marks or end <= start or end > len(text):
        return end
    cut = _cut_inside_mark(text, start, end, marks)
    if cut != end:
        # the span ends inside a mark: read it from the mark's start; the mark adjoins and is consumed below
        grown = marked_run_end(text, start, cut, marks, variant_arm=variant_arm)
        return grown if grown > end else end
    pos = end
    saw_mark = _ends_with_mark(text, start, end, marks)
    if not saw_mark:
        hit = mark_at(text, pos, marks)
        if hit is not None:
            pos += hit[0]
            saw_mark = True
    if not saw_mark and variant_arm and pos < len(text) and text[pos] == " " \
            and _name_shaped(text[start:end]):
        core_end = _token_core(text, pos + 1, marks)
        hit = mark_at(text, core_end, marks) if core_end > pos + 1 else None
        core = text[pos + 1:core_end]
        if hit is not None and any(c.isalpha() for c in core):
            pos = core_end + hit[0]
            saw_mark = True
    if not saw_mark:
        return end
    for _ in range(MAX_CONTINUATION_TOKENS):
        if pos >= len(text) or text[pos] != " " or pos + 1 >= len(text) \
                or text[pos + 1].isspace():
            break
        core_end = _token_core(text, pos + 1, marks)
        core = text[pos + 1:core_end]
        if not core or not (core.isdigit() or _name_shaped(core)):
            break
        nxt = core_end
        hit = mark_at(text, nxt, marks)
        if hit is not None:
            nxt += hit[0]
        # The token must END here: a word character straight after the core
        # (``10x``) is not the token this test read.
        if nxt < len(text) and _is_word(text[nxt]):
            break
        pos = nxt
    return pos


def _token_begin(text: str, end: int) -> int:
    """Start of the name-core token ending at ``end`` (letters, digits, and the in-name characters ``& ' + - .``)."""
    at = end
    while at > 0 and (_is_word(text[at - 1]) or text[at - 1] in "&'’+-."):
        at -= 1
    return at


def marked_run_start(text: str, start: int, end: int, marks: MarkSet, *,
                     never_leads: Callable[[str], bool], sentence_start: int,
                     heads: Iterable[Tuple[int, int]]) -> int:
    """The start of the proper-noun run a mark that OPENS ``text[start:end]`` closes.

    Returns ``start`` unchanged unless the span begins with a declared mark written straight after a letter or digit
    (no space): the mark belongs to that word, so the span starts where that word starts, and then on over the
    name-shaped words before it, each one space from the next, at most :data:`MAX_CONTINUATION_TOKENS`. The walk
    ends (module docstring, "A MARK NEVER OPENS A NAME") at a word ``never_leads`` accepts, at a possessive, at the
    sentence's first word (``sentence_start``: the offset in ``text`` where the sentence holding the mark starts),
    at a number, and at any other gap, a word ending in a period included. ``heads`` are the detectors' spans over
    ``text``: one ending where the glued word ends moves the start to its own start, with the sentence-start and
    number stops waived inside it. A word after opening punctuation is taken, and the walk stops there.
    """
    if not marks or start <= 0 or end <= start or start >= len(text):
        return start
    if mark_at(text, start, marks) is None or not _is_word(text[start - 1]):
        return start
    pos = _token_begin(text, start)
    if pos >= start or not any(_is_word(c) for c in text[pos:start]):
        return start
    head = min((int(a) for a, b in heads if int(b) == start and int(a) < pos), default=None)
    for _ in range(MAX_CONTINUATION_TOKENS):
        # the word before must end one space before ``pos`` on a letter or digit (a period ends the walk)
        if pos < 2 or text[pos - 1] != " " or not _is_word(text[pos - 2]):
            break
        begin = _token_begin(text, pos - 1)
        core = text[begin:pos - 1]
        inside = head is not None and begin >= head
        if head is not None and not inside:
            break                                   # the detector's head ends the run
        if not core or never_leads(core) or _possessive(core):
            break
        if not inside and (pos <= sentence_start or not _name_shaped(core)):
            break
        if begin > 0 and _OPENING.match(text[begin - 1]):
            if inside or _name_shaped(core):
                pos = begin                         # the word after an opening quote or bracket, then stop
            break
        if begin > 0 and not text[begin - 1].isspace():
            break
        if not inside and begin <= sentence_start:
            break
        pos = begin
    return pos


#: Opening punctuation: any opening bracket or initial quote (the Unicode classes Ps and Pi), and the two ASCII quotes,
#: which Unicode does not class by side.
_OPENING = regex.compile(r"[\p{Ps}\p{Pi}\"']")


def _possessive(token: str) -> bool:
    """Does ``token`` end in a possessive clitic (the pack's ``possessive_clitics``)?"""
    from kgspin_core.surface.parser_facts import active

    return active(reader="execution._mark_runs").clitic_tail.search(token) is not None


def strip_trailing_rendering(text: str, start: int, end: int,
                             marks: MarkSet) -> int:
    """``end`` moved back over a LETTER rendering that closes the span.

    A glyph stays in a surface (normalisation drops it from the identity); a
    rendering would not be dropped (``apple fitnesssm``), so the surface stops
    before it and the anchor step reads the mark beside the span instead.
    """
    for rendering, _declared in (marks.renderings if marks else ()):
        at = end - len(rendering)
        if at > start and text.startswith(rendering, at) \
                and mark_at(text, at, marks) is not None:
            return at
    return end

