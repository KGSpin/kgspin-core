"""Whole-word search with the word edge tested only where the searched text has one.

A surface such as "Intel" must not be found inside "Intelligent", so a match is refused when a letter or digit
stands right before or after it. The edge is tested only on a side where the surface itself begins or ends with a
letter or digit: "Disney+" ends with "+", so "Disney+Hulu" holds it, and "(Acme)" begins with "(", so "x(Acme)"
holds it.

Two kinds of neighbour never refuse a match:

* a letter of a script written without spaces between words (Thai, Lao, Myanmar, Khmer, Japanese kana, CJK
  ideographs). No character boundary there says where a word ends, so "トヨタ" stands in "トヨタ自動車は"
  exactly as a plain substring search finds it, and a surface that is itself in such a script gets no edge test;
* the underscore. It joins words in identifiers and file names rather than spelling one, so "Lorem" stands in
  "Lorem_Ipsum".

A plural or any other longer form is a longer word: "Director" does not stand in "Directors", for the same reason
it does not stand in "Directorship".

A cue declared with ``stem`` is the one exception, and it has one rule here (:func:`stem_pattern`, :func:`search_stem`),
shared by the engine's cue matcher, the evidence validator and the deterministic provenance: the cue matches a word it
BEGINS, either as written ("product" in "products") or, when it ends in a vowel, without that vowel ("include" in
"including"). The match is the whole word the cue begins, so every reporter reports the same span.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

# Thai, Lao, Myanmar, Khmer, kana, CJK ideographs (with extensions), compatibility ideographs, halfwidth kana
_UNSPACED = (
    "฀-໿က-႟ក-៿぀-ヿㇰ-ㇿ㐀-䶿一-鿿"
    "豈-﫿ｦ-ﾟ\U00020000-\U0003134f"
)
# a letter or digit of a script written with spaces between words
WORD_EDGE_CHAR = "[^\\W_" + _UNSPACED + "]"
_WORD_EDGE_CHAR_RE = re.compile(WORD_EDGE_CHAR)


def lower_in_place(text: str) -> str:
    """``text`` in lower case, every character at its own offset. One letter's lower case is two characters
    ("\u0130", the capital dotted I); it reads as "i" here. A text searched for offsets and the names looked for in
    it are both lowered with this."""
    return text.replace("\u0130", "i").lower()


def is_word_edge_char(ch: str) -> bool:
    """Is ``ch`` one character that a whole-word match may not touch?"""
    return len(ch) == 1 and _WORD_EDGE_CHAR_RE.match(ch) is not None


def whole_word_pattern(body: str, first: str, last: str) -> str:
    """The regex ``body`` with a word edge on the left when ``first`` (the searched text's first character) is a
    word character, and on the right when ``last`` (its last character) is one."""
    left = f"(?<!{WORD_EDGE_CHAR})" if is_word_edge_char(first) else ""
    right = f"(?!{WORD_EDGE_CHAR})" if is_word_edge_char(last) else ""
    return left + body + right


def search_whole(hay: str, needle: str) -> Optional["re.Match[str]"]:
    """The first whole-word occurrence of ``needle`` in ``hay``; ``None`` when there is none or ``needle`` is
    empty (an empty string names no word)."""
    if not needle:
        return None
    return re.search(whole_word_pattern(re.escape(needle), needle[0], needle[-1]), hay)


#: Vowels, for the elision arm of the stem rule. Five letters of an alphabet: orthography, not vocabulary.
_VOWELS = frozenset("aeiou")


def stem_heads(cue: str) -> Tuple[str, ...]:
    """The forms a stemmed ``cue`` may begin a word with: the cue as written, and, when it is longer than two
    characters and ends in a vowel, the cue without that vowel ("include" -> "includ", for "including")."""
    heads = [cue]
    if len(cue) > 2 and cue[-1].lower() in _VOWELS:
        heads.append(cue[:-1])
    return tuple(heads)


def stem_pattern(cue: str, *, gap: Optional[str] = None) -> str:
    """The regex of a stemmed ``cue``: one of its :func:`stem_heads` at a word's start, then the rest of that word.
    ``gap``, when given, is the regex a space inside a multi-word cue matches (default: the cue as written)."""
    def body(head: str) -> str:
        if gap is None:
            return re.escape(head)
        return gap.join(re.escape(p) for p in head.split())
    heads = "|".join(body(h) for h in stem_heads(cue))
    left = f"(?<!{WORD_EDGE_CHAR})" if is_word_edge_char(cue[:1]) else ""
    return f"{left}(?:{heads}){WORD_EDGE_CHAR}*"


def search_stem(hay: str, cue: str) -> Optional["re.Match[str]"]:
    """The first word of ``hay`` that the stemmed ``cue`` begins (:func:`stem_pattern`), as the whole word; ``None``
    when there is none or ``cue`` is empty."""
    if not cue:
        return None
    return re.search(stem_pattern(cue), hay)
