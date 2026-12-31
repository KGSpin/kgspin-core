"""Name cores — the DECOMPOSITION rule.

The variants of one cluster are not competing names, they DECOMPOSE. "Dr. X,
CEO" = name core "X" + honorific "Dr." + role "CEO".

The decorations come ONLY from DECLARED sources (the core is domain-agnostic):

* ``honorifics`` — the linguistic pack's honorifics block (leading);
* ``roles`` — the pack's role vocabulary (the ``office_titles`` block the
  artifact's role-cue anchors reference), trailing, optionally after a comma;
* ``suffixes`` — the artifact's declared ``surface: strip`` trailing tokens
  (the ``corporate_legal_forms`` list). RECORDED as evidence, NEVER stripped:
  ``surface: strip`` is emit-scoped and not an identity rule;
* lower-case-generic EDGE tokens ("the", "platform", "processor") — decided by
  capitalisation SHAPE, not a list: an edge token that is not name-shaped is a
  decoration of the name, not part of it. Interior lower-case tokens stay
  ("Bank of America").

Never strips a name to nothing: if every token is a decoration, the variant is
its own core. Pure, stdlib only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

_TOKEN = re.compile(r"\S+")
_EDGE_PUNCT = ".,;:()[]\"'’”“"


def _norm_token(tok: str) -> str:
    return tok.strip(_EDGE_PUNCT).casefold()


def name_shaped(tok: str) -> bool:
    """Capitalisation SHAPE of one token (the same rule as `_mention_index`)."""
    core = tok.strip(_EDGE_PUNCT)
    if not core:
        return False
    if core[0].isupper() or core[0].isdigit():
        return True
    return any(ch.isupper() or ch.isdigit() for ch in core[1:])


@dataclass(frozen=True)
class Decorations:
    """The declared decoration tokens, normalised (casefold, edge punct off)."""

    honorifics: frozenset = frozenset()
    roles: frozenset = frozenset()
    suffixes: frozenset = frozenset()

    @classmethod
    def of(cls, honorifics: Iterable[str] = (), roles: Iterable[str] = (),
           suffixes: Iterable[str] = ()) -> "Decorations":
        def n(xs):
            return frozenset(t for t in (_norm_token(str(x)) for x in xs) if t)
        return cls(n(honorifics), n(roles), n(suffixes))


@dataclass(frozen=True)
class NameCore:
    """One variant decomposed. ``start``/``end`` are offsets INSIDE the variant."""

    text: str
    start: int
    end: int
    honorific: Optional[str] = None
    role: Optional[str] = None
    suffix: Optional[str] = None
    generic: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def decorated(self) -> bool:
        return bool(self.honorific or self.role or self.generic)


def decompose(variant: str, decl: Decorations) -> NameCore:
    """The variant's name core and the declared decorations around it."""
    toks = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(variant)]
    if not toks:
        return NameCore(variant, 0, len(variant))
    i, j = 0, len(toks)
    honorific = role = None
    generic: List[str] = []
    while j - i > 1:
        tok = toks[i][0]
        if honorific is None and _norm_token(tok) in decl.honorifics:
            honorific = tok
            i += 1
            continue
        # An adjacent office title is written on either side of the name ("Chairman X" as well
        # as "X, Chairman"); the leading one is the same declared decoration as the trailing one
        if role is None and _norm_token(tok) in decl.roles:
            role = tok
            i += 1
            continue
        if not name_shaped(tok):
            generic.append(tok)
            i += 1
            continue
        break
    while j - i > 1:
        tok = toks[j - 1][0]
        if role is None and _norm_token(tok) in decl.roles:
            role = tok
            j -= 1
            continue
        if not name_shaped(tok):
            generic.append(tok)
            j -= 1
            continue
        break
    a, b = toks[i][1], toks[j - 1][2]
    # edge punctuation the decorations left behind ("X," before ", CEO")
    while b > a and variant[b - 1] in ",;:":
        b -= 1
    text = variant[a:b]
    if not text.strip():
        return NameCore(variant, 0, len(variant))
    last = text.split()[-1]
    suffix = last if _norm_token(last) in decl.suffixes and len(text.split()) > 1 else None
    return NameCore(text, a, b, honorific, role, suffix, tuple(generic))


def title_length(surface: str, titles: frozenset) -> int:
    """How far into ``surface`` its name starts, behind the declared ``titles`` it opens on ("Dr.", "Vice President");
    0 where it opens on none, or holds nothing else. ``titles`` are normalised, and one may be several words."""
    toks = [(_norm_token(m.group(0)), m.start()) for m in _TOKEN.finditer(surface)]
    longest, i = max((len(t.split()) for t in titles), default=0), 0
    while i < len(toks):
        n = next((n for n in range(min(longest, len(toks) - i), 0, -1)
                  if " ".join(t for t, _at in toks[i:i + n]) in titles), 0)
        if not n:
            return toks[i][1]
        i += n
    return 0


def leading_spans(core: str) -> List[Tuple[str, str, int]]:
    """Every (leading part, remainder, remainder offset) split of a core at a
    token boundary, longest leading part first. A remainder must open and close
    name-shaped and carry a letter ("Microsoft 365" never splits to "365")."""
    toks = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(core)]
    out = []
    for k in range(len(toks) - 1, 0, -1):
        lead = core[toks[0][1]:toks[k - 1][2]]
        rest = core[toks[k][1]:]
        rest_toks = rest.split()
        if not (name_shaped(rest_toks[0]) and name_shaped(rest_toks[-1])):
            continue
        if not any(ch.isalpha() for ch in rest):
            continue
        if not name_shaped(toks[0][0]):
            continue
        out.append((lead, rest, toks[k][1]))
    return out
