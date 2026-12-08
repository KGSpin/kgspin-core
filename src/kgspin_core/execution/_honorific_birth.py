"""A bare honorific is never born as an entity of its own.

A detector span that is
ONE of the linguistic pack's honorifics and nothing else (``Mr.``, ``Ms``,
``Dr.``) names nobody: the honorific is the PREFIX of the name written after
it. Measured on a 10-K filing: GLiNER returned ``Dr.`` as a
CORPORATE_LEADER at a chunk edge, the name it heads cut off by the boundary.

THE RULE — pack inventory + a contextual (adjacency) rule; core names no title:

* the span, after the leading function words the birth gate already sets aside,
  is exactly ONE token, and that token is a declared honorific (the pack's
  ``honorifics`` block, compared casefolded with edge punctuation off — the
  name-core decomposition's normalisation, ``_name_core._norm_token``);
* it is WRITTEN as a title, not as an acronym: an all-capitals run of two or
  more letters (``MS``, ``DR``) is an initialism, whatever the inventory says;
* the document writes a NAME-SHAPED token right after it (spaces, and at most
  one line break, between). That token opens the span the honorific prefixes.

A bare honorific followed by nothing name-shaped is NOT judged here: with no
name for it to prefix, the adjacency rule has nothing to say (the plan's
"no change when the honorific is followed by nothing").

Pure, stdlib only.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable, Optional

from kgspin_core.execution._name_core import _norm_token, name_shaped

__all__ = ["HONORIFIC_PREFIX", "declared_honorifics", "honorific_prefix_of"]

#: The ``birth_refused`` class (reason code) of a refused bare honorific.
HONORIFIC_PREFIX = "honorific_prefix"

#: What may stand between the honorific and the name it prefixes: horizontal
#: space, and at most one line break (a wrapped line, a chunk edge) — never a
#: blank line, which closes the paragraph.
_GAP = re.compile(r"[ \t ]*(?:\r?\n[ \t ]*)?")
_TOKEN = re.compile(r"\S+")


def declared_honorifics(honorifics: Iterable[str]) -> frozenset:
    """The pack's honorifics, normalised as the name core normalises them."""
    return frozenset(t for t in (_norm_token(str(h)) for h in honorifics or ()) if t)


def _title_written(token: str) -> bool:
    letters = [c for c in token if c.isalpha()]
    return not (len(letters) > 1 and all(c.isupper() for c in letters))


def honorific_prefix_of(surface: str, following: str, *, honorifics: frozenset,
                        is_lead_word: Callable[[str], bool] = lambda _t: False,
                        ) -> Optional[str]:
    """The name-shaped token a bare-honorific ``surface`` prefixes, else None.

    ``following``: the document text right after the span. ``honorifics``:
    :func:`declared_honorifics` of the pack's block. ``is_lead_word``: the
    birth gate's leading function words / determiners (set aside first, as
    ``_detector_birth_refusal`` sets them aside)."""
    if not honorifics:
        return None
    toks = surface.split()
    while toks and is_lead_word(toks[0]):
        toks = toks[1:]
    if len(toks) != 1:
        return None
    tok = toks[0]
    if _norm_token(tok) not in honorifics or not _title_written(tok):
        return None
    gap = _GAP.match(following or "")
    rest = (following or "")[gap.end():] if gap else (following or "")
    nxt = _TOKEN.match(rest)
    if nxt is None or not name_shaped(nxt.group(0)):
        return None
    return nxt.group(0).strip(".,;:()[]\"'’”“")
