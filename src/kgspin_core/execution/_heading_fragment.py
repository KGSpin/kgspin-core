"""A HEADING glued to the sentence that follows it is not that sentence's subject.

The defect, from a qualitative review (noise class ii):

    <LABEL>––On <date>, we acquired <LABEL>, a company that …

The trigger seam's unconstrained rule is "the rightmost typed candidate BEFORE
the anchor takes the subject seat". In that line the rightmost such candidate is
the HEADING, so the edge forms ``<label> acquired <registrant>`` — the
transaction backwards. Two of these shipped on one filing of the observed bed
and the same shape seated three more acquirers off a second heading. (The
illustration is deliberately generic: this repo is domain-agnostic and a real
company name here would be one consumer's instance data living in engine
source. The measured counts are in the sprint's dev report, where the bed
belongs.)

WHAT THE RULE IS, AND WHY IT IS NOT A GUESS ABOUT DASHES
----------------------------------------------------------
A plain-text rendering of a filing loses the tags that made a heading a
heading; what survives is the typography, and the typographic convention this
class of render produces is a RUN of dash characters with no space around it,
joining a short label to the paragraph it opens. That is a shape, and this
module decides it from Unicode's own answer to "is this character a dash"
(``unicodedata.category(ch) == 'Pd'``) rather than by spelling one. A filing
that heads its paragraphs with a dash character nobody here thought of is read
correctly anyway, which is the same discipline
:func:`kgspin_core.execution._anchor_bind._is_list_row` applies to bullets.

Three bounds keep it from reading an ordinary aside as a heading:

* the run must be at least :data:`MIN_DASH_RUN` characters — a single hyphen is
  a word-internal joiner (``life-changing``) and a single spaced dash is an
  aside, and neither opens a heading;
* the run must begin within :data:`MAX_FRAGMENT_CHARS` of the sentence start —
  a heading is a LABEL, and forty words before a dash is prose;
* the fragment must be dash-free itself, so the FIRST run wins and a sentence
  carrying several is not read as one enormous heading.

WHAT IT DOES, AND ONLY THAT
-----------------------------
It returns an OFFSET. The caller bars candidates lying before it from ONE seat
— the subject — and takes the next one to its left… which there is not, so the
seat falls to whatever the rest of the sentence offers (in the observed case
the self-reference ``we``, which resolves to the registrant, and the edge comes
out forwards). Nothing here refuses an edge, retypes a candidate, or touches
the object seat: a heading's own name is still a perfectly good OBJECT, and on
the observed line it is the right one.
"""

from __future__ import annotations

import unicodedata

__all__ = ["HEADING_FRAGMENT", "MAX_FRAGMENT_CHARS", "MIN_DASH_RUN",
           "fragment_end"]

#: The ledger reason code a seat barred by this rule carries.
HEADING_FRAGMENT = "heading_fragment"

#: How far into a sentence a heading's dash run may begin. A label, not a
#: clause: the observed renders put 3-45 characters before the run.
MAX_FRAGMENT_CHARS = 80

#: How many dash characters make a RUN. Two, because one is a hyphen.
MIN_DASH_RUN = 2


def _is_dash(ch: str) -> bool:
    return unicodedata.category(ch) == "Pd"


def fragment_end(text: str) -> int:
    """Where the sentence's opening heading fragment ENDS, or 0 for none.

    The returned offset is the index just past the dash run, so a caller can
    compare a candidate's sentence-relative start against it directly.
    """
    if not text:
        return 0
    limit = min(len(text), MAX_FRAGMENT_CHARS)
    index = 0
    while index < limit:
        if not _is_dash(text[index]):
            index += 1
            continue
        run = index
        while run < len(text) and _is_dash(text[run]):
            run += 1
        if run - index < MIN_DASH_RUN:
            # A lone dash is a hyphen or an aside; it also ENDS the search,
            # because a heading label does not contain one and whatever follows
            # is then prose rather than a heading.
            return 0
        if index == 0:
            # The sentence OPENS with the run: there is no label before it, so
            # there is no heading and nothing to bar.
            return 0
        return run
    return 0
