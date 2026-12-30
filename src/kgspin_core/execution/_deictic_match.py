"""Matching a birth SURFACE against a declared self-reference.

THE ANCHOR RULE, and it is the ONE rule
------------------------------------------------------
    "why even have 'the company' at all and not just anchor on 'company' with
     further qualifications after that anchor match?"

A declared self-reference token is a HEAD NOUN ANCHOR: matched at a word
boundary anywhere in the candidate surface, and what is left over is QUALIFIED
against the artifact's own ``function_words``.

An earlier design in this module matched a surface against a declared deictic
by ELIDING a leading determiner, and depended on a ``determiners`` pack block
that is staged and blocked. It was measured (demo-output rows 3-4) and then
REMOVED: two matchers that could disagree about
the same question is the thing this repo refuses everywhere else, and the
determiners block — if it is ever ratified — belongs to the cleaning
sieves, not to self-reference. What that design bought, the anchor rule buys
without a determiner list at all.

THE SHAPE OF THE DEFECT
-------------------------
A filing writes its self-reference as "the Company". The birth pass captures a
PROPER-NOUN RUN and an article is not part of one, so the candidate on the wire
is ``Company``. An artifact that declares only ``the company`` never meets it —
measured: the bare surface carries 436 mentions on one 10-K, takes a
whole-surface veto, and every sentence it was the registrant's only span in
loses its referent. Declaring the HEAD NOUN and qualifying the residue makes
both surfaces reach the same anchor.

THE QUALIFICATION IS THE WHOLE SAFETY ARGUMENT. A self-reference makes a match
a MENTION OF THE REGISTRANT, so a false positive relabels another company as
the filer in every document:

    "Company"                      residue []                      -> RESOLVES
    "the Company"                  residue [the]                   -> RESOLVES
    "the Company's"                residue [the] + clitic          -> RESOLVES
    "Aperture Company"             residue [aperture]              -> REFUSED
    "The Company's Board of …"     residue [board, of, directors]  -> REFUSED
    "Globex"                       no anchor at all                -> no match

and every refusal is LEDGERED with the residue that caused it, so a reader can
see which word stopped a resolution rather than inferring it.

NO VOCABULARY IN CORE, AND THE GAPS ARE REPORTED RATHER THAN PATCHED. The
function words are the artifact's. A determiner the filing actually uses that
the artifact's block does not carry (``our`` is one, on the current financial
line) shows up as an unqualified residue token, is counted, and is REPORTED —
core does not add the word. That is deliberate, and it is also the
only way the gap stays visible enough to be fixed where it belongs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, FrozenSet, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "ANCHOR_QUALIFIED",
    "DEFINITE_DETERMINERS_BLOCK",
    "DETERMINER_BLOCK_ABSENT",
    "INDEFINITE_DETERMINERS_BLOCK",
    "POSSESSIVE_CLITICS",
    "RESIDUE_CONTENT_WORD",
    "RESIDUE_INDEFINITE",
    "RESIDUE_NOT_FUNCTION_WORD",
    "AnchorHit",
    "SelfReferenceAnchorMatcher",
    "anchor_matcher_from_bundle",
]

# ===========================================================================
# THE ANCHOR RULE — a self-reference token is a HEAD NOUN ANCHOR
# ===========================================================================
#
#   "why even have 'the company' at all and not just anchor on 'company' with
#    further qualifications after that anchor match?"
#
# THE SHAPE OF THE DEFECT IT REPLACES. The elision design asked "is this
# surface a declared token with its article taken off", which needs to know
# what an article IS — a determiner list core may not hold and a pack block
# that is staged and blocked. The anchor design asks the question the other way
# round: does the DECLARED TOKEN occur in this surface, and is everything else
# in the surface a word that carries no reference of its own? That needs only
# `function_words`, which every artifact in the fleet already inlines.
#
# THE QUALIFICATION IS THE WHOLE SAFETY ARGUMENT, and it is strictly stronger
# than eliding a determiner. A self-reference makes a match a MENTION OF THE
# REGISTRANT, so a false positive relabels another company as the filer in
# every document. Under this rule:
#
#   "Company"                      residue []                      -> RESOLVES
#   "the Company"                  residue [the]                   -> RESOLVES
#   "the Company's"                residue [the] + clitic          -> RESOLVES
#   "Apple Company"                residue [apple]                 -> REFUSED
#   "The Company's Board of …"     residue [board, of, directors]  -> REFUSED
#   "Globex"                       no anchor at all                -> no match
#
# and the refusals are LEDGERED with the residue that caused them, so a reader
# can see which word stopped a resolution rather than inferring it.
#
# NO VOCABULARY IN CORE, AND THE GAPS ARE REPORTED RATHER THAN PATCHED. The
# function words are the artifact's. A determiner the filing actually uses that
# the artifact's block does not carry (`our` is one, on the current financial
# line) shows up as an unqualified residue token, is counted, and is REPORTED —
# core does not add the word. That is deliberate, and it is also the
# only way the gap stays visible enough to be fixed where it belongs.

# ===========================================================================
# AMENDMENT-2 — THE RESIDUE CLASS IS THE DETERMINERS
# ===========================================================================
#
# `function_words` was the residue class because it was the only block every
# artifact already inlined, and the note above says so plainly ("that needs
# only `function_words`, which every artifact in the fleet already inlines").
# It was the block that was AVAILABLE, not the block that is RIGHT: it carries
# prepositions and conjunctions as well as determiners, so "Company of" and
# "Company and" qualified on the same footing as "the Company".
#
# The pack now carries the right one. `definite_determiners` (13 tokens) is the
# WHOLE residue class — no subset, because a subset is a judgement about which
# determiners are "self-referential enough" and that judgement has no home in
# an engine. Singular/plural agreement with the head noun is a NUMBER check,
# not a list, and is not attempted here.
#
# AND THE REFUSAL SPLITS, which is what makes `indefinite_determiners` worth
# compiling at all. "A company" and "Aperture Company" are both refused today
# with one undifferentiated reason, and they are not the same refusal: the
# first is a generic reference to some company, the second is a DIFFERENT
# company named outright. A reader chasing false negatives wants the first
# class; a reader chasing false positives wants the second. One reason code
# could not serve either.
#
# ABSENT BLOCKS ⇒ EXACT MATCH, ledgered. An artifact whose pack carries NO
# residue vocabulary at all admits NO residue — the anchor must be the whole
# surface — which is what an absent vocabulary block has always meant here
# (`vocabulary.get(block, [])` returns `[]` and nothing qualifies). It is ledgered rather
# than silent because "the block was not there" and "the residue was not a
# determiner" are different runs and only one of them is a content gap.

#: The residue class, and the class that splits its refusal.
DEFINITE_DETERMINERS_BLOCK = "definite_determiners"
INDEFINITE_DETERMINERS_BLOCK = "indefinite_determiners"

#: Ledger reason codes for the anchor design.
ANCHOR_QUALIFIED = "anchor_qualified"
RESIDUE_NOT_FUNCTION_WORD = "residue_not_function_word"

#: AMENDMENT-2's split. `indefinite` when the first non-admitted residue token
#: is a declared INDEFINITE determiner ("A company"); `content_word` otherwise
#: ("Aperture Company", "the Company's Board of Directors").
RESIDUE_INDEFINITE = "indefinite"
RESIDUE_CONTENT_WORD = "content_word"

#: The artifact's pack writes no definite determiner, so the anchor must be the
#: whole surface. Emitted once per run by the caller, never per surface.
DETERMINER_BLOCK_ABSENT = "determiner_block_absent"

#: Possessive clitics, admitted in the residue beside the function words. They
#: are INFLECTION rather than vocabulary — a bound morpheme marking the
#: possessive case, which every English grammar prints and no domain owns.
POSSESSIVE_CLITICS: Tuple[str, ...] = ("'s", "\u2019s")

#: Trimmed from a token before it is compared. Punctuation only.
_TRIM = " \t\r\n.,;:()[]{}\"`\u201c\u201d"


@dataclass(frozen=True)
class AnchorHit:
    """One declared token found in one surface, with what was left over."""

    token: str
    surface: str
    #: Surface words outside the anchor, clitics already removed.
    residue: Tuple[str, ...] = ()
    #: Residue words the artifact's residue class does not carry. EMPTY on a
    #: qualified hit; the reason for the refusal otherwise.
    unqualified: Tuple[str, ...] = ()
    #: AMENDMENT-2. WHY the refusal, from the FIRST non-admitted residue token:
    #: `indefinite` when it is a declared indefinite determiner, `content_word`
    #: otherwise. ``None`` on a qualified hit and on the pre-AMENDMENT-2 path,
    #: where the caller keeps `residue_not_function_word`.
    refusal_class: Optional[str] = None

    @property
    def qualified(self) -> bool:
        return not self.unqualified


def _anchor_words(text: str, keep_case: bool = False) -> List[str]:
    """The surface as comparable WORDS, with possessive clitics split off.

    "The Company's" -> ["the", "company", "'s"], so the clitic can be admitted
    in the residue without the stem it was attached to becoming unmatchable.
    ``keep_case`` returns the same words as WRITTEN, word for word,
    for a ``case: sensitive`` declaration to be compared against.
    """
    out: List[str] = []
    for raw in str(text).split():
        token = raw.strip(_TRIM)
        if not token:
            continue
        lowered = token.lower()
        word = token if keep_case and len(token) == len(lowered) else lowered
        for clitic in POSSESSIVE_CLITICS:
            if lowered.endswith(clitic) and len(lowered) > len(clitic):
                out.append(word[: -len(clitic)])
                out.append(clitic)
                break
        else:
            out.append(word)
    return out


def _find(words: Sequence[str], needle: Sequence[str]) -> int:
    """Index of ``needle`` as a contiguous WORD run in ``words``, or -1.

    Word-run rather than substring, which is the whole of "at a word boundary":
    `company` must not match inside `accompany`, and it does not, because the
    comparison never sees a partial token.
    """
    n, m = len(words), len(needle)
    if m == 0 or m > n:
        return -1
    for start in range(n - m + 1):
        if list(words[start:start + m]) == list(needle):
            return start
    return -1


@dataclass(frozen=True)
class SelfReferenceAnchorMatcher:
    """Declared self-reference tokens as ANCHORS, qualified by definite determiners."""

    #: Declared tokens as word lists, LONGEST FIRST so the most specific
    #: declaration wins where two overlap.
    declared: Tuple[Tuple[str, ...], ...] = ()
    #: The pack's function words, for the callers that judge a name by its words; no part of the residue class.
    function_words: FrozenSet[str] = frozenset()
    #: The residue class, and the class that names its refusal.
    definite_determiners: FrozenSet[str] = frozenset()
    indefinite_determiners: FrozenSet[str] = frozenset()
    #: a ``case: sensitive`` declaration: its folded word list ->
    #: the words AS WRITTEN, which the surface must carry at the match.
    sensitive: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = ()

    @property
    def armed(self) -> bool:
        return bool(self.declared)

    @property
    def residue_class(self) -> FrozenSet[str]:
        """What the residue may contain: the declared definite determiners, nothing (exact match) when none are."""
        return self.definite_determiners

    @classmethod
    def build(cls, declared: Iterable[str], function_words: Iterable[str],
              definite_determiners: Iterable[str] = (),
              indefinite_determiners: Iterable[str] = (),
              sensitive: Iterable[str] = (),
              ) -> "SelfReferenceAnchorMatcher":
        tokens = []
        for raw in declared:
            words = tuple(_anchor_words(raw))
            if words and words not in tokens:
                tokens.append(words)
        tokens.sort(key=len, reverse=True)
        exact = []
        for raw in sensitive:
            folded, written = tuple(_anchor_words(raw)), tuple(_anchor_words(raw, keep_case=True))
            if folded and folded in tokens and all(folded != f for f, _w in exact):
                exact.append((folded, written))

        def _set(values: Iterable[str]) -> FrozenSet[str]:
            return frozenset(str(w).strip().lower() for w in values
                             if str(w).strip())

        return cls(declared=tuple(tokens),
                   function_words=_set(function_words),
                   definite_determiners=_set(definite_determiners),
                   indefinite_determiners=_set(indefinite_determiners),
                   sensitive=tuple(exact))

    def probe(self, *surfaces: str, folded: Iterable[str] = ()) -> Optional[AnchorHit]:
        """The first declared anchor found in any surface — hit OR refusal.

        Returns the hit whether or not it qualified, so the caller can ledger a
        REFUSAL with its residue. :meth:`match` is the same walk keeping only
        qualified hits, which is what a seating decision needs.

        A QUALIFIED hit anywhere wins over an unqualified one, so a candidate
        whose raw surface carries junk but whose stripped identity key does not
        still resolves.

        ``folded``: further surfaces, walked after ``surfaces``, that a caller has already
        case-folded or normalised (a stripped identity key). A ``case: sensitive`` token is never
        satisfied by one of them, because their case is no longer the text's; every other token reads
        them as before.
        """
        refusal: Optional[AnchorHit] = None
        walk = [(s, False) for s in surfaces] + [(s, True) for s in folded]
        for surface, is_folded in walk:
            text = str(surface or "").strip()
            if not text:
                continue
            words = _anchor_words(text)
            as_written = _anchor_words(text, keep_case=True) if self.sensitive else words
            exact = dict(self.sensitive)
            for needle in self.declared:
                at = _find(words, needle)
                if at in range(len(words)) and needle in exact and is_folded:
                    at = -1                 # a folded surface has lost the case a sensitive token needs
                elif at in range(len(words)) and needle in exact:
                    # a `case: sensitive` token stands only as written
                    at = next((k for k in range(len(words) - len(needle) + 1)
                               if tuple(as_written[k:k + len(needle)]) == exact[needle]), -1)
                if at < 0:
                    continue
                residue = tuple(w for i, w in enumerate(words)
                                if not (at <= i < at + len(needle))
                                and w not in POSSESSIVE_CLITICS)
                admitted = self.residue_class
                unqualified = tuple(w for w in residue if w not in admitted)
                # THE FIRST non-admitted token names the refusal, not the set:
                # "A company of record" is refused for the `a`, and a reader
                # chasing generic references wants to see that rather than the
                # `of` three words later.
                refusal_class = None
                if unqualified:
                    refusal_class = (
                        RESIDUE_INDEFINITE
                        if unqualified[0] in self.indefinite_determiners
                        else RESIDUE_CONTENT_WORD)
                hit = AnchorHit(token=" ".join(needle), surface=text,
                                residue=residue, unqualified=unqualified,
                                refusal_class=refusal_class)
                if hit.qualified:
                    return hit
                if refusal is None:
                    refusal = hit
                break
        return refusal

    def match(self, *surfaces: str, folded: Iterable[str] = ()) -> Optional[AnchorHit]:
        """The QUALIFIED hit, or ``None``. The seating question."""
        hit = self.probe(*surfaces, folded=folded)
        return hit if (hit is not None and hit.qualified) else None


def anchor_matcher_from_bundle(bundle: Any) -> SelfReferenceAnchorMatcher:
    """Build the anchor-rule matcher from the LOADED artifact and nothing else.

    All four vocabularies are the ARTIFACT's. Core names the blocks and holds
    none of their words — which is the whole reason the determiner classes went
    through pack governance rather than into a set literal here.
    """
    lists = bundle.lists
    reader = "anchor_matcher_from_bundle"
    return SelfReferenceAnchorMatcher.build(
        bundle.protagonist.self_reference or (),
        lists.require("function_words", reader=reader),
        lists.require(DEFINITE_DETERMINERS_BLOCK, reader=reader),
        lists.require(INDEFINITE_DETERMINERS_BLOCK, reader=reader),
        sensitive=getattr(bundle.protagonist, "self_reference_sensitive", ()) or (),
    )
