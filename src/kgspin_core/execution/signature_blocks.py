"""Signature-block → sentence normalization.

Execution/signature pages carry the dominant ``holds_position_at`` residue as
SIGNATURE BLOCKS — ``/s/ Name — Title`` fragments that have no dependency
clause to walk, so the relationship matcher cannot reach them (foundation
sprint: ~30 of 78 in-sample ``holds_position_at`` evidence sentences are
signature blocks). This module is the layout-normalization sibling of the
document parser's table-to-sentence / list-to-sentence passes: it detects
signature blocks structurally and emits a parseable synthetic sentence per
signatory so the *already-activated* matcher (appositive-title arm + keyword
rule) can fire.

Purely STRUCTURAL (vp-eng condition #7): this module performs layout → text
normalization only. It assigns NO entity types and NO relationship predicate
IDs — it emits a neutral natural-language clause; the downstream entity-typing
tier types the signatory and the matcher resolves the predicate. The synthetic
sentence binds the office to the filing entity via the self-reference token
"the Company" (resolved to the filer by the runtime coref map), NOT by naming
any company — so no document-specific literal is injected.

The signatory's TITLE is intentionally dropped from the synthetic clause: it is
not part of the ``(person, holds_position_at, company)`` triple, and complex
multi-part titles ("Senior Vice President, Chief Financial Officer") break the
appositive "TITLE of <Company>" parse. The original signature text is left in
place (sentences are INSERTED, not substituted), so no title lineage is lost.

ReDoS safety (vp-eng condition #6, re-affirmed as the layout sprint's vp-eng
amendment 1): every marker regex is a single linear scan — a literal ``/s/``
anchor followed by a bounded negated character class (``[^\n(]{1,100}``) with
NO nested or overlapping quantifiers — and the director-block / officer-bio-row
detectors added by the layout-normalization pass are
non-regex line scans (the Round-F startswith discipline): anchored on a
date-shaped or age-shaped LINE with bounded look-back/look-ahead, so they
cannot backtrack at all.

The layout-normalization pass (T2) extends the layer with the
three holdout shapes the holds_position_at RCA pinned
(the holdout RCA's T0 table; 33/34 misses are these):

* case-insensitive ``/S/`` markers with the concatenated ``CAPSNAMEName``
  cell artifact (observed execution page: ``/S/ RONALD E. BLAYLOCKRonald E.
  Blaylock`` and the two-line ``/S/ SUSAN DESMOND-HELLMANN ⏎⏎ Susan
  Desmond-Hellmann`` rendering) — the mixed-case form wins (scorer-surface
  dedup);
* director-block shape ``Title ⏎⏎ Date ⏎⏎ Name`` (rows signed by
  attorney-in-fact carry no ``/s/`` marker at all);
* officer bio-row shape ``Name ⏎⏎ Age ⏎⏎ Title…`` (executive-officer
  table).

``normalize_signature_blocks`` keeps its original contract (``/s/`` shapes
only — the fan-out read-site at kg_orchestrator:~2099 is byte-compatible
modulo the in-scope ``/S/`` case/dedup fix); the discovery routing seam calls
the umbrella ``normalize_layout_blocks`` which adds the two marker-less
shapes.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Tuple

from kgspin_core.surface.legal_forms import LegalForms

logger = logging.getLogger(__name__)

# A signatory line: the literal ``/s/`` marker, optional whitespace, then the
# signatory descriptor up to end-of-line or a parenthetical (date / "Principal
# Executive Officer" qualifier). Bounded + negated class → linear, ReDoS-safe.
_SIG_MARKER = re.compile(r"/s/[ \t]*([^\n(]{1,100})")

# The bare marker (F6): block-rendered
# filings (html_to_text inserts a newline per table cell) leave ``/s/`` alone
# on its line with the signatory name on a FOLLOWING line, so the same-line
# regex above matches nothing on real execution pages (observed: 18 markers,
# 0 captures). The bare marker triggers the bounded following-line scan.
# Case-insensitive since the layout-normalization pass: some
# renders the conformed-signature marker as ``/S/`` (17 markers, 0 lowercase).
_SIG_BARE = re.compile(r"/s/", re.IGNORECASE)

# Same-line descriptor continuation after a bare marker (identical shape to
# _SIG_MARKER's capture; split out so the bare-marker pass can try same-line
# first and fall through to the line scan).
_SIG_SAMELINE = re.compile(r"[ \t]*([^\n(]{1,100})")

# A name-shaped LINE for the following-line scan: 2-5 tokens, each either a
# bare ``&`` (corporate signatories) or an uppercase-led word with optional
# dots/hyphens/apostrophes (``J.``, ``Valdane``, ``Jr.``, ``Ravel``). Bounded
# per-token class, no nesting — linear. Small-caps shrapnel (``NDREW``,
# ``W``) fails the 2-token minimum; dates fail on digit-led tokens; titles
# ("Director and Chief...") fail on lowercase function words.
#: Held row C13: a name-line token is a bare ``&`` (punctuation, G5) or a
#: token the language pack's ``proper_noun_patterns`` reads as written as a name and ``name_token_patterns`` reads as
#: made of a name's characters (both blocks whole, through the run's binding; F12/F12a). The former ``{0,30}`` letter
#: bound is a count and is removed (F1 §8).
_AMPERSAND = "&"


def _is_name_line_token(token: str) -> bool:
    """Rulings F12/F12a: written as a name (``proper_noun_patterns``) AND made of a name's characters
    (``name_token_patterns``: letters and ' - . &), both pack blocks read whole; what the former class tested."""
    from kgspin_core.surface.patterns import active_block, matches
    return token == _AMPERSAND or (
        matches(active_block("proper_noun_patterns", reader="signature_blocks"), token)
        and matches(active_block("name_token_patterns", reader="signature_blocks"), token))

# Lowercase nobiliary/connective particles tolerated INSIDE a name line
# ("Lucien de Varenne", an invented name of that shape). Never the first token, and the
# line must still carry ≥2 uppercase-led tokens, so function-word prose
# ("We have served as…") and conjunctions stay rejected via the other tokens.
_NAME_PARTICLES = frozenset({
    "de", "da", "del", "der", "den", "di", "du", "la", "le", "van", "von",
    "ter", "ten", "el", "al", "bin", "ibn",
})

# Following-line scan bounds: enough to skip small-caps shrapnel (which can
# include the same-line remainder of the marker) + a multi-line title + a
# date line (one observed block puts the clean name on the 9th non-empty
# line), but never past the next ``/s/`` marker.
_SCAN_MAX_LINES = 10
_SCAN_MAX_CHARS = 400

# Title cells on layout pages are capitalized ("Chief Accounting Officer")
# and therefore name-shaped to a purely structural test. A line containing a
# title token is skipped so the scan reaches the signatory's clean-name line.
#
# EVACUATED (domain evacuation, findings-core.md
# B11). The token list was the officer/director vocabulary of a US corporate
# execution page. It is a LAYOUT LEXICON, but it is one document genre's
# layout lexicon, and core is not allowed to pick a genre.
#
# Empty default per the ``chunk_selector.py:169`` SECDocumentSegmenter
# precedent: the scanning MECHANISM stays here (it is generic line
# geometry); the vocabulary arrives from the bundle under
# ``layout_normalization.title_tokens``. With none declared the title-cell
# skip simply never fires and the scan falls through to its other tests.
_TITLE_TOKENS: frozenset = frozenset()


@dataclass(frozen=True)
class LayoutLexicon:
    """Bundle-supplied layout vocabulary for signature/layout normalization.

    B11 seam (domain evacuation). Every field defaults empty,
    which disables the guard that reads it — the generic line-geometry
    mechanism keeps working, it simply stops recognizing one genre's title
    cells and legal-entity suffixes.
    """

    title_tokens: frozenset = frozenset()
    #: The compiled ``corporate_legal_forms`` block through the one matcher (``surface/legal_forms``);
    #: a company line is one whose name ENDS in a designation, under each entry's case rule.
    legal_forms: LegalForms = field(default_factory=LegalForms.none)


#: All-empty lexicon — used when a caller supplies none.
_EMPTY_LEXICON = LayoutLexicon()


def layout_lexicon_from_bundle(bundle: Any,
                               title_tokens: Iterable[str] = ()) -> LayoutLexicon:
    """The layout lexicon, from the artifact's SERVED homes (MAP, 2026-09-18).

    The legacy ``layout_normalization`` block no v6.3 artifact serves is gone
    (intent record ``docs/refactor/unserved-keys/layout_normalization.md``):

      * ``title_tokens`` are the artifact's own ``position: adjacent`` anchor
        tokens (``officer_tables.title_tokens_from_types``),
        passed in by the caller that already holds the type vocabulary;
      * ``legal_forms`` is ``identity.linguistic_pack.legal_forms``. FROM T11 it
        is the compiled ``corporate_legal_forms`` block, parsed at load, and the loader refuses a
        bundle without it, so there is no absent arm. UNTIL T11 it is the TRANSITIONAL legacy
        bridge's vocabulary view (main's suffix block), which does not refuse (landing gate);
      * ``strong_title_tokens`` is REMOVED with the title-cell test it gated.
    """
    if bundle is None:                  # a caller with no bundle (unit literals): the empty lexicon
        legal = LegalForms.none()
    else:                               # from T11 a bundle without the block is refused at LOAD
        legal = bundle.lists.require("corporate_legal_forms", reader="layout_lexicon_from_bundle")
    return LayoutLexicon(
        title_tokens=frozenset(str(t).strip().lower() for t in title_tokens if str(t).strip()),
        legal_forms=legal,
    )


def _is_title_token(token: str, lexicon: LayoutLexicon = _EMPTY_LEXICON) -> bool:
    """Layout-lexicon membership with light plural tolerance
    ("Directors", "Officers" are title cells too).

    Reads the bundle-supplied ``title_tokens`` (B11). An empty lexicon can
    never match, so the title-cell skip is inert until a bundle declares it."""
    tokens = lexicon.title_tokens
    if not tokens:
        return False
    t = token.lower().rstrip(".,")
    return t in tokens or (t.endswith("s") and t[:-1] in tokens)


def _name_shaped_line(line: str, lexicon: LayoutLexicon = _EMPTY_LEXICON) -> str:
    """Return the cleaned name when ``line`` is name-shaped, else ``""``."""
    candidate = _signatory_name(line)
    if not candidate or len(candidate) > 60:
        return ""
    tokens = candidate.split()
    if not 2 <= len(tokens) <= 5:
        return ""
    if any(_is_title_token(t, lexicon) for t in tokens):
        return ""
    valid = upper_led = 0
    for i, t in enumerate(tokens):
        if _is_name_line_token(t):
            valid += 1
            upper_led += 1
        elif i > 0 and t.lower() in _NAME_PARTICLES:
            valid += 1
    if valid == len(tokens) and upper_led >= 2:
        return candidate
    return ""


def _name_from_following_lines(text: str, start: int, lexicon: LayoutLexicon = _EMPTY_LEXICON) -> Tuple[str, int]:
    """Scan the lines after a bare ``/s/`` marker for the signatory name.

    Returns ``(name, end_offset)`` where ``end_offset`` is the end of the
    captured name line (insertion point), or ``("", start)`` when no
    name-shaped line exists within the bounds. Stops at the next ``/s/``
    marker so one block can never steal the next block's signatory.
    """
    window = text[start:start + _SCAN_MAX_CHARS]
    nxt_m = _SIG_BARE.search(window)
    if nxt_m is not None:
        window = window[:nxt_m.start()]
    consumed = 0
    seen_nonempty = 0
    for raw_line in window.split("\n"):
        line_end = start + consumed + len(raw_line)
        consumed += len(raw_line) + 1
        line = raw_line.strip()
        if not line:
            continue
        seen_nonempty += 1
        if seen_nonempty > _SCAN_MAX_LINES:
            break
        name = _name_shaped_line(line, lexicon)
        if name:
            return name, line_end
    return "", start


def _squash_ws(s: str) -> str:
    return " ".join(s.split())


def _dedupe_caps_concat(name: str) -> str:
    """Collapse the concatenated ``CAPSNAMEMixedName`` table-cell artifact.

    Some conformed-signature pages render rows with the all-caps
    ``/S/`` cell and the mixed-case name cell concatenated without a
    separator (``RONALD E. BLAYLOCKRonald E. Blaylock``). Linear scan for an
    ``UPPER|UPPER+lower`` seam whose two halves are case-insensitively the
    same surface — only then is the mixed-case half returned, so legitimate
    intra-name case seams (``McDermott``) are never split.
    """
    n = len(name)
    for i in range(2, n - 1):
        if (
            name[i].isupper()
            and name[i - 1].isupper()
            and name[i + 1].islower()
            and _squash_ws(name[:i]).casefold()
            == _squash_ws(name[i:]).casefold()
        ):
            return name[i:].strip()
    return name


def _mixedcase_duplicate_from_following(
    text: str, start: int, caps_name: str,
    lexicon: LayoutLexicon = _EMPTY_LEXICON,
) -> Tuple[str, int]:
    """Find the mixed-case duplicate of an ALL-CAPS signatory capture.

    Two-line rendering: ``/S/ SUSAN DESMOND-HELLMANN`` with ``Susan
    Desmond-Hellmann`` on a following line (sometimes concatenated with the
    title cell: ``Margaret M. MaddenSenior Vice President…``). Bounded scan
    (same bounds as the name scan, stops at the next marker); a line equal —
    or prefix-equal with a name-shaped prefix — to the caps capture under
    casefold wins. Returns ``(mixed_name, line_end)`` or ``("", start)``.
    """
    key = _squash_ws(caps_name).casefold()
    window = text[start:start + _SCAN_MAX_CHARS]
    nxt_m = _SIG_BARE.search(window)
    if nxt_m is not None:
        window = window[:nxt_m.start()]
    consumed = 0
    seen_nonempty = 0
    for raw_line in window.split("\n"):
        line_end = start + consumed + len(raw_line)
        consumed += len(raw_line) + 1
        line = raw_line.strip()
        if not line:
            continue
        seen_nonempty += 1
        if seen_nonempty > _SCAN_MAX_LINES:
            break
        if _squash_ws(line).casefold() == key:
            if line != caps_name and not line.isupper():
                return line, line_end
            continue
        prefix = line[: len(caps_name)]
        if (
            _squash_ws(prefix).casefold() == key
            and not prefix.isupper()
            and _name_shaped_line(prefix, lexicon)
        ):
            return prefix.strip(), line_end
    return "", start

# Dash separators that delimit "Name — Title" in a signature line. A spaced
# hyphen is included; a bare in-word hyphen (e.g. "Smith-Jones") is NOT, so
# hyphenated surnames survive.
_DASH_SPLIT = re.compile(r"\s+[—–-]\s+|[—–]")

# Self-reference object: resolved to the filer by the runtime coref map. NOT a
# document-specific literal.
#: The referent a synthetic clause names, when the caller supplies none.
#:
#: SUPERSEDED AS A DEFAULT (clause 4a): it
#: is a HARD-CODED REFERENT inside a sentence the engine writes into a
#: document, and "the Company" is one domain's word for its filer. The
#: discovery path now passes :func:`referent_from_bundle`'s answer, read from
#: the artifact. This literal survives ONLY as the fallback for the fan-out
#: read-site, which calls `normalize_signature_blocks` with no referent and
#: must stay byte-compatible until it is migrated.
_SELF_REF = "the Company"


def referent_from_bundle(bundle: Any, main_entity: str = "") -> Tuple[str, str]:
    """What a synthetic clause should CALL the registrant. ``(text, source)``.

    Clause 4a: *"take it from the artifact (first
    declared self_reference head-noun token, rendered with the article, else
    the protagonist surface)"*.

    HOW "RENDERED WITH THE ARTICLE" IS DECIDED WITHOUT CORE OWNING AN ARTICLE.
    The domain has already written the rendered form down wherever it carries
    one: the preference is the declared self-reference token with the MOST
    WORDS, so an artifact carrying ``the company`` renders "the Company" and
    one carrying only ``company`` renders "Company" — and the second case SAYS
    so through the returned source, rather than core supplying the missing
    article from a list it may not hold.

    WHICH TOKENS ARE ELIGIBLE. A self-reference list mixes head-noun
    descriptors (``the company``) with pronouns and possessives (``we``,
    ``our``), and "X holds a position at we" is not a sentence. Separating them
    needs no word class: the artifact ALREADY names its descriptors a second
    time, in the protagonist type's own stoplist — that is the domain saying
    "this surface is the registrant's generic descriptor, not an entity". A
    token named in both places is a descriptor. When the two lists share
    nothing, every declared token is eligible and the most-words rule decides.

    Falls back to the protagonist surface, and then to the module literal, each
    reported through ``source`` so a reader can tell which arm answered.
    """
    declared = [str(t).strip() for t in (bundle.protagonist.self_reference or ())
                if str(t).strip()]
    if declared:
        stopped = _stoplisted_surfaces(bundle)
        eligible = [t for t in declared if t.lower() in stopped] or declared
        # Most words first, then alphabetical, so the choice is deterministic
        # across two loads of the same artifact.
        choice = sorted(eligible, key=lambda t: (-len(t.split()), t))[0]
        words = choice.split()
        rendered = " ".join(words[:-1] + [words[-1][:1].upper() + words[-1][1:]])
        if choice in {str(t).strip() for t in (getattr(bundle.protagonist, "self_reference_sensitive", ()) or ())}:
            rendered = choice    # BUG-979: a `case: sensitive` token is written exactly as declared, or no reader sees it
        return rendered, ("protagonist.self_reference"
                          + ("" if len(words) > 1 else " (bare: the artifact "
                             "declares no article-led form)"))
    if str(main_entity).strip():
        return str(main_entity).strip(), "main_entity"
    return _SELF_REF, "engine default (no artifact token, no main_entity)"


def _stoplisted_surfaces(bundle: Any) -> frozenset:
    """Every surface the protagonist's declared TYPE stoplists, case-folded.

    Both reads are DIRECT — an absent attribute RAISES
    (tests/architecture/test_no_defaulted_bundle_reads_20260908) — because every
    `NativeBundle` has both and a default here could only ever hide a caller
    handing this seam something that is not a compiled v6.3 artifact. What is
    genuinely optional is whether the artifact stoplists anything, and an empty
    answer sends :func:`referent_from_bundle` to "every declared token is
    eligible".
    """
    declaration = bundle.protagonist.declaration or {}
    # SUBTYPE first: it is what the artifact DECLARED (`declaration_type`),
    # and the family is derived from the ontology above it. The stoplist that
    # names the registrant's generic descriptors hangs off the declared type,
    # not off its parent.
    want = str(declaration.get("subtype") or declaration.get("family") or "")
    spec = bundle.ontology.get(want)
    out = set()
    for entry in (spec.stoplist if spec is not None else ()):
        tokens = entry.get("tokens") if isinstance(entry, dict) else None
        for token in (tokens or ()):
            if isinstance(token, str) and token.strip():
                out.add(token.strip().lower())
    return frozenset(out)


def _signatory_name(captured: str) -> str:
    """Reduce a raw ``/s/`` capture to the signatory NAME surface.

    Takes the segment before the first dash separator ("Name — Title" → "Name"),
    then trims trailing punctuation / role residue. Returns "" if nothing
    name-like remains. Conservative: when no delimiter is present the leading
    descriptor is kept verbatim (it still CONTAINS the name, which the entity
    tier types and the matcher binds — extra title words are inert).

    Deliberately VOCABULARY-FREE: this
    reduction is pure punctuation/whitespace geometry and takes no
    :class:`LayoutLexicon`. The B11 evacuation threaded a ``lexicon``
    parameter through here that the body never read — and never had read
    pre-evacuation either (the body is byte-identical across
    ``2e919bf``), so nothing was silently no-op'd. Title-token knowledge
    is applied one level UP, by ``_name_shaped_line``, which rejects a
    line whose reduced tokens hit ``lexicon.title_tokens``. Trimming
    titles *here* would defeat that guard: a title cell would reduce to a
    name-shaped residue and pass the very test meant to skip it.
    """
    name = _DASH_SPLIT.split(captured, maxsplit=1)[0]
    name = re.sub(r"\s+", " ", name).strip(" \t.,;:—–-")
    if len(name) < 2 or not any(c.isalpha() for c in name):
        return ""
    return name


def extract_signature_sentences(text: str, lexicon: LayoutLexicon = _EMPTY_LEXICON,
                                referent: str = _SELF_REF) -> List[Tuple[int, str]]:
    """Find signature blocks in ``text``; return ``(char_offset, sentence)``.

    ``char_offset`` is the end of the matched signature line (so the synthetic
    sentence is inserted immediately after the block, preserving document flow
    for the fan-out window). Empty list when no ``/s/`` markers are present.
    """
    return [(end, f"{name} holds a position at {referent}.")
            for end, name in signatories(text, lexicon)]


def signatories(text: str, lexicon: LayoutLexicon = _EMPTY_LEXICON) -> List[Tuple[int, str]]:
    """``(char_offset, signatory name)`` for every ``/s/`` marker with a name —
    the NAME CELL of each signature row (a name position by layout).
    ``char_offset`` as :func:`extract_signature_sentences`."""
    out: List[Tuple[int, str]] = []
    for m in _SIG_BARE.finditer(text):
        # Pass 1 — same-line descriptor (the original _SIG_MARKER shape).
        name = ""
        end = m.end()
        line_m = _SIG_SAMELINE.match(text, m.end())
        if line_m and line_m.group(1):
            name = _signatory_name(line_m.group(1))
            if name:
                end = line_m.end()
        # Pass 2 (F6) — block-rendered
        # layout: name on a following line (bounded scan, stops at the
        # next marker).
        if not name:
            name, end = _name_from_following_lines(text, m.end(), lexicon)
        if not name:
            logger.debug("signature marker with no name-like descriptor at %d", m.start())
            continue
        # Scorer-
        # surface dedup for the uppercase ``/S/`` cell renderings: collapse
        # a same-cell CAPS+Mixed concatenation, then prefer a following
        # line's mixed-case duplicate over the all-caps capture.
        name = _dedupe_caps_concat(name)
        if name.isupper():
            mixed, mixed_end = _mixedcase_duplicate_from_following(
                text, end, name, lexicon
            )
            if mixed:
                name, end = mixed, mixed_end
        out.append((end, name))
    return out


#: What frames each spliced sentence. Named because the record-offset map
#: (:func:`insertion_blocks`) must remove exactly what was added.
INSERT_FRAME = "\n\n"


def insertion_blocks(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """The ENRICHED-text ranges :func:`_apply_insertions` added, frame included.

    ``ranges`` is its second return value (the sentences alone). Removing these
    blocks from the enriched text gives back the record character for
    character, which is what maps an enriched offset to a record offset.
    """
    n = len(INSERT_FRAME)
    return [(a - n, b + n) for a, b in ranges]


def _apply_insertions(
    text: str, insertions: List[Tuple[int, str]]
) -> Tuple[str, List[Tuple[int, int]]]:
    """Splice synthetic sentences into ``text`` at their recorded offsets.

    Applied ascending with a running shift so each insertion's recorded range
    accounts for the length added by all earlier insertions (a descending
    apply leaves the higher-offset ranges stale once a lower insertion grows
    the prefix). Same positional-splice discipline as the table/list passes.
    """
    if not insertions:
        return text, []
    insertions = sorted(insertions, key=lambda x: x[0])
    ranges: List[Tuple[int, int]] = []
    shift = 0
    for offset, sentence in insertions:
        insert_text = INSERT_FRAME + sentence + INSERT_FRAME
        pos = offset + shift
        text = text[:pos] + insert_text + text[pos:]
        range_start = pos + len(INSERT_FRAME)
        ranges.append((range_start, range_start + len(sentence)))
        shift += len(insert_text)
    return text, ranges


def normalize_signature_blocks(text: str, lexicon: LayoutLexicon = _EMPTY_LEXICON,
                               referent: str = _SELF_REF) -> Tuple[str, List[Tuple[int, int]]]:
    """Insert a synthetic ``holds_position_at`` clause after each signature block.

    Returns ``(enriched_text, sig_char_ranges)`` where each range is the
    ``(start, end)`` of an inserted synthetic block (for downstream lineage
    tagging). Sentences are INSERTED (original signature text retained).
    ``/s/`` marker shapes only — see ``normalize_layout_blocks`` for the
    umbrella the discovery routing seam consumes.
    """
    return _apply_insertions(text, extract_signature_sentences(text, lexicon, referent))


# ---------------------------------------------------------------------------
# Marker-less layout shapes
# ---------------------------------------------------------------------------

def _person_name_line(line: str, lexicon: LayoutLexicon = _EMPTY_LEXICON) -> str:
    """Name line for the marker-less shapes: name-shaped, not an all-caps
    cell (TOC/section headers like ``PART III``), not a company name.

    A company name is one that ENDS in a legal designation (the
    block's ``position: end_of_name``), under each entry's case rule; a form
    elsewhere in the line ("Kestrel Co. Board") no longer disqualifies it."""
    name = _name_shaped_line(line, lexicon)
    if not name or name.isupper():
        return ""
    toks = name.split()
    if lexicon.legal_forms.designation_at_end(toks) < len(toks):
        return ""
    return name


def _officer_name_line(line: str, lexicon: LayoutLexicon = _EMPTY_LEXICON) -> str:
    """Name cell of an officer bio row, tolerating degree suffixes
    (``Jane Roe, DVM, Ph.D.`` → ``Jane Roe``)."""
    name = _person_name_line(line, lexicon)
    if name:
        return name
    head, _, tail = line.partition(",")
    head = head.strip()
    if head and head != line.strip():
        name = _person_name_line(head, lexicon)
        # A roman numeral of 2+ letters after the comma (orthography: ``Dana Voss, III``) stays with the name. The
        # pack's honorific suffixes do NOT (F11): a suffix strips from a person's name, as a title
        # does, so ``X, Jr.`` and ``X, Ph.D.`` name the row's person ``X`` (the former rule kept any pack honorific
        # here, written for generational suffixes, and so kept degrees once F11 put them in the block)
        first = tail.split(",", 1)[0].strip()
        token = first.rstrip(".")
        if name and token and token[:1].isupper() and " " not in token and len(token) >= 2 \
                and set(token) <= set("IVX"):
            return f"{name}, {first}"
        return name
    return ""


# ---------------------------------------------------------------------------
# The RECORD block a synthetic clause was derived from
# ---------------------------------------------------------------------------

#: How many non-empty record lines a synthetic clause's source block may hold:
#: a signature block is a marker line, a name line and at most a title and a
#: date; an officer row is a name, an age and a title.
SOURCE_BLOCK_LINES = 4

#: A line that OPENS a signature record: the conformed-signature marker, or the
#: attorney-in-fact asterisk (a lone ``*`` cell, or ``*By:``). Anchored at the
#: line start so a marker quoted inside prose is not a record boundary.
_RECORD_MARKER = re.compile(r"^(?:/s/|\*$|\*\s*By:)", re.IGNORECASE)


def _name_key(name: str) -> str:
    return "".join(ch for ch in name.casefold() if ch.isalnum())


def _names_someone_else(line: str, key: str,
                        lexicon: LayoutLexicon = _EMPTY_LEXICON) -> bool:
    """Is ``line`` the name cell of a person OTHER than the clause's subject?"""
    other = _officer_name_line(line, lexicon) or _name_shaped_line(line, lexicon)
    if not other:
        return False
    okey = _name_key(other)
    return bool(okey) and not (okey in key or key in okey)


#: A signature block's cells are short; a SENTENCE after it ("Pursuant to the
#: requirements …", "We have served as …") is the page's prose resuming.
_PROSE_MIN_TOKENS = 6


def _ends_the_block(line: str) -> bool:
    """Past a signature block's last cell: a page number (no letters) or a
    sentence of prose. Not applied inside an officer ROW, whose age cell has
    no letters and whose title cell may be a sentence — the row's own end
    bounds it there."""
    if not any(ch.isalpha() for ch in line):
        return True
    return line.endswith(".") and len(line.split()) >= _PROSE_MIN_TOKENS


def _line_around(text: str, pos: int) -> Tuple[int, int]:
    """``(start, end)`` of the line holding ``pos`` — a splice at a line's
    END (``pos`` on its newline) belongs to that line."""
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", start)
    return start, (len(text) if end < 0 else end)


def _stripped_line(record: str, start: int, end: int) -> Tuple[int, int, str]:
    """``(start, end, text)`` of one record line with its outer whitespace cut —
    the offsets point at exactly the characters the quote keeps."""
    raw = record[start:end]
    text = raw.strip()
    if not text:
        return start, start, ""
    lead = len(raw) - len(raw.lstrip())
    return start + lead, start + lead + len(text), text


def record_source_span(record: str, offset: int, *,
                       row_end: Optional[int] = None,
                       lexicon: LayoutLexicon = _EMPTY_LEXICON,
                       max_lines: int = SOURCE_BLOCK_LINES) -> Optional[Tuple[int, int]]:
    """WHERE in the record :func:`record_source_block`'s quote sits.

    ``(start, end)`` from the first kept line's first character to the last
    kept line's last one. The lines between are the kept lines plus blank
    ones, so ``record[start:end]`` equals the quote up to whitespace. ``None``
    when there is no block.
    """
    lines = _record_source_lines(record, offset, row_end=row_end,
                                 lexicon=lexicon, max_lines=max_lines)
    return (lines[0][0], lines[-1][1]) if lines else None


def record_source_block(record: str, offset: int, *,
                        row_end: Optional[int] = None,
                        lexicon: LayoutLexicon = _EMPTY_LEXICON,
                        max_lines: int = SOURCE_BLOCK_LINES) -> str:
    """The RECORD lines a synthetic clause was derived from.

    A clause is spliced at the END of the line that holds its subject
    (the officer row's name cell, the ``/s/`` line, or the signatory's name
    line). The block is anchored on THAT line — never on the lines above it,
    which belong to the previous row:

    * backward, only as far as the signature marker that opens this record
      (``/s/``, ``*``, ``*By:``), at most ``max_lines`` lines up, and only when
      no other person's name cell stands in between — a table row has no
      marker, so it starts at its name;
    * forward, to the row's end (``row_end``, the officer row's title cell) or,
      for a signature block, over its title/date lines — stopping before the
      next record's marker, another person's name cell, a page number or a
      sentence of prose; never past ``max_lines`` lines in all.

    Whose record it is, is read off the anchor line itself (the name it holds,
    marker stripped), so no clause text is parsed. Returned as the stripped
    lines joined by one space: a whitespace-normalised quote of the record.

    ``lexicon`` is read in both scans, through :func:`_names_someone_else`
    (``_officer_name_line`` / ``_name_shaped_line``): it is what tells a title
    line from another person's name cell, so without it a block stops at its
    own title line.
    """
    return " ".join(text for _s, _e, text in _record_source_lines(
        record, offset, row_end=row_end, lexicon=lexicon, max_lines=max_lines))


def _record_source_lines(record: str, offset: int, *,
                         row_end: Optional[int],
                         lexicon: LayoutLexicon,
                         max_lines: int) -> List[Tuple[int, int, str]]:
    """The walk behind :func:`record_source_block` and :func:`record_source_span`:
    the kept lines, in record order, each ``(start, end, stripped text)``."""
    if offset <= 0 or not record:
        return []
    offset = min(offset, len(record))
    a_start, a_end = _line_around(record, offset)
    anchor_line = _stripped_line(record, a_start, a_end)
    anchor = anchor_line[2]
    if not anchor:
        return []
    key = _name_key(_RECORD_MARKER.sub("", anchor))
    kept: List[Tuple[int, int, str]] = [anchor_line]
    # Backward: to this record's own marker, or nowhere.
    if not _RECORD_MARKER.match(anchor):
        back: List[Tuple[int, int, str]] = []
        pos = a_start
        while pos > 0 and len(back) < max_lines:
            l_start, l_end = _line_around(record, pos - 1)
            pos = l_start
            entry = _stripped_line(record, l_start, l_end)
            line = entry[2]
            if not line:
                continue
            if _RECORD_MARKER.match(line):
                kept = [entry] + list(reversed(back)) + kept
                break
            if _names_someone_else(line, key, lexicon):
                break
            back.append(entry)
    # Forward: the rest of this row / block.
    pos = a_end
    while pos < len(record) and len(kept) < max_lines:
        l_start = pos + 1
        if row_end is not None and l_start >= row_end:
            break
        l_end = record.find("\n", l_start)
        l_end = len(record) if l_end < 0 else l_end
        pos = l_end
        entry = _stripped_line(record, l_start, l_end)
        line = entry[2]
        if not line:
            continue
        if _RECORD_MARKER.match(line) or _names_someone_else(line, key, lexicon):
            break
        if row_end is None and _ends_the_block(line):
            break
        kept.append(entry)
    return kept


def _nonempty_lines(text: str) -> List[Tuple[int, int, str]]:
    """``(start, end, stripped)`` for every non-empty line — one linear pass."""
    out: List[Tuple[int, int, str]] = []
    pos = 0
    for raw in text.split("\n"):
        stripped = raw.strip()
        if stripped:
            out.append((pos, pos + len(raw), stripped))
        pos += len(raw) + 1
    return out




__all__ = [
    "SOURCE_BLOCK_LINES",
    "record_source_block",
    "record_source_span",
    "referent_from_bundle",
    "extract_signature_sentences",
    "signatories",
    "extract_director_block_sentences",
    "extract_officer_bio_sentences",
    "extract_layout_sentences",
    "normalize_signature_blocks",
    "normalize_layout_blocks",
]
