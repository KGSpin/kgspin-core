"""Lever 1 — span-completeness extension + malformed-surface rejection

Governing: the precision diagnosis, §2.2 (``R1_FRAGMENT`` 274/640, **78 sole**;
``R1_MALFORMED`` 26/640, **6 sole**) and §4.1 lever 1. It is the only lever the
diagnosis calls **global** — EDGAR needs it too (``Machfu`` for
``Machfu, Inc.``), not just arXiv.

Config shape adopted from a consumer's schema proposal (§3):
``entity_constraints.precision_pass.span_completeness``.

THE MECHANIC
------------
Extend an emitted endpoint RIGHTWARD, in three monotonic phases:

1. across the **maximal capitalised span** (``Tensor`` → ``Tensor Processing Unit``);
2. then across **lower-cased organisational/product suffixes** (``Dao AI`` → ``Dao AI lab``);
3. then across **one corporate designator**, optionally over its comma
   (``Machfu`` → ``Machfu, Inc.``), which terminates the name.

Phases never run backwards: once a lower-cased suffix is consumed, a further
capitalised token does not re-open phase 1.

ANCHORING (schema-proposal ask 1)
------------------------------------------
The proposal is right that a document-wide search is the wrong instrument —
it reported this lever's reference implementation returning ``Tensor Core
Semantics`` where the expected completion is ``Tensor Processing Unit``. Two
things close that here:

* the search window is the **evidence sentence**, never the document; and
* when the caller can supply the emitted span's character offset, the
  extension is **anchored at that offset** rather than searched for — but
  ONLY after the offset is VERIFIED against the source
  (``source[start:end] == surface``). ``ExtractedEntity.char_start`` is
  scope-dependent by documented contract (chunk-local at backend emission,
  document-global after aggregation) and its default ``0`` is
  indistinguishable from "unset", so an unverified offset is refused rather
  than trusted — using one in the wrong coordinate system would fabricate
  from a random part of the text, which is the exact failure the anchor is
  meant to prevent.

When no verified anchor is available the search runs, and an **ambiguous**
result (two distinct non-trivial completions in the sentence) keeps the
truncation rather than guessing between them.

THE HARD SAFETY CONSTRAINTS (learned the expensive way — §3.1, §4.1 risk)
------------------------------------------------------------------------
Over-extension **FABRICATES a surface the document does not contain**, which
is strictly worse than truncation. Two artefacts made the diagnosis
instrument's own first cut over-fire on EDGAR by ~40 %, and both are refused:

* **never extend across an enumeration comma.** The ONLY comma crossed is one
  immediately followed by a corporate designator. ``Tensor, Task, Latency``
  stops at ``Tensor``.
* **never extend across a sentence boundary.** The gap between the current end
  and the next token must be spaces and nothing else — a ``.``, ``;``, ``:``
  or newline ends the extension, EXCEPT a period belonging to a configured
  ``non_terminal_abbreviations`` entry (``St.``, ``No.``).
* **never extend into a parenthetical.** A token that OPENS a bracket ends the
  extension. This is the same constraint as the one above and was written as
  part of it ("a sentence terminator, a newline, a bracket"), but the gap check
  alone could not enforce it: the bracket is glued to its token, so the gap is
  a plain space. ``Intel Corporation (Intel)`` is a company followed by its own
  abbreviation, and 8 of one filing's 12 completions crossed into one before
  the dead-read-site audit measured it.

``and``/``or``/``nor`` are refused as suffixes by name and can never be
configured in, whatever the bundle says.

* **never extend into another emitted entity**. The walk sees only
  the sentence's characters, so it read ``the NMS Z90 motherboard`` as one
  capitalised run and carried a correctly typed maker over the product the
  same extraction emitted next to it. A caller that holds the document's other
  entities passes their claimed runs (``SiblingClaim``) and the walk stops at
  the first token that STARTS one, whatever its type: the token belongs to a
  name the extraction already read as a different entity. This names no type.
  A bundle may additionally list types (``stop_before_types``) whose claimed
  runs stop the walk wherever the token sits in them, which covers a sibling
  that CONTAINS the surface being completed; core carries no default list.
  The stop is reported (``SpanCompletion.stopped_by``) so it is recorded, not
  silent.

CONFIG — ``entity_constraints.precision_pass.span_completeness``
----------------------------------------------------------------
``enabled``                        bool, default False (⇒ byte-identical parity)
``organizational_suffixes``        list[str] — bundle CONTENT
``corporate_designators``          list[str] — bundle CONTENT; falls back to the
                                   ``fold`` forms of the compiled ``corporate_legal_forms``
                                   block when the block omits it
``non_terminal_abbreviations``     list[str] — a period that does not end a sentence
``reject_trailing_punctuation``    list[str] — R1_MALFORMED; empty ⇒ arm disarmed
``reject_unbalanced_brackets``     bool, default False — the other R1_MALFORMED arm
``safety.verbatim_substring_required``   bool, default True (refusing it is refused — see below)
``safety.never_cross_enumeration_comma`` bool, default True
``safety.never_cross_sentence_boundary`` bool, default True
``safety.max_extension_tokens``          int, default 4
``safety.strip_terminal_period``         bool, default False
``stop_before_types``              list[str], default [] — bundle CONTENT:
                                   sibling types whose claimed token runs stop
                                   the walk; empty ⇒ only the type-free
                                   sibling-start boundary acts

The gazetteer keys (``safety.gazetteer_*``) are REMOVED with the gazetteer
(products are never mastered externally; record
``docs/refactor/unserved-keys/gazetteer.md``).

``verbatim_substring_required`` is honoured only in the ``true`` direction:
the anti-fabrication invariant is unconditional, and a bundle setting it
``false`` does not get to switch it off.

THE FUNCTION IS THE PIPELINE'S
-----------------------------------------------------------------------------------
The type's block ARMS the lever; ``admit``'s ``span_completion_fn`` knob chooses
which function runs once it is armed, out of :data:`COMPLETION_FNS` (roster:
``capabilities.span_completion_fns``). ``extend`` is :func:`complete_surface`,
everything above, unchanged. ``identity`` is :func:`keep_surface`: the span the
producer located is returned as given, because a model-located span is an
adjudicated reading and the walk is a deterministic heuristic over it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Tuple, Union

from kgspin_core.capabilities.span_completion_fns import (
    EXTEND, IDENTITY, SPAN_COMPLETION_FN_NAMES)

from kgspin_core.surface.legal_forms import form_key

from ._native_precision import HARD_BOUNDARY_CHARS as _CLAUSE_BOUNDARY_CHARS

#: C0b candidate-trace reason code for a malformed-surface refusal.
MALFORMED_SURFACE_REASON = "malformed_surface"

#: The pack block whose words may never be crossed and may never be configured as an organisational suffix:
#: ``function_words``, read whole (vocabulary review R3, rule 3). Crossing ``and`` is how an
#: enumeration becomes one fabricated name. The block lacks ``but`` and ``nor`` (lost) and adds the determiners and
#: prepositions (the walk now stops at them): measured by the pass.
REFUSED_WORDS_BLOCK = "function_words"

DEFAULT_MAX_EXTENSION_TOKENS = 4

#: The reason a walk stopped short of what the capitalised run
#: allowed: the next token belongs to another emitted entity.
SIBLING_ENTITY_STOP = "sibling_entity"

#: Why a v1 completion ended, one reason per return of
#: :func:`complete_surface` / :func:`keep_surface`, recorded on the endpoint's
#: provenance (``completion.stop_reason``). ``SIBLING_ENTITY_STOP`` is one of them.
STOP_EXTENDED = "extended"
STOP_LEVER_OFF = "lever_off"
STOP_NOT_IN_SOURCE = "not_in_source"
STOP_NO_EXTENSION = "no_extension"
STOP_AMBIGUOUS = "ambiguous"
STOP_MALFORMED = "malformed"
STOP_SLASH_PAIR = "slash_pair"
STOP_IDENTITY_FN = "identity_fn"
#: the caller's ``maker_retaining`` split-lead rule kept the lead (``admit``)
STOP_SPLIT_LEAD = "split_lead"
STOP_REASONS_V1 = (STOP_EXTENDED, STOP_LEVER_OFF, STOP_NOT_IN_SOURCE, STOP_NO_EXTENSION,
                   STOP_AMBIGUOUS, SIBLING_ENTITY_STOP, STOP_MALFORMED, STOP_SLASH_PAIR,
                   STOP_SPLIT_LEAD, STOP_IDENTITY_FN)


_BRACKET_PAIRS = (("(", ")"), ("[", "]"), ("{", "}"))
#: The OPENING half of each pair. A token that begins with one of these
#: opens a parenthetical, which is a boundary in exactly the sense
#: ``never_cross_sentence_boundary`` already means — see ``_extend_from``.
_BRACKET_OPENERS = frozenset(opener for opener, _ in _BRACKET_PAIRS)
#: Characters stripped from a candidate token before it is classified.
_TOKEN_EDGE = " \t\r\n,;:.!?\"'()[]{}"

#: The characters that END A CLAUSE wherever they sit, including
#: INSIDE a whitespace-delimited token (``Conflict––Our``). ONE home, shared
#: with the licensing-cue clause window, so the two levers that ask "where does
#: this clause end?" cannot answer differently. A hyphen is deliberately not
#: one: it is legitimate inside a name (``Bristol-Myers``). Punctuation is a
#: tokenization fact and stays in core (pack ``list_delimiters`` governance
#: note: "punctuation is not here").
#: (imported at the module head as ``_CLAUSE_BOUNDARY_CHARS``)


@dataclass(frozen=True)
class SpanCompletionPolicy:
    """The compiled, immutable form of the bundle's lever-1 block."""

    enabled: bool = False
    organizational_suffixes: frozenset = frozenset()
    corporate_designators: frozenset = frozenset()
    non_terminal_abbreviations: frozenset = frozenset()
    reject_trailing_punctuation: Tuple[str, ...] = ()
    reject_unbalanced_brackets: bool = False
    max_extension_tokens: int = DEFAULT_MAX_EXTENSION_TOKENS
    never_cross_enumeration_comma: bool = True
    never_cross_sentence_boundary: bool = True
    strip_terminal_period: bool = False
    stop_before_types: frozenset = frozenset()
    #: R3: the pack's ``function_words``, lower-cased; read when the lever is enabled (``policy_from_bundle``)
    refused_words: frozenset = frozenset()

    @property
    def malformed_arm_armed(self) -> bool:
        """The R1_MALFORMED refusal fires only if the bundle configured it."""
        return bool(self.reject_trailing_punctuation) or self.reject_unbalanced_brackets


# ---------------------------------------------------------------------------
# Config plumbing
# ---------------------------------------------------------------------------


# The ``entity_constraints`` → ``precision_pass`` chain is written out inline in
# every flag-reading function on purpose: the bundle-flag registry generator's
# taint tracker is INTRA-function, so a factored ``_precision_pass(bundle)``
# accessor would make these reads invisible to
# ``docs/architecture/contracts/bundle-flag-read-sites.json``.
# ``_symmetric_self_loop`` sets the same precedent.
#
# NOTE on nesting: the adopted schema is a BLOCK
# (``precision_pass.span_completeness``), and the generator's taint does not
# survive a second ``.get`` hop. The registry therefore records the BLOCK key
# and not each sub-key; the sub-keys are declared in
# ``_bundle_read_declarations.CONSUMPTION_ANNOTATIONS`` so the contract states
# the limit rather than hiding it.

#: The block name inside ``entity_constraints.precision_pass``.
BLOCK = "span_completeness"


# ---------------------------------------------------------------------------
# CONFIG HOME — MOVED (row F1, ENTITY side).
#
# The legacy home was ``entity_constraints.precision_pass.span_completeness``,
# a LEGACY bundle key path. ``NativeBundle.__getattr__`` RAISES, so on
# the v6.3 flow engine that read took its ``{}`` default on every run and this
# lever was inert on the engine we ship. The read is now PER TYPE, off
# ``ontology.<T>.span_completion``, and the legacy read is DELETED rather than
# kept as a fallback.
#
# Per type, not per bundle, and that is the substantive half of the move:
# completing ``Tensor`` to ``Tensor Processing Unit`` is right for an offering
# and wrong for a surname, so a single global switch could only ever have been
# correct for one of them.
#
# The lever's OWN safety parameters (max extension tokens, the rejected
# trailing punctuation, the malformed arm) are engine mechanics, not domain
# levers, and stay on the policy's declared defaults — the type-level field is
# the ARMING decision, which is the decision the domain owns.
# ---------------------------------------------------------------------------


def _block(bundle: Any, type_name: Optional[str] = None) -> dict:
    """The per-type block: the ARMING decision plus the lever's parameters.

    The three edge levers read arming AND parameters out of one block
    (`relationships.<REL>.precision.<lever>`); this one reads the same two
    things out of `ontology.<T>.span_completion`. Making the entity lever
    arming-only would have left it the single lever a domain can turn on and
    not tune, for no reason but which key path it landed on.
    """
    from ._native_precision import span_completion_block

    return dict(span_completion_block(bundle, type_name))


def span_completion_enabled(bundle: Any, type_name: Optional[str] = None) -> bool:
    """The lever-1 master gate — absent ⇒ OFF ⇒ byte-identical parity.

    ``type_name=None`` is unarmed by design: span completion REWRITES a
    surface, and rewriting on the strength of a type nobody has settled would
    put the completed form into identity, dedupe and alias registration on
    evidence that has not been adjudicated.
    """
    from ._native_precision import span_completion_for_type

    return span_completion_for_type(bundle, type_name)


def _lowered_set(raw: Any) -> frozenset:
    if not raw or isinstance(raw, (str, bytes)):
        return frozenset()
    return frozenset(str(item).strip().lower() for item in raw if str(item).strip())


def _dotless_set(raw: Any) -> frozenset:
    return frozenset(item.rstrip(".") for item in _lowered_set(raw))


def _designator_set(raw: Any) -> frozenset:
    """Corporate designators under the one legal-form key: letters and digits, case-folded,
    so ``L.L.C.``, ``LLC`` and ``llc`` are one designator. Every designator comparison below uses the same key."""
    return frozenset(k for k in (form_key(str(item)) for item in (raw or ())) if k)


def _bool(block: dict, key: str, default: bool) -> bool:
    value = block.get(key, default)
    return default if value is None else bool(value)


def policy_from_bundle(bundle: Any, type_name: Optional[str] = None) -> SpanCompletionPolicy:
    """Build the lever-1 policy from ``ontology.<T>.span_completion``."""
    block = _block(bundle, type_name)
    safety = block.get("safety") or {}
    if not isinstance(safety, dict):
        safety = {}
    try:
        max_tokens = int(
            safety.get("max_extension_tokens", DEFAULT_MAX_EXTENSION_TOKENS)
        )
    except (TypeError, ValueError):
        max_tokens = DEFAULT_MAX_EXTENSION_TOKENS

    designators = _designator_set(block.get("corporate_designators"))
    if not designators:
        # `Inc`/`Corp`/`Ltd` are properties of English corporate
        # naming, so the language-universal primitive is where the list belongs
        # — never a per-type field, and never a literal here.
        #
        # F1 re-home: the v6.3 artifact carries that vocabulary INLINE
        # (artifact format 2), so the native shape is asked FIRST. Without
        # this the lever would arm on the native path and then complete
        # nothing, because the legacy `linguistic_common` attribute does not
        # exist on a NativeBundle — a lever that runs and can never fire is the
        # same defect as one that never runs, wearing a better costume.
        # The one legal-form list (`corporate_legal_forms`, `surface/legal_forms.py`), under its
        # one key, the same key every designator comparison below uses.
        legal = bundle.lists.require("corporate_legal_forms", reader="span_completion")
        designators = legal.keys()
    # The legacy arms (`linguistic_common`'s suffix list; the pack's retired suffix block) are
    # REMOVED with the retired block. FROM T11 a bundle without `corporate_legal_forms` is refused at
    # load; until T11 the flow reads the TRANSITIONAL legacy bridge, which does not refuse (landing gate).

    punctuation = tuple(
        str(item) for item in (block.get("reject_trailing_punctuation") or ())
        if str(item)
    )

    enabled = bool(block.get("enabled", False))
    # R3: the words a walk never crosses, read where the lever runs (an enabled block), never as empty
    refused = (frozenset(w.strip().lower() for w in bundle.lists.require(
        REFUSED_WORDS_BLOCK, reader="span_completion")) if enabled else frozenset())
    return SpanCompletionPolicy(
        enabled=enabled,
        refused_words=refused,
        # A function word can never be an organisational suffix, whatever the
        # bundle says — crossing one fabricates a name out of an enumeration.
        organizational_suffixes=(
            _lowered_set(block.get("organizational_suffixes")) - refused
        ),
        corporate_designators=designators,
        # Same argument, same source: which abbreviations do not terminate a
        # sentence is a fact about the language, and the artifact carries the
        # pack's list inline. `vocabulary.dotless_abbreviations` is the view the
        # sentence splitter already reads, so the completion and the splitter
        # cannot disagree about where a sentence ends.
        non_terminal_abbreviations=(
            _dotless_set(block.get("non_terminal_abbreviations"))
            or frozenset(bundle.lists.abbreviation_masks(reader="span_completion")[0] or ())
        ),
        reject_trailing_punctuation=punctuation,
        reject_unbalanced_brackets=_bool(block, "reject_unbalanced_brackets", False),
        max_extension_tokens=max(0, max_tokens),
        never_cross_enumeration_comma=_bool(
            safety, "never_cross_enumeration_comma", True
        ),
        never_cross_sentence_boundary=_bool(
            safety, "never_cross_sentence_boundary", True
        ),
        strip_terminal_period=_bool(safety, "strip_terminal_period", False),
        # Bundle content, empty by default. Type names are the
        # bundle's own vocabulary and are compared as written.
        stop_before_types=frozenset(
            str(item).strip() for item in (
                block.get("stop_before_types") or ()
                if not isinstance(block.get("stop_before_types"), (str, bytes)) else ())
            if str(item).strip()),
    )


# ---------------------------------------------------------------------------
# The R1_MALFORMED admission predicate
# ---------------------------------------------------------------------------


def is_malformed_surface(surface: str, policy: SpanCompletionPolicy) -> bool:
    """True for a surface that is syntactically truncated on its own face.

    Two configured shapes, both from the diagnosis' ``R1_MALFORMED``
    classifier and both decidable without the document: a trailing
    punctuation mark the bundle rejects (``The Citadel,``) and an unbalanced
    bracket (``Volta (SM70``).
    """
    text = (surface or "").strip()
    if not text:
        return False
    if policy.reject_trailing_punctuation and text.endswith(
        tuple(policy.reject_trailing_punctuation)
    ):
        return True
    if policy.reject_unbalanced_brackets:
        for opener, closer in _BRACKET_PAIRS:
            if text.count(opener) != text.count(closer):
                return True
    return False


# ---------------------------------------------------------------------------
# The runs other emitted entities claim
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SiblingClaim:
    """A character run of the source that ANOTHER emitted entity claims.

    ``start``/``end`` index the same text the walk reads. ``type_name`` is the
    sibling's settled type, or ``None``; only ``stop_before_types`` reads it.
    ``surface`` is carried for the record.
    """

    start: int
    end: int
    type_name: Optional[str] = None
    surface: str = ""


@dataclass(frozen=True)
class SpanCompletion:
    """The completed surface, why the walk stopped when a sibling stopped it, and
    which completion function produced it (``fn``, a roster name).

    Additive: ``stop_reason`` (one of :data:`STOP_REASONS_V1` on v1, the
    SpanBounds cut reason on v2), ``marked_span`` (the occurrence read) and
    ``extended_span`` (``[marked start, completed end]``, ``None`` when nothing extended),
    both indexing ``source_text``. ``None`` where the walk never located an occurrence."""

    surface: str
    stopped_by: Optional[str] = None
    stopped_at: Optional[str] = None
    fn: str = EXTEND
    stop_reason: Optional[str] = None
    marked_span: Optional[Tuple[int, int]] = None
    extended_span: Optional[Tuple[int, int]] = None


def sibling_claims(
    source: str,
    siblings: Iterable[Tuple[str, Optional[str]]],
    spans: Iterable[Tuple[int, int, Optional[str]]] = (),
) -> Tuple[SiblingClaim, ...]:
    """The runs of ``source`` other entities claim: every word-boundary
    occurrence of each ``(surface, type)`` (case-insensitive — a claim can only
    stop a walk, so a wider match is the conservative direction), plus each
    recorded ``(start, end, type)`` span that lies inside ``source``."""
    out = []
    low = source.lower()
    for surface, type_name in siblings:
        text = str(surface or "").strip()
        if not text or text.lower() not in low:
            continue
        for start, end in _occurrences(low, text.lower()):
            out.append(SiblingClaim(start, end, type_name, text))
    for start, end, type_name in spans:
        if 0 <= start < end <= len(source):
            out.append(SiblingClaim(start, end, type_name, source[start:end]))
    return tuple(out)


def _claiming(claims: Tuple[SiblingClaim, ...], tok_start: int, tok_end: int,
              origin: int, policy: SpanCompletionPolicy) -> Optional[SiblingClaim]:
    """The sibling claim that stops the walk at the token ``[tok_start, tok_end)``.

    Two arms. The type-free one: a claim that STARTS at this token, after the
    occurrence being completed — the token opens another entity's name. The
    bundle's one: a claim of a ``stop_before_types`` type that covers any part
    of the token, wherever that claim starts (a sibling CONTAINING the surface
    is the case only this arm reaches).
    """
    for claim in claims:
        if origin < claim.start and tok_start <= claim.start < tok_end:
            return claim
    if policy.stop_before_types:
        for claim in claims:
            if (claim.type_name in policy.stop_before_types
                    and claim.start < tok_end and claim.end > tok_start):
                return claim
    return None


# ---------------------------------------------------------------------------
# The extension mechanic
# ---------------------------------------------------------------------------


def _is_capitalized(token: str) -> bool:
    """Is the token written as a name? Held row C7: the language pack's
    ``proper_noun_patterns``, read whole through the run's binding. Read whole, an inner-capital token ("iPad") now
    continues a name in phase 1 as well (held-rows table §3.2, measured by the pass)."""
    from kgspin_core.surface.patterns import active_block, matches
    return any(ch.isalpha() for ch in token) and matches(
        active_block("proper_noun_patterns", reader="span_completion"), token)


def _next_token(source: str, pos: int) -> Optional[tuple]:
    """The next space-delimited token at/after ``pos`` → ``(raw, end)``."""
    n = len(source)
    while pos < n and source[pos] == " ":
        pos += 1
    if pos >= n:
        return None
    end = pos
    while end < n and not source[end].isspace():
        end += 1
    return source[pos:end], end


def _last_token(source: str, end: int) -> str:
    """The final whitespace-delimited token of ``source[:end]``."""
    head = source[:end]
    parts = head.rsplit(" ", 1)
    return parts[-1].strip(_TOKEN_EDGE)


def _designator_end(raw: str, raw_end: int) -> int:
    """End offset keeping a corporate designator's own abbreviating dot.

    ``Inc.`` keeps its period (it is part of the abbreviation); ``Inc,``
    does not keep the comma.
    """
    trimmed = raw.rstrip(_TOKEN_EDGE)
    kept = len(trimmed)
    if len(raw) > kept and raw[kept] == ".":
        kept += 1
    return raw_end - (len(raw) - kept)


def _plain_end(raw: str, raw_end: int) -> int:
    """End offset with the token's trailing punctuation trimmed off."""
    return raw_end - (len(raw) - len(raw.rstrip(_TOKEN_EDGE)))


def _extend_from(source: str, end: int, policy: SpanCompletionPolicy) -> int:
    """Return the new end offset for an occurrence ending at ``end``."""
    return _walk(source, end, policy)[0]


def _walk(source: str, end: int, policy: SpanCompletionPolicy,
          claims: Tuple[SiblingClaim, ...] = (),
          origin: Optional[int] = None) -> Tuple[int, Optional[SiblingClaim]]:
    """The new end offset for an occurrence ``[origin, end)``, and the sibling
    claim that stopped the walk (``None`` when nothing claimed the next token)."""
    if origin is None:
        origin = end
    # THE SURFACE'S OWN TRAILING COMMA IS AN ENUMERATION COMMA TOO.
    #
    # The comma rule in the loop below inspects ``source[cur_end]`` — the
    # character AFTER the occurrence — so a surface that already ENDS in a
    # comma walks straight past it and the next capitalised token joins the
    # name. Measured on a held-out filing: ``Kestrel, Arden,`` (a truncated
    # product enumeration) completed to ``Kestrel, Arden, Corvo``, which
    # fabricates one product out of three real ones — the §"THE HARD SAFETY
    # CONSTRAINTS" class, arriving through the one position the guard does not
    # look at. Which side of the match boundary the comma was captured on is
    # an artefact of the upstream span; it is the same comma either way.
    #
    # The ONE comma the module may cross is still crossable: a comma
    # immediately followed by a corporate designator falls through to the loop,
    # which seats the designator on its own branch.
    if policy.never_cross_enumeration_comma and source[:end].rstrip().endswith(","):
        _nxt = _next_token(source, end)
        if _nxt is None or form_key(_nxt[0]) not in policy.corporate_designators:
            return end, None
    # A SURFACE THAT ALREADY ENDS IN ITS CORPORATE DESIGNATOR IS
    # COMPLETE, except for further DESIGNATORS. The loop below makes a
    # designator terminal "whatever phase we are in" — but only a designator it
    # CROSSES. One the upstream span already carried was never looked at, so
    # ``Microsoft Corp`` on a table-as-text line ("Large-cap: Microsoft Corp
    # Mid-cap: Axis …") walked on into the next label and shipped as
    # ``Microsoft Corp Mid-cap``. A designator chain is still one name
    # (``<Name> & Co.`` -> ``<Name> & Co., LLC``, measured on the r17 reference
    # filings), so only a designator — or the designator comma — may follow.
    designated = form_key(_last_token(source, end)) in policy.corporate_designators
    cur_end = end
    added = 0
    phase = 1  # 1 = capitalised run, 2 = organisational suffixes, 3 = terminal
    n = len(source)
    stopped: Optional[SiblingClaim] = None
    while added < policy.max_extension_tokens and phase < 3:
        # --- the corporate-designator comma: the ONE comma we may cross ---
        # Terminal either way: a comma NOT followed by a designator is an
        # enumeration comma, and crossing one is the fabrication §4.1 names.
        if cur_end < n and source[cur_end] == "," and policy.corporate_designators:
            if policy.never_cross_enumeration_comma:
                nxt = _next_token(source, cur_end + 1)
                if nxt is not None:
                    raw, raw_end = nxt
                    if form_key(raw) in policy.corporate_designators:
                        cur_end = _designator_end(raw, raw_end)
                break
            # The bundle disarmed the enumeration guard; still terminal.
            nxt = _next_token(source, cur_end + 1)
            if nxt is not None:
                raw, raw_end = nxt
                cur_end = _plain_end(raw, raw_end)
            break

        # --- an abbreviation period that does not end a sentence ---
        if (
            cur_end < n
            and source[cur_end] == "."
            and _last_token(source, cur_end).lower()
            in policy.non_terminal_abbreviations
        ):
            cur_end += 1
            continue

        scan = cur_end
        while scan < n and source[scan] == " ":
            scan += 1
        gap = source[cur_end:scan]
        if not gap:
            # Anything other than a space sits between us and the next token:
            # a sentence terminator, a newline, a bracket. Stop.
            if policy.never_cross_sentence_boundary or cur_end >= n:
                break
        nxt = _next_token(source, cur_end)
        if nxt is None:
            break
        raw, raw_end = nxt
        # A TOKEN THAT OPENS A BRACKET OPENS A PARENTHETICAL, AND THAT IS A
        # BOUNDARY. The gap check above says so in prose — "a sentence
        # terminator, a newline, A BRACKET. Stop." — and cannot enforce it:
        # the bracket is glued to the token (``(Intel``), so the gap it
        # measures is a plain space and the token sails through phase 1 as an
        # ordinary capitalised word. ``_plain_end`` then trims the token's
        # TRAILING punctuation only, so the opener survives into the completed
        # surface and its closer does not.
        #
        # Measured on a held-out filing: 8 of 12 completions were this
        # shape — ``Initech Corporation`` -> ``Initech Corporation (Initech``,
        # ``AI`` -> ``AI Oy (Brightwave AI``. A parenthetical after a name is the
        # name's own abbreviation, not four more tokens of it, so crossing it
        # FABRICATES — which §"THE HARD SAFETY CONSTRAINTS" calls strictly
        # worse than the truncation the lever exists to repair.
        if policy.never_cross_sentence_boundary and raw[:1] in _BRACKET_OPENERS:
            break
        bare = raw.strip(_TOKEN_EDGE)
        if not bare:
            break
        # A CLAUSE BOUNDARY INSIDE THE TOKEN IS STILL A BOUNDARY. The
        # gap check sees only what sits BETWEEN tokens; ``Conflict––Our`` is one
        # whitespace token, it is capitalised, and phase 1 took all of it
        # (a one-word name followed by a heading joined to it with dashes). The bracket rule
        # above is the same class; the token is not crossed.
        if policy.never_cross_sentence_boundary and any(
                ch in _CLAUSE_BOUNDARY_CHARS for ch in bare):
            break
        low = bare.lower()
        if low in policy.refused_words:
            break
        # Designator first: ``Fusemachines Inc.`` must keep the abbreviating
        # dot, and a designator terminates the name whatever phase we are in.
        if form_key(bare) in policy.corporate_designators:
            consume = "designator"
        elif designated:
            break                    # nothing but a designator follows one
        elif phase == 1 and _is_capitalized(bare):
            consume = "capitalised"
        elif low in policy.organizational_suffixes:
            consume = "suffix"
        else:
            break
        # A TOKEN ANOTHER EMITTED ENTITY CLAIMS IS NOT THIS NAME'S.
        # Asked only of a token the walk is about to consume, so a recorded
        # stop always names a sibling the walk would otherwise have crossed.
        if claims:
            tok_start = raw_end - len(raw.lstrip(_TOKEN_EDGE))
            stopped = _claiming(claims, tok_start, tok_start + len(bare), origin, policy)
            if stopped is not None:
                break
        if consume == "designator":
            cur_end = _designator_end(raw, raw_end)
            phase = 3
        else:
            if consume == "suffix":
                phase = 2
            cur_end = _plain_end(raw, raw_end)
        added += 1

    return cur_end, stopped


def _occurrences(source: str, surface: str) -> list:
    """Word-boundary occurrences of ``surface`` in ``source``."""
    if not surface:
        return []
    pattern = re.compile(
        r"(?<![0-9A-Za-z])" + re.escape(surface) + r"(?![0-9A-Za-z])"
    )
    return [(m.start(), m.end()) for m in pattern.finditer(source)]


def verified_anchor(
    source_text: str,
    surface: str,
    char_start: Optional[int],
    char_end: Optional[int],
) -> Optional[Tuple[int, int]]:
    """The caller's offset, but only if it actually indexes ``surface`` here.

    ``ExtractedEntity`` offsets are chunk-local at backend emission and
    document-global after aggregation, and their default ``0`` is
    indistinguishable from "unset" — so an offset is used only when the
    source text at that span IS the surface. Everything else returns
    ``None`` and the caller falls back to the sentence-scoped search.
    """
    if char_start is None or char_end is None:
        return None
    try:
        start, end = int(char_start), int(char_end)
    except (TypeError, ValueError):
        return None
    if end <= start or start < 0 or end > len(source_text):
        return None
    if source_text[start:end] != surface:
        return None
    return start, end


def extend_surface(
    surface: str,
    source_text: str,
    policy: SpanCompletionPolicy,
    *,
    char_start: Optional[int] = None,
    char_end: Optional[int] = None,
    claims: Tuple[SiblingClaim, ...] = (),
) -> str:
    """:func:`complete_surface`'s surface alone."""
    return complete_surface(surface, source_text, policy, char_start=char_start,
                            char_end=char_end, claims=claims).surface


def complete_surface(
    surface: str,
    source_text: str,
    policy: SpanCompletionPolicy,
    *,
    char_start: Optional[int] = None,
    char_end: Optional[int] = None,
    claims: Union[Tuple[SiblingClaim, ...], Callable[[], Tuple[SiblingClaim, ...]]] = (),
) -> SpanCompletion:
    """Extend ``surface`` to its complete form within ``source_text``.

    Anchored at ``(char_start, char_end)`` when that offset verifies against
    the source (schema-proposal ask 1); otherwise searched, over the
    evidence sentence only, with an ambiguous result keeping the truncation.

    Returns ``surface`` unchanged whenever the lever is off, the surface is
    not verbatim in the source, nothing extends, the completion is ambiguous,
    or the completion would be malformed. The completed surface is ALWAYS
    either the input surface or a verbatim substring of ``source_text``.

    ``claims`` are the runs other emitted entities hold in ``source_text``
    (:func:`sibling_claims`), or a zero-argument callable returning
    them, called only when some occurrence would extend (the caller's claim
    set can be the whole document's candidates). A walk stops before a token
    one of them claims, and ``stopped_by`` says so. An occurrence a sibling
    stopped before it extended at all ATTESTS the surface as written, so it
    joins the candidate set as the surface itself: claims can shorten or
    withhold a completion, never create one the unclaimed walk would not make.
    """
    if not policy.enabled:
        return SpanCompletion(surface, stop_reason=STOP_LEVER_OFF)
    if not surface or not source_text:
        return SpanCompletion(surface, stop_reason=STOP_NOT_IN_SOURCE)
    if policy.max_extension_tokens <= 0:
        return SpanCompletion(surface, stop_reason=STOP_LEVER_OFF)

    anchor = verified_anchor(source_text, surface, char_start, char_end)
    occurrences = [anchor] if anchor is not None else _occurrences(source_text, surface)
    first = tuple(occurrences[0]) if occurrences else None
    from kgspin_core.surface import dispatch as _surface
    _run = _surface.active()
    if _run is not None:
        # surface: v2 — SpanBounds: token edges, the type's declared designators only, hard
        # boundaries; ``max_extension_tokens`` is the budget of ADDED tokens on both paths
        _claims = claims() if callable(claims) else claims
        _detail: dict = {}
        done, by, at = _surface.complete_span_v2(
            _run, surface, source_text, anchor=anchor, occurrences=occurrences,
            designators=tuple(policy.organizational_suffixes | policy.corporate_designators),
            siblings=[(c.start, c.end, c.type_name) for c in _claims], max_added_tokens=policy.max_extension_tokens,
            detail=_detail, stop_before_types=tuple(sorted(policy.stop_before_types)),
            refused=tuple(sorted(policy.refused_words)))
        return SpanCompletion(done, stopped_by=by, stopped_at=at,
                              stop_reason=_detail.get("stop_reason"),
                              marked_span=_detail.get("marked_span"),
                              extended_span=_detail.get("extended_span"))
    if callable(claims):
        # A stop is only ever recorded on a token the walk would consume, so
        # when no occurrence extends unclaimed the claims cannot matter.
        if not any(_walk(source_text, end, policy)[0] > end for _start, end in occurrences):
            return SpanCompletion(surface, stop_reason=(STOP_NO_EXTENSION if occurrences
                                                        else STOP_NOT_IN_SOURCE),
                                  marked_span=first)
        claims = tuple(claims())
    if not occurrences:
        return SpanCompletion(surface, stop_reason=STOP_NOT_IN_SOURCE)
    stops = []
    candidates = set()
    #: the occurrence each candidate came from (the first that produced it)
    origin_of: dict = {}
    for start, end in occurrences:
        new_end, stop = _walk(source_text, end, policy, claims, start)
        if stop is not None:
            stops.append(stop)
            if new_end == end:
                candidates.add(surface)
                origin_of.setdefault(surface, (start, end))
        if new_end > end:
            candidates.add(source_text[start:new_end])
            origin_of.setdefault(source_text[start:new_end], (start, end))
    stop_record = ({"stopped_by": SIBLING_ENTITY_STOP, "stopped_at": stops[0].surface}
                   if stops else {})

    if len(candidates) != 1:
        # 0 ⇒ nothing to do; >1 ⇒ genuine ambiguity, keep the truncation.
        return SpanCompletion(surface, **stop_record,
                              stop_reason=(STOP_AMBIGUOUS if candidates else
                                           SIBLING_ENTITY_STOP if stops else STOP_NO_EXTENSION),
                              marked_span=None if candidates else first)
    extended = candidates.pop()
    marked = origin_of.get(extended, first)
    if extended == surface:
        return SpanCompletion(surface, **stop_record,
                              stop_reason=SIBLING_ENTITY_STOP if stops else STOP_NO_EXTENSION,
                              marked_span=marked)
    if policy.strip_terminal_period and extended.endswith("."):
        stem = extended[:-1]
        _last = stem.rsplit(" ", 1)[-1]
        if (form_key(_last) not in policy.corporate_designators
                and _last.rstrip(".").lower() not in policy.non_terminal_abbreviations):
            extended = stem

    # Belt and braces on the two invariants this lever exists to protect. The
    # anti-fabrication check is unconditional: a bundle does not get to switch
    # `verbatim_substring_required` off.
    if extended not in source_text:  # pragma: no cover - unreachable by construction
        return SpanCompletion(surface, stop_reason=STOP_NOT_IN_SOURCE)
    if is_malformed_surface(extended, policy):
        return SpanCompletion(surface, stop_reason=STOP_MALFORMED, marked_span=marked)
    # Two names written as one
    # token, "<A>/<B>", are two candidates at birth; completion must not glue
    # them back. The completion stops at a slash pair the surface did not
    # already carry. Orthography only (the same rule as the birth split).
    cut = next((m.start() for m in _SLASH_PAIR.finditer(extended)
                if m.start() >= len(surface.rstrip())), None)
    if cut is not None:
        extended = extended[:cut].rstrip(_TOKEN_EDGE)
        if len(extended) <= len(surface):
            return SpanCompletion(surface, **stop_record, stop_reason=STOP_SLASH_PAIR,
                                  marked_span=marked)
    # the completed text starts at the marked occurrence (a verbatim prefix walk; the
    # terminal-period strip and the slash cut only shorten it)
    ext = (marked[0], marked[0] + len(extended)) if marked is not None and \
        source_text[marked[0]:marked[0] + len(extended)] == extended else None
    return SpanCompletion(extended, **stop_record,
                          stop_reason=STOP_SLASH_PAIR if cut is not None else STOP_EXTENDED,
                          marked_span=marked, extended_span=ext)


#: ``<name>/<Name>`` with no space either side (item 7; mirrors
#: ``flow.spine_bindings._SLASH_PAIR`` — kept here so this module stays
#: import-light).
_SLASH_PAIR = re.compile(r"(?<=[A-Za-z0-9])/(?=[A-Z0-9])")


def keep_surface(
    surface: str,
    source_text: str,  # noqa: ARG001  # complete_surface's signature (dispatch)
    policy: SpanCompletionPolicy,  # noqa: ARG001  # complete_surface's signature (dispatch)
    *,
    char_start: Optional[int] = None,  # noqa: ARG001  # complete_surface's signature (dispatch)
    char_end: Optional[int] = None,  # noqa: ARG001  # complete_surface's signature (dispatch)
    claims: Union[Tuple[SiblingClaim, ...],  # noqa: ARG001  # complete_surface's signature (dispatch)
                  Callable[[], Tuple[SiblingClaim, ...]]] = (),
) -> SpanCompletion:
    """The ``identity`` completion function: the located span, as given.

    Same signature as :func:`complete_surface`, so the caller dispatches without
    knowing which one runs. Reads nothing: no walk, no claims (a callable is not
    called), so no widened form exists to present or to register as an alias.
    """
    return SpanCompletion(surface, fn=IDENTITY, stop_reason=STOP_IDENTITY_FN)


#: roster name -> completion function. The names are the ``span_completion_fn``
#: knob's members (``capabilities.span_completion_fns``); the check below keeps
#: the two in step, so a roster entry with no function fails at import.
COMPLETION_FNS = {
    EXTEND: complete_surface,
    IDENTITY: keep_surface,
}
if tuple(COMPLETION_FNS) != SPAN_COMPLETION_FN_NAMES:  # pragma: no cover - import-time guard
    raise ImportError(
        f"span completion functions {tuple(COMPLETION_FNS)} do not match the roster "
        f"{SPAN_COMPLETION_FN_NAMES} (capabilities.span_completion_fns)")


def completion_fn(name: str) -> Callable[..., SpanCompletion]:
    """The completion function a roster name selects; an unknown name raises."""
    try:
        return COMPLETION_FNS[name]
    except KeyError:
        raise ValueError(
            f"span_completion_fn {name!r} is not one of {list(COMPLETION_FNS)}") from None


__all__ = [
    "BLOCK",
    "COMPLETION_FNS",
    "DEFAULT_MAX_EXTENSION_TOKENS",
    "MALFORMED_SURFACE_REASON",
    "REFUSED_WORDS_BLOCK",
    "SIBLING_ENTITY_STOP",
    "STOP_NOT_IN_SOURCE",
    "STOP_REASONS_V1",
    "STOP_SPLIT_LEAD",
    "SiblingClaim",
    "SpanCompletion",
    "SpanCompletionPolicy",
    "complete_surface",
    "completion_fn",
    "extend_surface",
    "is_malformed_surface",
    "keep_surface",
    "policy_from_bundle",
    "sibling_claims",
    "span_completion_enabled",
    "verified_anchor",
]
