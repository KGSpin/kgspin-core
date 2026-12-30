"""The licensing-cue clause window: does a trigger word license THIS reading?

THE MECHANIC
------------
A relationship's trigger being *somewhere in the sentence* is not evidence that it licenses THESE two endpoints. A
reading a trigger word formed loses its licence, in order:

1. ``cross_clause`` — the endpoints do not share a clause;
2. ``no_licensing_cue`` — they share a clause, but the reading's own trigger is not inside it;
3. ``inverted_licensing_cue`` — only in a flow that does not parse: the trigger is inside the clause but right behind
   a negation or a contrast (``rather than relying on``, ``instead of``). Where a parse reads the sentence, what a
   contrast phrase introduces is known and the phrase denies exactly that (``flow/_contrast``); it takes no licence.

This module holds the clause cut, the inversion lookback and the declared settings. The question itself is asked per
reading at admission (``flow/_reading_worth.licence``), where a lost licence lowers what that reading is worth by the
declared ``weight``. It never refuses the relationship.

THE CLAUSE-BOUNDARY RISK NOTE, PINNED IN CODE
---------------------------------------------
§4.1's risk column for this lever is one sentence long and it is the whole
design constraint:

    "Risk is the clause-boundary definition: a bare ``and`` must not be a
    boundary, or true conjunctions of objects die."

So the boundary set is: hard punctuation (``;``, ``:``, ``—``) plus a
bundle-supplied subordinator list — and ``and``/``or``/``nor``/``,`` are
refused as boundary markers unless the bundle *explicitly* sets
``bare_and_is_a_boundary: true``, which the adopted schema marks "MUST default
false". A bundle that merely lists ``and`` in ``clause_separators`` gets it
dropped; it has to say so in the dedicated field, where a reviewer will see it.
``Nvidia offers Orin AGX and Thor`` therefore keeps both objects.

THE INVERSION GUARD IS CUE-SCOPED (a flow without a parse)
----------------------------------------------------------
An inversion marker anywhere in the sentence would kill true facts in any
sentence that also contains a contrast. The guard instead requires the marker
to sit immediately before the *matched cue occurrence*, within
``cue_window_tokens`` tokens. The sprint's
fixture — "implements custom AllReduce kernels **rather than relying on**
NCCL" — has ``rather than`` ending exactly where ``relying on`` begins, so it
is caught; a sentence that merely contains ``rather`` elsewhere is not.

CONFIG — ``relationships.<REL>.precision.licensing_cue``
--------------------------------------------------------

``enabled``                    bool; False: none of the settings below is read (no reading is judged)
``window``                     str, must be ``clause``; any other value FAILS LOUD
``clause_separators``          list[str] — subordinators; bundle CONTENT.
                               ``and``/``or``/``nor``/``,`` are refused unless
                               ``bare_and_is_a_boundary`` is explicitly true.
``bare_and_is_a_boundary``     bool — the §4.1 risk note as a dial
``inversion_cues``             list[str] — negation/contrast phrases; bundle CONTENT. Each denies the words it
                               introduces, for every reading (``flow/_contrast``)
``cue_window_tokens``          int — the CUE WINDOW: how many tokens
                               before the matched cue an inversion marker must sit
                               to count. **Schema v6.3.3 only**, and it is the
                               rename of the colliding ``window_tokens``; see
                               WINDOW-TOKENS-NAME-COLLISION below.
``inversion_lookback_tokens``  int — the PRE-6.3.3 spelling of the same
                               window (core extension; the proposal left the window
                               size implicit). Declaring both is a REFUSAL.

WINDOW-TOKENS-NAME-COLLISION (resolved by schema v6.3.3)
------------------------------------------------------------------------
v6.3.2 spelled this field ``licensing_cue.window_tokens`` — the same name as
``scan_relationship_signals.policy.window_tokens``, the RETIRED legacy fan-out
token budget. Two unrelated quantities with one name, in one artifact family:
the v6.8 census mis-classified the domain field as BLOCKED on the strength of
the pipeline knob's retirement, which is a measurement reading the wrong field
and reporting a verdict about it.

v6.3.3 renames the domain field to ``cue_window_tokens``. Core reads the new
name **only on an artifact that declares schema 6.3.3 or later**, and REFUSES
the old ``window_tokens`` outright. Neither refusal is pedantry: a 6.3.2
artifact carrying a 6.3.3 field would gain behaviour its declared schema does
not describe (the same rule blueprint's conformance gate enforces from the other
side), and a domain that wrote ``window_tokens`` believes it set the window —
silently ignoring it is the declared-and-inert defect this programme removes.
``require_cue_in_clause``      bool, default True — the ``no_licensing_cue`` arm
``refuse_cross_clause``        bool, default True — the ``cross_clause`` arm
``contrast_weight``            number >= 0 — what a contrast across a reading takes off its worth
``weight``                     number >= 0 — what a lost licence takes off the reading's worth. Not declared: the reading
                               is taken to 0. Schema 6.3.53.
"""

from __future__ import annotations



# ---------------------------------------------------------------------------
# CONFIG HOME — MOVED (row F1).
#
# The legacy home was ``entity_constraints.precision_pass.<block>``, a LEGACY
# legacy-bundle key path. On the v6.3 flow engine ``NativeBundle.__getattr__``
# RAISES, so that read took its ``{}`` default on every native run: this lever —
# built, measured and reviewed on 2026-08-08 — was inert on the engine we ship,
# silently, for a month. The read is now PER PREDICATE, off
# ``relationships.<REL>.precision``, and the legacy read is DELETED rather than
# kept as a fallback. Two homes answering on different paths is exactly what
# made a working lever look like one nobody had turned on.
#
# `predicate=None` reads an unarmed block, which is what a caller with no
# predicate in hand must get: this is an EDGE lever, and an edge always has one.
# ---------------------------------------------------------------------------
import re
from dataclasses import dataclass
from typing import Any, Optional

from kgspin_core.surface.parser_facts import one_apostrophe
from ._native_precision import HARD_BOUNDARY_CHARS
from ._native_precision import edge_precision_block as _precision_block
from ._word_edges import search_whole

#: C0b candidate-trace reason codes for the three refusals.
CROSS_CLAUSE_REASON = "cross_clause"
NO_LICENSING_CUE_REASON = "no_licensing_cue"
INVERTED_CUE_REASON = "inverted_licensing_cue"
#: Markers that may NEVER be a clause boundary, whatever the bundle says: the pack's ``list_delimiters`` block, read
#: whole (vocabulary review R2, rule 3), plus the comma (punctuation, not vocabulary). The diagnosis'
#: §4.1 risk note in executable form: crossing these kills true object conjunctions. The block lacks ``nor`` (lost:
#: a bundle may now declare it a boundary) and adds ``as well as``, ``plus``, ``versus``, ``vs``.
REFUSED_BOUNDARY_BLOCK = "list_delimiters"
REFUSED_BOUNDARY_PUNCTUATION = frozenset({","})

#: ``HARD_BOUNDARY_CHARS`` — punctuation that always ends a clause, a comma
#: deliberately absent — is imported from its one home, ``_native_precision``
#: (shared with span completion), and re-exported here.

#: The v6.3.3 name for the cue window, and the pre-6.3.3 spelling of the same
#: quantity. ONE window, two names across a schema revision — never two homes at
#: once (declaring both is a refusal, the F8 precedent).
CUE_WINDOW_KEY = "cue_window_tokens"
LEGACY_CUE_WINDOW_KEY = "inversion_lookback_tokens"
#: What a contrast across a reading takes off its worth.
CONTRAST_WEIGHT_KEY = "contrast_weight"

#: The colliding name v6.3.3 retired. Refused, never read.
COLLIDING_CUE_WINDOW_KEY = "window_tokens"

#: The first schema revision that declares ``cue_window_tokens``.
CUE_WINDOW_SCHEMA_MIN = (6, 3, 3)

#: The only ``window`` this module implements.
REQUIRED_WINDOW = "clause"

#: The block name inside ``entity_constraints.precision_pass``.
BLOCK = "licensing_cue_windows"

_WORD_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z'\-]*")


class LicensingWindowError(ValueError):
    """The bundle asked for a window shape this module does not implement."""


@dataclass(frozen=True)
class LicensingWindowPolicy:
    """The compiled, immutable form of the bundle's lever-3 config."""

    enabled: bool = False
    boundary_markers: frozenset = frozenset()
    inversion_markers: tuple = ()
    inversion_lookback_tokens: int = 0
    require_cue_in_clause: bool = True
    refuse_cross_clause: bool = True
    #: What a contrast across a reading takes off its worth.
    contrast_weight: float = 0.0
    #: What a lost licence takes off a reading's worth; None: the reading is taken to 0.
    weight: Optional[float] = None


# ---------------------------------------------------------------------------
# Config plumbing
# ---------------------------------------------------------------------------


# The ``entity_constraints`` → ``precision_pass`` chain is written out inline
# in every flag-reading function on purpose — see the same note in
# ``_generic_endpoint_sieve``: the registry generator's taint tracker is
# intra-function, and a factored accessor hides these keys from the wave-3
# bundle-flag contract. The adopted schema is a BLOCK, and the taint does not
# survive a second ``.get`` hop, so the registry records the BLOCK key; the
# sub-keys are declared in
# ``_bundle_read_declarations.CONSUMPTION_ANNOTATIONS``.


def licensing_clause_window_enabled(bundle: Any, predicate: Optional[str] = None) -> bool:
    """The lever-3 master gate — the block's own switch."""
    return bool(_precision_block(bundle, predicate, "licensing_cue").get("enabled", False))


def _lowered_tuple(raw: Any) -> tuple:
    if not raw or isinstance(raw, (str, bytes)):
        return ()
    out = []
    for item in raw:
        text = str(item).strip().lower()
        if text:
            out.append(text)
    # Longest first so "rather than relying on" wins over "rather than".
    return tuple(sorted(set(out), key=lambda s: (-len(s), s)))


def _schema_at_least(bundle: Any, minimum: tuple) -> bool:
    """Does the artifact DECLARE a schema at or above ``minimum``?

    An artifact with no declared version answers False. That is the
    conservative direction and the only defensible one: a field is read because
    the schema the artifact claims to conform to declares it, and "no claim" is
    not a claim that it does.
    """
    raw = str(bundle.identity.bundle_schema_version or "").strip()
    parts = []
    for chunk in raw.split("."):
        digits = "".join(c for c in chunk if c.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) >= minimum if parts else False


def _cue_window(bundle: Any, block: dict) -> int:
    """The cue window, from whichever spelling this artifact's schema declares.

    Three refusals, and each one exists because the silent version of it has
    already cost this programme a measurement:

    * ``window_tokens`` — the RETIRED colliding name. A domain that wrote it
      believes it set the window; reading it would resurrect the collision and
      ignoring it silently is the declared-and-inert defect.
    * ``cue_window_tokens`` on a pre-6.3.3 artifact — the field does not exist
      in the schema the artifact declares, so honouring it would give that
      artifact behaviour its own conformance gate says it cannot have.
    * BOTH spellings at once — two homes for one window. The F8 decision settled
      that this is a REFUSAL and not a precedence rule, for the reason every
      dual home in this repo has taught: whichever one loses is silent.
    """
    if COLLIDING_CUE_WINDOW_KEY in block:
        raise LicensingWindowError(
            f"relationships.<REL>.precision.licensing_cue."
            f"{COLLIDING_CUE_WINDOW_KEY} is declared. That name was RETIRED by "
            f"schema v6.3.3 (WINDOW-TOKENS-NAME-COLLISION): it collided with "
            f"the pipeline knob `scan_relationship_signals.policy.window_tokens`, "
            f"and one name for two unrelated quantities is how the v6.8 census "
            f"reported a verdict about the wrong field. Rename it to "
            f"{CUE_WINDOW_KEY!r} and recompile."
        )
    new_spelling = block.get(CUE_WINDOW_KEY)
    old_spelling = block.get(LEGACY_CUE_WINDOW_KEY)
    if new_spelling is not None and old_spelling is not None:
        raise LicensingWindowError(
            f"relationships.<REL>.precision.licensing_cue declares BOTH "
            f"{CUE_WINDOW_KEY!r} and {LEGACY_CUE_WINDOW_KEY!r}. They are the "
            f"same window under two spellings; declaring both is a refusal and "
            f"not a precedence rule, because whichever one loses would be "
            f"silent."
        )
    if new_spelling is not None:
        if not _schema_at_least(bundle, CUE_WINDOW_SCHEMA_MIN):
            raise LicensingWindowError(
                f"relationships.<REL>.precision.licensing_cue.{CUE_WINDOW_KEY} "
                f"is declared, but the artifact declares schema "
                f"{str(bundle.identity.bundle_schema_version or '(none)')!r}. "
                f"That field arrives in v"
                f"{'.'.join(str(p) for p in CUE_WINDOW_SCHEMA_MIN)}; honouring "
                f"it here would give this artifact behaviour the schema it "
                f"claims to conform to does not describe."
            )
        raw = new_spelling
    else:
        raw = old_spelling
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise LicensingWindowError(f"relationships.<REL>.precision.licensing_cue.{CUE_WINDOW_KEY} is {raw!r}; it is a "
                                   f"whole number of tokens.")
    return raw


def _weight(block: dict, key: str = "weight") -> Optional[float]:
    """The declared price of a lost licence (``weight``) or of a contrast, or None where the bundle declares none."""
    value = block.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
        raise LicensingWindowError(f"relationships.<REL>.precision.licensing_cue.{key} is {value!r}; it is a number "
                                   f"of 0 or more.")
    return float(value)


def policy_from_bundle(bundle: Any, predicate: Optional[str] = None) -> LicensingWindowPolicy:
    """Build the lever-3 policy from ``precision_pass.licensing_cue_windows``.

    Raises :class:`LicensingWindowError` when the bundle asks for a ``window``
    other than ``clause`` — silently running a clause window while the bundle
    believes it asked for something else is the failure mode this repo keeps
    paying for.
    """
    block = dict(_precision_block(bundle, predicate, "licensing_cue"))
    if not isinstance(block, dict):
        block = {}

    window = block.get("window", REQUIRED_WINDOW)
    if window is not None and str(window).strip() != REQUIRED_WINDOW:
        raise LicensingWindowError(
            f"precision_pass.licensing_cue_windows.window is {window!r}; core "
            f"implements only {REQUIRED_WINDOW!r}."
        )

    if not block.get("enabled"):
        return LicensingWindowPolicy()              # switched off: none of its settings is read
    lookback = _cue_window(bundle, block)

    markers = set(_lowered_tuple(block.get("clause_separators")))
    if markers and not block["bare_and_is_a_boundary"]:
        # The §4.1 risk note, enforced: a list word is never a boundary
        # unless the bundle says so in the field built to be noticed.
        markers -= REFUSED_BOUNDARY_PUNCTUATION | {
            w.strip().lower() for w in bundle.lists.require(
                REFUSED_BOUNDARY_BLOCK, reader="licensing_clause_window")}

    return LicensingWindowPolicy(
        enabled=True,
        boundary_markers=frozenset(markers),
        inversion_markers=_lowered_tuple(block.get("inversion_cues")),
        inversion_lookback_tokens=max(0, lookback),
        require_cue_in_clause=bool(block["require_cue_in_clause"]),
        refuse_cross_clause=bool(block["refuse_cross_clause"]),
        contrast_weight=_weight({key: block[key] for key in (CONTRAST_WEIGHT_KEY,)}, CONTRAST_WEIGHT_KEY) or 0.0,
        weight=_weight(block),
    )


# ---------------------------------------------------------------------------
# Clause segmentation
# ---------------------------------------------------------------------------


def split_clauses(sentence: str, policy: LicensingWindowPolicy) -> list:
    """Segment ``sentence`` into ``(start, end)`` clause spans.

    Boundaries are :data:`HARD_BOUNDARY_CHARS` and whole-word occurrences of
    the policy's subordinator markers. Commas and coordinating conjunctions
    are NOT boundaries — see the module docstring.
    """
    text = sentence or ""
    if not text:
        return []
    cuts = set()
    for idx, ch in enumerate(text):
        if ch in HARD_BOUNDARY_CHARS:
            cuts.add(idx)
    for marker in policy.boundary_markers:
        if " " in marker:
            for m in re.finditer(re.escape(marker), text, flags=re.IGNORECASE):
                cuts.add(m.start())
        else:
            for m in re.finditer(
                rf"\b{re.escape(marker)}\b", text, flags=re.IGNORECASE
            ):
                cuts.add(m.start())

    spans = []
    start = 0
    for cut in sorted(cuts):
        if cut > start:
            spans.append((start, cut))
        start = cut
    spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _tokens_before(text_lower: str, pos: int, count: int) -> str:
    """The ``count`` word-tokens immediately preceding ``pos``, re-joined."""
    if count <= 0 or pos <= 0:
        return ""
    words = list(_WORD_RE.finditer(one_apostrophe(text_lower), 0, pos))
    if not words:
        return ""
    tail = words[-count:]
    return text_lower[tail[0].start():pos]


def is_inverted(
    text_lower: str, cue_start: int, policy: LicensingWindowPolicy
) -> Optional[str]:
    """The inversion marker immediately preceding the cue, or ``None``.

    Cue-scoped on purpose: an inversion marker elsewhere in the sentence is
    not evidence that THIS cue is negated.
    """
    if not policy.inversion_markers:
        return None
    window = _tokens_before(text_lower, cue_start, policy.inversion_lookback_tokens)
    if not window:
        return None
    for marker in policy.inversion_markers:
        # a contiguous run of whole tokens, as the schema states: "not" is not inside "notably"
        if search_whole(window, marker) is not None:
            return marker
    return None


__all__ = [
    "BLOCK",
    "LicensingWindowError",
    "REQUIRED_WINDOW",
    "CROSS_CLAUSE_REASON",
    "COLLIDING_CUE_WINDOW_KEY",
    "CUE_WINDOW_KEY",
    "CUE_WINDOW_SCHEMA_MIN",
    "LEGACY_CUE_WINDOW_KEY",
    "HARD_BOUNDARY_CHARS",
    "INVERTED_CUE_REASON",
    "LicensingWindowPolicy",
    "NO_LICENSING_CUE_REASON",
    "REFUSED_BOUNDARY_BLOCK",
    "REFUSED_BOUNDARY_PUNCTUATION",
    "is_inverted",
    "licensing_clause_window_enabled",
    "policy_from_bundle",
    "split_clauses",
]
