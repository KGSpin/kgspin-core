"""Lever 3 — licensing-cue clause window + inversion guard

Governing: the precision diagnosis report
§2.2 (``R3_NO_LICENSING_VERB`` 111/640 · **35
sole**; ``R3_INVERTED`` 22/640 · **8 sole**; ``R3_CROSS_CLAUSE`` 16/640 · **6
sole**) and §4.1 lever 3 — "the most surgical of the four", and the one class
that is **worse on EDGAR than on arXiv** (5.4 % vs 2.5 %), so it pays twice.

THE MECHANIC
------------
A predicate's licensing cue being *somewhere in the sentence* is not evidence
that the cue licenses THESE two endpoints. Three refusals, in order:

1. ``cross_clause`` — the endpoints do not share a clause;
2. ``no_licensing_cue`` — they share a clause, but the predicate's cue is not
   inside it;
3. ``inverted`` — the cue is inside the clause but sits under negation or
   contrast (``rather than relying on``, ``instead of``, ``is almost absent``).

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
``Nvidia offers Orin AGX and Thor`` therefore keeps both objects by default.

THE INVERSION GUARD IS CUE-SCOPED
---------------------------------
An inversion marker anywhere in the sentence would kill true facts in any
sentence that also contains a contrast. The guard instead requires the marker
to sit immediately before the *matched cue occurrence*, within
``licensing_inversion_lookback_tokens`` tokens (default 4). The sprint's
fixture — "implements custom AllReduce kernels **rather than relying on**
NCCL" — has ``rather than`` ending exactly where ``relying on`` begins, so it
is caught; a sentence that merely contains ``rather`` elsewhere is not.

CONFIG — ``entity_constraints.precision_pass.licensing_cue_windows``
--------------------------------------------------------------------
Shape adopted from the consumer schema proposal (§3).

``enabled``                    bool, default False (⇒ byte-identical parity)
``window``                     str, must be ``clause``; any other value FAILS LOUD
``clause_separators``          list[str] — subordinators; bundle CONTENT.
                               ``and``/``or``/``nor``/``,`` are refused unless
                               ``bare_and_is_a_boundary`` is explicitly true.
``bare_and_is_a_boundary``     bool, **default False** — the §4.1 risk note as a dial
``inversion_cues``             list[str] — negation/contrast phrases; bundle CONTENT
``per_predicate_cues``         {predicate: [cue, …]} — the licensing vocabulary,
                               keyed by predicate name
``cue_window_tokens``          int, default 4 — the CUE WINDOW: how many tokens
                               before the matched cue an inversion marker must sit
                               to count. **Schema v6.3.3 only**, and it is the
                               rename of the colliding ``window_tokens``; see
                               WINDOW-TOKENS-NAME-COLLISION below.
``inversion_lookback_tokens``  int, default 4 — the PRE-6.3.3 spelling of the same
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

``per_predicate_cues`` exists because a consumer's probe (schema-proposal
§1 row 4) established that a new key nested inside a ``relationship_patterns``
entry compiles clean and is then **silently dropped** — so core's own plan's
suggestion to carry lever-3 cues as "bundle anchors" would have been a no-op
with no warning. Core reads ``per_predicate_cues[predicate]`` first and falls
back to the cues the calling seam already holds
(``RelationshipRule.trigger_keywords`` / the compiled
``relationship_constraints[predicate].anchor_keywords``).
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
from typing import Any, Optional, Sequence

from kgspin_core.surface.parser_facts import one_apostrophe
from ._native_precision import HARD_BOUNDARY_CHARS
from ._native_precision import edge_precision_block as _precision_block
from ._word_edges import lower_in_place, search_whole

#: C0b candidate-trace reason codes for the three refusals.
CROSS_CLAUSE_REASON = "cross_clause"
NO_LICENSING_CUE_REASON = "no_licensing_cue"
INVERTED_CUE_REASON = "inverted_licensing_cue"
#: No endpoint of the edge can be placed in the sentence — not by the producer's recorded
#: seat spans, not as written, not by the edge's own evidence span. The lever no longer passes such an edge.
ENDPOINT_UNLOCATED_REASON = "licensing_endpoint_unlocated"

#: Markers that may NEVER be a clause boundary, whatever the bundle says: the pack's ``list_delimiters`` block, read
#: whole (vocabulary review R2, rule 3), plus the comma (punctuation, not vocabulary). The diagnosis'
#: §4.1 risk note in executable form: crossing these kills true object conjunctions. The block lacks ``nor`` (lost:
#: a bundle may now declare it a boundary) and adds ``as well as``, ``plus``, ``versus``, ``vs``.
REFUSED_BOUNDARY_BLOCK = "list_delimiters"
REFUSED_BOUNDARY_PUNCTUATION = frozenset({","})

#: ``HARD_BOUNDARY_CHARS`` — punctuation that always ends a clause, a comma
#: deliberately absent — is imported from its one home, ``_native_precision``
#: (shared with span completion), and re-exported here.

DEFAULT_INVERSION_LOOKBACK_TOKENS = 4

#: The v6.3.3 name for the cue window, and the pre-6.3.3 spelling of the same
#: quantity. ONE window, two names across a schema revision — never two homes at
#: once (declaring both is a refusal, the F8 precedent).
CUE_WINDOW_KEY = "cue_window_tokens"
LEGACY_CUE_WINDOW_KEY = "inversion_lookback_tokens"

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
    inversion_lookback_tokens: int = DEFAULT_INVERSION_LOOKBACK_TOKENS
    require_cue_in_clause: bool = True
    refuse_cross_clause: bool = True
    #: ``per_predicate_cues`` — the licensing vocabulary the bundle authored,
    #: keyed by predicate. Empty ⇒ fall back to the seam's own cues.
    per_predicate_cues: tuple = ()

    def cues_for(self, predicate: Optional[str]) -> tuple:
        """Bundle-authored cues for ``predicate``, or ``()``."""
        if not predicate:
            return ()
        target = str(predicate).strip().lower()
        for name, cues in self.per_predicate_cues:
            if name == target:
                return cues
        return ()


@dataclass(frozen=True)
class LicensingVerdict:
    """The window's answer. ``admitted`` is the only field a seam must honor."""

    admitted: bool
    reason: str = "admitted"
    #: The cue occurrence that licensed the fact, when one did.
    matched_cue: Optional[str] = None

    def __bool__(self) -> bool:  # pragma: no cover - ergonomic sugar
        return self.admitted


ADMITTED = LicensingVerdict(True)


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
    """The lever-3 master gate — absent ⇒ OFF ⇒ byte-identical parity."""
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


def _bool(block: dict, key: str, default: bool) -> bool:
    value = block.get(key, default)
    return default if value is None else bool(value)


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
        raw = old_spelling if old_spelling is not None else DEFAULT_INVERSION_LOOKBACK_TOKENS
    try:
        return int(raw)
    except (TypeError, ValueError):
        return DEFAULT_INVERSION_LOOKBACK_TOKENS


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

    lookback = _cue_window(bundle, block)

    markers = set(_lowered_tuple(block.get("clause_separators")))
    if markers and not _bool(block, "bare_and_is_a_boundary", False):
        # The §4.1 risk note, enforced: a list word is never a boundary
        # unless the bundle says so in the field built to be noticed.
        markers -= REFUSED_BOUNDARY_PUNCTUATION | {
            w.strip().lower() for w in bundle.lists.require(
                REFUSED_BOUNDARY_BLOCK, reader="licensing_clause_window")}

    raw_cues = block.get("per_predicate_cues") or {}
    per_predicate = tuple(
        (str(name).strip().lower(), _lowered_tuple(cues))
        for name, cues in (raw_cues.items() if isinstance(raw_cues, dict) else ())
        if str(name).strip() and cues
    )

    return LicensingWindowPolicy(
        enabled=bool(block.get("enabled", False)),
        boundary_markers=frozenset(markers),
        inversion_markers=_lowered_tuple(block.get("inversion_cues")),
        inversion_lookback_tokens=max(0, lookback),
        require_cue_in_clause=_bool(block, "require_cue_in_clause", True),
        refuse_cross_clause=_bool(block, "refuse_cross_clause", True),
        per_predicate_cues=per_predicate,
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


def _find_spans(text_lower: str, needle: str) -> list:
    """Whole-word-ish occurrences of ``needle`` (already lower-cased)."""
    if not needle:
        return []
    pattern = re.compile(
        r"(?<![0-9A-Za-z])" + re.escape(needle) + r"(?![0-9A-Za-z])"
    )
    return [(m.start(), m.end()) for m in pattern.finditer(text_lower)]


def _tokens_before(text_lower: str, pos: int, count: int) -> str:
    """The ``count`` word-tokens immediately preceding ``pos``, re-joined."""
    if count <= 0 or pos <= 0:
        return ""
    words = list(_WORD_RE.finditer(one_apostrophe(text_lower), 0, pos))
    if not words:
        return ""
    tail = words[-count:]
    return text_lower[tail[0].start():pos]


def _folded_cue_spans(sentence: str, cues: Sequence[str], predicate: Optional[str]) -> list:
    """``[(start, end, cue)]`` — the predicate's cues found in ``sentence`` through its ``cue_fold``.

    The anchor scan finds a predicate's anchors through ``relationships.<P>.cue_fold`` under surface v2
    (``anchor_scanner._scan_for_anchors`` → ``surface.dispatch.compile_anchor_keywords`` / ``anchor_matches_v2``).
    This window then looked for the cue by exact lower-cased text only, so a hit the fold found ("competed with"
    for the anchor "competes with" under ``[lemma]``) was refused ``no_licensing_cue``. The same two dispatch
    functions match the cues here, so the scan and the licence read one fold. Empty under surface v1, without a
    predicate, or when the predicate's fold is ``exact`` alone (the exact lower-cased match below already decides
    those, and an exact fold must leave every admission byte-identical)."""
    from kgspin_core.surface import dispatch as _surface
    from kgspin_core.surface.folds import FoldSet

    run = _surface.active()
    if run is None or not predicate or not cues or run.cue_fold(str(predicate)).kinds == FoldSet().kinds:
        return []
    compiled, entries = _surface.compile_anchor_keywords(run, [(str(c), str(predicate), None) for c in cues])
    return [(start, end, kw) for start, end, kw, _p, _c, _f in
            _surface.anchor_matches_v2(run, sentence, compiled, entries)]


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


# ---------------------------------------------------------------------------
# The admission decision
# ---------------------------------------------------------------------------


def admit_relationship(
    *,
    sentence: str,
    subject_text: str,
    object_text: str,
    cues: Sequence[str],
    policy: LicensingWindowPolicy,
    predicate: Optional[str] = None,
    seat_spans: Optional[dict] = None,
    evidence_at: Optional[int] = None,
    list_cue_at: Optional[int] = None,
) -> LicensingVerdict:
    """Admit or refuse a relationship on licensing-window grounds.

    Returns :data:`ADMITTED` unchanged whenever the lever is off.

    WHERE THE ENDPOINTS STAND (an endpoint not found AS WRITTEN once made the lever pass the edge, so a verdict
    turned on spelling — "Company X Inc." recorded, "Company X" written).
    All offsets are sentence-relative:

    * ``list_cue_at`` — the edge was formed from a cue's LIST (a ``list_id`` edge: registrant-to-member or a member
      pair). The list belongs to the cue's clause whatever ":" or ";" stands between them, so both endpoints are
      judged in the clause holding the governing cue;
    * ``seat_spans`` — ``{"subject": (a, b) | None, "object": (a, b) | None}``, the producer's recorded seat
      positions; ``None`` is an UNWRITTEN seat (the registrant put into an empty seat);
    * otherwise each endpoint is found as written.

    An endpoint with no position (unwritten, or not found) stands in the clause of the other; with neither placed,
    both stand at ``evidence_at`` (the edge's own evidence span). Nothing placed at all is
    :data:`ENDPOINT_UNLOCATED_REASON` — never a pass by default.
    """
    if not policy.enabled or not sentence:
        return ADMITTED

    text_lower = lower_in_place(sentence)
    clauses = split_clauses(sentence, policy)
    if not clauses:
        return ADMITTED
    if list_cue_at is not None and 0 <= int(list_cue_at) < len(sentence):
        subj_spans = obj_spans = [(int(list_cue_at), int(list_cue_at) + 1)]
    else:
        if seat_spans is not None:
            # a recorded span outside this sentence (a record continued past a line break) places nothing here
            def _here(span):
                return [tuple(span)] if span and span[0] is not None and 0 <= int(span[0]) < len(sentence) else []
            subj_spans = _here(seat_spans.get("subject"))
            obj_spans = _here(seat_spans.get("object"))
        else:
            subj_spans = _find_spans(text_lower, lower_in_place((subject_text or "").strip()))
            obj_spans = _find_spans(text_lower, lower_in_place((object_text or "").strip()))
        if not subj_spans and not obj_spans:
            if evidence_at is None or not 0 <= int(evidence_at) < len(sentence):
                return LicensingVerdict(False, ENDPOINT_UNLOCATED_REASON)
            subj_spans = obj_spans = [(int(evidence_at), int(evidence_at) + 1)]
        subj_spans = subj_spans or obj_spans
        obj_spans = obj_spans or subj_spans

    cue_list = [str(c).strip().lower() for c in (cues or ()) if str(c).strip()]
    folded = _folded_cue_spans(sentence, cue_list, predicate) if cue_list else []

    def _clause_of(span):
        for start, end in clauses:
            if start <= span[0] < end:
                return (start, end)
        return None

    shared = []
    for s in subj_spans:
        s_clause = _clause_of(s)
        if s_clause is None:
            continue
        for o in obj_spans:
            if _clause_of(o) == s_clause:
                shared.append(s_clause)
    if not shared:
        if policy.refuse_cross_clause:
            return LicensingVerdict(False, CROSS_CLAUSE_REASON)
        return ADMITTED

    # A cue inside a shared clause, not under inversion, licenses the fact.
    inverted_marker = None
    saw_cue = False
    for start, end in shared:
        clause_lower = text_lower[start:end]
        for cue in cue_list:
            for c_start, _c_end in _find_spans(clause_lower, cue):
                saw_cue = True
                marker = is_inverted(clause_lower, c_start, policy)
                if marker is None:
                    return LicensingVerdict(True, "admitted", cue)
                inverted_marker = marker
        # The cues the predicate's cue_fold finds (empty unless the fold is wider than exact).
        for f_start, _f_end, cue in folded:
            if start <= f_start < end:
                saw_cue = True
                marker = is_inverted(clause_lower, f_start - start, policy)
                if marker is None:
                    return LicensingVerdict(True, "admitted", cue)
                inverted_marker = marker

    if saw_cue:
        # Every cue occurrence in every shared clause was inverted.
        return LicensingVerdict(False, INVERTED_CUE_REASON, inverted_marker)
    if policy.require_cue_in_clause and cue_list:
        return LicensingVerdict(False, NO_LICENSING_CUE_REASON)
    return ADMITTED


__all__ = [
    "ADMITTED",
    "BLOCK",
    "LicensingWindowError",
    "REQUIRED_WINDOW",
    "CROSS_CLAUSE_REASON",
    "COLLIDING_CUE_WINDOW_KEY",
    "CUE_WINDOW_KEY",
    "CUE_WINDOW_SCHEMA_MIN",
    "DEFAULT_INVERSION_LOOKBACK_TOKENS",
    "LEGACY_CUE_WINDOW_KEY",
    "HARD_BOUNDARY_CHARS",
    "INVERTED_CUE_REASON",
    "ENDPOINT_UNLOCATED_REASON",
    "LicensingVerdict",
    "LicensingWindowPolicy",
    "NO_LICENSING_CUE_REASON",
    "REFUSED_BOUNDARY_BLOCK",
    "REFUSED_BOUNDARY_PUNCTUATION",
    "admit_relationship",
    "is_inverted",
    "licensing_clause_window_enabled",
    "policy_from_bundle",
    "split_clauses",
]
