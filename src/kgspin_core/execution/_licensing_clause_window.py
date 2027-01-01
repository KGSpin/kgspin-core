"""The licensing-cue clause window: does a trigger word license THIS reading?

THE MECHANIC
------------
A relationship's trigger being *somewhere in the sentence* is not evidence that it licenses THESE two endpoints. A
reading a trigger word formed loses its licence, in order:

1. ``cross_clause`` — the endpoints do not share a clause;
2. ``no_licensing_cue`` — they share a clause, but the reading's own trigger is not inside it.

A contrast phrase takes no licence: what it introduces is read from the parse, and it denies exactly that
(``flow/_contrast``).

This module holds the clause cut and the declared settings. The question itself is asked per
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

CONFIG — ``precision.licensing_cue``
------------------------------------
``clause_separators``, ``inversion_cues`` and ``contrast_weight`` are facts of the language and stand in
``relationship_defaults`` alone; a relationship may write the other four itself.

``window``                     str, must be ``clause``; any other value FAILS LOUD
``clause_separators``          list[str] — subordinators; bundle CONTENT.
                               ``and``/``or``/``nor``/``,`` are refused unless
                               ``bare_and_is_a_boundary`` is explicitly true.
``bare_and_is_a_boundary``     bool — the §4.1 risk note as a dial
``inversion_cues``             list[str] — negation/contrast phrases; bundle CONTENT. Each denies the words it
                               introduces, for every reading (``flow/_contrast``); empty: no contrast is read
``require_cue_in_clause``      bool — the ``no_licensing_cue`` arm
``refuse_cross_clause``        bool — the ``cross_clause`` arm
``contrast_weight``            number >= 0 — what a contrast across a reading takes off its worth
``weight``                     number >= 0 — what a lost licence takes off the reading's worth; 0: no licence is asked.
                               ``refuse``: the reading is taken to 0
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

from ._native_precision import HARD_BOUNDARY_CHARS
from ._native_precision import edge_precision_block as _precision_block

#: C0b candidate-trace reason codes for the two refusals.
CROSS_CLAUSE_REASON = "cross_clause"
NO_LICENSING_CUE_REASON = "no_licensing_cue"
#: Markers that may NEVER be a clause boundary, whatever the bundle says: the pack's ``list_delimiters`` block, read
#: whole (vocabulary review R2, rule 3), plus the comma (punctuation, not vocabulary). The diagnosis'
#: §4.1 risk note in executable form: crossing these kills true object conjunctions. The block lacks ``nor`` (lost:
#: a bundle may now declare it a boundary) and adds ``as well as``, ``plus``, ``versus``, ``vs``.
REFUSED_BOUNDARY_BLOCK = "list_delimiters"
REFUSED_BOUNDARY_PUNCTUATION = frozenset({","})

#: ``HARD_BOUNDARY_CHARS`` — punctuation that always ends a clause, a comma
#: deliberately absent — is imported from its one home, ``_native_precision``
#: (shared with span completion), and re-exported here.

#: The only ``window`` this module implements.
REQUIRED_WINDOW = "clause"

#: The block name inside ``entity_constraints.precision_pass``.
BLOCK = "licensing_cue_windows"


class LicensingWindowError(ValueError):
    """The bundle asked for a window shape this module does not implement."""


@dataclass(frozen=True)
class LicensingWindowPolicy:
    """The compiled, immutable form of the bundle's lever-3 config."""

    boundary_markers: frozenset = frozenset()
    inversion_markers: tuple = ()
    require_cue_in_clause: bool = True
    refuse_cross_clause: bool = True
    #: What a contrast across a reading takes off its worth.
    contrast_weight: float = 0.0
    #: What a lost licence takes off a reading's worth; None: the reading is taken to 0.
    weight: Optional[float] = 0.0

    @property
    def asks_licence(self) -> bool:
        """Can a lost licence cost a reading anything? Where it cannot, none is asked."""
        return self.weight != 0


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


def _weight(bundle: Any, predicate: Optional[str], block: dict, key: str) -> Optional[float]:
    """The declared price of a lost licence (``weight``) or of a contrast, or None where the bundle writes ``refuse``."""
    value = block.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
        raise LicensingWindowError(f"{bundle.precision_key(predicate, f'licensing_cue.{key}')} is {value!r}; it is a "
                                   f"number of 0 or more.")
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

    if not block:
        return LicensingWindowPolicy()              # a predicate the bundle does not hold

    markers = set(_lowered_tuple(block.get("clause_separators")))
    if markers and not block["bare_and_is_a_boundary"]:
        # The §4.1 risk note, enforced: a list word is never a boundary
        # unless the bundle says so in the field built to be noticed.
        markers -= REFUSED_BOUNDARY_PUNCTUATION | {
            w.strip().lower() for w in bundle.lists.require(
                REFUSED_BOUNDARY_BLOCK, reader="licensing_clause_window")}

    return LicensingWindowPolicy(
        boundary_markers=frozenset(markers),
        inversion_markers=_lowered_tuple(block.get("inversion_cues")),
        require_cue_in_clause=bool(block["require_cue_in_clause"]),
        refuse_cross_clause=bool(block["refuse_cross_clause"]),
        contrast_weight=_weight(bundle, predicate, block, "contrast_weight") or 0.0,
        weight=_weight(bundle, predicate, block, "weight"),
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


__all__ = [
    "BLOCK",
    "LicensingWindowError",
    "REQUIRED_WINDOW",
    "CROSS_CLAUSE_REASON",
    "HARD_BOUNDARY_CHARS",
    "LicensingWindowPolicy",
    "NO_LICENSING_CUE_REASON",
    "REFUSED_BOUNDARY_BLOCK",
    "REFUSED_BOUNDARY_PUNCTUATION",
    "policy_from_bundle",
    "split_clauses",
]
