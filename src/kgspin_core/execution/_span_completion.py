"""Lever 1 — span completion

THE MECHANIC
------------
Extend an emitted endpoint rightward across the type's declared designators only (``Kestrow`` -> ``Kestrow, Inc.``).
The walk itself is the surface layer's (``surface/bounds.SpanBounds``, reached through
``surface/dispatch.complete_span``); this module holds its policy and the runs other entities claim.

ANCHORING
---------
* the search window is the **evidence sentence**, never the document; and
* when the caller can supply the emitted span's character offset, the extension is **anchored at that offset**, but
  only after the offset is verified against the source (``source[start:end] == surface``). An entity's offsets are
  chunk-local at backend emission and document-global after aggregation, and their default ``0`` is
  indistinguishable from "unset", so an unverified offset is refused rather than trusted.

When no verified anchor is available the search runs, and an **ambiguous** result (two distinct completions in the
sentence) keeps the surface rather than guessing between them.

THE SAFETY CONSTRAINTS
----------------------
Over-extension fabricates a surface the document does not contain, which is worse than truncation:

* **never across an enumeration comma** — the only comma crossed is one immediately followed by a designator;
* **never across a sentence boundary** or into a parenthetical;
* **never across a function word** (the pack's ``function_words``), whatever the bundle says;
* **never into another emitted entity**. A caller that holds the document's other entities passes their claimed runs
  (``SiblingClaim``) and the walk stops at the first token that starts one, whatever its type.
  The stop is reported (``SpanCompletion.stopped_by``), so it is recorded, not silent.

CONFIG — ``ontology.<T>``
-------------------------
``span_completion``                        ``enabled`` | ``disabled``
``span_completion_max_extension_tokens``   int; written wherever ``span_completion`` is ``enabled``

The designators are the language pack's ``corporate_legal_forms``, the one legal-form list. The safety rules above are
not settings.

THE FUNCTION IS THE PIPELINE'S
-----------------------------------------------------------------------------------
The type's setting ARMS the lever; ``admit``'s ``span_completion_fn`` knob chooses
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

from ._word_edges import lower_in_place

#: The pack block whose words may never be crossed: ``function_words``, read whole (vocabulary review R3, rule 3). Crossing ``and`` is how an
#: enumeration becomes one fabricated name. The block lacks ``but`` and ``nor`` (lost) and adds the determiners and
#: prepositions (the walk now stops at them): measured by the pass.
REFUSED_WORDS_BLOCK = "function_words"

#: The reason a walk stopped short of what the capitalised run
#: allowed: the next token belongs to another emitted entity.
SIBLING_ENTITY_STOP = "sibling_entity"

#: Why a completion ended without a walk, recorded on the endpoint's provenance (``completion.stop_reason``); a walk's
#: own reasons are ``surface/bounds``'s.
STOP_LEVER_OFF = "lever_off"
STOP_NOT_IN_SOURCE = "not_in_source"
STOP_AMBIGUOUS = "ambiguous"
STOP_IDENTITY_FN = "identity_fn"
#: the caller's ``maker_retaining`` split-lead rule kept the lead (``admit``)
STOP_SPLIT_LEAD = "split_lead"


@dataclass(frozen=True)
class SpanCompletionPolicy:
    """The compiled, immutable form of a type's lever-1 settings."""

    enabled: bool
    #: ``None`` only where the lever is off, and nothing walks
    max_extension_tokens: Optional[int] = None
    corporate_designators: frozenset = frozenset()
    #: R3: the pack's ``function_words``, lower-cased; read when the lever is enabled (``policy_from_bundle``)
    refused_words: frozenset = frozenset()


# ---------------------------------------------------------------------------
# Config plumbing
# ---------------------------------------------------------------------------
# The settings are PER TYPE: completing a company's name to its legal form is right, and doing it to a surname is wrong.


def span_completion_enabled(bundle: Any, type_name: Optional[str] = None) -> bool:
    """The lever-1 master gate.

    ``type_name=None`` is unarmed by design: span completion REWRITES a
    surface, and rewriting on the strength of a type nobody has settled would
    put the completed form into identity, dedupe and alias registration on
    evidence that has not been adjudicated.
    """
    from ._native_precision import span_completion_for_type

    return span_completion_for_type(bundle, type_name)


def policy_from_bundle(bundle: Any, type_name: Optional[str] = None) -> SpanCompletionPolicy:
    """The lever-1 policy of one type. Off: nothing else is read, because nothing walks."""
    if not span_completion_enabled(bundle, type_name):
        return SpanCompletionPolicy(enabled=False)
    return SpanCompletionPolicy(
        enabled=True,
        max_extension_tokens=bundle.ontology[type_name].span_completion_max_extension_tokens,
        # The one legal-form list (`corporate_legal_forms`, `surface/legal_forms.py`), under its one key, the key every
        # designator comparison uses.
        corporate_designators=bundle.lists.require("corporate_legal_forms", reader="span_completion").keys(),
        # R3: the words a walk never crosses, read where the lever runs, never as empty
        refused_words=frozenset(w.strip().lower() for w in bundle.lists.require(
            REFUSED_WORDS_BLOCK, reader="span_completion")),
    )


# ---------------------------------------------------------------------------
# The runs other emitted entities claim
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SiblingClaim:
    """A character run of the source that ANOTHER emitted entity claims.

    ``start``/``end`` index the same text the walk reads. ``type_name`` is the
    sibling's settled type, or ``None``, for the record.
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

    ``stop_reason`` (the SpanBounds cut reason, or why no walk ran), ``marked_span`` (the occurrence read) and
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
    low = lower_in_place(source)
    for surface, type_name in siblings:
        text = str(surface or "").strip()
        if not text or lower_in_place(text) not in low:
            continue
        for start, end in _occurrences(low, lower_in_place(text)):
            out.append(SiblingClaim(start, end, type_name, text))
    for start, end, type_name in spans:
        if 0 <= start < end <= len(source):
            out.append(SiblingClaim(start, end, type_name, source[start:end]))
    return tuple(out)


# ---------------------------------------------------------------------------
# The extension mechanic
# ---------------------------------------------------------------------------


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
    not verbatim in the source, nothing extends or the completion is
    ambiguous. The completed surface is ALWAYS either the input surface or a
    verbatim substring of ``source_text``. Runs inside a surface run
    (``surface/dispatch.bind``), as every flow does.

    ``claims`` are the runs other emitted entities hold in ``source_text``
    (:func:`sibling_claims`), or a zero-argument callable returning them. A
    walk stops before a token one of them claims, and ``stopped_by`` says so.
    An occurrence a sibling stopped before it extended at all ATTESTS the
    surface as written, so it joins the candidate set as the surface itself.
    """
    if not policy.enabled:
        return SpanCompletion(surface, stop_reason=STOP_LEVER_OFF)
    if not surface or not source_text:
        return SpanCompletion(surface, stop_reason=STOP_NOT_IN_SOURCE)

    anchor = verified_anchor(source_text, surface, char_start, char_end)
    occurrences = [anchor] if anchor is not None else _occurrences(source_text, surface)
    from kgspin_core.surface import dispatch as _surface
    detail: dict = {}
    done, by, at = _surface.complete_span(
        _surface.bound(), surface, source_text, anchor=anchor, occurrences=occurrences,
        designators=tuple(policy.corporate_designators),
        siblings=[(c.start, c.end, c.type_name) for c in (claims() if callable(claims) else claims)],
        max_added_tokens=policy.max_extension_tokens, detail=detail,
        refused=tuple(sorted(policy.refused_words)))
    return SpanCompletion(done, stopped_by=by, stopped_at=at, stop_reason=detail.get("stop_reason"),
                          marked_span=detail.get("marked_span"), extended_span=detail.get("extended_span"))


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
    "COMPLETION_FNS",
    "REFUSED_WORDS_BLOCK",
    "SIBLING_ENTITY_STOP",
    "STOP_NOT_IN_SOURCE",
    "STOP_SPLIT_LEAD",
    "SiblingClaim",
    "SpanCompletion",
    "SpanCompletionPolicy",
    "complete_surface",
    "completion_fn",
    "extend_surface",
    "keep_surface",
    "policy_from_bundle",
    "sibling_claims",
    "span_completion_enabled",
    "verified_anchor",
]
