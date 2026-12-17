"""Shared helpers for agentic extraction: JSON repair, parse, schema enforce.

RE-HOMED from
``execution.extractors._agentic_helpers``. It was the ONE module in the
``execution.extractors`` package the v6.3 flow engine actually needs —
``flow.agentic_bindings`` imports ``parse_entities_and_rels`` and
``parse_entities_rels_map`` from it — so the package could not be deleted
around it. Moving it out is what let the package go; the module itself is
unchanged apart from this docstring.

SIX BUNDLE-READING HELPERS DELETED, and
the reason matters. ``conceptual_nouns_from_bundle``,
``build_entity_types_block``, ``build_relationship_types_block``,
``build_valid_entity_types``, ``build_type_hierarchy``, ``types_compatible`` and
``enforce_schema`` between them held EIGHT defaulted reads of legacy bundle
fields — ``entity_constraints``, ``entity_parent_types`` (x3),
``type_semantic_definitions`` (x2), ``relationship_constraints``,
``relationship_equivalents``. The v6.3 compiled artifact declares none of them,
so ``NativeBundle`` serves none of them, so every one of those reads took its
hardcoded default on every run of the engine we ship.

They are deleted rather than converted because they had NO CALLER: the two names
this module exists for are the two the docstring above already names. The
flow-engine ``enforce_schema`` binding is a DIFFERENT function
(``flow/agentic_bindings.py:396``) that never called this one. Deleting a
callerless helper is byte-identical by construction, which is the bar AC-3 sets.

``_CONCEPTUAL_NOUNS`` stays: it is the wave-1 evacuation's proof marker (an
EMPTY frozenset where a finance gazetteer used to be), pinned by
``tests/architecture/test_no_hardcoded_domain_gazetteers_20260810.py``. What
went with the reader is the claim that a bundle could refill it.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# EVACUATED (domain evacuation). This was a SECOND, independent copy of the finance conceptual-noun
# gazetteer — "goodwill", "amortization", "receivables", "payables",
# "impairment", "restructuring", … — filtering the agentic analyst's entity
# output. The entity_filters copy went first; this one
# is the same leak in the same wave, so it goes with it rather than being
# left behind as the surviving instance.
#
# Core default is now EMPTY, and
# there is no reader left to refill it:
# ``conceptual_nouns_from_bundle`` read ``entity_constraints.conceptual_noun_
# blocklist``, a legacy bundle field the v6.3 artifact does not declare, and it
# had no caller. The constant stays as the EVACUATION MARKER the wave-1 gate
# asserts against — an empty set where a finance gazetteer used to be. If the
# blocklist is wanted back it is a v6.3 schema key first, read through a
# ``NativeBundle`` accessor, not a default this module supplies.
_CONCEPTUAL_NOUNS: frozenset = frozenset()


def clean_json(text: str) -> str:
    if not text:
        return text
    stripped = text.strip()
    if stripped.startswith("```"):
        first_nl = stripped.find("\n")
        if first_nl >= 0:
            stripped = stripped[first_nl + 1:]
        if stripped.endswith("```"):
            stripped = stripped[:-3]
    return stripped.strip()


def parse_entities_and_rels(text: str) -> Dict[str, Any]:
    """Parse a ``{"entities": [...], "relationships": [...]}`` JSON
    body with a lenient regex fallback for truncated responses."""
    cleaned = clean_json(text)
    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            return {"entities": [], "relationships": []}
        return {
            "entities": parsed.get("entities", []) or [],
            "relationships": parsed.get("relationships", []) or [],
        }
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return {
                    "entities": parsed.get("entities", []) or [],
                    "relationships": parsed.get("relationships", []) or [],
                }
            except json.JSONDecodeError:
                pass
        return {"entities": [], "relationships": []}


def parse_entities_rels_map(text: str) -> Dict[str, Any]:
    """Variant that also extracts ``updated_entity_map`` for analyst.

    Always returns a dict: top-level JSON of any other shape (a bare
    list, string, number) is non-conforming analyst output and maps to
    the empty fallback instead of leaking to callers.
    """
    fallback = {"entities": [], "relationships": [], "updated_entity_map": []}
    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                parsed = json.loads(match.group())
        except Exception as exc:
            logger.warning(
                "agentic JSON fallback parse failed (%s: %s); "
                "returning empty result",
                type(exc).__name__, exc,
            )
    if not isinstance(parsed, dict):
        return fallback
    return parsed


def macro_chunk(
    text: str,
    max_chunk_chars: int,
    overlap_fraction: float,
) -> list[dict]:
    """Paragraph-aware chunker with proportional overlap."""
    paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    if not paragraphs:
        return [{"text": text, "chunk_id": "chunk_0"}]

    total_len = sum(len(p) for p in paragraphs)
    if total_len == 0:
        return [{"text": text, "chunk_id": "chunk_0"}]

    num_chunks = max(1, (total_len + max_chunk_chars - 1) // max_chunk_chars)
    chunk_size = total_len // num_chunks
    overlap_size = int(chunk_size * overlap_fraction)

    chunks: list[dict] = []
    current_text: list[str] = []
    current_len = 0
    chunk_idx = 0

    for para in paragraphs:
        current_text.append(para)
        current_len += len(para)

        if current_len >= chunk_size:
            chunks.append({
                "text": "\n\n".join(current_text),
                "chunk_id": f"chunk_{chunk_idx}",
            })
            chunk_idx += 1

            overlap_text: list[str] = []
            overlap_len = 0
            for p in reversed(current_text):
                if overlap_len + len(p) > overlap_size:
                    break
                overlap_text.insert(0, p)
                overlap_len += len(p)

            current_text = overlap_text
            current_len = overlap_len

    if current_text:
        chunks.append({
            "text": "\n\n".join(current_text),
            "chunk_id": f"chunk_{chunk_idx}",
        })

    return chunks


# ---------------------------------------------------------------------------
# The evidence an agentic relation asserts, and its verdict.
#
# The model's reply may carry, per relation, ``evidence`` as a bare quote (the
# ``evidence_required`` schema's string) or as an object ``{quote?, char_start?,
# char_end?}`` with positions into the window it was shown; per entity,
# ``evidence: {surface_start?, surface_end?}``. The engine authors no prompt
# text for these: the keys are declared in ``kgspin_core.prompting.schemas``
# (``RELATION_EVIDENCE_KEYS`` / ``ENTITY_EVIDENCE_KEYS``) and read here.
#
# Every relation the agentic flow returns is validated before it leaves the
# engine. The verdict rides on the edge under ``metadata.evidence_validation``
# until interface 0.46.0 gives evidence provenance its own fields; an
# ``unverified`` edge is KEPT — the verdict is what makes it honest.
# ---------------------------------------------------------------------------

#: The edge-record key the verdict rides under (inside ``metadata``) until
#: interface 0.46.0's evidence-provenance fields land; then it moves there.
EVIDENCE_VALIDATION_KEY = "evidence_validation"
#: The per-edge ledger mechanism.
EVIDENCE_VALIDATED_MECHANISM = "evidence_validated"


#: What ``admit``'s
#: provenance invariant does with an edge that carries an evidence verdict and
#: whose ``evidence`` string is not in the text of record. ``keep`` (default):
#: the edge passes, flagged by its verdict; ``drop``: the not-in-text refusal, as
#: before. Read from the CALLER's run services under this key — a bundle home
#: would be a v6.3 schema key first (blueprint), not a default core supplies.
EVIDENCE_POLICY_SERVICE = "evidence_policy"
EVIDENCE_POLICY_MECHANISM = "evidence_policy"
POLICY_KEEP = "keep"
POLICY_DROP = "drop"
EVIDENCE_POLICIES = (POLICY_KEEP, POLICY_DROP)


def resolve_evidence_policy(services: Mapping[str, Any]) -> Tuple[str, str]:
    """``(policy, source)``: the caller's ``evidence_policy`` service, or
    ``keep`` by default. Any other value is refused by name — a typo must not
    silently pick a side."""
    if EVIDENCE_POLICY_SERVICE not in services or services.get(EVIDENCE_POLICY_SERVICE) is None:
        return POLICY_KEEP, "default"
    value = str(services.get(EVIDENCE_POLICY_SERVICE)).strip().lower()
    if value not in EVIDENCE_POLICIES:
        raise ValueError(
            f"evidence_policy {services.get(EVIDENCE_POLICY_SERVICE)!r} is not one of "
            f"{list(EVIDENCE_POLICIES)}: `keep` passes an "
            f"agentic edge whose evidence is not in the text, flagged by its verdict; `drop` refuses it")
    return value, "caller"


def relation_evidence_assertion(rel: Mapping[str, Any]) -> Dict[str, Any]:
    """The evidence a relation record asserts, as the validator's mapping.

    A string is a quote; a mapping contributes only the declared keys; anything
    else (absent, a number, a list) asserts nothing."""
    from kgspin_core.prompting.schemas import RELATION_EVIDENCE_KEYS

    raw = rel.get("evidence")
    if isinstance(raw, str):
        return {"quote": raw} if raw.strip() else {}
    if isinstance(raw, Mapping):
        return {k: raw[k] for k in RELATION_EVIDENCE_KEYS if k in raw and raw[k] is not None}
    return {}


#: How :func:`evidence_window` placed a payload's window in the layout text.
WINDOW_NUMBERED = "numbered_sentences"   # the numbered sentences the model was shown
WINDOW_EXACT = "exact"                   # chunk_text is the layout text at chunk_start
WINDOW_CHUNK_OFFSETS = "chunk_offsets"   # a flow chunk, placed by its offset map (A3)
WINDOW_CHUNK_ONLY = "chunk_only"         # no layout placement: the chunk is its own text


def payload_window(payload: Mapping[str, Any], prepared_text: str) -> Tuple[str, Optional[Tuple[int, int]]]:
    """The prepared text and the ``[start, end)`` window of it one payload's
    model was shown.

    A payload's ``chunk_text`` is an exact substring of the layout text at
    ``chunk_start`` (pinned by the prompting tests); when it is not — or the
    layout text is absent — the window text ITSELF is the prepared text, so a
    position is never read against text the model did not see."""
    text, window, _ = evidence_window(payload, prepared_text)
    return text, window


def evidence_window(payload: Mapping[str, Any], prepared_text: str, *,
                    chunk_offsets: Optional[Sequence[Sequence[int]]] = None
                    ) -> Tuple[str, Optional[Tuple[int, int]], str]:
    """``(text, window, basis)``: the text a payload's evidence is validated against,
    the ``[start, end)`` of it the model was shown, and how that was decided.

    In order:

    1. ``numbered_sentences`` — the payload records the layout span of the
       sentences it showed (``shown_span``); the window is that span.
    2. ``exact`` — ``chunk_text`` is the layout text at ``chunk_start``.
    3. ``chunk_offsets`` (A3) — a flow chunk joins its sentences with one space
       so it is not a substring wherever the layout had other
       whitespace between them; its offset map places it EXACTLY, and the window
       is the layout span from its first sentence's start to its last's end.
       The match is not relaxed: the validator's own normalisation is what lets
       a quote copied from the joined text meet the layout's whitespace.
    4. ``chunk_only`` — nothing places it; the chunk ITSELF is the text, so a
       position is never read against text the model did not see.
    """
    chunk = str(payload.get("chunk_text") or "")
    span = payload.get("shown_span")
    if prepared_text and payload.get("chunk_layout") == WINDOW_NUMBERED and span:
        lo, hi = int(span[0]), int(span[1])
        if 0 <= lo < hi <= len(prepared_text):
            return prepared_text, (lo, hi), WINDOW_NUMBERED
    try:
        start = int(payload.get("chunk_start") or 0)
    except (TypeError, ValueError):
        start = -1
    if prepared_text and start >= 0 and prepared_text[start:start + len(chunk)] == chunk:
        return prepared_text, (start, start + len(chunk)), WINDOW_EXACT
    if prepared_text and chunk_offsets:
        lo = int(chunk_offsets[0][1])
        hi = int(chunk_offsets[-1][1]) + int(chunk_offsets[-1][2])
        if 0 <= lo < hi <= len(prepared_text):
            return prepared_text, (lo, hi), WINDOW_CHUNK_OFFSETS
    return chunk, None, WINDOW_CHUNK_ONLY


def _chunk_to_layout(chunk_offsets: Sequence[Sequence[int]], at: int, length: int) -> Optional[int]:
    """A chunk-relative offset as a layout offset through the chunk's offset map
    (``(chunk_rel, layout_start, length)`` per sentence); ``None`` for a span that
    straddles a join (it has no contiguous layout span)."""
    for rel, doc, span_len in reversed(chunk_offsets):
        if at >= rel:
            return doc + (at - rel) if (at - rel) + length <= span_len else None
    return None


def window_assertion(assertion: Mapping[str, Any], payload: Mapping[str, Any], text: str,
                     window: Optional[Tuple[int, int]], basis: str, *,
                     chunk_offsets: Optional[Sequence[Sequence[int]]] = None) -> Dict[str, Any]:
    """The assertion in the validator's coordinates: positions relative to ``window``.

    * ``numbered_sentences``: ``{sentence_index, char_start, char_end}`` are offsets
      inside the numbered sentence AS SHOWN; they map to layout offsets through
      :func:`kgspin_core.prompting.numbered.sentence_positions`. A sentence the
      window did not show, or offsets that do not fit it, become a span just past
      the window's end — the model asserted a position outside what it saw, and
      the validator's bounds check says so (``position_out_of_bounds``, or the
      quote governs). Nothing is guessed or clamped.
    * ``chunk_offsets``: chunk-relative positions map through the offset map.
    * otherwise the positions are already window-relative.

    ``sentence_index`` never reaches the validator (it has no meaning there)."""
    out = {k: v for k, v in assertion.items() if k != "sentence_index"}
    # a sentence number with no offsets asserts no position (the quote alone governs)
    has_positions = any(assertion.get(k) is not None for k in ("char_start", "char_end"))
    if not has_positions or window is None or basis not in (WINDOW_NUMBERED, WINDOW_CHUNK_OFFSETS):
        return out
    lo, hi = window
    past = (hi - lo, hi - lo + 1)
    mapped: Optional[Tuple[int, int]] = None
    if basis == WINDOW_NUMBERED:
        from kgspin_core.prompting.numbered import numbered_lookup, sentence_positions
        index = assertion.get("sentence_index")
        shown = numbered_lookup(payload.get("shown_sentences") or ())
        if isinstance(index, int) and not isinstance(index, bool) and index in shown:
            s, e = shown[index]
            mapped = sentence_positions(text[s:e], s, assertion.get("char_start"), assertion.get("char_end"))
    else:
        a, b = assertion.get("char_start"), assertion.get("char_end")
        if (isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool) and not isinstance(b, bool)
                and 0 <= a < b):
            doc = _chunk_to_layout(chunk_offsets or (), a, b - a)
            mapped = None if doc is None else (doc, doc + (b - a))
    a, b = (mapped[0] - lo, mapped[1] - lo) if mapped is not None else past
    out["char_start"], out["char_end"] = a, b
    return out


def validate_agentic_relation(assertion: Mapping[str, Any], prepared: Any, *,
                              window: Optional[Tuple[int, int]],
                              subject_surface: str, object_surface: str,
                              cues: Sequence[Any] = ()) -> Any:
    """Run the deterministic validator for one agentic relation.

    ``prepared`` is a :class:`kgspin_core.evidence.PreparedText` built once
    per document. Returns the :class:`kgspin_core.evidence.EvidenceVerdict`."""
    from kgspin_core.evidence import validate_evidence

    return validate_evidence(assertion, prepared, subject_surface=subject_surface,
                             object_surface=object_surface, cues=tuple(cues), window=window)


def cue_surfaces(cue_set: Any) -> Tuple[Tuple[str, bool], ...]:
    """A compiled bundle cue set's ``(spelling, stem)`` pairs, in declared
    order, each alternative of an ``a|b`` cue on its own, ``stem`` as the cue
    declares it (a spelling declared twice is stemmed when either declaration
    is). ``None`` (no cues declared) -> ()."""
    if cue_set is None:
        return ()
    out: Dict[str, bool] = {}
    for token in getattr(cue_set, "tokens", ()) or ():
        stem = bool(getattr(token, "stem", False))
        for alt in str(getattr(token, "token", "") or "").split("|"):
            alt = alt.strip()
            if alt:
                out[alt] = out.get(alt, False) or stem
    return tuple(out.items())


__all__ = [
    "EVIDENCE_POLICIES",
    "EVIDENCE_POLICY_MECHANISM",
    "EVIDENCE_POLICY_SERVICE",
    "POLICY_DROP",
    "POLICY_KEEP",
    "resolve_evidence_policy",
    "EVIDENCE_VALIDATED_MECHANISM",
    "EVIDENCE_VALIDATION_KEY",
    "cue_surfaces",
    "evidence_window",
    "payload_window",
    "window_assertion",
    "WINDOW_CHUNK_OFFSETS",
    "WINDOW_CHUNK_ONLY",
    "WINDOW_EXACT",
    "WINDOW_NUMBERED",
    "relation_evidence_assertion",
    "validate_agentic_relation",
    "_CONCEPTUAL_NOUNS",
    "clean_json",
    "parse_entities_and_rels",
    "parse_entities_rels_map",
    "macro_chunk",
]
