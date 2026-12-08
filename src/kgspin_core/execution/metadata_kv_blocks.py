"""Key-value metadata → sentence normalization (generic, domain-blind).

The F1 forensics
(kgspin-blueprint clinical fingerprints, finding 3)
pinned the failure: the sentence-scoped fan-out cannot bind entities
scattered across STRUCTURED metadata — "Sponsor: Sanofi" on one line, a
condition list on another, the intervention only in the title. The entities
are never co-located with a relationship anchor, so nothing binds.

This is the layout-normalization sibling of ``signature_blocks`` (the
Round-G ``/s/`` / director-block / officer-bio shapes) and the document
parser's table-to-sentence pass: it detects ``Key: Value`` metadata lines
STRUCTURALLY and emits a parseable synthetic sentence per value, so the
already-activated typer + matcher can reach the surface in a clean,
window-local sentence.

DOMAIN-BLIND (vp-eng MAJOR amendment 2, BINDING): core implements a generic
``Key: Value`` block mechanic ONLY. It assigns NO entity types and NO
relationship predicate ids and hardcodes NO key names. The BUNDLE declares
the key vocabulary and the synthetic-sentence template per key (the
``entity_subtype_promotions`` precedent — bundle-declared vocabulary driving
a generic core mechanic). A clinical bundle maps ``Sponsor`` / ``Conditions``;
a financial bundle could map ``Auditor`` / ``Segments``; core never names any
of them. Empty template map ⇒ zero scans, byte-identical text.

ReDoS-safe (vp-eng condition, re-affirmed every layout sprint): NO regex at
all. Detection is anchored ``str``-prefix matching on a normalized key set
plus bounded ``str.split`` — a single linear pass with no backtracking.

Template contract (per declared key):

    Sponsor:
      template: "{value} is the sponsor of the study."
    Conditions:
      template: "{value} is a medical condition studied in the trial."
      split: [",", ";"]

``{value}`` is the only substitution. ``split`` (optional) lists literal
delimiters; a value is split on ANY of them and one sentence is emitted per
non-empty part (the "Conditions: A, B; C" → three sentences case). A template
with no ``{value}`` placeholder, or a malformed entry, is skipped defensively.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Tuple

from .signature_blocks import _apply_insertions

logger = logging.getLogger(__name__)

__all__ = [
    "normalize_metadata_kv_blocks",
    "extract_metadata_kv_sentences",
    "build_kv_template_index",
]

# Bounds — a metadata VALUE, not prose. A line whose value exceeds this is
# treated as running text, not a metadata cell, and skipped (keeps the
# synthetic sentences clean and the pass linear).
_MAX_VALUE_CHARS = 200
# A defensive ceiling on values-per-line after splitting (a delimited cell,
# not a paragraph). Excess parts beyond this are dropped with a debug log.
_MAX_VALUES_PER_LINE = 32


def build_kv_template_index(
    templates: Mapping[str, Any],
) -> Dict[str, Tuple[str, Tuple[str, ...]]]:
    """Normalize a bundle's ``key_value_metadata_templates`` to a lookup.

    Returns ``casefolded_key -> (template, split_delimiters)``. Malformed
    entries (non-dict, missing/blank template, no ``{value}`` placeholder)
    are skipped with a warning — a domain misconfiguration must not crash the
    extraction pass, and silently emitting a broken sentence would be worse.
    Empty / falsy input ⇒ empty index (the gate-off path).
    """
    if not templates or not isinstance(templates, Mapping):
        return {}
    index: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
    for key, spec in templates.items():
        key_norm = str(key).strip().casefold()
        if not key_norm:
            continue
        if isinstance(spec, str):
            spec = {"template": spec}
        if not isinstance(spec, Mapping):
            logger.warning(
                "[METADATA-KV] template for key %r is not a mapping; skipping",
                key,
            )
            continue
        template = str(spec.get("template", "")).strip()
        if not template or "{value}" not in template:
            logger.warning(
                "[METADATA-KV] template for key %r missing a '{value}' "
                "placeholder; skipping",
                key,
            )
            continue
        raw_split = spec.get("split") or []
        if isinstance(raw_split, str):
            raw_split = [raw_split]
        split = tuple(
            str(d) for d in raw_split if str(d)
        )
        index[key_norm] = (template, split)
    return index


def _split_value(value: str, delimiters: Tuple[str, ...]) -> List[str]:
    """Split ``value`` on ANY of ``delimiters`` (linear; no regex)."""
    parts = [value]
    for delim in delimiters:
        nxt: List[str] = []
        for part in parts:
            nxt.extend(part.split(delim))
        parts = nxt
    out = [p.strip() for p in parts if p.strip()]
    if len(out) > _MAX_VALUES_PER_LINE:
        logger.debug(
            "[METADATA-KV] %d values on one line exceeds cap %d; truncating",
            len(out), _MAX_VALUES_PER_LINE,
        )
        from kgspin_core.surface.refusal import record_cap
        record_cap('execution.metadata_kv_blocks._split_value', limit=_MAX_VALUES_PER_LINE,
                   observed=len(out), unit='values')
        out = out[:_MAX_VALUES_PER_LINE]
    return out


def extract_metadata_kv_sentences(
    text: str,
    template_index: Mapping[str, Tuple[str, Tuple[str, ...]]],
) -> List[Tuple[int, str]]:
    """Find ``Key: Value`` metadata lines; return ``(char_offset, sentence)``.

    ``char_offset`` is the end of the matched metadata line, so the synthetic
    sentence is inserted immediately after the cell (same insertion discipline
    as ``signature_blocks``). Empty list when the index is empty or no line
    matches a declared key.
    """
    if not template_index:
        return []
    out: List[Tuple[int, str]] = []
    pos = 0
    for raw_line in text.split("\n"):
        line_end = pos + len(raw_line)
        pos = line_end + 1  # account for the stripped "\n"
        line = raw_line.strip()
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key_norm = key.strip().casefold()
        spec = template_index.get(key_norm)
        if spec is None:
            continue
        value = value.strip()
        if not value or len(value) > _MAX_VALUE_CHARS:
            continue
        template, split = spec
        for part in _split_value(value, split):
            try:
                sentence = template.format(value=part)
            except (KeyError, IndexError, ValueError):
                # A template referencing an unknown field — skip defensively
                # (build_kv_template_index already requires {value}).
                continue
            out.append((line_end, sentence))
    return out


def normalize_metadata_kv_blocks(
    text: str,
    templates: Mapping[str, Any],
) -> Tuple[str, List[Tuple[int, int]]]:
    """Insert a synthetic sentence after each declared ``Key: Value`` cell.

    Returns ``(enriched_text, char_ranges)`` where each range is the
    ``(start, end)`` of an inserted synthetic block (downstream lineage).
    Sentences are INSERTED (the original metadata line is retained). Empty
    template map ⇒ ``(text, [])`` with the SAME text object (gate-off parity).
    """
    index = build_kv_template_index(templates)
    if not index:
        return text, []
    return _apply_insertions(text, extract_metadata_kv_sentences(text, index))
