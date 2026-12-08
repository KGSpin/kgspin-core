"""Slug registry post-processing — condense + coalesce + winner selection.

Wave E carve (2026-04-22): relocated from ``fan_out.py`` per the
Wave B blueprint. Handles three registry-level operations that run
after the per-anchor fan-out:

* ``_condense_slugs`` — merge single-token PERSON slugs onto full-name
  slugs sharing the same surname.
* ``_coalesce_overlapping_slugs`` — enforce the single-entity-per-span
  rule by removing lower-confidence duplicates.
* ``_pick_slug_winner`` — tie-breaker used by the coalescence pass.

Public surface is preserved via re-export from
``kgspin_core.execution.fan_out``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from .._fan_out_types import SlugCandidate


def _condense_slugs(
    slug_registry: Dict[Tuple[str, str], SlugCandidate],
    person_like_types: Optional[Set[str]] = None,
) -> int:
    """Run condensation pass — merge surname matches for person-like slugs.

    ``person_like_types`` is the consumer's set of types whose surface forms
    behave like personal names, so that a lone surname merges onto the
    full-name slug. It was the literal ``("PERSON", "EXECUTIVE", "EMPLOYEE")``
    in two places in this function until
    it was removed: one consumer's person ladder,
    deciding whose surnames get merged in every consumer's documents.

    Empty or ``None`` means the pass does not run: there is no in-code person
    ontology to fall back to. The caller resolves the set from
    ``domain_ontology.type_families.person_like``.
    """
    if not person_like_types:
        return 0
    person_like = {str(t).strip().upper() for t in person_like_types if str(t).strip()}
    if not person_like:
        return 0
    merges = 0

    # Build surname index for multi-token PERSON-probable slugs
    surname_index: Dict[str, List[Tuple[str, str]]] = {}
    for key, slug in slug_registry.items():
        dominant = max(slug.type_scores, key=slug.type_scores.get) if slug.type_scores else None
        if dominant and dominant.upper() in person_like:
            tokens = slug.raw_text.split()
            if len(tokens) >= 2:
                surname = tokens[-1].lower()
                surname_index.setdefault(surname, []).append(key)

    # Merge single-token PERSON slugs with full-name slugs
    for key in list(slug_registry.keys()):
        slug = slug_registry[key]
        norm_text, section_id = key
        tokens = norm_text.split()
        if len(tokens) != 1:
            continue

        dominant = max(slug.type_scores, key=slug.type_scores.get) if slug.type_scores else None
        if not dominant or dominant.upper() not in person_like:
            continue

        surname = tokens[0]
        full_name_keys = [k for k in surname_index.get(surname, []) if k[1] == section_id]
        if len(full_name_keys) == 1:
            target_key = full_name_keys[0]
            target_slug = slug_registry[target_key]
            # Merge type scores
            for t, v in slug.type_scores.items():
                target_slug.type_scores[t] = target_slug.type_scores.get(t, 0.0) + v
            # Normalize
            total = sum(target_slug.type_scores.values())
            if total > 0:
                target_slug.type_scores = {t: v / total for t, v in target_slug.type_scores.items()}
            merges += 1

    return merges


def _coalesce_overlapping_slugs(
    slug_registry: Dict[Tuple[str, str], SlugCandidate],
    *,
    main_entity_text: Optional[str] = None,
    loser_history: Optional[
        Dict[Tuple[str, str], List[SlugCandidate]]
    ] = None,
) -> int:
    """Remove overlapping slugs, keeping the best candidate per token span.

    Enforces the rule: no two entities may occupy the same token space.
    Winner selection priority:
      1. Slug whose normalized_text matches main_entity_text (NEW —
         top-level priority above NER signal).
      2. Has NER type signal (spacy_confirmed or provenance_type
         contains 'spacy'/'gliner').
      3. Highest type confidence (max of type_scores values, threshold
         0.05).
      4. Longest span (more tokens in raw_text).

    When
    ``loser_history`` is provided, every losing candidate is appended
    to ``loser_history[winner_key]`` (preserving order considered) so
    downstream SlugSpan construction can populate
    ``SlugSpan.candidates`` with the full audit trail (winner first,
    then losers in tie-break order).
    """
    # Group slugs by sentence_index to only compare within same sentence
    by_sentence: Dict[int, List[Tuple[Tuple[str, str], SlugCandidate]]] = {}
    for key, slug in slug_registry.items():
        by_sentence.setdefault(slug.sentence_index, []).append((key, slug))

    removed = 0
    keys_to_remove: Set[Tuple[str, str]] = set()

    for _sent_idx, entries in by_sentence.items():
        if len(entries) < 2:
            continue

        # Sort by char_offset for overlap detection
        entries_with_offset = [
            (key, slug) for key, slug in entries
            if slug.char_offset is not None
        ]
        if len(entries_with_offset) < 2:
            continue

        entries_with_offset.sort(key=lambda x: x[1].char_offset)

        # Find overlap groups using sweep-line
        # Two slugs overlap if their character spans intersect
        for i, (key_i, slug_i) in enumerate(entries_with_offset):
            if key_i in keys_to_remove:
                continue
            span_i_start = slug_i.char_offset
            span_i_end = span_i_start + len(slug_i.raw_text)

            for j in range(i + 1, len(entries_with_offset)):
                key_j, slug_j = entries_with_offset[j]
                if key_j in keys_to_remove:
                    continue
                span_j_start = slug_j.char_offset
                span_j_start + len(slug_j.raw_text)

                # Check overlap
                if span_j_start >= span_i_end:
                    break  # No more overlaps possible (sorted by start)

                # Overlapping — pick winner
                winner_key, loser_key = _pick_slug_winner(
                    key_i, slug_i, key_j, slug_j,
                    main_entity_text=main_entity_text,
                )
                keys_to_remove.add(loser_key)

                # Record the losing candidate on the
                # winner's history so SlugSpan.candidates can carry the
                # full audit trail. Resolve the loser to its candidate
                # before deletion (registry lookup still valid here).
                if loser_history is not None:
                    _loser_slug = slug_registry.get(loser_key)
                    if _loser_slug is not None:
                        loser_history.setdefault(winner_key, []).append(
                            _loser_slug
                        )

                # If the winner changed, update our reference for further comparisons
                if loser_key == key_i:
                    break  # slug_i lost, stop comparing it

    for key in keys_to_remove:
        if key in slug_registry:
            del slug_registry[key]
            removed += 1

    return removed


def _pick_slug_winner(
    key_a: Tuple[str, str], slug_a: SlugCandidate,
    key_b: Tuple[str, str], slug_b: SlugCandidate,
    *,
    main_entity_text: Optional[str] = None,
) -> Tuple[Tuple[str, str], Tuple[str, str]]:
    """Pick winner between two overlapping slugs.

    Priority:
      1. main_entity_text match (NEW) — slug whose normalized_text
         matches the document's main_entity wins unconditionally.
      2. NER signal.
      3. Type confidence.
      4. Span length.

    Returns (winner_key, loser_key).
    """
    def _has_ner_signal(slug: SlugCandidate) -> bool:
        prov = getattr(slug, "provenance_type", "")
        return (
            getattr(slug, "spacy_confirmed", False)
            or "spacy" in prov
            or "gliner" in prov
        )

    def _max_type_confidence(slug: SlugCandidate) -> float:
        if not slug.type_scores:
            return 0.0
        return max(slug.type_scores.values())

    # Priority 1: main_entity match (top-level).
    if main_entity_text:
        main_norm = main_entity_text.lower().strip()
        a_main = slug_a.normalized_text == main_norm
        b_main = slug_b.normalized_text == main_norm
        if a_main and not b_main:
            return key_a, key_b
        if b_main and not a_main:
            return key_b, key_a

    a_ner = _has_ner_signal(slug_a)
    b_ner = _has_ner_signal(slug_b)

    # Priority 2: NER signal
    if a_ner and not b_ner:
        return key_a, key_b
    if b_ner and not a_ner:
        return key_b, key_a

    # Priority 3: Type confidence
    a_conf = _max_type_confidence(slug_a)
    b_conf = _max_type_confidence(slug_b)
    if abs(a_conf - b_conf) > 0.05:  # Meaningful difference
        return (key_a, key_b) if a_conf >= b_conf else (key_b, key_a)

    # Priority 4: Span length
    if len(slug_a.raw_text) >= len(slug_b.raw_text):
        return key_a, key_b
    return key_b, key_a


__all__ = [
    "_coalesce_overlapping_slugs",
    "_condense_slugs",
    "_pick_slug_winner",
]
