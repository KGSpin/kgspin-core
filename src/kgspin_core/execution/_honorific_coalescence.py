"""Text-based person-entity coalescer (Wave 2 Stream 3B).

Complements the span-based :mod:`slug_coalescence` by merging
person entities at **different** text positions that refer to the same
real-world person. Driven by surname + optional first-initial match
after honorific stripping.

Algorithm — generic across honorific lists; the LIST is bundle config
(``bundle.linguistic_common.honorifics``), the
ALGORITHM lives here. Empty list ⇒ algorithm degrades to first-initial
coalescence with no honorific stripping — still useful and preserves
back-compat for bundles that don't reference ``linguistic_common``.

Public surface:

    coalesce_persons_by_honorific(entities, *, honorifics, person_types,
                                  main_entity_id=None)
        -> tuple[list[ExtractedEntity], dict[str, str]]

Returns ``(survivors, alias_map)`` where ``alias_map`` is
``{loser_text_lower: winner_text}``. Callers re-point downstream
relationship endpoints and L-Module entity text using this map so the
text-based binding pass (`kg_orchestrator` entity_registry stage) finds
the survivor.

Trade-off (acknowledged): the surname-only path (no first initials in
the surname group) can false-merge distinct people with the same
surname (e.g., "Mr Smith" and "Mrs Smith" both strip to "Smith"). The
algorithm is conservative when ambiguity is detectable — if 2+
distinct first-initials are seen within a surname group, bare-surname
entities are left un-merged. The VP-Eng RCA case (J. Valdane + Valdane +
Mr. Valdane) is captured by the unambiguous first-initial path.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .h_module import ExtractedEntity

logger = logging.getLogger(__name__)


def _strip_honorifics(text: str, honorifics: Sequence[str]) -> str:
    """Strip a leading honorific token from ``text``.

    Case-tolerant; matches both dotted ("Mr.") and dotless ("Mr") forms
    on a word boundary. Empty ``honorifics`` is a no-op. Returns the
    input stripped of surrounding whitespace if no honorific matches.
    """
    stripped = text.strip()
    if not stripped or not honorifics:
        return stripped
    lower = stripped.lower()
    for h in honorifics:
        if not h:
            continue
        h_clean = h.strip()
        if not h_clean:
            continue
        # Dotted form: "Mr. " prefix on a space boundary.
        prefix = h_clean.lower() + " "
        if lower.startswith(prefix):
            return stripped[len(h_clean):].lstrip()
        # Dotless variant: "Mr Valdane" — drop a trailing dot from the
        # configured honorific and retry on the same word boundary.
        h_dotless = h_clean.rstrip(".")
        if h_dotless != h_clean:
            prefix_dotless = h_dotless.lower() + " "
            if lower.startswith(prefix_dotless):
                return stripped[len(h_dotless):].lstrip()
    return stripped


def _canonicalize_person_name(
    text: str,
    honorifics: Sequence[str],
) -> Tuple[Tuple[str, Optional[str]], str]:
    """Return ``((surname, first_initial), stripped_text)`` for ``text``.

    ``surname`` is the last whitespace-delimited token, lowercased.
    ``first_initial`` is the first character of the first token,
    lowercased — but only when more than one token is present. A
    single-token name has ``first_initial=None`` (surname-only mention,
    ambiguous).

    Examples (with honorifics=["Mr."]):
      "J. Valdane"    -> (("valdane", "j"),  "J. Valdane")
      "Valdane"       -> (("valdane", None), "Valdane")
      "Mr. Valdane"   -> (("valdane", None), "Valdane")
      "J. C. Reed"    -> (("reed",    "j"),  "J. C. Reed")
      "Tom Avelin"    -> (("avelin",  "t"),  "Tom Avelin")
    """
    stripped = _strip_honorifics(text, honorifics)
    parts = stripped.split()
    if not parts:
        return (("", None), stripped)
    surname = parts[-1].lower()
    first_initial: Optional[str] = None
    if len(parts) > 1 and parts[0]:
        first_initial = parts[0][0].lower()
    return ((surname, first_initial), stripped)


def get_bundle_honorifics(bundle) -> List[str]:
    """The honorifics to strip, read from the artifact's INLINE linguistic pack.

    **THE DATA IS ALREADY THERE**, so this is a read, not a new key.

    The old resolution was two legacy keys — ``linguistic_common.honorifics`` as
    the universal floor and ``honorifics_extension`` as the domain extension.
    Neither is declared by the v6.3 compiled artifact and ``NativeBundle``
    exposes no accessor for either, so both read empty and this returned ``[]``
    on every artifact this engine can load: **honorific stripping was a silent
    no-op**, degrading to first-initial coalescence, at read sites reachable from
    all three pipeline families.

    The compile-path cutover first folded it to ``return []`` on the
    "unserved key ⇒ dead branch" rule. That was wrong twice over: the branch is
    an edge-maker (the 2026-09-08 measurement — legacy 31 relationships, v6.3 9),
    and unlike the other edge-makers **its vocabulary needs no schema work at
    all**. Artifact format 2 inlines the linguistic pack, its two blocks are
    ``abbreviations`` and ``honorifics``, and
    ``bundle.identity.linguistic_pack.vocabulary.get("honorifics", [])`` returns the list this function
    was reaching for under the wrong name. So the fix is the read.

    This is the same re-home ``_span_completion.py`` already made for corporate
    designators, and its comment is the argument: *"a lever that runs and can
    never fire is the same defect as one that never runs, wearing a better
    costume."*

    **This CHANGES OUTPUT.** Honorifics are stripped now where they were not, so
    ``Mr. <Surname>`` and ``<Surname>`` coalesce. That is the intent.

    Ordering is the pack's own, deduplicated case-insensitively, so a pack that
    lists a title twice cannot produce two strip attempts.
    """
    raw = bundle.lists.require("honorifics", reader="get_bundle_honorifics")

    seen_lower: Set[str] = set()
    merged: List[str] = []
    for h in raw or ():
        if not h:
            continue
        h_str = str(h)
        key = h_str.lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)
        merged.append(h_str)
    return merged


def _pick_winner_idx(
    entities: List[ExtractedEntity],
    group_indices: List[int],
    stripped_by_idx: Dict[int, str],
    *,
    main_entity_id: Optional[str] = None,
) -> int:
    """Pick the surviving entity index within a merge group.

    Tie-break order:
      1. ``main_entity_id`` priority — if the document's main entity is
         in the group, it wins unconditionally.
      2. Number of tokens in the *stripped* text — more tokens carry
         more identifying signal ("J. Valdane" beats "Valdane").
      3. Length of the stripped text — longer = more descriptive.
      4. Original text matches stripped text — prefer the entity that
         was already honorific-free ("Valdane" beats "Mr. Valdane" when
         both strip to "Valdane").
      5. First-seen (lowest list index) — deterministic.
    """
    def score(idx: int) -> Tuple[int, int, int, int, int]:
        ent = entities[idx]
        stripped = stripped_by_idx[idx]
        is_main = (
            main_entity_id is not None
            and ent.identifier == main_entity_id
        )
        tok_count = len(stripped.split())
        strip_len = len(stripped)
        already_clean = 1 if ent.text.strip() == stripped else 0
        # Negate idx for "first-seen wins" under max() comparison.
        return (
            1 if is_main else 0,
            tok_count,
            strip_len,
            already_clean,
            -idx,
        )

    best = group_indices[0]
    best_score = score(best)
    for cand in group_indices[1:]:
        cand_score = score(cand)
        if cand_score > best_score:
            best = cand
            best_score = cand_score
    return best


def coalesce_persons_by_honorific(
    entities: Iterable[ExtractedEntity],
    *,
    honorifics: Sequence[str],
    person_types: Set[str],
    main_entity_id: Optional[str] = None,
) -> Tuple[List[ExtractedEntity], Dict[str, str]]:
    """Coalesce person entities by surname + first-initial match.

    Groups eligible entities (whose ``entity_type`` is in ``person_types``)
    by their canonical surname; within each surname group, merges
    entities with compatible first-initials:

      - 0 distinct non-None first-initials → all merge (bare surnames).
      - 1 distinct non-None first-initial → all (bare + initial-bearing)
        merge into a single survivor.
      - 2+ distinct non-None first-initials → bucket by first-initial.
        Bare-surname (None) entities in such an ambiguous group are
        intentionally left alone — we can't safely guess which person
        a bare-surname mention refers to.

    Non-person entities (and entities whose canonical surname is empty)
    pass through unchanged.

    Returns:
        (survivors, alias_map). ``alias_map`` keys are
        ``loser.text.lower().strip()``; values are the winner's
        ``ExtractedEntity.text`` (original — not stripped). Callers
        rewrite downstream relationship endpoint text using this map
        so the entity-registry binding pass finds the survivor.
    """
    entity_list = list(entities)
    n = len(entity_list)
    if n < 2:
        return entity_list, {}

    # Phase 1: canonicalize eligible entities.
    canon_keys: Dict[int, Tuple[str, Optional[str]]] = {}
    stripped_by_idx: Dict[int, str] = {}
    surname_buckets: Dict[str, List[int]] = {}
    for idx, ent in enumerate(entity_list):
        if ent.entity_type not in person_types:
            continue
        (surname, first_initial), stripped = _canonicalize_person_name(
            ent.text, honorifics,
        )
        if not surname:
            continue
        canon_keys[idx] = (surname, first_initial)
        stripped_by_idx[idx] = stripped
        surname_buckets.setdefault(surname, []).append(idx)

    if not surname_buckets:
        return entity_list, {}

    # Phase 2: within each surname bucket, form merge groups.
    merge_groups: List[List[int]] = []
    for surname, idxs in surname_buckets.items():
        if len(idxs) < 2:
            continue
        distinct_initials: Set[str] = set()
        for i in idxs:
            _, fi = canon_keys[i]
            if fi is not None:
                distinct_initials.add(fi)

        if len(distinct_initials) == 0:
            # All bare-surname mentions — merge into one.
            merge_groups.append(list(idxs))
        elif len(distinct_initials) == 1:
            # Unambiguous: the one initial-bearing class plus all
            # bare-surname mentions share an identity.
            merge_groups.append(list(idxs))
        else:
            # Ambiguous — bucket the initial-bearing entities by
            # first-initial; leave bare-surname entities alone.
            by_initial: Dict[str, List[int]] = {}
            for i in idxs:
                _, fi = canon_keys[i]
                if fi is None:
                    continue
                by_initial.setdefault(fi, []).append(i)
            for bucket in by_initial.values():
                if len(bucket) >= 2:
                    merge_groups.append(bucket)

    if not merge_groups:
        return entity_list, {}

    # Phase 3: resolve winners; build the survivor list + alias_map.
    losers: Set[int] = set()
    alias_map: Dict[str, str] = {}
    merged_count = 0
    for group in merge_groups:
        winner_idx = _pick_winner_idx(
            entity_list, group, stripped_by_idx,
            main_entity_id=main_entity_id,
        )
        winner = entity_list[winner_idx]
        for loser_idx in group:
            if loser_idx == winner_idx:
                continue
            loser = entity_list[loser_idx]
            losers.add(loser_idx)
            key = loser.text.lower().strip()
            if key and key not in alias_map:
                alias_map[key] = winner.text
            # Preserve provenance on the winner.
            if loser.text and loser.text != winner.text:
                winner.add_alias(loser.text, source="honorific_coalescence")
            for alias in loser.aliases:
                winner.add_alias(alias.identifier, source=alias.source)
            merged_count += 1

    survivors: List[ExtractedEntity] = [
        ent for idx, ent in enumerate(entity_list) if idx not in losers
    ]
    if merged_count:
        logger.debug(
            "[HONORIFIC_COALESCE] merged %d person entities "
            "(honorifics=%d, groups=%d, pre=%d → post=%d)",
            merged_count, len(honorifics), len(merge_groups),
            n, len(survivors),
        )
    return survivors, alias_map


__all__ = [
    "coalesce_persons_by_honorific",
    "get_bundle_honorifics",
    "_strip_honorifics",
    "_canonicalize_person_name",
]
