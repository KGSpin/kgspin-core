"""Tight-window honorific↔full-name person canonicalization (F5).

Ports the C0a precedent
(`feature/` @ fd64e70) as the
SHARED person-canonicalization primitive available to BOTH pipelines
(a root cause found in review: `Mr. Valdane` never merges with `Jorin Valdane` because
the document-global honorific coalescer is discovery-only and fan-out
has only `_strip_honorifics`).

Complements :mod:`_honorific_coalescence` (the document-global surname +
first-initial coalescer that runs at the discovery chunk-merge phase
boundary). This module applies the C0a TIGHT-BOUND discipline (vp-eng
Major Vigilance, binding): two same-surname mentions merge ONLY when

  * both lie within the tight window of each other (same ``section_id``
    or proximal char distance) — far-apart same-surname mentions (an SEC
    signature block hundreds of lines from a bio) are NEVER merged, which
    preserves abbreviated-form facts;
  * their first-initials are *compatible* — equal, or at least one is a
    bare-surname mention (no first initial). Distinct initials
    ("J. Valdane" vs "M. Valdane") are NEVER merged, regardless of proximity;
  * the merged group contains a SPELLED-OUT first-name member — the
    unification target. Abbreviated mentions rewrite UP to the full name,
    never abbreviated→abbreviated.

Hardenings over the parked C0a (this sprint):

  * **No bare-surname bridging under ambiguity** — when a surname bucket
    carries ≥ 2 distinct concrete first-initials, bare-surname mentions
    are excluded from union edges entirely. (In the parked version a bare
    "Mr. Smith" could transitively bridge "John Smith" and "Mary Smith"
    into one component; the document-global honorific coalescer already
    refuses exactly this, and the same discipline applies here.)
  * **Missing position ⇒ no merge** — a mention with no section_id and an
    unset char span (0/0 is "not set" per the ExtractedEntity contract)
    can never be window-adjacent. Without this, all-zero offsets would
    silently degrade the tight window to document-global greedy merging.

Reuses `_honorific_coalescence` internals (`_canonicalize_person_name`,
`_pick_winner_idx`, `get_bundle_honorifics`, `_person_type_set`) per the
RCA spec.

Public surface:

    coalesce_persons_tight_window(entities, *, honorifics, person_types,
                                  main_entity_id=None, char_window=...)
        -> tuple[list[ExtractedEntity], dict[str, str]]
        ExtractedEntity-shaped path (discovery). Same contract as
        `coalesce_persons_by_honorific`.

    compute_person_surface_alias_map(mentions, *, honorifics,
                                     char_window=...)
        -> dict[str, str]
        Surface-level path for callers whose entities are not
        ExtractedEntity (the fan-out lineage path): ``mentions`` is a
        sequence of ``(text, char_start, section_id)`` where
        ``char_start``/``section_id`` may be ``None`` (⇒ never merged).
        Returns ``{loser_text_lower: winner_text}``.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ._honorific_coalescence import (
    _canonicalize_person_name,
    _pick_winner_idx,
)

logger = logging.getLogger(__name__)

# Default tight-window radius in document-global characters. The executive-bio
# full-name and its abbreviated body mention sit within a few sentences
# (~hundreds of chars); the signature block is thousands of chars away. 3000
# chars (~40 lines of a 10-K) comfortably separates the two without reaching
# across sections.
DEFAULT_CHAR_WINDOW = 3000


class _UnionFind:
    """Minimal union-find over mention indices."""

    def __init__(self) -> None:
        self._parent: Dict[int, int] = {}

    def find(self, x: int) -> int:
        self._parent.setdefault(x, x)
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        # Path compression.
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, x: int, y: int) -> None:
        self._parent[self.find(x)] = self.find(y)

    def groups(self) -> Dict[int, List[int]]:
        out: Dict[int, List[int]] = {}
        for x in list(self._parent):
            out.setdefault(self.find(x), []).append(x)
        return out


def _has_position(char_start: Optional[int], section_id: Optional[str]) -> bool:
    """A mention is positionable when it carries a section or a real char
    offset. ``char_start`` 0 with no section is the ExtractedEntity "not
    set" default — treated as unknown (never window-adjacent)."""
    if section_id:
        return True
    return char_start is not None and char_start > 0


def _within_window(
    a_char: Optional[int],
    a_sec: Optional[str],
    b_char: Optional[int],
    b_sec: Optional[str],
    *,
    char_window: int,
) -> bool:
    """True iff the two mentions are in the same tight window.

    Same non-empty ``section_id`` is the strongest signal; otherwise fall
    back to document-global character proximity. We do NOT merge on char
    proximity when both carry section_ids that differ — distinct sections
    are distinct windows even if physically close. A mention with no
    position information is never window-adjacent (hardening; see module
    docstring).
    """
    if not _has_position(a_char, a_sec) or not _has_position(b_char, b_sec):
        return False
    if a_sec and b_sec:
        return a_sec == b_sec
    if a_char is None or b_char is None:
        return False
    return abs(int(a_char) - int(b_char)) <= char_window


def _initials_compatible(fi_a: Optional[str], fi_b: Optional[str]) -> bool:
    """Mergeable initials: equal, or at least one is a bare surname (None).

    Distinct concrete initials are an explicit NON-merge (catastrophic-FP
    guard: "J. Valdane" and "M. Valdane" are different people).
    """
    if fi_a is None or fi_b is None:
        return True
    return fi_a == fi_b


def _first_token(stripped: str) -> str:
    parts = stripped.split()
    return parts[0] if parts else ""


def _is_spelled_first_name(stripped: str) -> bool:
    """True iff the first token is a spelled-out given name (≥2 alpha chars),
    i.e. NOT a bare initial like "J." or "J".

    This is the unification TARGET predicate: we only rewrite an abbreviated
    or bare-surname mention TO a member that carries a real first name. A
    window whose only members are abbreviated ("J. Valdane", "J. Valdane,
    Chairman of the Board") has no spelled first name → it is left
    untouched, which preserves the SEC signature-block facts whose gold
    subjects ARE the abbreviated forms.
    """
    tok = _first_token(stripped).strip(".")
    return sum(ch.isalpha() for ch in tok) >= 2


def _merge_groups_for_mentions(
    mentions: Sequence[Tuple[str, Optional[int], Optional[str]]],
    honorifics: Sequence[str],
    char_window: int,
) -> Tuple[List[List[int]], Dict[int, str]]:
    """Core grouping shared by both public entry points.

    ``mentions`` is ``[(text, char_start, section_id), ...]``. Returns
    ``(merge_groups, stripped_by_idx)`` where each group has ≥ 2 members,
    satisfies the window + initial-compatibility + ambiguity disciplines,
    and is NOT yet filtered for the spelled-first-name target (callers do
    that, since winner selection differs by entity shape).
    """
    canon_keys: Dict[int, Tuple[str, Optional[str]]] = {}
    stripped_by_idx: Dict[int, str] = {}
    surname_buckets: Dict[str, List[int]] = {}
    for idx, (text, _char, _sec) in enumerate(mentions):
        (surname, first_initial), stripped = _canonicalize_person_name(
            text, honorifics,
        )
        if not surname:
            continue
        canon_keys[idx] = (surname, first_initial)
        stripped_by_idx[idx] = stripped
        surname_buckets.setdefault(surname, []).append(idx)

    uf = _UnionFind()
    for surname, idxs in surname_buckets.items():
        if len(idxs) < 2:
            continue
        # Ambiguity discipline (hardening): with ≥ 2 distinct concrete
        # initials in the bucket, bare-surname mentions may not form
        # union edges at all — they would otherwise transitively bridge
        # distinct people through union-find.
        distinct_initials: Set[str] = set()
        for i in idxs:
            fi = canon_keys[i][1]
            if fi is not None:
                distinct_initials.add(fi)
        ambiguous = len(distinct_initials) >= 2

        for a_pos in range(len(idxs)):
            i = idxs[a_pos]
            fi_i = canon_keys[i][1]
            if ambiguous and fi_i is None:
                continue
            for b_pos in range(a_pos + 1, len(idxs)):
                j = idxs[b_pos]
                fi_j = canon_keys[j][1]
                if ambiguous and fi_j is None:
                    continue
                if not _initials_compatible(fi_i, fi_j):
                    continue
                a_text, a_char, a_sec = mentions[i]
                b_text, b_char, b_sec = mentions[j]
                if not _within_window(
                    a_char, a_sec, b_char, b_sec, char_window=char_window,
                ):
                    continue
                uf.union(i, j)

    merge_groups = [g for g in uf.groups().values() if len(g) >= 2]
    return merge_groups, stripped_by_idx


def compute_person_surface_alias_map(
    mentions: Sequence[Tuple[str, Optional[int], Optional[str]]],
    *,
    honorifics: Sequence[str],
    char_window: int = DEFAULT_CHAR_WINDOW,
) -> Dict[str, str]:
    """Surface-level canonicalization for non-ExtractedEntity callers.

    ``mentions`` is ``[(text, char_start, section_id), ...]`` — already
    filtered to person-typed surfaces by the caller. Position fields may
    be ``None`` (⇒ that mention never merges). Returns
    ``{loser_text_lower: winner_text}``; an empty dict means nothing to
    rewrite.
    """
    if len(mentions) < 2:
        return {}
    merge_groups, stripped_by_idx = _merge_groups_for_mentions(
        mentions, honorifics, char_window,
    )
    alias_map: Dict[str, str] = {}
    for group in merge_groups:
        full_members = [
            i for i in group if _is_spelled_first_name(stripped_by_idx[i])
        ]
        if not full_members:
            continue

        # Winner: the fullest spelled-name member — most stripped tokens,
        # then longest stripped text, then already-honorific-free, then
        # first-seen. Mirrors `_pick_winner_idx` without entity objects.
        def _score(i: int) -> Tuple[int, int, int, int]:
            stripped = stripped_by_idx[i]
            already_clean = 1 if mentions[i][0].strip() == stripped else 0
            return (
                len(stripped.split()), len(stripped), already_clean, -i,
            )

        winner_idx = max(full_members, key=_score)
        winner_text = mentions[winner_idx][0]
        for loser_idx in group:
            if loser_idx == winner_idx:
                continue
            key = mentions[loser_idx][0].lower().strip()
            if key and key != winner_text.lower().strip() and key not in alias_map:
                alias_map[key] = winner_text
    if alias_map:
        logger.debug(
            "[TIGHT_WINDOW_COALESCE] surface alias map: %d rewrites "
            "(window=%dch)", len(alias_map), char_window,
        )
    return alias_map


def coalesce_persons_tight_window(
    entities: Iterable,
    *,
    honorifics: Sequence[str],
    person_types: Set[str],
    main_entity_id: Optional[str] = None,
    char_window: int = DEFAULT_CHAR_WINDOW,
):
    """Unify abbreviated ↔ full person mentions within a tight window.

    ExtractedEntity-shaped path (discovery). Groups eligible
    (``entity_type in person_types``) entities by surname; within each
    surname bucket, connects pairs that are BOTH window-proximal AND
    initial-compatible via union-find; each connected component containing
    a spelled-first-name member merges into a single survivor (the fuller
    name, via the shared honorific-pass winner rule).

    Returns ``(survivors, alias_map)``; ``alias_map`` keys are
    ``loser.text.lower().strip()``, values the winner's original ``text``
    — the same contract as ``coalesce_persons_by_honorific`` so callers
    reuse the identical alias-application loop.
    """
    entity_list = list(entities)
    n = len(entity_list)
    if n < 2:
        return entity_list, {}

    # Build the mention view over person-typed entities only; remember the
    # mapping back to entity-list indices.
    mention_rows: List[Tuple[str, Optional[int], Optional[str]]] = []
    row_to_entity_idx: List[int] = []
    for idx, ent in enumerate(entity_list):
        if getattr(ent, "entity_type", None) not in person_types:
            continue
        mention_rows.append((
            ent.text,
            getattr(ent, "char_start", None),
            getattr(ent, "section_id", None),
        ))
        row_to_entity_idx.append(idx)

    if len(mention_rows) < 2:
        return entity_list, {}

    merge_groups_rows, stripped_by_row = _merge_groups_for_mentions(
        mention_rows, honorifics, char_window,
    )
    if not merge_groups_rows:
        return entity_list, {}

    # Translate row indices → entity-list indices for winner selection.
    losers: Set[int] = set()
    alias_map: Dict[str, str] = {}
    merged_count = 0
    for group_rows in merge_groups_rows:
        full_rows = [
            r for r in group_rows if _is_spelled_first_name(stripped_by_row[r])
        ]
        if not full_rows:
            continue
        group_entity_idxs = [row_to_entity_idx[r] for r in full_rows]
        stripped_by_entity_idx = {
            row_to_entity_idx[r]: stripped_by_row[r] for r in group_rows
        }
        winner_idx = _pick_winner_idx(
            entity_list, group_entity_idxs, stripped_by_entity_idx,
            main_entity_id=main_entity_id,
        )
        winner = entity_list[winner_idx]
        for r in group_rows:
            loser_idx = row_to_entity_idx[r]
            if loser_idx == winner_idx:
                continue
            loser = entity_list[loser_idx]
            losers.add(loser_idx)
            key = loser.text.lower().strip()
            if key and key not in alias_map:
                alias_map[key] = winner.text
            if loser.text and loser.text != winner.text:
                winner.add_alias(loser.text, source="tight_window_coalescence")
            for alias in getattr(loser, "aliases", []) or []:
                winner.add_alias(alias.identifier, source=alias.source)
            merged_count += 1

    survivors = [
        ent for idx, ent in enumerate(entity_list) if idx not in losers
    ]
    if merged_count:
        logger.debug(
            "[TIGHT_WINDOW_COALESCE] merged %d person entities "
            "(window=%dch, groups=%d, pre=%d → post=%d)",
            merged_count, char_window, len(merge_groups_rows), n,
            len(survivors),
        )
    return survivors, alias_map


__all__ = [
    "coalesce_persons_tight_window",
    "compute_person_surface_alias_map",
    "DEFAULT_CHAR_WINDOW",
]
