"""Parity contract: the gate's entity-matching == the extraction path's.

VP-Eng MAJOR (folded into the sprint plan): *"Entity-matching parity — or
the gate is theater. The gate's entity-detection MUST match the primary
extraction path's entity/typing logic ... proven for all supported types +
aliasing schemes."*

We achieve parity **by construction**: the exact-match decision lives in
one function, :func:`entity_alias_matching.match_entity_to_alias_set`,
which BOTH the extraction seed-lock pass (``apply_seed_lock``) and the
disjointness gate import and call. These tests pin that:

1. Structural — ``seed_resolver`` references the very same function object
   the gate uses (no shadow copy can drift).
2. Behavioral — over a battery spanning every supported type + aliasing
   scheme (canonical, alias, subsidiary, ticker, "the "-prefix, case and
   whitespace variants, and genuine non-matches), the gate matcher
   returns a hit *iff* ``apply_seed_lock`` collapses the entity, and to
   the identical canonical name + type.

This file pins the EXACT-ALIAS tier's parity with extraction. The gate's
surface-NORMALIZATION (for eval-set comparison) conforms to a different
contract — the manifest normalizer — pinned separately in
``test_disjointness_gate_normalizer_parity.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional, Tuple

from tests._adr110 import pack_blocks

#: R12: the pack's definite_determiners block, whole
DET = frozenset(w.lower() for w in pack_blocks("definite_determiners")["definite_determiners"])

import pytest

from kgspin_core.execution import entity_alias_matching  # noqa: F401
from kgspin_core.execution.entity_alias_matching import (
    match_entity_to_alias_set,
)

# An eval/seed set spanning the supported entity types + aliasing schemes.
EVAL_ENTITIES = {
    "entities": [
        {"name": "Apple Inc.", "type": "COMPANY",
         "aliases": ["Apple", "AAPL"]},
        {"name": "Johnson & Johnson", "type": "COMPANY",
         "aliases": ["J&J", "JNJ", "Janssen"]},           # subsidiary alias
        {"name": "UnitedHealth Group", "type": "COMPANY",
         "aliases": ["UNH", "Optum"]},
        {"name": "Tom Avelin", "type": "CORPORATE_LEADER",
         "aliases": ["Thomas D. Avelin"]},
        {"name": "iPhone", "type": "COMMERCIAL_OFFERING", "aliases": []},
        {"name": "The Americas", "type": "GEOPOLITICAL_ENTITY",
         "aliases": []},                                  # "the "-prefix case
    ]
}

# (surface input, expected canonical or None) — the contract battery.
BATTERY = [
    ("Apple Inc.", "Apple Inc."),       # canonical, exact
    ("apple inc.", "Apple Inc."),       # lower-case
    ("APPLE INC.", "Apple Inc."),       # upper-case
    ("  Apple Inc.  ", "Apple Inc."),   # surrounding whitespace
    ("Apple", "Apple Inc."),            # short alias
    ("AAPL", "Apple Inc."),             # ticker alias
    ("J&J", "Johnson & Johnson"),       # ampersand alias
    ("Janssen", "Johnson & Johnson"),   # subsidiary alias
    ("Optum", "UnitedHealth Group"),    # subsidiary alias
    ("UNH", "UnitedHealth Group"),      # ticker alias
    ("Thomas D. Avelin", "Tom Avelin"),    # person alias (CORPORATE_LEADER)
    ("iPhone", "iPhone"),               # product (COMMERCIAL_OFFERING)
    ("the Americas", "The Americas"),   # leading "the " strip
    ("General Motors", None),           # real but DISJOINT — must NOT match
    ("Mara Quillon", None),               # real but DISJOINT
    ("", None),                         # empty
    ("the company", None),              # generic
]


@pytest.fixture(scope="module")
def lookup():
    # Build via the gate's own loader (mirrors build_alias_lookup exactly).
    from kgspin_core.execution.disjointness_gate import load_eval_entity_set
    return load_eval_entity_set(EVAL_ENTITIES)


# ---------------------------------------------------------------------------
# TWO OF THE THREE PARITY
# CLAIMS IN THIS FILE LOST THEIR SUBJECT.
#
# The file existed to prove that the disjointness GATE and the EXTRACTION
# seed-lock make the same match decision. `execution/seed_resolver.py` was
# legacy-only and is deleted, so there is no second decision to compare
# against, and asserting parity with nothing is not a weaker test — it is a
# green light with no claim behind it.
#
# Deleted with the legacy path (named, per the sprint bar):
#   test_seed_resolver_uses_the_shared_matcher   (structural: same fn object)
#   test_gate_matcher_agrees_with_extraction     (behavioural: hit/miss + type)
#
# `test_gate_matcher_matches_expected` STAYS. It is the arm that never
# referenced extraction — it anchors the battery's stated expectations against
# `match_entity_to_alias_set` directly — and it is now the gate's only
# behavioural coverage in this file. Re-pointing the parity claim at a v6.3
# consumer is the open follow-up, not a deletion side-effect.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("surface,expected_canonical", BATTERY)
def test_gate_matcher_matches_expected(
    surface: str, expected_canonical, lookup
) -> None:
    """Sanity anchor independent of extraction: the battery's stated
    expectations hold for the gate matcher itself."""
    result = match_entity_to_alias_set(surface, lookup, leading_determiners=DET)
    if expected_canonical is None:
        assert result is None
    else:
        assert result is not None and result[0] == expected_canonical
