"""Rename micro-wave (2026-08-26) — contract tests for both renames.

Two bundle keys were renamed, ahead of the bulk v5 wave, as ONE coordinated
release across core / blueprint schema v4.3 / tuner v0.2.6.2:

1. ``deterministic_anchors`` -> ``semantic_anchors``. The field, the credibility
   pool family (``semantic_anchor``) and the typing ledger now use one name.
   They named one concept with three spellings, and the mismatch is why the
   field and the pool family were repeatedly reasoned about as separate
   mechanisms.
2. ``intel_linking_prompt`` -> ``cross_hub_linking_prompt``. It sits beside
   ``cross_hub_relations`` and drives the same cross-hub linking; "intel"
   described neither its input nor its output.

**CLEAN BREAK — no dual acceptance** (program principle P1: not in production,
no backward compatibility). A dual read would leave the old spelling alive in
bundles indefinitely, which is how a rename becomes permanent debt.

**Clean break is not silent break.** A bundle still carrying an old key is
DETECTED and reported — loud log plus a BUG-294 ledger entry — because dropping
a key with no announcement would create exactly the silent-degrade site that
WS-B-beta-1's B5 work spent a sprint removing: zero anchors, every downstream
count moves, nothing says why.
"""

from __future__ import annotations

import json
import logging

import pytest

from kgspin_core.execution.anchor_scanner import (
    LEGACY_ANCHORS_KEY,
    SEMANTIC_ANCHORS_KEY,
)


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_renamed_prompt_still_reaches_the_linking_block
# --------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# 1. deterministic_anchors -> semantic_anchors
# ---------------------------------------------------------------------------


def test_semantic_anchors_is_the_declared_key():
    assert SEMANTIC_ANCHORS_KEY == "semantic_anchors"
    assert LEGACY_ANCHORS_KEY == "deterministic_anchors"


# THREE TESTS REMOVED WITH
# THEIR SUBJECT: `test_new_key_builds_the_registry`,
# `test_old_key_contributes_nothing`, `test_old_key_is_loud_and_accounted`
# exercised `_build_deterministic_anchor_registry`, deleted as callerless
# (docs/refactor/naming-parity/entity_constraints.types.md). The key constants and
# the no-live-read guard below still stand.


def test_no_source_read_site_still_names_the_old_anchor_key():
    """AST-free but path-scoped: no live read of the old spelling remains.

    Comments and the detection constant legitimately mention it, so this checks
    for a `.get(` READ rather than any mention — the same discipline the WS-A
    pins settled on after a comment made a deleted behaviour look alive.
    """
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "kgspin_core"
    offenders = []
    for path in src.rglob("*.py"):
        text = path.read_text()
        if f'.get("{LEGACY_ANCHORS_KEY}"' in text:
            offenders.append(str(path.relative_to(src)))
    assert not offenders, f"live reads of the old anchor key remain: {offenders}"


# ---------------------------------------------------------------------------
# 2. intel_linking_prompt -> cross_hub_linking_prompt
# ---------------------------------------------------------------------------


def test_cross_hub_linking_prompt_is_the_declared_key():
    from kgspin_core.execution.disjointness_gate import (
        CROSS_HUB_LINKING_PROMPT_KEY,
        LEGACY_LINKING_PROMPT_KEY,
    )

    assert CROSS_HUB_LINKING_PROMPT_KEY == "cross_hub_linking_prompt"
    assert LEGACY_LINKING_PROMPT_KEY == "intel_linking_prompt"


def test_extraction_context_carries_the_renamed_field():
    import dataclasses

    from kgspin_core.execution.graph_aware import ExtractionContext

    names = {f.name for f in dataclasses.fields(ExtractionContext)}
    assert "cross_hub_linking_prompt" in names
    assert "intel_linking_prompt" not in names, (
        "the pre-rename carrier field is back; the key and its carrier must "
        "share one name or the rename is only half done"
    )




def test_no_source_read_site_still_names_the_old_prompt_key():
    from pathlib import Path

    from kgspin_core.execution.disjointness_gate import LEGACY_LINKING_PROMPT_KEY

    src = Path(__file__).resolve().parents[1] / "src" / "kgspin_core"
    offenders = []
    for path in src.rglob("*.py"):
        text = path.read_text()
        if (f'["{LEGACY_LINKING_PROMPT_KEY}"]' in text
                or f'.{LEGACY_LINKING_PROMPT_KEY}' in text):
            offenders.append(str(path.relative_to(src)))
    assert not offenders, f"live uses of the old prompt key remain: {offenders}"
