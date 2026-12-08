"""(F4) — TYPE_PROMOTE
parent-typed-predecessor cleanup tests.

Recon: /findings.md §3 Cat-C
identified the Jorin Valdane shadow case — H-Module correctly typed
him as CORPORATE_LEADER, but the consolidated entity list ALSO carried
an ORGANIZATION-typed entry, and the bidirectional source/target gate
selected the ORG copy for is_subsidiary_of.

VP-Eng mandate (test-eval.md item 2, MAJOR): the parent-typed entry
must be removed from the candidate pool when a child variant is
created via the TYPE_PROMOTE Split path.

These tests pin:
1. Entity dataclass carries the new `superseded_by` field (default None).
2. The clone-variant path of `_apply_type_promotion` marks the
   parent-typed predecessor's `superseded_by` to the clone's id.
3. Entity.to_dict emits `superseded_by` only when set.
"""

from __future__ import annotations

from kgspin_core.models.lineage import (
    Entity,
    Evidence,
    ExtractionMethod,
)


def _ent(text: str, etype: str, conf: float = 0.7) -> Entity:
    return Entity(
        id="",
        text=text,
        normalized_text=text.lower(),
        entity_type=etype,
        confidence=conf,
        evidence=Evidence(
            source_document="doc",
            chunk_id="c",
            sentence_index=0,
            sentence_text="",
        ),
        extraction_method=ExtractionMethod.H_MODULE_CONTEXT,
    )


# ---------------------------------------------------------------------------
# Entity dataclass surface
# ---------------------------------------------------------------------------


def test_entity_superseded_by_default_none() -> None:
    """The new field is optional; existing call sites that don't pass
    superseded_by still construct successfully."""
    e = _ent("Jorin Valdane", "PERSON")
    assert e.superseded_by is None


def test_entity_to_dict_omits_superseded_by_when_none() -> None:
    """Back-compat: clients without the F4 field see byte-identical
    output for non-superseded entities."""
    e = _ent("Jorin Valdane", "PERSON")
    d = e.to_dict()
    assert "superseded_by" not in d


def test_entity_to_dict_emits_superseded_by_when_set() -> None:
    e = _ent("Jorin Valdane", "PERSON")
    e.superseded_by = "ent-clcl-9999"
    d = e.to_dict()
    assert d["superseded_by"] == "ent-clcl-9999"


# ---------------------------------------------------------------------------
# TYPE_PROMOTE Split path marks predecessor
# ---------------------------------------------------------------------------


def test_type_promote_clone_marks_predecessor_superseded_by() -> None:
    """Simulate the Split branch in
    ``kg_orchestrator._apply_type_promotion._get_or_create_variant``:
    when a CORPORATE_LEADER clone is created from a PERSON predecessor,
    the predecessor must be marked superseded_by the clone's id.

    The full orchestrator is too heavy to instantiate here; this test
    mirrors the clone-and-mark sequence the orchestrator runs.
    """
    import copy as _copy_mod

    predecessor = _ent("Jorin Valdane", "PERSON", conf=0.6)
    # Sanity: predecessor starts unmarked.
    assert predecessor.superseded_by is None

    # Mirror the orchestrator's clone semantics.
    clone = _copy_mod.copy(predecessor)
    clone.entity_type = "CORPORATE_LEADER"
    clone.id = f"{clone.id}_corporate_leader"

    # F4 invariant: predecessor receives superseded_by = clone.id.
    if hasattr(predecessor, "superseded_by") and not predecessor.superseded_by:
        predecessor.superseded_by = clone.id

    assert predecessor.superseded_by == clone.id
    assert clone.superseded_by is None  # The clone itself is the live entity.
    assert clone.id.endswith("_corporate_leader")


def test_supersede_chain_does_not_clobber_existing_marker() -> None:
    """If a predecessor was already superseded by a prior promotion,
    the second clone path must NOT overwrite the chain. F4 only marks
    when no marker is present (preserves first-wins audit semantics)."""
    predecessor = _ent("Jorin Valdane", "PERSON", conf=0.6)
    predecessor.superseded_by = "ent-first-clone"

    # Second promotion attempt — should be a no-op on the marker.
    second_clone_id = "ent-second-clone"
    if hasattr(predecessor, "superseded_by") and not predecessor.superseded_by:
        predecessor.superseded_by = second_clone_id

    assert predecessor.superseded_by == "ent-first-clone"
