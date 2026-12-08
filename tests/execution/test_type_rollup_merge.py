"""Tests for the type-rollup-aware merging.

When spaCy emits ORG on the same span GLiNER emits COMPANY (and the
bundle taxonomy says COMPANY → ORG), the two records refer to the
same entity at different specificity. The merge collapses them to one
record at the LEAF (most specific) type with union provenance.
Incompatible-type overlaps (e.g. spaCy PERSON + GLiNER COMPANY)
remain as separate records so the cross-phase coalescer can resolve
them at the slug level.
"""

from __future__ import annotations

from kgspin_core.execution.ner.merge import (
    _is_ancestor_of,
    _merge_entity_lists,
    reconcile_types,
)


# Bundle taxonomy used in tests — mirrors financial-v0.2.
TAXONOMY = {
    "COMPANY": "ORG",
    "CORPORATE_LEADER": "PERSON",
    "COMMERCIAL_OFFERING": "PRODUCT",
}


# ---------------------------------------------------------------------------
# reconcile_types — the 6 mandated coverage cases.
# ---------------------------------------------------------------------------


def test_reconcile_types_same_type_returns_that_type():
    assert reconcile_types("COMPANY", "COMPANY", TAXONOMY) == "COMPANY"
    assert reconcile_types("ORG", "ORG", TAXONOMY) == "ORG"


def test_reconcile_types_ancestor_of_returns_descendant():
    """When the first arg is the ancestor (ORG) and the second is the
    descendant (COMPANY), the descendant (more specific) wins."""
    assert reconcile_types("ORG", "COMPANY", TAXONOMY) == "COMPANY"


def test_reconcile_types_descendant_of_returns_descendant():
    """Symmetric to the previous test — descendant wins regardless of
    which side declared it."""
    assert reconcile_types("COMPANY", "ORG", TAXONOMY) == "COMPANY"


def test_reconcile_types_siblings_return_none():
    """Two leaf types that share a parent (or are otherwise unrelated)
    are incompatible — caller emits both."""
    sibling_taxonomy = {
        "EXECUTIVE": "PERSON",
        "EMPLOYEE": "PERSON",
    }
    assert reconcile_types("EXECUTIVE", "EMPLOYEE", sibling_taxonomy) is None


def test_reconcile_types_unrelated_returns_none():
    """Types with no ancestry relationship — incompatible."""
    assert reconcile_types("PERSON", "COMPANY", TAXONOMY) is None
    assert reconcile_types("PRODUCT", "PERSON", TAXONOMY) is None


def test_reconcile_types_cycle_safe():
    """A malformed taxonomy with a cycle (A → B → A) must not infinite
    loop. The function may return either side as the 'descendant' in a
    2-cycle (both are reachable from each other), but it MUST terminate.
    """
    cyclic = {"A": "B", "B": "A"}
    # The contract: must terminate. Result may be "A" or "B" depending
    # on which side's ancestor check runs first, but never hangs.
    result = reconcile_types("A", "B", cyclic)
    assert result in ("A", "B"), (
        "Cyclic taxonomy must terminate with one of the two as leaf; "
        f"got {result!r}"
    )
    # Deeper cycle: A → B → C → A. Same termination guarantee.
    deep_cyclic = {"A": "B", "B": "C", "C": "A"}
    result2 = reconcile_types("A", "C", deep_cyclic)
    assert result2 in ("A", "C")


def test_reconcile_types_missing_parent_returns_none():
    """When a type has no entry in the taxonomy, it's treated as a
    root — the function returns None for any non-equal comparison."""
    sparse_taxonomy = {"COMPANY": "ORG"}  # no entry for DRUG
    assert reconcile_types("COMPANY", "DRUG", sparse_taxonomy) is None
    assert reconcile_types("DRUG", "COMPANY", sparse_taxonomy) is None


# ---------------------------------------------------------------------------
# _is_ancestor_of — direct unit tests on the helper.
# ---------------------------------------------------------------------------


def test_is_ancestor_of_chain_through_intermediate():
    """A grandparent is also an ancestor (transitivity)."""
    taxonomy = {"CEO": "EXECUTIVE", "EXECUTIVE": "PERSON"}
    assert _is_ancestor_of("PERSON", "CEO", taxonomy)
    assert _is_ancestor_of("EXECUTIVE", "CEO", taxonomy)
    assert not _is_ancestor_of("CEO", "PERSON", taxonomy)


def test_is_ancestor_of_strict_not_reflexive():
    """A type is not its own ancestor."""
    assert not _is_ancestor_of("PERSON", "PERSON", TAXONOMY)


# ---------------------------------------------------------------------------
# _merge_entity_lists with subtype_to_parent — end-to-end.
# ---------------------------------------------------------------------------


def _make(text, start, end, *, gliner_type=None, spacy_type=None, mode=None):
    rec = {"text": text, "start": start, "end": end}
    if gliner_type:
        rec["gliner_type"] = gliner_type
        rec["gliner_confidence"] = 0.9
    if spacy_type:
        rec["spacy_type"] = spacy_type
    if mode:
        rec["discovery_mode"] = mode
    return rec


def test_merge_rolls_up_compatible_overlap_to_leaf():
    """spaCy emits ORG (ancestor); GLiNER emits COMPANY (descendant).
    They refer to the same span — the merge collapses to one record
    at the LEAF type COMPANY with provenance ['spacy','gliner']."""
    spacy_list = [_make("Acme Corp", 0, 9, spacy_type="ORG", mode="spacy")]
    gliner_list = [_make("Acme Corp", 0, 9, gliner_type="COMPANY", mode="gliner")]

    merged = _merge_entity_lists(
        spacy_list, gliner_list, subtype_to_parent=TAXONOMY,
    )
    assert len(merged) == 1
    rec = merged[0]
    assert rec["gliner_type"] == "COMPANY", (
        "Leaf type must be retained on the merged record"
    )
    assert set(rec["provenance"]) == {"spacy", "gliner"}


def test_merge_does_not_collapse_incompatible_overlap():
    """spaCy emits PERSON; GLiNER emits COMPANY on the same span. The
    types are siblings/unrelated — do NOT merge. Both records pass
    through (Priority 3 longest-span tie-breaks pick one).

    Note: the current overlap-resolution rules also pick a winner among
    multiple typed overlaps to keep downstream pools small. We only
    assert that the LEAF-collapse path didn't fire — the kept record
    must retain a single declared type, not the merged-leaf shape."""
    spacy_list = [_make("Apple", 0, 5, spacy_type="PERSON", mode="spacy")]
    gliner_list = [_make("Apple", 0, 5, gliner_type="COMPANY", mode="gliner")]

    merged = _merge_entity_lists(
        spacy_list, gliner_list, subtype_to_parent=TAXONOMY,
    )
    # Exactly one record (Priority 3 picks among typed siblings); it
    # must NOT carry the union-provenance shape (since collapse skipped).
    assert len(merged) == 1
    rec = merged[0]
    # The kept record carries one declared type, not both.
    has_person = rec.get("spacy_type") == "PERSON"
    has_company = rec.get("gliner_type") == "COMPANY"
    assert has_person ^ has_company, (
        "Incompatible types must not be merged — one wins, the other "
        f"is dropped via Priority 3. Got record: {rec!r}"
    )


def test_merge_handles_no_taxonomy_gracefully():
    """With ``subtype_to_parent=None`` the leaf-collapse step is a
    no-op — the function falls back to the earlier priority order
    (type-signal + longer-span). Equal types still merge implicitly
    because Priority 3 picks the longer span among typed candidates."""
    spacy_list = [_make("Acme", 0, 4, spacy_type="ORG", mode="spacy")]
    gliner_list = [_make("Acme Corp", 0, 9, gliner_type="COMPANY", mode="gliner")]

    merged = _merge_entity_lists(spacy_list, gliner_list)  # no taxonomy
    # The longer GLiNER span wins (it's typed and longer).
    assert len(merged) == 1
    assert merged[0]["text"] == "Acme Corp"


def test_merge_main_entity_priority_overrides_rollup():
    """Priority 1 (main_entity_text match) still fires above Priority
    2 (type rollup). A main_entity match wins outright, even if it
    would otherwise have collapsed compatibly."""
    spacy_list = [_make("Acme Corp", 0, 9, spacy_type="ORG", mode="spacy")]
    gliner_list = [_make("Acme Corp", 0, 9, gliner_type="COMPANY", mode="gliner")]

    merged = _merge_entity_lists(
        spacy_list, gliner_list,
        main_entity_text="Acme Corp",
        subtype_to_parent=TAXONOMY,
    )
    assert len(merged) == 1
    # Main entity wins outright — first-seen typed candidate retained.
    assert merged[0]["text"] == "Acme Corp"


def test_merge_three_way_rollup_to_deepest_leaf():
    """Three-deep taxonomy (CEO → EXECUTIVE → PERSON). When all three
    spans overlap, the merge should land at the deepest leaf."""
    deep_taxonomy = {"CEO": "EXECUTIVE", "EXECUTIVE": "PERSON"}
    e1 = [_make("Jane Smith", 0, 10, spacy_type="PERSON", mode="spacy")]
    e2 = [_make("Jane Smith", 0, 10, gliner_type="EXECUTIVE", mode="gliner")]
    e3 = [_make("Jane Smith", 0, 10, gliner_type="CEO", mode="gliner_v2")]

    merged = _merge_entity_lists(e1, e2, e3, subtype_to_parent=deep_taxonomy)
    assert len(merged) == 1
    # The deepest type CEO wins as leaf; provenance unions all three.
    leaf_type = merged[0].get("gliner_type") or merged[0].get("spacy_type")
    assert leaf_type == "CEO"
    assert set(merged[0]["provenance"]) == {"spacy", "gliner", "gliner_v2"}


def test_merge_disjoint_spans_pass_through_unchanged():
    """Sanity: non-overlapping spans must not interact."""
    spacy_list = [_make("Acme", 0, 4, spacy_type="ORG", mode="spacy")]
    gliner_list = [_make("Widget", 10, 16, gliner_type="PRODUCT", mode="gliner")]

    merged = _merge_entity_lists(
        spacy_list, gliner_list, subtype_to_parent=TAXONOMY,
    )
    assert len(merged) == 2
