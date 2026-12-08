"""Memo 09 regression tests for build_context_coreference_map.

Locks the layered-merge contract for fallback_tokens (bundle
protagonist.self_reference) and document_context. Pre-Memo-09 the function
silently dropped fallback_tokens whenever document_context was non-empty,
which broke fan-out runs (AAPL/JNJ/UHC) where bundle tokens like
"the Company" / "Registrant" never resolved to the filer.
"""

from kgspin_core.models.coreference import build_context_coreference_map


def test_fallback_tokens_merge_with_document_context():
    """Both sources populated, no overlap → both visible in coref_map."""
    document_context = {
        "sponsor": {"value": "Sanofi", "self_refs": ["the sponsor"]},
    }
    fallback_tokens = ["Our business", "the Company", "the Registrant"]
    coref_map, collisions = build_context_coreference_map(
        document_context=document_context,
        main_entity="Apple Inc.",
        fallback_tokens=fallback_tokens,
    )

    # Bundle fallback tokens → main_entity
    assert coref_map["our business"] == "Apple Inc."
    assert coref_map["the company"] == "Apple Inc."
    assert coref_map["the registrant"] == "Apple Inc."
    # Document context role → role value
    assert coref_map["the sponsor"] == "Sanofi"
    # No overlap → no collisions
    assert collisions == []


def test_document_context_wins_collision():
    """Token in BOTH sources → document_context value wins; collision logged."""
    document_context = {
        "sponsor": {"value": "Sanofi", "self_refs": ["the company"]},
    }
    fallback_tokens = ["the Company"]
    coref_map, collisions = build_context_coreference_map(
        document_context=document_context,
        main_entity="Apple Inc.",
        fallback_tokens=fallback_tokens,
    )

    # document_context wins on collision
    assert coref_map["the company"] == "Sanofi"

    # Collision side-effect contract: exactly one warning, format locked
    assert len(collisions) == 1
    msg = collisions[0]
    assert "the company" in msg.lower()
    assert "Apple Inc." in msg          # bundle value (overridden)
    assert "Sanofi" in msg              # role value (winner)
    assert "role=sponsor" in msg


def test_empty_document_context_uses_fallback_only():
    """Backward compat: empty document_context → fallback → main_entity."""
    coref_map, collisions = build_context_coreference_map(
        document_context={},
        main_entity="Apple Inc.",
        fallback_tokens=["Our business", "the Company"],
    )

    assert coref_map == {
        "our business": "Apple Inc.",
        "the company": "Apple Inc.",
    }
    assert collisions == []


def test_empty_fallback_tokens_uses_document_context_only():
    """Backward compat: no fallback → only document_context entries."""
    document_context = {
        "sponsor": {"value": "Sanofi", "self_refs": ["the sponsor"]},
        "registrant": {"value": "Apple Inc.", "self_refs": ["the registrant"]},
    }
    coref_map, collisions = build_context_coreference_map(
        document_context=document_context,
        main_entity="",
        fallback_tokens=None,
    )

    assert coref_map == {
        "the sponsor": "Sanofi",
        "the registrant": "Apple Inc.",
    }
    assert collisions == []
