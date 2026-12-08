"""
Shared spaCy utilities for dependency tree operations.

This module centralizes spaCy-related helpers used by both the
DiscoveryTool (SVO extraction) and the Anchor Head (nominalization
extraction) to avoid code duplication.
"""


def get_noun_phrase_span(token):
    """
    Get the full noun phrase span containing a token.

    Tries spaCy's built-in noun_chunks first for accuracy,
    then falls back to the token's subtree (capped at 10 tokens
    to avoid spanning the entire sentence).

    Args:
        token: A spaCy Token object.

    Returns:
        A spaCy Span covering the noun phrase.
    """
    doc = token.doc
    # Use spaCy's noun_chunks if the token falls within one
    for chunk in doc.noun_chunks:
        if token.i >= chunk.start and token.i < chunk.end:
            return chunk
    # Fallback: return the subtree span (capped to avoid huge spans)
    subtree_indices = sorted(t.i for t in token.subtree)
    if subtree_indices and len(subtree_indices) <= 10:
        return doc[min(subtree_indices):max(subtree_indices) + 1]
    # If subtree is too large, just return the token itself
    return doc[token.i:token.i + 1]
