"""Phase-A source-span capture for relationship provenance.

Authoritative contract (Phase A):
``docs/cross-repo/provenance-contract-20260617.md``.

Every relationship must carry a provenance block exposing the verbatim
sentence it was extracted from, the source document id, and the character
offsets of that sentence inside the document::

    relationship.provenance = {
        "source_span":     {"char_start": <int>, "char_end": <int>},
        "source_sentence": "<verbatim sentence from the source document>",
        "source_doc_id":   "<the document the span came from>",
    }

``source_sentence`` and ``source_doc_id`` already live on every
:class:`~kgspin_core.models.lineage.Evidence` (as ``sentence_text`` and
``source_document``). The missing Phase-A piece is the character span: every
``Evidence.character_span`` ships ``None`` today. This module fills it.

The span is located by finding the verbatim ``sentence_text`` inside the
document's reference text, so the invariant held by construction is::

    reference_text[char_start:char_end] == evidence.sentence_text

That is exactly the demo-signal the contract requires: the persisted
``source_sentence`` is verifiably the actual sentence at ``source_span`` in
``source_doc_id`` — real evidence, not a synthesized ``{subject}{predicate}
{object}`` template.

Design notes:

* **Pure + domain-agnostic.** Plain string search; no bundle, model, network,
  or filesystem access. Safe to call from the single dispatch funnel for every
  extractor path (discovery, fan-out, agentic).
* **Honest about misses.** A ``sentence_text`` that is empty, or that is not a
  verbatim substring of the reference text (e.g. an LLM-paraphrased evidence
  string from an agentic path, or a synthetic ``"Derived from …"`` reasoner
  sentence), leaves the span ``None``. We never fabricate an offset — an absent
  span is an honest "no verbatim span" marker, mirroring the ``"unknown"``
  philosophy already used by the provenance envelope.
* **Phase B is untouched.** ``confidence`` / ``verification_status`` are
  reserved for Phase B (pending the VP-DS gold-set protocol) and are NOT
  populated here.
"""

from __future__ import annotations

from typing import Iterable


def stamp_source_spans(relationships: Iterable, reference_text: str) -> int:
    """Stamp ``evidence.character_span`` on each relationship, in place.

    For every relationship whose ``evidence.sentence_text`` is a verbatim
    substring of ``reference_text``, sets ``evidence.character_span`` to the
    ``(char_start, char_end)`` offsets such that
    ``reference_text[char_start:char_end] == evidence.sentence_text``.

    Relationships with no evidence, an empty sentence, or a sentence that is
    not found verbatim are left untouched (span stays ``None``).

    Args:
        relationships: iterable of objects exposing ``.evidence`` with a
            mutable ``character_span`` and a ``sentence_text`` attribute
            (duck-typed to avoid a models<->provenance import cycle).
        reference_text: the document text the sentence offsets resolve
            against — the canonical document, or the post-transform scan view
            when the orchestrator enriched the input (e.g. table_to_sentences).

    Returns:
        The number of relationships whose span was successfully located.
    """
    if not reference_text:
        return 0

    stamped = 0
    for rel in relationships:
        evidence = getattr(rel, "evidence", None)
        if evidence is None:
            continue
        sentence = getattr(evidence, "sentence_text", "") or ""
        if not sentence:
            continue
        start = reference_text.find(sentence)
        if start < 0:
            # Not a verbatim substring — leave span None rather than fabricate.
            continue
        evidence.character_span = (start, start + len(sentence))
        stamped += 1
    return stamped
