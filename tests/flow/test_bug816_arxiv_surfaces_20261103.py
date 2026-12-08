"""BUG-816 on the real documents: why the three arXiv candidates had no located span. Model-free.

The re-run of the tuner's L1 documents on the fix (core 3f8f78813, flow
``discovery_deep``, bundle A0A3-S2c control, arxiv_paper genre) completed all three. Each refused
exactly one candidate, ``birth_refused_no_located_span``, cause ``straddles_sentence_join``:

    arxiv:2203.15439  default:nearest          surface ", nearest"            (in the ledger)
    arxiv:2302.11052  default:although batch   surface ". Although batch"     (inferred: key + cause)
    arxiv:2605.00515  default:sci china inf    surface ',” Sci. China Inf'    (in the ledger, period-stripped)

The common shape: a spaCy span that OPENS ON PUNCTUATION glued to the previous word. In the chunk
the occurrence crosses a sentence join, so ``_chunk_to_doc`` gives no span (correct), and the
BUG-707 document lookup ``_document_spans`` cannot match either, because its ``(?<!\\w)`` lead
anchor sits before the punctuation and the punctuation follows a letter. The text without the
leading punctuation IS in the document. These cases pin that state on the real excerpts; whether
the lookup (or the detector surface) should change is a separate ruling, not this file.

Excerpts are verbatim from the L1 export texts. The sentence split puts the join inside the
surface, which is the state the run reported (for 2605.00515 it is the abbreviation period after
``Sci.``; for 2302.11052 the sentence end before ``Although``; for 2203.15439 the split is
constructed at the comma to reach the same state).
"""
from __future__ import annotations

import pytest

from kgspin_core.flow.spine_bindings import _chunk_to_doc, _close_chunk, _document_spans

CASES = [
    pytest.param("hardware-friendly manner, nearest voting is exploited in",
                 ["hardware-friendly manner,", "nearest voting is exploited in"],
                 ", nearest", "nearest", id="arxiv_2203.15439"),
    pytest.param("Learning contextual information. Although batch negative",
                 ["Learning contextual information.", "Although batch negative"],
                 ". Although batch", "Although batch", id="arxiv_2302.11052"),
    pytest.param("Architectures and technologies,” Sci. China Inf. Sci., vol. 68",
                 ["Architectures and technologies,” Sci.", "China Inf.", "Sci., vol. 68"],
                 ",” Sci. China Inf", "Sci. China Inf", id="arxiv_2605.00515"),
]


def _chunk(doc: str, parts: list) -> dict:
    sents, at = [], 0
    for i, p in enumerate(parts):
        start = doc.index(p, at)
        sents.append({"text": p, "start": start, "end": start + len(p), "index": i})
        at = start + len(p)
    return _close_chunk(sents, 0)


@pytest.mark.parametrize("doc,parts,surface,bare", CASES)
def test_the_occurrence_straddles_a_join_and_the_document_lookup_misses(doc, parts, surface, bare):
    chunk = _chunk(doc, parts)
    at = chunk["text"].find(surface)
    assert at >= 0, "the detector's surface is in the joined chunk text"
    assert _chunk_to_doc(chunk, at, len(surface)) is None          # straddles a sentence join
    assert _document_spans(doc, surface, chunk) == []              # the BUG-816 state
    # the cause: the leading punctuation; the bare text is in the document
    [(s, e)] = _document_spans(doc, bare, chunk)
    assert doc[s:e] == bare
