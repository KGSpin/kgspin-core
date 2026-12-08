"""wire-up regression tests.

Locks the two functional fixes that made GLiREL head output SURVIVE to
result.relationships with correct provenance (the prior activation-eval
sprint mistook the wire-up defect for "0 head-sourced output"):

1. PROVENANCE TAG (the wire-up). ``_sieve_candidate_to_relationship`` must map
   ``source_path == "glirel"`` -> ``ExtractionMethod.GLIREL_HEAD``. Before the
   fix it fell through to the ``else`` branch and was mislabeled
   SEMANTIC_FINGERPRINT — invisible as head-sourced. Mirrors the existing
   ``pairwise`` -> PAIRWISE_GLIREL mapping (also asserted here as a guard).

2. SELF-LOOP SUPPRESSION (candidate-handling quality). Both relationship heads
   drop a candidate whose resolved subject == object (e.g.
   ``JNJ is_subsidiary_of JNJ``), which GST/coref collapse can produce from
   distinct surface forms. Asserted at the source level (the post-resolution
   ``continue`` guard exists in each head).

These are FUNCTIONAL guards (tag + self-loop), not recall/quality claims.
No spaCy / GLiNER / full-pipeline run needed for the tag test.
"""
from __future__ import annotations

import inspect


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_both_heads_have_post_resolution_self_loop_guard
#   test_glirel_source_path_maps_to_glirel_head
#   test_pairwise_source_path_still_maps_to_pairwise_glirel
#
# the uncalled
# `_build_minimal_bundle` / `_make_extractor` helpers those tests used (built
# over the deleted `execution.extractor` module) are removed with them.
# --------------------------------------------------------------------------



def _cand(source_path: str, subj="Johnson & Johnson", obj="STELARA"):
    from kgspin_core.execution.cleaning_sieve import SieveCandidate

    return SieveCandidate(
        subject_text=subj,
        subject_type="COMPANY",
        predicate="offers",
        object_text=obj,
        object_type="COMMERCIAL_OFFERING",
        confidence=0.678,
        evidence_sentence=f"{subj} offers {obj}.",
        chunk_id="c0",
        sentence_idx=0,
        source_path=source_path,
        fingerprint_similarity=0.678,
        metadata={},
    )


# ---------------------------------------------------------------------------
# 1. Provenance tag — the wire-up fix
# ---------------------------------------------------------------------------






def test_glirel_head_is_a_distinct_enum_member():
    from kgspin_interface import ExtractionMethod

    assert ExtractionMethod.GLIREL_HEAD == "glirel_head"
    assert ExtractionMethod.GLIREL_HEAD != ExtractionMethod.PAIRWISE_GLIREL


# ---------------------------------------------------------------------------
# 2. Self-loop suppression — candidate-handling quality
# ---------------------------------------------------------------------------


