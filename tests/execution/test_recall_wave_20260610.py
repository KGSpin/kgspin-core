"""unit tests for F3-core / F6-core.

Pinned examples come from an internal RCA:

* F3 (RCA-2): the slug fan-out's role projection zeroes GLiNER-confirmed
  PRODUCT slugs (`slug_type_incompatible_both_roles`) — REMICADE's
  fan-out drop point. Two opt-in escapes:
  - role-binding: a GLiNER-confirmed product slug binds the product
    target role of an offers-class anchor
    (`precision_pass.product_offers_role_binding_enabled`);
  - entity-only fallback: a product slug failing BOTH roles is emitted
    as a relationship-less entity
    (`precision_pass.product_entity_only_emission_enabled`).
* F6 (RCA-3 bug b): `normalize_signature_blocks` extracted nothing on
  block-rendered filings (html_to_text puts the signatory name on the
  line(s) AFTER `/s/`) and the flag was off everywhere. The pinned
  layouts: JNJ `"/s/\\n J. Valdane"`, UNH small-caps shrapnel
  `"/s/ A\\nNDREW\\n W\\nITTY\\n...\\nAndrew Witty"`.

Both fixes are bundle-opt-in; the parity tests pin flag-off inertness.
"""

from __future__ import annotations



from kgspin_core.execution._fan_out_types import AnchorHit
from kgspin_core.execution.signature_blocks import (
    extract_signature_sentences,
    normalize_signature_blocks,
)
from _native_bundle_double import NativeBundleDouble  # noqa: E402  (bundle stubs need the full NativeBundle surface)

# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT (pass 2). Each exercised code this sprint deleted; every one was
# confirmed by `pytest --tb=line` to fail on a ModuleNotFoundError naming a
# deleted module, not on an assertion.
#
# Removed:
#   TestSignatureUnifiedFanOutWiring::test_flag_off_parity_no_synthetic_clause
#   TestSignatureUnifiedFanOutWiring::test_flag_on_synthetic_clause_reaches_anchor_scan
#
# the uncalled scaffolding
# those tests (and the earlier-removed F3 seam tests) used — `_F3Bundle`,
# `_run_seam` (driving the deleted slug-fan-out module) and `_wiring_bundle`
# (over the deleted `execution.extractor`) — is removed with them.
# --------------------------------------------------------------------------


# ── F3: shared scaffolding ──────────────────────────────────────────────

ENTITY_TYPES = [
    "COMMERCIAL_OFFERING", "COMPANY", "CORPORATE_LEADER",
    "ORG", "PERSON", "PRODUCT",
]


def _anchor(predicate: str, sentence: str) -> AnchorHit:
    return AnchorHit(
        sentence_text=sentence, sentence_index=0, chunk_id="c0",
        predicate=predicate, similarity=0.0, threshold_used=0.0,
        anchor_span="kw", match_source="keyword", confidence=0.5,
        anchor_start=0, anchor_end=2, char_offset=0,
    )


REMICADE_SENT = (
    "Lower sales of REMICADE (infliximab) was due to continued "
    "biosimilar competition."
)


def _phrases(*specs):
    """Canned `_discover_entities_for_sentence` rows: (text, gliner_type)."""
    out = []
    pos = 0
    for text, gtype in specs:
        out.append({
            "text": text, "start": pos, "end": pos + len(text),
            "gliner_type": gtype, "gliner_confidence": 0.9,
            "discovery_mode": "gliner",
        })
        pos += len(text) + 1
    return out


# ── F3: role-binding escape ─────────────────────────────────────────────

class TestSignatureBlockLayouts:
    def test_title_line_skipped_to_reach_name(self):
        # UNH Roos block: the capitalized title cells precede the clean
        # name line — a structural name-shape test alone would capture
        # "Chief Accounting Officer".
        text = (
            "/s/ T\nHOMAS\n R\nOOS\n\nSenior Vice President and\n\n"
            "Chief Accounting Officer\n\n(principal accounting officer)\n\n"
            "February 27, 2025\n\nThomas Roos\n"
        )
        # (MAP):
        # the title-cell vocabulary is the pack's `office_titles`, handed to
        # the lexicon by the caller.
        from kgspin_core.execution.signature_blocks import (
            layout_lexicon_from_bundle,
        )

        titles = ["chief", "officer", "president", "executive", "vice",
                  "senior", "director", "chairman", "secretary",
                  "treasurer", "controller", "principal", "accounting",
                  "financial", "operating", "general", "counsel",
                  "attorney-in-fact", "member"]
        out = extract_signature_sentences(
            text, layout_lexicon_from_bundle(NativeBundleDouble(), title_tokens=titles),
            referent="the Company",
        )
        assert [s for _, s in out] == [
            "Thomas Roos holds a position at the Company."]

    def test_same_line_legacy_layout_still_captured(self):
        out = extract_signature_sentences("/s/ Jane Doe — Chief Executive\n", referent="the Company")
        assert [s for _, s in out] == [
            "Jane Doe holds a position at the Company."]

    def test_pinned_jnj_next_line_layout(self):
        # JNJ 10-K execution page: bare marker, name on the next line.
        # Pre-F6 this layout produced ZERO captures (18 markers, 0 names).
        text = "/s/\n J. Valdane\n\nChairman of the Board\n\nFebruary 13, 2025\n"
        out = extract_signature_sentences(text, referent="the Company")
        assert [s for _, s in out] == [
            "J. Valdane holds a position at the Company."]

    def test_pinned_unh_smallcaps_shrapnel_layout(self):
        # UNH 10-K: small-caps rendering splits the name into case
        # shrapnel; the clean form follows. The scan must skip the
        # shrapnel AND the capitalized title line.
        text = (
            "/s/ A\nNDREW\n W\nITTY\n\n"
            "Andrew Witty\n\nChief Executive Officer\n"
        )
        out = extract_signature_sentences(text, referent="the Company")
        assert [s for _, s in out] == [
            "Andrew Witty holds a position at the Company."]


    def test_scan_never_crosses_next_marker(self):
        # A nameless block must not steal the next block's signatory.
        text = "/s/\n123 Main Street\n/s/\n J. J. Pellan\n"
        out = extract_signature_sentences(text, referent="the Company")
        assert [s for _, s in out] == [
            "J. J. Pellan holds a position at the Company."]

    def test_date_and_paren_lines_rejected(self):
        text = "/s/\nFebruary 13, 2025\n(Principal Executive Officer)\n"
        assert extract_signature_sentences(text, referent="the Company") == []

    def test_no_marker_no_output(self):
        assert extract_signature_sentences("Plain prose, no signatures.", referent="the Company") == []

    def test_normalize_ranges_align_with_inserted_sentences(self):
        text = "/s/\n J. Valdane\n\nDirector\n\n/s/\n M. C. Beckerle\n\nDirector\n"
        enriched, ranges = normalize_signature_blocks(text, referent="the Company")
        assert len(ranges) == 2
        for start, end in ranges:
            assert enriched[start:end].endswith("the Company.")
        assert "J. Valdane holds a position at the Company." in enriched
        assert "M. C. Beckerle holds a position at the Company." in enriched

    def test_original_text_retained_inserted_not_substituted(self):
        text = "/s/\n J. Valdane\n"
        enriched, _ = normalize_signature_blocks(text, referent="the Company")
        assert "/s/" in enriched and " J. Valdane" in enriched
