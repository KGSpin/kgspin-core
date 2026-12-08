"""unit tests for F1-core / F2-core / F5.

Pinned examples come from an internal RCA:

* F1 (RCA-1): single-token lowercase admissions `biosimilar` / `contract`
  and the multi-word `covered outpatient drugs` (JNJ chunk_267).
* F2 (RCA-2): multi-word offers keywords `a treatment for` /
  `is indicated for` were unmatchable on fan-out's single-token Path 2.
* F5 (RCA-3): person-typed garbage classes — XBRL camel-run members,
  section headers, product surfaces — and the missing
  `Mr. Valdane` ↔ `Jorin Valdane` canonicalization (C0a tight-bound
  discipline: far-surname counterexamples must NOT merge).
"""

from __future__ import annotations

from kgspin_core.execution.anchor_head_gate import ANCHOR_SIGNAL_STRENGTH_KEY
import pytest

from kgspin_core.execution.anchor_scanner import (
    _scan_for_anchors,
    build_anchor_keyword_map,
    build_anchor_phrase_table,
    get_anchor_phrase_table,
)
from kgspin_core.execution.h_module import ExtractedEntity
from kgspin_core.execution._tight_window_coalescence import (
    coalesce_persons_tight_window,
    compute_person_surface_alias_map,
)
from _native_bundle_double import NativeBundleDouble, native_bundle  # noqa: E402  (bundle stubs need the full NativeBundle surface)


# ── helpers ─────────────────────────────────────────────────────────────

JNJ_DOC = (
    "Johnson & Johnson develops REMICADE (infliximab), a treatment for "
    "rheumatoid arthritis. REMICADE is indicated for Crohn's disease. "
    "The biosimilar market expanded. A biosimilar competes with REMICADE. "
    "Each biosimilar version is cheaper. The contract was renewed; a "
    "contract dispute followed; the contract terms held. Globex remains "
    "a competitor. Globex and Globex again."
)


def _cand(subj, st, obj, ot, predicate="offers", source_path="anchor_head"):
    return SieveCandidate(
        subject_text=subj, subject_type=st, predicate=predicate,
        object_text=obj, object_type=ot, confidence=0.9,
        evidence_sentence="x", chunk_id="c0", sentence_idx=0,
        source_path=source_path,
    )


# ── F1-core: Filter E lowercase extension ───────────────────────────────

class TestFilterETruecasingOracle:
    def _sieve(self, **kw):
        defaults = dict(
            proper_noun_gate_enabled=True,
            document_text=JNJ_DOC,
            type_saw_enabled=False,
            entropy_saw_enabled=False,
        )
        defaults.update(kw)
        return CleaningSieve(**defaults)












# ── F2-core: multi-word anchor phrase scan ──────────────────────────────

REL_ANCHORS = {
    "offers": {
        "enabled": True, ANCHOR_SIGNAL_STRENGTH_KEY: 0.8,
        "keywords": ["markets", "a treatment for", "is indicated for"],
    },
    "competes_with": {
        "enabled": True, ANCHOR_SIGNAL_STRENGTH_KEY: 0.7,
        "keywords": ["competition"],
    },
    "disabled_rel": {
        "enabled": False, ANCHOR_SIGNAL_STRENGTH_KEY: 0.5,
        "keywords": ["multi word never", "single"],
    },
}


def _Bundle(anchors):
    """A real bundle whose `relationships.<REL>` declare the scanner-shaped
    `anchors` above, in the YAML's own shape.

    The v6.3 loader always scans phrases (BUG-333), and a predicate is
    `enabled` exactly when it declares anchors — so a disabled entry is written
    as a predicate declaring none.
    """
    return native_bundle(relationships={
        name: {"anchors": list(spec["keywords"]) if spec.get("enabled") else [],
               "signal_strength": spec[ANCHOR_SIGNAL_STRENGTH_KEY]}
        for name, spec in anchors.items()})


class TestAnchorPhraseScan:
    def test_phrase_table_holds_only_enabled_multiword_keywords(self):
        table = build_anchor_phrase_table(REL_ANCHORS)
        phrases = {p for entries in table.values() for (_, p, _, _) in entries}
        assert phrases == {"a treatment for", "is indicated for"}

    def test_single_token_map_unchanged_by_phrase_support(self):
        kw_map = build_anchor_keyword_map(REL_ANCHORS)
        assert "markets" in kw_map
        # Multi-word keywords still land in the single-token map (legacy
        # shape, unmatchable there) — Path 2b is what matches them.
        assert "a treatment for" in kw_map

    def test_pinned_remicade_context_anchors_offers(self):
        # RCA-2 S1 drop point: this sentence previously produced ZERO
        # offers anchors (multi-word keyword unmatchable).
        sents = [{
            "text": "REMICADE (infliximab), a treatment for rheumatoid "
                    "arthritis, is sold worldwide.",
            "index": 0,
        }]
        hits = _scan_for_anchors(sents, _Bundle(REL_ANCHORS), None)
        offers = [h for h in hits if h.predicate == "offers"]
        assert len(offers) == 1
        assert offers[0].anchor_span == "a treatment for"
        assert offers[0].anchor_start >= 0
        assert offers[0].confidence == pytest.approx(0.8)

    def test_pinned_is_indicated_for_anchors_offers(self):
        sents = [{
            "text": "REMICADE is indicated for Crohn's disease.",
            "index": 0,
        }]
        hits = _scan_for_anchors(sents, _Bundle(REL_ANCHORS), None)
        assert [h.anchor_span for h in hits
                if h.predicate == "offers"] == ["is indicated for"]

    def test_single_token_behavior_unchanged_without_multiword_keywords(self):
        # Parity: a bundle with only single-token keywords produces the
        # same hits whether or not phrase support exists (empty table).
        anchors = {
            "offers": {"enabled": True, ANCHOR_SIGNAL_STRENGTH_KEY: 0.8,
                       "keywords": ["markets"]},
        }
        bundle = _Bundle(anchors)
        assert build_anchor_phrase_table(anchors) == {}
        sents = [
            {"text": "The company markets STELARA worldwide.", "index": 0},
            {"text": "REMICADE is indicated for Crohn's disease.", "index": 1},
        ]
        hits = _scan_for_anchors(sents, bundle, None)
        assert [(h.sentence_index, h.predicate, h.anchor_span)
                for h in hits] == [(0, "offers", "markets")]

    def test_phrase_and_single_token_coexist_in_one_sentence(self):
        sents = [{
            "text": "Amid competition, REMICADE is indicated for Crohn's "
                    "disease.",
            "index": 0,
        }]
        hits = _scan_for_anchors(sents, _Bundle(REL_ANCHORS), None)
        spans = {(h.predicate, h.anchor_span) for h in hits}
        assert ("competes_with", "competition") in spans
        assert ("offers", "is indicated for") in spans

    def test_phrase_emitted_once_per_sentence_predicate(self):
        sents = [{
            "text": "It is indicated for X and is indicated for Y.",
            "index": 0,
        }]
        hits = _scan_for_anchors(sents, _Bundle(REL_ANCHORS), None)
        assert len([h for h in hits
                    if h.anchor_span == "is indicated for"]) == 1

    def test_phrase_table_prebuilt_once_per_bundle(self):
        bundle = _Bundle(REL_ANCHORS)
        assert get_anchor_phrase_table(bundle) is get_anchor_phrase_table(bundle)

    def test_no_partial_phrase_match(self):
        sents = [{"text": "This is indicated clearly.", "index": 0}]
        hits = _scan_for_anchors(sents, _Bundle(REL_ANCHORS), None)
        assert hits == []




# ── F5: person-shape gate ───────────────────────────────────────────────

HONORIFICS = ("Mr.", "Ms.", "Mrs.", "Dr.")
DOC_LOWER = (
    "jorin valdane is ceo. mr. valdane became chairman. tremfya, impella "
    "and zelle are products."
)


class _GateBundle(NativeBundleDouble):
    entity_constraints = {
        "precision_pass": {"person_shape_gate_enabled": True}}
    entity_parent_types = {
        "CORPORATE_LEADER": "PERSON", "COMPANY": "ORGANIZATION"}
    linguistic_common = {"honorifics": list(HONORIFICS)}
    honorifics_extension: list = []
    unknown_type_credibility_threshold = None


class _GateOffBundle(_GateBundle):
    entity_constraints: dict = {}


PERSON_TYPES = {"PERSON", "CORPORATE_LEADER"}


def _ent(text, char_start, section_id=None, etype="CORPORATE_LEADER"):
    return ExtractedEntity(
        text=text, entity_type=etype,
        char_start=char_start, section_id=section_id)


class TestTightWindowCanonicalization:
    def test_merges_valdane_pair_within_window(self):
        survivors, alias_map = coalesce_persons_tight_window(
            [_ent("Jorin Valdane", 1000), _ent("Mr. Valdane", 1500)],
            honorifics=HONORIFICS, person_types=PERSON_TYPES)
        assert [e.text for e in survivors] == ["Jorin Valdane"]
        assert alias_map == {"mr. valdane": "Jorin Valdane"}

    def test_far_surname_counterexample_not_merged(self):
        # C0a discipline: the SEC signature-block mention thousands of
        # chars away preserves its abbreviated-form fact.
        survivors, alias_map = coalesce_persons_tight_window(
            [_ent("Jorin Valdane", 1000), _ent("J. Valdane", 51000)],
            honorifics=HONORIFICS, person_types=PERSON_TYPES)
        assert sorted(e.text for e in survivors) == [
            "J. Valdane", "Jorin Valdane"]
        assert alias_map == {}

    def test_distinct_initials_never_merge_even_proximal(self):
        survivors, alias_map = coalesce_persons_tight_window(
            [_ent("John Smith", 1000), _ent("Mary Smith", 1200)],
            honorifics=HONORIFICS, person_types=PERSON_TYPES)
        assert len(survivors) == 2 and alias_map == {}

    def test_bare_surname_cannot_bridge_distinct_people(self):
        # Hardening over parked C0a: with ≥2 distinct concrete initials,
        # "Mr. Smith" may not transitively union John and Mary.
        survivors, alias_map = coalesce_persons_tight_window(
            [_ent("John Smith", 1000), _ent("Mr. Smith", 1100),
             _ent("Mary Smith", 1200)],
            honorifics=HONORIFICS, person_types=PERSON_TYPES)
        assert len(survivors) == 3 and alias_map == {}

    def test_position_unknown_never_merges(self):
        # char_start 0 + no section is the "not set" sentinel — without
        # this the tight window degrades to document-global merging.
        survivors, alias_map = coalesce_persons_tight_window(
            [_ent("Jorin Valdane", 0), _ent("Mr. Valdane", 0)],
            honorifics=HONORIFICS, person_types=PERSON_TYPES)
        assert len(survivors) == 2 and alias_map == {}

    def test_same_section_is_a_window(self):
        survivors, alias_map = coalesce_persons_tight_window(
            [_ent("Jorin Valdane", 1000, "sec_1"),
             _ent("Mr. J. Valdane", 99000, "sec_1")],
            honorifics=HONORIFICS, person_types=PERSON_TYPES)
        assert [e.text for e in survivors] == ["Jorin Valdane"]
        assert alias_map == {"mr. j. valdane": "Jorin Valdane"}

    def test_abbreviated_only_window_left_untouched(self):
        survivors, alias_map = coalesce_persons_tight_window(
            [_ent("J. Valdane", 1000), _ent("Mr. J. Valdane", 1100)],
            honorifics=HONORIFICS, person_types=PERSON_TYPES)
        assert len(survivors) == 2 and alias_map == {}

    def test_non_person_types_pass_through(self):
        survivors, alias_map = coalesce_persons_tight_window(
            [_ent("Acme Corp", 1000, etype="COMPANY"),
             _ent("Acme", 1100, etype="COMPANY")],
            honorifics=HONORIFICS, person_types=PERSON_TYPES)
        assert len(survivors) == 2 and alias_map == {}

    def test_winner_keeps_loser_alias_provenance(self):
        survivors, _ = coalesce_persons_tight_window(
            [_ent("Jorin Valdane", 1000), _ent("Mr. Valdane", 1500)],
            honorifics=HONORIFICS, person_types=PERSON_TYPES)
        aliases = {a.identifier for a in survivors[0].aliases}
        assert "Mr. Valdane" in aliases

    def test_surface_alias_map_for_cross_pipeline_union(self):
        # The fan-out / union path: plain (text, char_start, section_id)
        # rows — demo signal 5's primitive.
        alias_map = compute_person_surface_alias_map(
            [("Mr. Valdane", 1500, None), ("Jorin Valdane", 1000, None),
             ("J. Valdane", 51000, None)],
            honorifics=HONORIFICS)
        assert alias_map == {"mr. valdane": "Jorin Valdane"}

    def test_surface_alias_map_none_position_never_merges(self):
        alias_map = compute_person_surface_alias_map(
            [("Mr. Valdane", None, None), ("Jorin Valdane", 1000, None)],
            honorifics=HONORIFICS)
        assert alias_map == {}
