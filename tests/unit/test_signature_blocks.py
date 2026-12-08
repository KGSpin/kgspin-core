"""Signature-block → sentence normalization — Task 5


Structural layout normalization: ``/s/ Name — Title`` blocks become a neutral
synthetic clause per signatory so the relationship matcher can reach the
dominant ``holds_position_at`` signature-block residue. The parser stays purely
structural — these tests assert text-level behavior, NO entity/rel IDs.
"""
from __future__ import annotations

import time

from kgspin_core.execution.signature_blocks import (
    extract_signature_sentences,
    normalize_signature_blocks,
)


def test_em_dash_signature_extracts_name():
    text = "/s/ Thomas D. Avelin — Chief Executive Officer and Director\n"
    out = extract_signature_sentences(text)
    assert len(out) == 1
    _, sentence = out[0]
    assert sentence == "Thomas D. Avelin holds a position at the Company."


def test_signature_block_prefix_and_initials():
    text = "Signature block: /s/ J. J. Pellan — Chief Financial Officer\n"
    out = extract_signature_sentences(text)
    assert out[0][1] == "J. J. Pellan holds a position at the Company."


def test_repeated_name_after_dash_takes_pre_dash_name():
    text = "/s/ J. Valdane — J. Valdane, Chairman of the Board and Chief Executive Officer\n"
    out = extract_signature_sentences(text)
    assert out[0][1] == "J. Valdane holds a position at the Company."


def test_hyphenated_surname_survives():
    # an in-word hyphen must NOT be treated as a Name—Title delimiter.
    text = "/s/ Mary Smith-Jones\n"
    out = extract_signature_sentences(text)
    assert out[0][1] == "Mary Smith-Jones holds a position at the Company."


def test_multiple_signatories():
    text = (
        "/s/ Alec Gorvell — Director\n"
        "/s/ Andrea Jung — Director\n"
        "/s/ Arthur D. Levinson — Director and Chair of the Board\n"
    )
    out = extract_signature_sentences(text)
    names = [s.split(" holds")[0] for _, s in out]
    assert names == ["Alec Gorvell", "Andrea Jung", "Arthur D. Levinson"]


def test_no_signature_marker_is_noop():
    text = "The Company reported strong revenue growth in fiscal 2024."
    assert extract_signature_sentences(text) == []
    enriched, ranges = normalize_signature_blocks(text)
    assert enriched == text and ranges == []


def test_normalize_inserts_after_block_preserving_original():
    text = "Header.\n/s/ Tom Avelin — CEO\nFooter."
    enriched, ranges = normalize_signature_blocks(text)
    # original signature text is retained (inserted, not substituted)
    assert "/s/ Tom Avelin — CEO" in enriched
    assert "Tom Avelin holds a position at the Company." in enriched
    assert len(ranges) == 1
    s, e = ranges[0]
    assert enriched[s:e] == "Tom Avelin holds a position at the Company."


def test_marker_without_name_is_skipped():
    text = "/s/ \n/s/ (Principal Officer)\n"
    # first has no descriptor; second's descriptor opens with a paren → empty
    assert extract_signature_sentences(text) == []


def test_redos_safety_pathological_input_is_linear():
    # A large malformed run (no newline, no paren) must not blow up: the bounded
    # negated class caps the match and the scan stays linear.
    pathological = "/s/ " + "A " * 100_000
    t0 = time.perf_counter()
    out = extract_signature_sentences(pathological)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"signature regex took {elapsed:.2f}s — possible ReDoS"
    # one marker → at most one synthetic sentence
    assert len(out) <= 1


def test_offsets_descending_apply_without_corruption():
    text = "/s/ A B — X\nmid prose\n/s/ C D — Y\n"
    enriched, ranges = normalize_signature_blocks(text)
    assert "A B holds a position at the Company." in enriched
    assert "C D holds a position at the Company." in enriched
    # both synthetic ranges land on the expected text
    for s, e in ranges:
        assert enriched[s:e].endswith("holds a position at the Company.")
