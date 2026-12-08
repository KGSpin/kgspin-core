"""Tests for the ReDoS-safe PII scrubber (sprint Task 1 + BLOCKER A)."""

from __future__ import annotations

import time

import pytest

from kgspin_core.resolver.pii_scrubber import PIIScrubber, scrub_context


@pytest.fixture
def scrubber() -> PIIScrubber:
    return PIIScrubber()


# --- redaction correctness --------------------------------------------------


def test_redacts_fake_ssn(scrubber: PIIScrubber) -> None:
    report = scrubber.scrub("Employee SSN is 123-45-6789 per the filing.")
    assert "123-45-6789" not in report.scrubbed_context
    assert "[REDACTED_SSN]" in report.scrubbed_context
    assert report.redaction_counts.get("SSN") == 1


def test_redacts_email(scrubber: PIIScrubber) -> None:
    report = scrubber.scrub("Contact jane.doe@example.com for details.")
    assert "jane.doe@example.com" not in report.scrubbed_context
    assert "[REDACTED_EMAIL]" in report.scrubbed_context


def test_redacts_phone(scrubber: PIIScrubber) -> None:
    for raw in ("Call +1 (415) 555-0142 now", "tel 415-555-0142", "415.555.0142"):
        report = scrubber.scrub(raw)
        assert "555-0142" not in report.scrubbed_context and "555.0142" not in report.scrubbed_context
        assert "[REDACTED_PHONE]" in report.scrubbed_context


def test_multiple_pii_in_one_context(scrubber: PIIScrubber) -> None:
    report = scrubber.scrub(
        "SSN 123-45-6789, email a@b.co, phone 212-555-0188 all present."
    )
    assert report.total_redactions == 3
    assert {"SSN", "EMAIL", "PHONE"} <= set(report.redaction_counts)


def test_no_pii_is_untouched(scrubber: PIIScrubber) -> None:
    text = "NVIDIA Corporation reported record datacenter revenue."
    report = scrubber.scrub(text)
    assert report.scrubbed_context == text
    assert not report.had_pii


def test_empty_context(scrubber: PIIScrubber) -> None:
    assert scrubber.scrub("").scrubbed_context == ""
    assert scrubber.scrub_text("") == ""


def test_audit_spans_reference_original_offsets(scrubber: PIIScrubber) -> None:
    text = "SSN 123-45-6789 here"
    report = scrubber.scrub(text)
    assert report.spans
    pii_type, start, end = report.spans[0]
    assert pii_type == "SSN"
    assert text[start:end] == "123-45-6789"


def test_module_convenience() -> None:
    assert "[REDACTED_SSN]" in scrub_context("ssn 123-45-6789")


# --- FP guard (VP-DS): scrubbing context must not touch the surface --------




# --- ReDoS / performance (BLOCKER A) ---------------------------------------


@pytest.mark.parametrize(
    "evil",
    [
        "a" * 200_000,                       # long non-matching run
        ("123-45-678" * 20_000),             # near-SSN repetition
        ("a@" * 100_000),                    # near-email repetition
        ("(415)555" * 25_000),               # near-phone repetition
        ("1" * 200_000),                     # long digit run
    ],
)
def test_no_catastrophic_backtracking(scrubber: PIIScrubber, evil: str) -> None:
    """Linear-time patterns must scrub document-scale adversarial input fast.

    A backtracking regex would blow well past this budget on these inputs.
    """
    start = time.perf_counter()
    scrubber.scrub(evil)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, f"scrub took {elapsed:.3f}s — possible ReDoS"
