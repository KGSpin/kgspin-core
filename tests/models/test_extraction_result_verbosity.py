"""Tests for `provenance_verbosity` toggle on ExtractionResult /
Entity serialisation (sprint-v2 Task C).

Acceptance gates:
  - `verbosity="minimal"` (default) reproduces pre-sprint output
    byte-identically vs the golden file in fixtures/.
  - `verbosity="full"` adds slug_bag (with candidates) per entity.
  - Invalid values raise ValueError.
  - to_json round-trips JSON-parseable for both verbosities.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from kgspin_core.execution._fan_out_types import SlugCandidate
from kgspin_core.execution._slug_span import SlugSpan

from .fixtures.golden_extraction_fixture import build_fixture


_GOLDEN_PATH = (
    pathlib.Path(__file__).parent
    / "fixtures"
    / "extraction_result_golden_pre_sprint.json"
)


def _minimal_without_provenance(result) -> str:
    """Serialize minimal output, stripping the non-deterministic
    ``_provenance`` block so the byte-identity contract on the *semantic*
    payload (entities/relationships/provenance/...) still holds.

    adds a top-level
    ``_provenance`` triple to every artifact. Its ``code_sha`` (live git),
    ``host`` (live hostname), and ``run_timestamp`` are environment-dependent,
    so they cannot be byte-compared against a frozen golden. The block's
    presence and shape are asserted separately in
    ``test_provenance_block_present_and_well_formed``.
    """
    d = result.to_dict()
    d.pop("_provenance", None)
    return json.dumps(d, indent=2, default=str, sort_keys=True)


def test_minimal_verbosity_byte_identical_to_pre_sprint():
    """Default verbosity produces byte-identical output to the golden
    (excluding the new non-deterministic ``_provenance`` block)."""
    result = build_fixture()
    new_minimal = _minimal_without_provenance(result)
    golden = _GOLDEN_PATH.read_text()
    assert new_minimal == golden, (
        "minimal verbosity must reproduce pre-sprint output byte-identically "
        "(modulo the _provenance block)"
    )


def test_minimal_verbosity_holds_with_populated_slug_bag():
    """Even when entities carry slug_bag in memory, minimal output stays
    byte-identical (the toggle is pure projection, not a state mutation)."""
    result = build_fixture()
    cand = SlugCandidate(
        raw_text="Acme Corp",
        char_offset=0,
        sentence_index=0,
        type_scores={"ORG": 0.95},
    )
    span = SlugSpan(
        text="Acme Corp",
        char_offset=0,
        char_len=9,
        ner_signal=True,
        type_confidence=0.95,
        candidates=[cand],
    )
    result.entities[0].slug_bag.append(span)
    new_minimal = _minimal_without_provenance(result)
    golden = _GOLDEN_PATH.read_text()
    assert new_minimal == golden, (
        "minimal verbosity must hide slug_bag even when it is populated "
        "in memory"
    )


def test_provenance_block_present_and_well_formed():
    """Every artifact carries a top-level ``_provenance`` triple."""
    result = build_fixture()
    out = result.to_dict()
    assert "_provenance" in out, "every artifact must embed _provenance"
    p = out["_provenance"]
    # the three gate axes must always be present and non-empty for a real run
    for axis in ("code_sha", "bundle_version", "pipeline_version"):
        assert axis in p, f"_provenance missing gate axis {axis!r}"
        assert p[axis], f"_provenance.{axis} must be non-empty"
    assert p["schema"] == "kgspin-provenance-v1"
    # bundle_version is always <semver>@<hash-or-marker>
    assert "@" in p["bundle_version"]
    # informational axes present (not gated)
    assert "host" in p and "run_timestamp" in p


def test_full_verbosity_adds_slug_bag():
    """`verbosity='full'` adds slug_bag with the candidates audit trail."""
    result = build_fixture()
    cand = SlugCandidate(
        raw_text="Acme Corp",
        char_offset=0,
        sentence_index=0,
        type_scores={"ORG": 0.95},
    )
    span = SlugSpan(
        text="Acme Corp",
        char_offset=0,
        char_len=9,
        ner_signal=True,
        type_confidence=0.95,
        candidates=[cand],
    )
    result.entities[0].slug_bag.append(span)
    full = result.to_dict(verbosity="full")
    assert "slug_bag" in full["entities"][0]
    assert full["entities"][0]["slug_bag"][0]["text"] == "Acme Corp"
    bag = full["entities"][0]["slug_bag"][0]
    assert bag["candidates"][0]["raw_text"] == "Acme Corp"
    assert bag["candidates"][0]["type_scores"] == {"ORG": 0.95}


def test_invalid_verbosity_raises_valueerror():
    """`verbosity='loud'` rejected with ValueError."""
    result = build_fixture()
    with pytest.raises(ValueError, match="verbosity must be one of"):
        result.to_dict(verbosity="loud")


def test_full_verbosity_round_trip_json_parseable():
    """`to_json(verbosity='full')` returns valid parseable JSON."""
    result = build_fixture()
    cand = SlugCandidate(
        raw_text="Acme Corp",
        char_offset=0,
        sentence_index=0,
        type_scores={"ORG": 0.95},
    )
    result.entities[0].slug_bag.append(
        SlugSpan(
            text="Acme Corp",
            char_offset=0,
            char_len=9,
            candidates=[cand],
        )
    )
    raw = result.to_json(verbosity="full")
    parsed = json.loads(raw)
    assert parsed["entities"][0]["slug_bag"][0]["text"] == "Acme Corp"


def test_to_json_default_is_minimal():
    """`to_json()` with no kwarg defaults to minimal."""
    result = build_fixture()
    cand = SlugCandidate(
        raw_text="Acme Corp",
        char_offset=0,
        sentence_index=0,
        type_scores={"ORG": 0.95},
    )
    result.entities[0].slug_bag.append(
        SlugSpan(
            text="Acme Corp",
            char_offset=0,
            char_len=9,
            candidates=[cand],
        )
    )
    raw = result.to_json()
    parsed = json.loads(raw)
    assert "slug_bag" not in parsed["entities"][0]
