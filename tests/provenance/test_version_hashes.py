"""Tests for the triple-hash canonicalization rule (Phase 2 INSTALLATION).

The hard-coded expected hashes here are the **cross-version stability
contract**. If a future Python version changes float ``repr()`` semantics
or ``json.dumps`` ordering, these tests fail loudly so the change is
caught before customers see hash drift.
"""

from __future__ import annotations

import math
import os
from unittest import mock

import pytest

from kgspin_core.provenance import (
    HashCanonicalizationError,
    TripleHash,
    bundle_version_hash,
    freeze_for_extraction,
    installation_version_hash,
    pipeline_version_hash,
)
from kgspin_core.provenance.version_hashes import _canonical_json, _stable_hash


# ---------------------------------------------------------------------------
# Canonical JSON / stable hash primitives
# ---------------------------------------------------------------------------


def test_canonical_json_sorts_keys():
    a = _canonical_json({"b": 1, "a": 2})
    b = _canonical_json({"a": 2, "b": 1})
    assert a == b == '{"a":2,"b":1}'


def test_canonical_json_sorts_nested_keys():
    a = _canonical_json({"outer": {"z": 1, "a": 2}})
    assert a == '{"outer":{"a":2,"z":1}}'


def test_canonical_json_preserves_list_order():
    """Lists keep their insertion order — order-sensitive lists carry meaning."""
    a = _canonical_json([3, 1, 2])
    assert a == "[3,1,2]"


def test_canonical_json_no_whitespace():
    a = _canonical_json({"x": [1, 2, {"y": "z"}]})
    assert " " not in a


def test_canonical_json_ensure_ascii():
    a = _canonical_json({"x": "café"})
    # ensure_ascii=True → non-ASCII escaped
    assert "café" not in a
    assert "\\u" in a


def test_canonical_json_rejects_nan():
    with pytest.raises(HashCanonicalizationError):
        _canonical_json({"x": float("nan")})


def test_canonical_json_rejects_inf():
    with pytest.raises(HashCanonicalizationError):
        _canonical_json({"x": float("inf")})


def test_canonical_json_rejects_neg_inf():
    with pytest.raises(HashCanonicalizationError):
        _canonical_json({"x": float("-inf")})


def test_stable_hash_is_deterministic():
    payload = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}}
    h1 = _stable_hash(payload)
    h2 = _stable_hash(payload)
    assert h1 == h2
    assert len(h1) == 16


def test_stable_hash_changes_with_input():
    h1 = _stable_hash({"a": 1})
    h2 = _stable_hash({"a": 2})
    assert h1 != h2


def test_stable_hash_invariant_to_key_order():
    h1 = _stable_hash({"a": 1, "b": 2})
    h2 = _stable_hash({"b": 2, "a": 1})
    assert h1 == h2


def test_stable_hash_changes_with_list_order():
    """Lists ARE order-sensitive — anchor-list order carries meaning."""
    h1 = _stable_hash({"items": [1, 2, 3]})
    h2 = _stable_hash({"items": [3, 2, 1]})
    assert h1 != h2


def test_stable_hash_cross_version_stability():
    """Hard-coded expected hash for a fixture payload.

    If this fails, Python's float ``repr()`` or ``json.dumps`` ordering
    changed. Investigate before bumping the constant — customers depend
    on hash stability.
    """
    payload = {
        "x": 0.1,
        "y": 1.0 / 3.0,
        "name": "fixture",
        "items": [1, 2, 3],
    }
    h = _stable_hash(payload)
    # Locked at 2026-04-26 against CPython 3.13.
    assert h == "00d9b544577a7abc", f"hash drift detected: got {h!r}"


# ---------------------------------------------------------------------------
# Pipeline version hash
# ---------------------------------------------------------------------------


def test_pipeline_version_hash_is_16_hex_chars():
    h = pipeline_version_hash()
    assert len(h) == 16
    assert all(c in "0123456789abcdef" for c in h)


def test_pipeline_version_hash_respects_commit_override():
    """KGSPIN_CORE_COMMIT_OVERRIDE makes the hash deterministic in tests."""
    # Bypass the lru_cache by clearing it.
    from kgspin_core.provenance.version_hashes import _kgspin_core_commit
    _kgspin_core_commit.cache_clear()

    with mock.patch.dict(os.environ, {"KGSPIN_CORE_COMMIT_OVERRIDE": "abc123"}):
        h1 = pipeline_version_hash()
    _kgspin_core_commit.cache_clear()
    with mock.patch.dict(os.environ, {"KGSPIN_CORE_COMMIT_OVERRIDE": "abc123"}):
        h2 = pipeline_version_hash()
    assert h1 == h2

    _kgspin_core_commit.cache_clear()
    with mock.patch.dict(os.environ, {"KGSPIN_CORE_COMMIT_OVERRIDE": "def456"}):
        h3 = pipeline_version_hash()
    assert h1 != h3
    _kgspin_core_commit.cache_clear()


# ---------------------------------------------------------------------------
# Bundle / installation hashes
# ---------------------------------------------------------------------------


def test_bundle_version_hash_deterministic():
    bundle = {
        "version": "1.0.0",
        "domain": "test",
        "entity_fingerprints": {},
    }
    assert bundle_version_hash(bundle) == bundle_version_hash(bundle)


def test_bundle_version_hash_changes_on_field_mutation():
    base = {"domain": "test", "version": "1.0"}
    alt = {"domain": "test", "version": "1.1"}
    assert bundle_version_hash(base) != bundle_version_hash(alt)


def test_installation_version_hash_deterministic():
    cfg = {
        "nli_max_candidates_per_sentence": 64,
        "chunking_max_chars": 40000,
        "chunking_overlap": 0.15,
    }
    assert installation_version_hash(cfg) == installation_version_hash(cfg)


def test_installation_version_hash_changes_on_field_mutation():
    base = {"extraction_max_workers": 1}
    alt = {"extraction_max_workers": 4}
    assert installation_version_hash(base) != installation_version_hash(alt)


# ---------------------------------------------------------------------------
# TripleHash + freeze_for_extraction
# ---------------------------------------------------------------------------


def test_triple_hash_is_frozen():
    th = TripleHash(pipeline="p", bundle="b", installation="i")
    with pytest.raises(Exception):
        # frozen dataclass — assignment raises FrozenInstanceError
        th.pipeline = "x"  # type: ignore[misc]


def test_triple_hash_to_dict():
    th = TripleHash(pipeline="aaaaa", bundle="bbbbb", installation="ccccc")
    assert th.to_dict() == {
        "pipeline_version_hash": "aaaaa",
        "bundle_version_hash": "bbbbb",
        "installation_version_hash": "ccccc",
    }


def test_freeze_for_extraction_returns_triple_hash():
    bundle = {"domain": "test", "version": "1.0"}
    install = {"extraction_max_workers": 1}
    th = freeze_for_extraction(bundle, install)
    assert isinstance(th, TripleHash)
    assert len(th.pipeline) == 16
    assert len(th.bundle) == 16
    assert len(th.installation) == 16


def test_freeze_for_extraction_isolates_bundle_from_installation():
    """Mutating only the bundle changes only bundle_version_hash."""
    bundle_a = {"domain": "test"}
    bundle_b = {"domain": "test", "extra": "field"}
    install = {"extraction_max_workers": 1}
    th_a = freeze_for_extraction(bundle_a, install)
    th_b = freeze_for_extraction(bundle_b, install)
    assert th_a.bundle != th_b.bundle
    assert th_a.installation == th_b.installation


def test_freeze_for_extraction_isolates_installation_from_bundle():
    """Mutating only the installation changes only installation_version_hash."""
    bundle = {"domain": "test"}
    install_a = {"extraction_max_workers": 1}
    install_b = {"extraction_max_workers": 4}
    th_a = freeze_for_extraction(bundle, install_a)
    th_b = freeze_for_extraction(bundle, install_b)
    assert th_a.installation != th_b.installation
    assert th_a.bundle == th_b.bundle


def test_freeze_for_extraction_is_reproducible():
    """Same inputs → same triple-hash. The reproducibility contract."""
    bundle = {"domain": "test", "items": [1, 2, 3]}
    install = {"extraction_max_workers": 4}
    th1 = freeze_for_extraction(bundle, install)
    th2 = freeze_for_extraction(bundle, install)
    assert th1 == th2
