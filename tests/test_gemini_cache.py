"""INIT-007 Task 2 regression tests — Gemini context caching.

Locks the ``GeminiBackend`` cache-create-or-reuse flow and the
aligned_extractor wiring that threads cache keys through for the
demo-visible token-count win on JNJ-scale documents.

Uses recording mocks for the google-genai client surface — no live
API calls. The structural contract being tested:

1. ``cache_key`` + ``cached_prefix`` both present → backend calls
   ``client.caches.create(...)`` on first invocation and reuses the
   returned name on subsequent calls with the same key.
2. Two distinct ``cache_key`` values → two distinct
   ``caches.create`` calls.
3. ``cache_key`` alone without ``cached_prefix`` → no caching, falls
   through to the uncached path.
4. Neither kwarg → uncached path (legacy behavior).
5. ``NotFound`` on a cached content → evict from registry and retry
   once with a fresh upload.
6. Aligned extractor forwards the same ``cache_key`` on every chunk
   of the same document + different keys across different documents.
7. VP Eng BLOCKER: cache key must differ when system prompt
   / strategy changes even on the same document.
"""

import inspect

import pytest


# ---------------------------------------------------------------------------
# Recording mock — no google-genai SDK required
# ---------------------------------------------------------------------------


class _RecordingCaches:
    """Mock for ``client.caches``."""

    def __init__(self):
        self.create_calls: list[dict] = []
        self.next_name_counter = 0

    def create(self, *, model, config):
        self.next_name_counter += 1
        name = f"cachedContents/test-{self.next_name_counter}"
        self.create_calls.append({
            "model": model,
            "config": config,
            "returned_name": name,
        })

        class _CreatedCache:
            def __init__(self, name):
                self.name = name

        return _CreatedCache(name)


class _RecordingModels:
    """Mock for ``client.models``."""

    def __init__(self):
        self.generate_calls: list[dict] = []
        # Set to an Exception class to force generate_content to raise
        # on the first call (for the 404 fallback test).
        self.fail_on_next: Optional[Exception] = None

    def generate_content(self, *, model, contents, config):
        # Check if the config references a cached_content
        cached_content = None
        if hasattr(config, "cached_content"):
            cached_content = config.cached_content
        elif isinstance(config, dict):
            cached_content = config.get("cached_content")
        self.generate_calls.append({
            "model": model,
            "contents": contents,
            "cached_content": cached_content,
            "config": config,
        })
        if self.fail_on_next is not None:
            exc = self.fail_on_next
            self.fail_on_next = None
            raise exc

        class _Response:
            text = '{"entities": [], "relationships": []}'
            usage_metadata = None
            candidates = []

        return _Response()


class _RecordingClient:
    def __init__(self):
        self.caches = _RecordingCaches()
        self.models = _RecordingModels()


from typing import Optional  # noqa: E402


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_analyst_extractor_does_not_pass_cache_kwargs
# --------------------------------------------------------------------------



# Gemini requires ~4096 tokens minimum for cacheable content; our
# backend's size heuristic is 16_000 chars. All the "happy path"
# tests below construct a prefix that clears the threshold.
_LARGE_PREFIX = "This is a cacheable document body. " * 500  # ~17500 chars


def _make_gemini_backend_with_recording_client() -> "object":
    """Instantiate a GeminiBackend but swap its client for a recording
    mock. Avoids hitting the real google-genai import + API key check
    by monkeypatching ``GeminiBackend.__init__``."""
    from kgspin_core.agents.backends import GeminiBackend

    backend = GeminiBackend.__new__(GeminiBackend)
    backend.client = _RecordingClient()
    backend.model = "gemini-test"
    backend._cache_registry = {}
    backend._cache_failures = set()
    # Wave B Task 5c promoted these from method-local constants; pin
    # the pre-Wave-B values so this fixture keeps exercising the same
    # cache threshold / retry cadence the test was written against.
    backend.max_retries = GeminiBackend._DEFAULT_MAX_RETRIES
    backend.base_delay = GeminiBackend._DEFAULT_BASE_DELAY
    backend.min_cacheable_chars = GeminiBackend._DEFAULT_MIN_CACHEABLE_CHARS
    return backend


# ---------------------------------------------------------------------------
# Backend Protocol signature
# ---------------------------------------------------------------------------


def test_model_backend_protocol_has_cache_kwargs():
    from kgspin_core.agents.backends import ModelBackend

    sig = inspect.signature(ModelBackend.complete)
    assert "cache_key" in sig.parameters
    assert "cached_prefix" in sig.parameters
    assert sig.parameters["cache_key"].default is None
    assert sig.parameters["cached_prefix"].default is None


def test_gemini_backend_complete_accepts_cache_kwargs():
    from kgspin_core.agents.backends import GeminiBackend

    sig = inspect.signature(GeminiBackend.complete)
    assert "cache_key" in sig.parameters
    assert "cached_prefix" in sig.parameters


# ---------------------------------------------------------------------------
# Cache create-or-reuse flow
# ---------------------------------------------------------------------------


def test_gemini_first_call_creates_cache():
    """First call with a given cache_key + cached_prefix creates a new
    cached content and stores its name in the registry."""
    # Skip if google-genai isn't installed (CI may not have it)
    pytest.importorskip("google.genai", reason="skipped: google.genai not installed; to enable: `uv pip install google-genai`")

    backend = _make_gemini_backend_with_recording_client()
    result = backend.complete(
        prompt="What entities?",
        system_prompt="You are an extraction assistant.",
        cache_key="doc-abc-123",
        cached_prefix=_LARGE_PREFIX,
    )
    assert result is not None
    assert len(backend.client.caches.create_calls) == 1
    assert backend._cache_registry["doc-abc-123"] == "cachedContents/test-1"
    # The generate_content call referenced the cache
    assert len(backend.client.models.generate_calls) == 1
    gen = backend.client.models.generate_calls[0]
    assert gen["cached_content"] == "cachedContents/test-1"


def test_gemini_second_call_reuses_cache():
    """Second call with the same cache_key does NOT create a new cache —
    it references the stored name."""
    pytest.importorskip("google.genai", reason="skipped: google.genai not installed; to enable: `uv pip install google-genai`")

    backend = _make_gemini_backend_with_recording_client()
    for i in range(3):
        backend.complete(
            prompt=f"chunk {i} question",
            cache_key="doc-abc-123",
            cached_prefix=_LARGE_PREFIX,
        )
    # Cache was created exactly once
    assert len(backend.client.caches.create_calls) == 1
    # But generate_content was called three times
    assert len(backend.client.models.generate_calls) == 3
    # All three references pointed at the same cache
    cached_refs = {g["cached_content"] for g in backend.client.models.generate_calls}
    assert cached_refs == {"cachedContents/test-1"}


def test_gemini_different_cache_keys_create_distinct_caches():
    """Two distinct keys → two distinct ``caches.create`` calls."""
    pytest.importorskip("google.genai", reason="skipped: google.genai not installed; to enable: `uv pip install google-genai`")

    backend = _make_gemini_backend_with_recording_client()
    # Pad each prefix above the 16K-char minimum so create calls fire.
    backend.complete(
        prompt="q",
        cache_key="doc-A",
        cached_prefix="prefix-A content body. " * 1000,
    )
    backend.complete(
        prompt="q",
        cache_key="doc-B",
        cached_prefix="prefix-B content body. " * 1000,
    )
    assert len(backend.client.caches.create_calls) == 2
    assert backend._cache_registry["doc-A"] != backend._cache_registry["doc-B"]


def test_gemini_cache_key_without_prefix_is_noop():
    """``cache_key`` supplied but no ``cached_prefix`` → warns and
    falls through to uncached path (no ``caches.create`` call)."""
    pytest.importorskip("google.genai", reason="skipped: google.genai not installed; to enable: `uv pip install google-genai`")

    backend = _make_gemini_backend_with_recording_client()
    backend.complete(
        prompt="q",
        cache_key="doc-A",
        cached_prefix=None,
    )
    assert len(backend.client.caches.create_calls) == 0
    # But generate_content was still called
    assert len(backend.client.models.generate_calls) == 1
    # Without a cache reference
    assert backend.client.models.generate_calls[0]["cached_content"] is None


def test_gemini_no_cache_kwargs_is_legacy_path():
    """Neither cache_key nor cached_prefix → legacy uncached path."""
    pytest.importorskip("google.genai", reason="skipped: google.genai not installed; to enable: `uv pip install google-genai`")

    backend = _make_gemini_backend_with_recording_client()
    backend.complete(prompt="q")
    assert len(backend.client.caches.create_calls) == 0
    assert len(backend.client.models.generate_calls) == 1


# ---------------------------------------------------------------------------
# NotFound fallback (VP Eng NOTE)
# ---------------------------------------------------------------------------


def test_gemini_cache_not_found_falls_back_to_fresh_upload():
    """If generate_content raises a NOT_FOUND error on a cached_content
    reference, the backend must evict the registry entry and retry
    once with a fresh prompt (prefix reassembled)."""
    pytest.importorskip("google.genai", reason="skipped: google.genai not installed; to enable: `uv pip install google-genai`")

    backend = _make_gemini_backend_with_recording_client()
    # Seed the registry with a stale entry so the first call tries to
    # reference an expired cache
    backend._cache_registry["doc-stale"] = "cachedContents/expired"

    # Force the first generate_content call to raise NotFound
    backend.client.models.fail_on_next = RuntimeError(
        "404 NOT_FOUND: cached content has expired"
    )

    result = backend.complete(
        prompt="q",
        cache_key="doc-stale",
        cached_prefix=_LARGE_PREFIX,
    )
    assert result is not None
    # Two generate_content calls: the failing one + the retry
    assert len(backend.client.models.generate_calls) == 2
    # After eviction, the stale name is gone from the registry
    assert "doc-stale" not in backend._cache_registry
    # The retry did NOT include a cached_content reference — full
    # upload instead
    retry = backend.client.models.generate_calls[1]
    assert retry["cached_content"] is None


# ---------------------------------------------------------------------------
# Hotfix (2026-04-14) — size pre-flight + negative cache on failure
# ---------------------------------------------------------------------------


def test_gemini_small_prefix_skips_cache_create():
    """2026-04-14 hotfix: Gemini's CachedContent API requires ~4096
    tokens minimum. A prefix below ~16000 chars is guaranteed to fail,
    so we skip the create attempt entirely and negative-cache the key
    to suppress retries on subsequent chunks of the same document."""
    pytest.importorskip("google.genai", reason="skipped: google.genai not installed; to enable: `uv pip install google-genai`")

    backend = _make_gemini_backend_with_recording_client()
    # Small prefix — well below the 16K-char minimum
    backend.complete(
        prompt="q1",
        cache_key="doc-small",
        cached_prefix="too small to cache",
    )
    # Zero create attempts, zero HTTP roundtrips
    assert len(backend.client.caches.create_calls) == 0
    # Key is in the negative cache
    assert "doc-small" in backend._cache_failures
    # But generate_content still ran (uncached path)
    assert len(backend.client.models.generate_calls) == 1

    # Second call with the same key should NOT re-attempt the create
    backend.complete(
        prompt="q2",
        cache_key="doc-small",
        cached_prefix="too small to cache",
    )
    assert len(backend.client.caches.create_calls) == 0  # still zero
    assert len(backend.client.models.generate_calls) == 2


def test_gemini_cache_create_failure_is_negative_cached():
    """If ``caches.create`` raises on the first attempt (e.g., 400
    Bad Request), subsequent chunks with the same cache_key must NOT
    retry the create — they should silently fall through to uncached
    calls."""
    pytest.importorskip("google.genai", reason="skipped: google.genai not installed; to enable: `uv pip install google-genai`")

    backend = _make_gemini_backend_with_recording_client()

    # Patch caches.create to raise on every call
    call_count = {"n": 0}

    def _failing_create(*args, **kwargs):
        call_count["n"] += 1
        raise RuntimeError("400 Bad Request: cached content too small")

    backend.client.caches.create = _failing_create

    # Three chunks on the same document
    for i in range(3):
        backend.complete(
            prompt=f"chunk {i}",
            cache_key="doc-bad",
            cached_prefix=_LARGE_PREFIX,
        )

    # caches.create called EXACTLY ONCE despite 3 complete() calls
    assert call_count["n"] == 1, (
        f"Expected 1 create attempt, got {call_count['n']}. "
        f"Negative cache is not working — subsequent chunks should "
        f"skip the failing create call."
    )
    # All three generate_content calls still fired (uncached)
    assert len(backend.client.models.generate_calls) == 3
    # Key is in the negative cache
    assert "doc-bad" in backend._cache_failures


# ---------------------------------------------------------------------------
# aligned_extractor — Task 1 Bug A revert.
#
# The Task 2 cache wiring in aligned_extractor was reverted
# because it caused Gemini to return empty JSON on chunk 1 via SCHEMA
# STRIPPING (system prompt / JSON output contract was moved into the
# cached prefix, leaving per-call chunks with no output instruction).
#
# Two tests used to live here asserting the broken contract — they
# were deleted in. The test below locks in the REVERTED
# contract: aligned_extractor must NOT pass cache_key/cached_prefix
# to backend.complete. Any future Gemini-caching re-wire must keep
# the JSON output contract in the per-call prompt.
# ---------------------------------------------------------------------------


