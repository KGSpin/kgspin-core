"""Google Gemini API backend.

Imports from ``._base`` only; does not reference any other vendor.

Carries the context-cache logic (Gemini-
specific ``CachedContent`` API with negative-cache for prefixes below
the ~4096-token minimum).
"""

from __future__ import annotations

import logging
import os
import random
import time
from typing import Any, Dict, Optional

from ._base import (
    BackendResult,
    BaseModelBackend,
    _clean_json_markdown,
    register_backend,
    required_model,
)

logger = logging.getLogger(__name__)


def _resolve_int(kwarg: Optional[int], env_var: str, default: int) -> int:
    """Ctor-kwarg → env-var → class-default resolution for int knobs.

    Silently falls back to ``default`` on a malformed env-var value
    (logs once at WARN) so a typo in ops config can't bring down the
    backend — the prior inline constants were unbreakable, so
    preserving that property here is important.
    """
    if kwarg is not None:
        return int(kwarg)
    raw = os.getenv(env_var)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "[GEMINI] ignoring malformed %s=%r; using default %d",
            env_var, raw, default,
        )
        return default


def _resolve_float(kwarg: Optional[float], env_var: str, default: float) -> float:
    """Ctor-kwarg → env-var → class-default resolution for float knobs."""
    if kwarg is not None:
        return float(kwarg)
    raw = os.getenv(env_var)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning(
            "[GEMINI] ignoring malformed %s=%r; using default %.2f",
            env_var, raw, default,
        )
        return default


@register_backend("gemini")
class GeminiBackend(BaseModelBackend):
    """Google Gemini API backend. Tested and supported."""

    # Class-level fallbacks — ctor kwargs override these; env vars
    # override the class defaults. Wave B Task 5c promoted these from
    # method-local constants so operators can tune retry cadence and
    # cache gating without patching source.
    _DEFAULT_MAX_RETRIES = 3
    _DEFAULT_BASE_DELAY = 2.0
    # Gemini 2.5 requires ~4096 tokens minimum for cacheable content;
    # 16_000 chars is a conservative heuristic at ~4 chars/token. A
    # prefix below threshold is guaranteed to fail at create time so
    # we skip and negative-cache.
    _DEFAULT_MIN_CACHEABLE_CHARS = 16_000

    def __init__(
        self,
        model: str,
        *,
        max_retries: Optional[int] = None,
        base_delay: Optional[float] = None,
        min_cacheable_chars: Optional[int] = None,
    ):
        try:
            import google.genai as genai
        except ImportError as e:
            if e.name == "google" or (e.name or "").startswith("google"):
                raise ImportError(
                    "GeminiBackend requires the 'google-genai' SDK. "
                    "Install with: pip install 'kgspin-core[gemini]'"
                ) from e
            raise

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_GENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "Gemini API key not found. Set GEMINI_API_KEY or GOOGLE_GENAI_API_KEY "
                "environment variable. Get your key at: https://aistudio.google.com/app/apikey"
            )

        self.client = genai.Client(api_key=api_key)
        self.model = required_model(model, "gemini")
        # Resolution order: explicit ctor kwarg → env var → class default.
        self.max_retries = _resolve_int(
            max_retries, "KGSPIN_GEMINI_MAX_RETRIES", self._DEFAULT_MAX_RETRIES,
        )
        self.base_delay = _resolve_float(
            base_delay, "KGSPIN_GEMINI_BASE_DELAY", self._DEFAULT_BASE_DELAY,
        )
        self.min_cacheable_chars = _resolve_int(
            min_cacheable_chars,
            "KGSPIN_GEMINI_MIN_CACHEABLE_CHARS",
            self._DEFAULT_MIN_CACHEABLE_CHARS,
        )
        # Context-cache registry.
        # Maps opaque caller-provided ``cache_key`` → the
        # ``CachedContent`` name returned by ``client.caches.create``.
        # In-process only; Gemini's own backend TTL handles expiry
        # (default 5 minutes). On NOT_FOUND we evict and re-create.
        self._cache_registry: Dict[str, str] = {}
        # Negative cache.
        # If a cache_key's first ``caches.create`` call fails (e.g.
        # 400 because the prefix is below Gemini's minimum cacheable
        # token count of ~4096), remember it here so subsequent
        # chunks of the same document don't re-spam the same failing
        # HTTP call. One log line per session instead of one per
        # chunk.
        self._cache_failures: set[str] = set()

    def _execute_with_retry(self, func, *args, **kwargs):
        """Execute Gemini API call with exponential backoff.

        Retries on 429/500/503/timeout errors.
        """
        # the call is always made once: max_retries 0 means no retry, never no call (a None reply would read as an
        # empty answer)
        max_retries = max(1, int(self.max_retries))
        base_delay = self.base_delay

        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                error_msg = str(e).lower()
                is_retryable = (
                    "429" in error_msg
                    or "500" in error_msg
                    or "503" in error_msg
                    or "resource exhausted" in error_msg
                    or "quota" in error_msg
                    or "timeout" in error_msg
                    or "deadline" in error_msg
                    or "internal" in error_msg
                )

                if is_retryable and attempt < max_retries - 1:
                    delay = (base_delay * (2**attempt)) + random.uniform(0.5, 2.0)
                    # Do NOT log `{e}` —
                    # provider error bodies can echo back fragments of the
                    # prompt (safety-filter hits, malformed input, etc.)
                    # and would leak document content into application
                    # logs. Log only the exception type and a short,
                    # non-echoing summary.
                    logger.warning(
                        "Gemini error (%s). Retrying in %.1fs (attempt %d/%d)...",
                        type(e).__name__,
                        delay,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(delay)
                else:
                    raise

    def _get_or_create_cache(
        self,
        cache_key: str,
        cached_prefix: str,
        system_prompt: Optional[str],
    ) -> Optional[str]:
        """Return a ``CachedContent`` name for the given ``cache_key``.

        If the key is already in the registry, return the stored
        name. If the key is in the negative-cache of known failures,
        return ``None`` silently (no retry). Otherwise, call
        ``client.caches.create`` to build a new cache from the
        ``cached_prefix`` (+ optional system prompt), store the
        returned name, and return it. On failure, add the key to the
        negative cache so subsequent chunks of the same document
        don't re-attempt the same failing call.

        Returns ``None`` if the underlying SDK does not support
        caching (e.g., a mock client in tests), if the prefix is
        below Gemini's minimum cacheable size, or if the create
        call fails. The caller then falls through to an uncached
        ``generate_content`` call.
        """
        # Fast path: already have a valid cache for this key.
        if cache_key in self._cache_registry:
            return self._cache_registry[cache_key]

        # Negative cache — known-failed keys don't retry on every
        # subsequent chunk. Silent (no log spam, no HTTP roundtrip).
        if cache_key in self._cache_failures:
            return None

        # Pre-flight size check — Gemini 2.5 requires ~4096 tokens
        # minimum for cacheable content. A prefix below the threshold
        # is guaranteed to fail at create time; skip and flag.
        if len(cached_prefix) < self.min_cacheable_chars:
            self._cache_failures.add(cache_key)
            logger.info(
                "[GEMINI] context cache skipped — prefix is %d chars "
                "(below ~4096-token minimum, ~%d chars). key=%s. "
                "Falling back to uncached calls for this document. "
                "To get the caching win, increase the cached_prefix "
                "size (include the full document body, not just the "
                "bundle type blocks).",
                len(cached_prefix),
                self.min_cacheable_chars,
                cache_key[:12],
            )
            return None

        from google.genai import types

        caches_api = getattr(self.client, "caches", None)
        if caches_api is None or not hasattr(caches_api, "create"):
            # SDK version without caching support — skip silently and
            # negative-cache so we don't probe on every chunk.
            self._cache_failures.add(cache_key)
            return None

        try:
            cache_config = types.CreateCachedContentConfig(
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=cached_prefix)],
                    )
                ],
                system_instruction=system_prompt,
                ttl="300s",  # 5 minutes, matches Gemini's minimum billable window
            )
            created = caches_api.create(model=self.model, config=cache_config)
            name = getattr(created, "name", None)
            if not name:
                logger.warning(
                    "[GEMINI] caches.create returned no name — skipping cache"
                )
                self._cache_failures.add(cache_key)
                return None
            self._cache_registry[cache_key] = name
            logger.info(
                "[GEMINI] context cache created: %s (key=%s, prefix_chars=%d)",
                name, cache_key[:12], len(cached_prefix),
            )
            return name
        except Exception as exc:
            # Log the exception TYPE + the short str(exc) one-line
            # summary (VP Sec reminder: DO NOT echo the prompt body,
            # but the HTTP status + error code is safe). Negative-
            # cache the key so the rest of the document's chunks
            # don't re-spam the same failing HTTP call.
            self._cache_failures.add(cache_key)
            short_msg = str(exc).splitlines()[0][:200] if str(exc) else "(no message)"
            logger.warning(
                "[GEMINI] context cache create failed (%s: %s) — "
                "falling back to uncached calls for this document. "
                "key=%s. Subsequent chunks will skip the cache probe.",
                type(exc).__name__,
                short_msg,
                cache_key[:12],
            )
            return None

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        label: str = "",
        temperature: float | None = None,
        cache_key: Optional[str] = None,
        cached_prefix: Optional[str] = None,
        model: Optional[str] = None,
    ) -> BackendResult:
        from google.genai import types

        # Per-call model wins over ctor default.
        # The context-cache registry is keyed by caller-supplied cache_key
        # (not by model), so mid-flight model swaps on a cached doc are
        # the caller's responsibility — they should rotate cache_key if
        # they change the model for semantic reasons.
        effective_model = model or self.model

        config_kwargs: Dict[str, Any] = {
            "temperature": temperature if temperature is not None else 0.1,
            "response_mime_type": "application/json",
            "system_instruction": system_prompt,
        }
        # When caller gives us None, omit the
        # max_output_tokens field entirely so Gemini uses its own model
        # ceiling. Was silently capping JSON output at 4096 before.
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens

        # Context-cache wiring.
        # Requires both ``cache_key`` AND ``cached_prefix``. The
        # prefix is the large, stable part of the prompt (system
        # instructions + document); the ``prompt`` parameter is the
        # small per-call body (chunk text / query). First call with
        # a given key creates the cache; subsequent calls reference
        # it, avoiding re-upload of the prefix tokens.
        cache_name: Optional[str] = None
        if cache_key and cached_prefix:
            cache_name = self._get_or_create_cache(
                cache_key=cache_key,
                cached_prefix=cached_prefix,
                system_prompt=system_prompt,
            )
        elif cache_key and not cached_prefix:
            logger.warning(
                "[GEMINI] cache_key supplied without cached_prefix — "
                "caching is a no-op on this call. To get the context-"
                "reuse win, split your prompt: put the stable prefix "
                "(system instructions + document) in cached_prefix "
                "and the per-call body in prompt."
            )

        if cache_name is not None:
            # When referencing a cached content, system_instruction
            # must NOT be supplied separately — it's already baked
            # into the cache. Remove it from config_kwargs.
            config_kwargs.pop("system_instruction", None)
            config_kwargs["cached_content"] = cache_name

        config = types.GenerateContentConfig(**config_kwargs)

        def _call():
            return self.client.models.generate_content(
                model=effective_model,
                contents=prompt,
                config=config,
            )

        try:
            response = self._execute_with_retry(_call)
        except Exception as exc:
            # Graceful fallback on cache NOT_FOUND.
            # Gemini's minimum TTL is 5 min; mid-session
            # eviction is real. Evict from registry, retry once fresh.
            err_msg = str(exc).lower()
            if cache_name is not None and (
                "not_found" in err_msg or "not found" in err_msg or "404" in err_msg
            ):
                logger.info(
                    "[GEMINI] cached content %s expired — evicting from registry "
                    "and retrying with a fresh upload",
                    cache_name,
                )
                self._cache_registry.pop(cache_key, None)
                # Rebuild config without cached_content so the retry
                # does a full upload.
                config_kwargs.pop("cached_content", None)
                config_kwargs["system_instruction"] = system_prompt
                config = types.GenerateContentConfig(**config_kwargs)
                # Prepend the prefix back onto the prompt for the
                # retry since we're no longer using the cache.
                retry_prompt = (
                    f"{cached_prefix}\n\n{prompt}" if cached_prefix else prompt
                )

                def _retry_call():
                    return self.client.models.generate_content(
                        model=effective_model,
                        contents=retry_prompt,
                        config=config,
                    )
                response = self._execute_with_retry(_retry_call)
            else:
                raise

        # Token tracking
        tokens_used = 0
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            tokens_used = (response.usage_metadata.prompt_token_count or 0) + (
                response.usage_metadata.candidates_token_count or 0
            )

        # Capture finish reason from Gemini response
        finish_reason = ""
        if hasattr(response, "candidates") and response.candidates:
            candidate = response.candidates[0]
            if hasattr(candidate, "finish_reason"):
                finish_reason = str(candidate.finish_reason)

        raw_text = response.text if hasattr(response, "text") and response.text else ""
        # Clean markdown wrappers that Gemini adds to JSON responses
        raw_text = _clean_json_markdown(raw_text)

        prefix = f"[{label}] " if label else ""
        logger.info(
            f"{prefix}Gemini response: {len(raw_text)} chars, {tokens_used} tokens, finish_reason={finish_reason}"
        )

        return BackendResult(
            text=raw_text,
            tokens_used=tokens_used,
            model=effective_model,
            finish_reason=finish_reason,
            served_model=str(getattr(response, "model_version", None) or "") or None,
        )

    # -- File upload path (Gemini-only) -----------------------------------
    # Reference: https://ai.google.dev/gemini-api/docs/files
    #
    # The Files API lets callers hand Gemini large documents via upload
    # (up to 2 GB per file, 20 GB per project) instead of embedding them
    # inline in the prompt. The primary use in KGSpin is AgenticFlashExtractor,
    # which does a single-shot whole-document call and would otherwise
    # silently truncate or 400 on inline text beyond the context window.
    #
    # File upload is Gemini-specific; other backends (Anthropic, Ollama, etc.)
    # inherit the ``BaseModelBackend`` default that raises
    # ``NotImplementedError``. Callers either try the upload path and
    # catch ``NotImplementedError`` (``AgenticFlashExtractor``) or
    # dispatch based on the backend instance they wired in.

    def upload_document(
        self,
        *,
        document_bytes: bytes,
        mime_type: str,
        display_name: str | None = None,
    ) -> Any:
        """Upload in-memory bytes to Gemini's File API.

        Returns the SDK's ``types.File`` handle — its ``.name`` (e.g.
        ``"files/abc-123"``) persists for 48h; pass the handle (or its
        name) back via ``complete_with_document``. Files auto-expire;
        callers may ``client.files.delete(name=...)`` sooner to free
        project quota.
        """
        import io as _io

        from google.genai import types as _gtypes

        buf = _io.BytesIO(document_bytes)
        return self.client.files.upload(
            file=buf,
            config=_gtypes.UploadFileConfig(
                mime_type=mime_type,
                display_name=display_name or "document",
            ),
        )

    def complete_with_document(
        self,
        prompt: str,
        *,
        document_bytes: bytes,
        document_mime_type: str,
        document_name: str | None = None,
        system_prompt: str | None = None,
        max_tokens: Optional[int] = None,
        temperature: float | None = None,
        model: Optional[str] = None,
        label: str = "",
    ) -> BackendResult:
        """Single-call generation with an uploaded document as input.

        Uploads ``document_bytes`` via the Files API, then calls
        ``generate_content`` with ``contents=[uploaded, prompt]`` so the
        model receives the document and the prompt as separate parts.
        This is the recommended path for full-document single-shot
        extraction (AgenticFlashExtractor) — avoids the inline-context
        ceiling and lets Gemini stream the file through.

        No context caching on this path (Files-uploaded content isn't
        eligible for the CachedContent cache key scheme). Call
        signature is intentionally parallel to ``complete`` so callers
        can swap between inline + file paths with minimal diff.
        """
        from google.genai import types as _gtypes

        effective_model = model or self.model
        uploaded = self.upload_document(
            document_bytes=document_bytes,
            mime_type=document_mime_type,
            display_name=document_name,
        )

        config_kwargs: Dict[str, Any] = {
            "temperature": temperature if temperature is not None else 0.1,
            "response_mime_type": "application/json",
            "system_instruction": system_prompt,
        }
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens
        config = _gtypes.GenerateContentConfig(**config_kwargs)

        def _call() -> Any:
            return self.client.models.generate_content(
                model=effective_model,
                contents=[uploaded, prompt],
                config=config,
            )

        response = self._execute_with_retry(_call)

        tokens_used = 0
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            tokens_used = (response.usage_metadata.prompt_token_count or 0) + (
                response.usage_metadata.candidates_token_count or 0
            )

        finish_reason = ""
        if hasattr(response, "candidates") and response.candidates:
            candidate = response.candidates[0]
            if hasattr(candidate, "finish_reason"):
                finish_reason = str(candidate.finish_reason)

        raw_text = response.text if hasattr(response, "text") and response.text else ""
        raw_text = _clean_json_markdown(raw_text)

        prefix = f"[{label}] " if label else ""
        logger.info(
            f"{prefix}Gemini file-upload response: {len(raw_text)} chars, "
            f"{tokens_used} tokens, finish_reason={finish_reason}, "
            f"file={uploaded.name}"
        )

        return BackendResult(
            text=raw_text,
            tokens_used=tokens_used,
            model=effective_model,
            finish_reason=finish_reason,
            served_model=str(getattr(response, "model_version", None) or "") or None,
        )
