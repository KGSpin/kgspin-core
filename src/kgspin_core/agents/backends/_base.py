"""Shared base for all vendor backends — Protocol, registry, helpers.

Each vendor
class lives in its own sibling module under ``backends/``. This file
holds everything the vendor modules depend on: the registry decorator,
the ``ModelBackend`` Protocol, the ``BaseModelBackend`` async mixin, and
the two shared JSON-cleanup / prompt-reassembly helpers.

Constraint: vendor modules import from here
only — never from one another.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Type

logger = logging.getLogger(__name__)


# --- Backend Registry ---
#
# Each backend class registers itself via @register_backend("name").
# create_backend() looks up the class by name and instantiates it with
# the kwargs passed through. Unknown names raise a ValueError listing
# every currently-registered backend.

_BACKEND_REGISTRY: Dict[str, Type["ModelBackend"]] = {}


def required_model(model: Optional[str], backend: str) -> str:
    """``model``, or a ValueError: a backend has no model of its own and reads none from the environment."""
    if not model:
        raise ValueError(f"the {backend} backend needs a model name; it has no default")
    return model


def register_backend(name: str):
    """Decorator that registers a backend class under ``name``.

    Usage:
        @register_backend("anthropic")
        class AnthropicBackend(BaseModelBackend): ...
    """
    def _wrap(cls):
        _BACKEND_REGISTRY[name] = cls
        return cls
    return _wrap


def get_registered_backends() -> List[str]:
    """Return a sorted list of all currently-registered backend names.

    Useful for CLI help text, README generation, and error messages.
    """
    return sorted(_BACKEND_REGISTRY.keys())


@dataclass
class BackendResult:
    """Result from a backend completion call."""

    text: str
    tokens_used: int
    model: str
    finish_reason: str = ""
    #: The provider's own split when it reports one: None means the provider
    #: did not say, never 0.
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    #: Who SERVED the call, as the response says — for a router
    #: (OpenRouter) the upstream provider and the model string it returned.
    #: None means the response did not say.
    served_provider: Optional[str] = None
    served_model: Optional[str] = None
    #: The completion tokens the provider reports as reasoning (OpenRouter
    #: ``usage.completion_tokens_details.reasoning_tokens``). None = not reported.
    reasoning_tokens: Optional[int] = None


class ModelBackend(Protocol):
    """Protocol for LLM backends used by the H-Module agent.

    ``max_tokens`` defaults to None, to let the model hit its own
    ceiling or the API's
    limit. A hardcoded 4096 cap was truncating long JSON responses on
    large documents. Each concrete backend translates None into a
    backend-appropriate unbounded/ceiling value (Ollama ``num_predict=-1``,
    Anthropic ``_ANTHROPIC_DEFAULT_MAX_TOKENS``, Gemini omits the field,
    OpenAI-compatible SDKs omit the field).

    Optional ``cache_key`` +
    ``cached_prefix`` kwargs for backends that support context
    caching (currently only Gemini via ``CachedContent``). Callers
    that want the caching win split their prompt into a stable
    "prefix" (system instruction + extraction rules + document) and
    a "per-call" body (chunk text / query), passing an opaque
    ``cache_key`` that uniquely identifies the prefix. First call
    with a given key creates the cache; subsequent calls with the
    same key reference it without re-uploading the prefix. Backends
    without caching support accept and ignore the kwargs for
    signature conformance.

    Wave-A (2026-04-22): all params after ``prompt`` are keyword-only
    (``*, ...``). No ``**kwargs: Any`` escape hatch — unknown kwargs
    raise ``TypeError`` at call time. This mirrors the
    ``kgspin_interface.ModelBackend`` Protocol (0.8.1). Backends that
    want vendor-specific extensions add extra keyword-only params on
    the concrete class; callers that hold the concrete-class reference
    get them, callers that hold the Protocol reference don't.
    """

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float | None = None,
        cache_key: Optional[str] = None,
        cached_prefix: Optional[str] = None,
        model: Optional[str] = None,
    ) -> BackendResult: ...

    async def complete_async(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float | None = None,
        cache_key: Optional[str] = None,
        cached_prefix: Optional[str] = None,
        model: Optional[str] = None,
    ) -> BackendResult:
        """Async completion path.

        Default implementation in BaseModelBackend wraps the sync
        complete() call with asyncio.to_thread so concurrent agent
        callers (HModuleResolver, QHeadValidator) don't block the
        event loop. Backends may override with a native async client
        (httpx, anthropic.AsyncAnthropic, etc.) for true concurrency.

        Optional per-call ``model`` override
        wins over the backend instance's ctor-set default. When ``None``,
        the instance default applies.
        """
        ...

    def complete_with_document(
        self,
        prompt: str,
        *,
        document_bytes: bytes,
        document_mime_type: str,
        document_name: Optional[str] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float | None = None,
        model: Optional[str] = None,
    ) -> BackendResult:
        """Single-call generation with an uploaded document as input.

        Wave-A (2026-04-22): hoisted onto the Protocol (was Gemini-
        specific). Backends with native document-upload support
        (Gemini Files API; future Anthropic file attachments)
        implement this. Backends without it raise
        ``NotImplementedError`` with a message identifying the
        vendor — callers then know exactly which backend doesn't
        support the path. Removes the ``hasattr(backend,
        "complete_with_document")`` duck-type that lived in the demo's
        ``AgenticFlashExtractor``.
        """
        ...


def _reassemble_prompt(prompt: str, cached_prefix: Optional[str]) -> str:
    """Prepend a cached prefix back onto a prompt for backends that
    don't implement context caching.

    A caller may split its prompt into a
    cacheable system/instruction prefix and a per-chunk body. Backends
    with real caching (Gemini) use the two halves separately. Backends
    without caching support (everyone else) reassemble them into the
    original full prompt so the semantics are preserved.
    """
    if cached_prefix:
        return f"{cached_prefix}\n\n{prompt}"
    return prompt


class BaseModelBackend:
    """Mixin providing a default async wrapper for sync backends.

    Backends that don't have a native async client
    can inherit from this class to get a complete_async method that
    runs complete() in a worker thread via asyncio.to_thread. This
    keeps the asyncio event loop free for other tasks (parallel
    H-module resolution, q-head validation) without requiring every
    backend to implement async natively.

    Wave-A (2026-04-22): also supplies a default
    ``complete_with_document`` that raises ``NotImplementedError``
    with a vendor-tagged message. Backends with real file-upload
    support (Gemini) override it; everyone else inherits the raise.
    """

    async def complete_async(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float | None = None,
        cache_key: Optional[str] = None,
        cached_prefix: Optional[str] = None,
        model: Optional[str] = None,
    ) -> BackendResult:
        import asyncio

        return await asyncio.to_thread(
            self.complete,  # type: ignore[attr-defined]
            prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            cache_key=cache_key,
            cached_prefix=cached_prefix,
            model=model,
        )

    def complete_with_document(
        self,
        prompt: str,
        *,
        document_bytes: bytes,
        document_mime_type: str,
        document_name: Optional[str] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float | None = None,
        model: Optional[str] = None,
    ) -> BackendResult:
        raise NotImplementedError(
            f"{type(self).__name__} does not support document upload. "
            "Use Gemini (``GeminiBackend``) for native Files-API upload, "
            "or fall back to the inline ``complete()`` path with the "
            "document text concatenated into the prompt."
        )


def _clean_json_markdown(text: str) -> str:
    """Strip markdown code block wrappers from JSON responses.

    Models often wrap JSON in ```json ... ``` fences.
    """
    if not text:
        return text
    clean = text.strip()
    if clean.startswith("```json"):
        clean = clean[7:]
    elif clean.startswith("```"):
        clean = clean[3:]
    if clean.endswith("```"):
        clean = clean[:-3]
    return clean.strip()


_UNTESTED_WARNING = (
    "{cls} is UNTESTED scaffolding — no live API verification has been "
    "performed on this backend. Use at your own risk. Set the appropriate "
    "API key environment variable and confirm responses against your "
    "expectations before relying on it for production."
)
