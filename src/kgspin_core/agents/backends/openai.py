"""OpenAI cloud API backend.

extracted from the legacy ``backends.py`` god-file.
Imports from ``._base`` only; does not reference any other vendor.

Sprint llm-validation-20260523: ``base_url`` and ``api_key_env`` added so
the same OpenAI-compatible backend can route through OpenRouter (and
other OpenAI-compatible providers) without a new provider entry. The
public OpenAI cloud remains the default.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from ._base import (
    BackendResult,
    BaseModelBackend,
    _clean_json_markdown,
    _reassemble_prompt,
    register_backend,
)

logger = logging.getLogger(__name__)

# Models we've already warned about missing usage accounting — one
# warning per (base_url, model) per process, not one per chunk.
_USAGE_WARNED: set[tuple[str | None, str]] = set()


def _tokens_from_usage(usage: object) -> int | None:
    """Best-effort token count from an OpenAI-compatible ``usage`` block.

    OpenAI-compatible providers (OpenRouter upstreams among them) don't
    all populate ``total_tokens`` — some return only ``prompt_tokens`` /
    ``completion_tokens``, some omit usage entirely. Returns ``None``
    when no usable field is present so the caller can warn.
    """
    if usage is None:
        return None
    total = getattr(usage, "total_tokens", None)
    if total:
        return int(total)
    prompt = getattr(usage, "prompt_tokens", None) or 0
    completion = getattr(usage, "completion_tokens", None) or 0
    if prompt or completion:
        return int(prompt) + int(completion)
    return None


@register_backend("openai")
class OpenAIBackend(BaseModelBackend):
    """OpenAI / OpenAI-compatible cloud backend.

    Reuses the ``openai`` SDK. Defaults to the public OpenAI endpoint;
    pass ``base_url`` to point at an OpenAI-compatible provider (e.g.
    OpenRouter — ``https://openrouter.ai/api/v1``).

    Environment variables:
        OPENAI_API_KEY: API key for the OpenAI public cloud (default).
        OPENAI_MODEL:   Optional. Model identifier. Default: ``gpt-4o-mini``.

    Constructor args:
        model: Vendor-specific model id.
        base_url: Optional override for OpenAI-compatible endpoints.
        api_key_env: Env-var name to read the API key from. Defaults to
            ``OPENAI_API_KEY``. Lets an alias keep its key out of the
            shared OpenAI slot (e.g. ``OPENROUTER_API_KEY``).
        timeout: Per-request timeout in seconds, passed straight to
            ``openai.OpenAI(timeout=...)``. Bounds the SSL ``recv()`` so
            a wedged upstream socket (sprint llm-validation-20260523's
            CLOSE_WAIT incidents) cannot hang the harness. The OpenAI
            SDK raises ``openai.APITimeoutError`` after the deadline.
            ``None`` keeps the SDK default (which has no client-side
            cap on the socket layer).
        provider_routing: OpenAI-compatible providers (notably
            OpenRouter) accept extra request-body fields for routing
            control. Forwarded into ``extra_body`` on every chat
            completion. Use ``{"provider": {"order": [...], "allow_fallbacks": False}}``
            to pin a single upstream provider — reduces the
            non-determinism observed in the validation sprint's
            340-vs-304 flag variance.
    """

    def __init__(
        self,
        model: str = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
        timeout: float | None = None,
        provider_routing: dict | None = None,
        max_retries: int | None = None,
    ):
        try:
            import openai
        except ImportError as e:
            if e.name == "openai":
                raise ImportError(
                    "OpenAIBackend requires the 'openai' SDK. "
                    "Install with: pip install 'kgspin-core[openai]'"
                ) from e
            raise

        key_var = api_key_env or "OPENAI_API_KEY"
        api_key = os.getenv(key_var)
        if not api_key:
            raise ValueError(
                f"OpenAI-compatible API key not found in env var {key_var!r}. "
                f"Set {key_var}=... for this backend."
            )

        client_kwargs: dict = {"api_key": api_key}
        if base_url is not None:
            client_kwargs["base_url"] = base_url
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        if max_retries is not None:
            # the SDK default is 2; a caller bounding latency (the agentic A/B:
            # 180 s, one retry) passes it explicitly
            client_kwargs["max_retries"] = int(max_retries)
        self.max_retries = max_retries
        self.client = openai.OpenAI(**client_kwargs)
        self.base_url = base_url
        self.api_key_env = key_var
        self.timeout = timeout
        self.provider_routing = provider_routing
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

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
    ) -> BackendResult:
        # OpenAI prompt caching is organization-scoped and automatic, with
        # no client-side wiring, so the cached prefix is reassembled into
        # the prompt.
        prompt = _reassemble_prompt(prompt, cached_prefix)
        del cache_key, cached_prefix

        # The per-call model wins over the ctor default.
        effective_model = model or self.model

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Omit max_tokens when None so the OpenAI
        # SDK's own default applies.
        create_kwargs = {
            "model": effective_model,
            "messages": messages,
            "temperature": temperature if temperature is not None else 0.0,
        }
        if max_tokens is not None:
            create_kwargs["max_tokens"] = max_tokens
        # Sprint llm-validation-20260523 + Phase-3 curation:
        # OpenAI-compatible providers accept extra body fields for
        # routing control. The OpenRouter ``provider`` block pins
        # upstream provider order + disables fallbacks — required for
        # curator-bar reproducibility.
        if self.provider_routing:
            create_kwargs["extra_body"] = dict(self.provider_routing)
        response = self.client.chat.completions.create(**create_kwargs)

        if not getattr(response, "choices", None):
            # A router can answer HTTP 200 with an `error` object and
            # no choices (a pinned upstream failed; with fallbacks off nothing
            # reroutes it). Say so, with the upstream's own words, instead of
            # failing as an opaque TypeError on `choices[0]`.
            raise EmptyCompletionError(response)
        raw_text = response.choices[0].message.content
        cleaned_text = _clean_json_markdown(raw_text)

        tokens_used = _tokens_from_usage(getattr(response, "usage", None))
        if tokens_used is None:
            tokens_used = 0
            warn_key = (self.base_url, effective_model)
            if warn_key not in _USAGE_WARNED:
                _USAGE_WARNED.add(warn_key)
                logger.warning(
                    "[OPENAI_BACKEND] response from model=%s (base_url=%s) "
                    "carried no usable usage block; token accounting will "
                    "read 0 for these calls — cost/latency is being masked.",
                    effective_model, self.base_url or "openai-default",
                )

        usage = getattr(response, "usage", None)
        served_provider, served_model = _served(response)
        return BackendResult(
            text=cleaned_text,
            tokens_used=tokens_used,
            model=effective_model,
            prompt_tokens=(int(getattr(usage, "prompt_tokens")) if getattr(usage, "prompt_tokens", None) is not None else None),
            completion_tokens=(int(getattr(usage, "completion_tokens")) if getattr(usage, "completion_tokens", None) is not None else None),
            served_provider=served_provider,
            served_model=served_model,
            reasoning_tokens=_reasoning_tokens(usage),
        )


def _reasoning_tokens(usage: object) -> Optional[int]:
    """``usage.completion_tokens_details.reasoning_tokens`` when the provider reports it (an SDK object or a plain
    mapping in ``model_extra``); None otherwise, never 0 for "not said"."""
    details = getattr(usage, "completion_tokens_details", None)
    if details is None:
        extra = getattr(usage, "model_extra", None) or {}
        details = extra.get("completion_tokens_details") if isinstance(extra, dict) else None
    value = details.get("reasoning_tokens") if isinstance(details, dict) else getattr(details, "reasoning_tokens", None)
    return int(value) if value is not None else None


class EmptyCompletionError(RuntimeError):
    """A completion with no choices. The message carries the
    response's ``error`` object and the upstream that served it, when given."""

    def __init__(self, response: object) -> None:
        extra = getattr(response, "model_extra", None) or {}
        error = getattr(response, "error", None) or (extra.get("error") if isinstance(extra, dict) else None)
        provider, model = _served(response)
        super().__init__(f"the completion carried no choices (upstream {provider or 'unknown'}, model "
                         f"{model or 'unknown'}): {str(error)[:400] if error else 'no error object given'}")


def _served(response: object) -> tuple:
    """``(provider, model)`` the response says served it. OpenRouter
    adds a top-level ``provider`` field the SDK keeps as an extra attribute;
    ``model`` is the string the upstream returned. None when absent."""
    provider = getattr(response, "provider", None)
    if provider is None:
        extra = getattr(response, "model_extra", None) or {}
        provider = extra.get("provider") if isinstance(extra, dict) else None
    model = getattr(response, "model", None)
    return (str(provider) if provider else None), (str(model) if model else None)
