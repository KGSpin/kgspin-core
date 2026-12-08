"""Nexa SDK backend via OpenAI-compatible API.

extracted from the legacy ``backends.py`` god-file.
Imports from ``._base`` only; does not reference any other vendor.
"""

from __future__ import annotations

import os
from typing import Optional

from ._base import (
    BackendResult,
    BaseModelBackend,
    _clean_json_markdown,
    _reassemble_prompt,
    register_backend,
)


@register_backend("nexa")
class NexaBackend(BaseModelBackend):
    """Nexa SDK backend via OpenAI-compatible API. Tested and supported.

    Adapted from kgen NexaProvider. Nexa lacks native JSON mode,
    so _clean_json_markdown() is applied to all responses.
    """

    def __init__(self, model: str = None, base_url: str = None):
        try:
            import openai
        except ImportError as e:
            if e.name == "openai":
                raise ImportError(
                    "NexaBackend requires the 'openai' SDK. "
                    "Install with: pip install 'kgspin-core[local]'"
                ) from e
            raise

        self.base_url = base_url or os.getenv(
            "NEXA_BASE_URL", "http://localhost:8000/v1"
        )
        self.model = model or os.getenv("NEXA_MODEL", "model")
        self.client = openai.OpenAI(base_url=self.base_url, api_key="not-needed")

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
        # Nexa serves local OpenAI-compatible
        # endpoints so remote context caching doesn't apply.
        # Reassemble the original full prompt so the semantics are preserved.
        prompt = _reassemble_prompt(prompt, cached_prefix)
        del cache_key, cached_prefix

        # Per-call model wins over ctor default.
        effective_model = model or self.model

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Omit max_tokens when None so the SDK's
        # own default (unbounded within the model ceiling) applies.
        create_kwargs = {
            "model": effective_model,
            "messages": messages,
            "temperature": temperature if temperature is not None else 0.1,
        }
        if max_tokens is not None:
            create_kwargs["max_tokens"] = max_tokens
        response = self.client.chat.completions.create(**create_kwargs)

        raw_text = response.choices[0].message.content
        cleaned_text = _clean_json_markdown(raw_text)

        tokens_used = 0
        if response.usage:
            tokens_used = response.usage.total_tokens

        return BackendResult(
            text=cleaned_text,
            tokens_used=tokens_used,
            model=effective_model,
        )
