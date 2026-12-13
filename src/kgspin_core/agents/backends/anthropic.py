"""Anthropic Claude API backend.

extracted from the legacy ``backends.py`` god-file.
Imports from ``._base`` only; does not reference any other vendor.
"""

from __future__ import annotations

import os
from typing import Optional

from ._base import (
    BackendResult,
    BaseModelBackend,
    _reassemble_prompt,
    register_backend,
)

# Per-backend "unbounded" translation.
# Anthropic's messages.create() REQUIRES max_tokens (non-None); we
# pass this ceiling when the caller provides None. 16384 is 4x the
# old default, well under any Claude model's output ceiling, and
# gives real JSON responses room to breathe. Tightening this later
# is a per-model optimization, not a bug.
_ANTHROPIC_DEFAULT_MAX_TOKENS = 16384


@register_backend("anthropic")
class AnthropicBackend(BaseModelBackend):
    """Anthropic Claude API backend. Tested and supported."""

    def __init__(self, model: str = None):
        try:
            import anthropic
        except ImportError as e:
            if e.name == "anthropic":
                raise ImportError(
                    "AnthropicBackend requires the 'anthropic' SDK. "
                    "Install with: pip install 'kgspin-core[anthropic]'"
                ) from e
            raise

        # The client would build without a key and fail at the first call with a TypeError; refuse here, as the
        # Gemini backend does, so a run with no key never starts
        if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
            raise ValueError("Anthropic API key not found. Set ANTHROPIC_API_KEY environment variable.")
        self.client = anthropic.Anthropic()
        self.model = model or os.getenv(
            "ANTHROPIC_MODEL", "claude-sonnet-4-20250514"
        )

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
        # Anthropic has its own prompt-caching API
        # (beta header + cache_control markers on message blocks);
        # a later change can hook it in if needed. For now, reassemble
        # the cached prefix back onto the prompt so the semantics
        # match the full-prompt call pattern.
        prompt = _reassemble_prompt(prompt, cached_prefix)
        del cache_key, cached_prefix

        # Per-call model wins over ctor default.
        effective_model = model or self.model

        # Anthropic's messages.create() requires max_tokens. When the
        # caller gives us None (the unbounded contract), fall back
        # to _ANTHROPIC_DEFAULT_MAX_TOKENS (16384 — 4x the legacy cap,
        # safe for all Claude models).
        effective_max_tokens = (
            max_tokens if max_tokens is not None else _ANTHROPIC_DEFAULT_MAX_TOKENS
        )
        kwargs = {
            "model": effective_model,
            "max_tokens": effective_max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature if temperature is not None else 0.0,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = self.client.messages.create(**kwargs)

        tokens_used = 0
        if hasattr(response, "usage"):
            tokens_used = response.usage.input_tokens + response.usage.output_tokens

        return BackendResult(
            text=response.content[0].text,
            tokens_used=tokens_used,
            model=effective_model,
        )
