"""Mistral cloud API backend. UNTESTED scaffolding.

extracted from the legacy ``backends.py`` god-file.
Imports from ``._base`` only; does not reference any other vendor.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from ._base import (
    BackendResult,
    BaseModelBackend,
    _UNTESTED_WARNING,
    _clean_json_markdown,
    _reassemble_prompt,
    register_backend,
)

logger = logging.getLogger(__name__)


@register_backend("mistral")
class MistralBackend(BaseModelBackend):
    """Mistral cloud API backend. UNTESTED scaffolding.

    Uses the ``mistralai`` SDK (PyPI: ``mistralai``, current stable 2.x).
    No live verification has been performed against this backend — see the
    warning emitted at instantiation.

    Environment variables:
        MISTRAL_API_KEY: Required. Your Mistral API key.
        MISTRAL_MODEL:   Optional. Model identifier. Default: ``mistral-large-latest``.
    """

    def __init__(self, model: str = None):
        try:
            # mistralai 2.x: the Mistral client lives at mistralai.client.Mistral
            from mistralai.client import Mistral
        except ImportError as e:
            # Narrow: only intercept the case where the mistralai package itself
            # is missing. If a sub-import fails (e.g., the package is half-broken),
            # let the original error propagate so we don't hide real bugs.
            if (e.name or "").startswith("mistralai") and "mistralai" not in (
                getattr(e, "path", "") or ""
            ):
                raise ImportError(
                    "MistralBackend requires the 'mistralai' SDK (>=2.0). "
                    "Install with: pip install 'kgspin-core[mistral]'"
                ) from e
            raise

        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise ValueError(
                "Mistral API key not found. Set MISTRAL_API_KEY environment variable. "
                "Get a key at: https://console.mistral.ai/"
            )

        self.client = Mistral(api_key=api_key)
        self.model = model or os.getenv("MISTRAL_MODEL", "mistral-large-latest")
        logger.warning(_UNTESTED_WARNING.format(cls="MistralBackend"))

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
        # Mistral doesn't currently expose a
        # client-side context-caching API. Reassemble to preserve
        # the full-prompt semantics.
        prompt = _reassemble_prompt(prompt, cached_prefix)
        del cache_key, cached_prefix

        # Per-call model wins over ctor default.
        effective_model = model or self.model

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Omit max_tokens when None so the
        # mistralai SDK's own default applies.
        complete_kwargs = {
            "model": effective_model,
            "messages": messages,
            "temperature": temperature if temperature is not None else 0.0,
        }
        if max_tokens is not None:
            complete_kwargs["max_tokens"] = max_tokens
        # mistralai 2.x: client.chat.complete(model=..., messages=..., ...)
        response = self.client.chat.complete(**complete_kwargs)

        raw_text = response.choices[0].message.content
        cleaned_text = _clean_json_markdown(raw_text)

        tokens_used = 0
        if getattr(response, "usage", None):
            tokens_used = response.usage.total_tokens

        return BackendResult(
            text=cleaned_text,
            tokens_used=tokens_used,
            model=effective_model,
        )
