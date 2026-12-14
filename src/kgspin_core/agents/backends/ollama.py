"""Ollama local model backend via REST API.

extracted from the legacy ``backends.py`` god-file.
Imports from ``._base`` only; does not reference any other vendor.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import requests

from ._base import (
    BackendResult,
    BaseModelBackend,
    _reassemble_prompt,
    register_backend,
)

logger = logging.getLogger(__name__)

# Ollama's num_predict=-1 means "unbounded; stop when the model
# emits its own stop token". We use this when the caller gives us
# None, removing the 4096 cap that was silently truncating long
# JSON responses on large documents.
_OLLAMA_UNBOUNDED_SENTINEL = -1

# Wave-A (2026-04-22): single source of truth for the Ollama HTTP
# completion timeout. Audit flagged a drift — request used 600s but
# the error message quoted 300s. The error message is formatted from
# the same constant now. Tunable: ``KGSPIN_OLLAMA_COMPLETION_TIMEOUT``.
_OLLAMA_COMPLETION_TIMEOUT = float(
    os.getenv("KGSPIN_OLLAMA_COMPLETION_TIMEOUT", "600")
)


class OllamaRequestError(RuntimeError):
    """An Ollama call that got no reply (a timeout, no connection, an HTTP error). Raised, never turned into an
    empty reply: an empty reply would read as "the model found nothing"."""


@register_backend("ollama")
class OllamaBackend(BaseModelBackend):
    """Ollama local model backend via REST API. Tested and supported.

    Talks to a running Ollama server over HTTP. No third-party SDK required
    beyond the core ``requests`` dependency — works with a bare
    ``pip install kgspin-core`` (no extras needed).

    Environment variables:
        OLLAMA_BASE_URL: Base URL of the Ollama server.
                         Default: ``http://localhost:11434``
        OLLAMA_MODEL:    Model tag to use. Default: ``qwen2.5:32b``

    Prerequisites: install Ollama (https://ollama.com/) and pull the model
    you intend to use, e.g. ``ollama pull qwen2.5:32b``, then ``ollama serve``.
    ``__init__`` performs a connectivity probe and logs a warning if the
    server is unreachable or the requested model is not present.
    """

    def __init__(self, model: str = None, base_url: str = None):
        self.base_url = base_url or os.getenv(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        )
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:32b")
        self._test_connection()

    def _test_connection(self):
        """Test Ollama connectivity and model availability.

        Adapted from kgen OllamaProvider._test_connection().
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()

            models_data = response.json().get("models", [])
            available_models = [m["name"] for m in models_data]

            if self.model in available_models:
                logger.info(f"Ollama connected: {self.base_url}, model: {self.model}")
                return

            # Try partial match
            model_base = self.model.split(":")[0]
            matching = [m for m in available_models if model_base in m]
            if matching:
                old_model = self.model
                self.model = matching[0]
                logger.warning(
                    f"Model '{old_model}' not found, using '{self.model}' instead"
                )
            else:
                logger.warning(
                    f"Model '{self.model}' not found in Ollama. "
                    f"Available: {available_models}. "
                    f"Run: ollama pull {self.model}"
                )

        except requests.exceptions.RequestException as e:
            logger.warning(
                f"Could not connect to Ollama at {self.base_url}: {e}. "
                f"Make sure Ollama is running: ollama serve"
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
        # Ollama serves local models; Gemini's
        # remote-cache economics don't apply. Reassemble the cached
        # prefix back onto the prompt so aligned_extractor callers
        # see identical semantics with or without caching.
        prompt = _reassemble_prompt(prompt, cached_prefix)
        del cache_key, cached_prefix

        # Per-call model wins over ctor default.
        effective_model = model or self.model

        # When caller gives us None, use Ollama's
        # num_predict=-1 "unbounded — stop on stop token" sentinel
        # instead of the legacy 4096 cap.
        num_predict = (
            max_tokens if max_tokens is not None else _OLLAMA_UNBOUNDED_SENTINEL
        )
        payload = {
            "model": effective_model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": temperature if temperature is not None else 0.1,
                "num_ctx": 8192,
                "num_predict": num_predict,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=_OLLAMA_COMPLETION_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()

            tokens_used = data.get("prompt_eval_count", 0) + data.get(
                "eval_count", 0
            )

            return BackendResult(
                text=data.get("response", ""),
                tokens_used=tokens_used,
                model=effective_model,
            )

        except requests.exceptions.Timeout as e:
            raise OllamaRequestError(
                f"Ollama request timed out after {_OLLAMA_COMPLETION_TIMEOUT:.0f}s for model {effective_model} "
                f"(KGSPIN_OLLAMA_COMPLETION_TIMEOUT raises the limit)") from e
        except requests.exceptions.ConnectionError as e:
            raise OllamaRequestError(
                f"cannot connect to Ollama at {self.base_url}; is Ollama running? Start it with: ollama serve") from e
        except requests.exceptions.HTTPError as e:
            raise OllamaRequestError(f"Ollama HTTP error for model {effective_model}: {e}") from e
