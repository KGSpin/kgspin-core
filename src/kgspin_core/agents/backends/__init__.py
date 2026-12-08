"""Model-backend abstraction for agent dispatch.

Provides a pluggable backend system so agents (H-Module, PatternCompiler, etc.)
can use different LLM providers through a single ``ModelBackend`` Protocol.
Core holds no opinion about which vendor's output is "better" — bundle
configuration picks the backend, and the physics engine dispatches.

Supported backends (via optional install extras):
- Anthropic: ``kgspin-core[anthropic]``
- Gemini:    ``kgspin-core[gemini]``
- Ollama:    (no extras — local REST)
- Nexa:      ``kgspin-core[local]``
- OpenAI:    ``kgspin-core[openai]`` (scaffold; emits a startup warning)
- Mistral:   ``kgspin-core[mistral]`` (scaffold; emits a startup warning)

Backends self-register via ``@register_backend("name")``. ``create_backend(name)``
dispatches via the registry; adding a new backend is a single-file change.

Each backend lives in its own ``backends/{vendor}.py`` file; each vendor file
stays under 450 LOC and there are no cross-vendor imports.
``__init__.py`` is a pure re-export layer.
"""

from __future__ import annotations

import os
from typing import List

# --- Base layer (Protocol, registry, helpers) ---
from ._base import (
    BackendResult,
    BaseModelBackend,
    ModelBackend,
    _BACKEND_REGISTRY,
    get_registered_backends,
    register_backend,
)

# --- Vendor modules — importing each triggers @register_backend decoration ---
from .anthropic import AnthropicBackend
from .gemini import GeminiBackend
from .gliner import GLiNERBackend
from .mistral import MistralBackend
from .nexa import NexaBackend
from .ollama import OllamaBackend
from .openai import OpenAIBackend


def create_backend(
    backend_type: str = None,
    *,
    dotless_abbreviations: frozenset = frozenset(),
    dotted_abbreviations: frozenset = frozenset(),
    bundle=None,
    **kwargs,
) -> ModelBackend:
    """Factory that dispatches to a registered backend by name.

    Backend selection (in priority order):
        1. Explicit ``backend_type`` argument.
        2. ``KGEN_LLM_BACKEND`` environment variable.
        3. Falls back to ``"gliner"`` (the local NER backend).

    All other ``**kwargs`` are passed through to the backend's ``__init__``.
    Backends raise ``TypeError`` on unrecognized kwargs (Option α — pass-through),
    which surfaces user errors at the call site rather than masking them.

    ``dotless_abbreviations`` / ``dotted_abbreviations`` are the
    bundle-sourced sentence-segmentation abbreviation sets, resolved by the
    caller from ``bundle.identity.linguistic_pack.vocabulary.dotless_abbreviations`` /
    ``bundle.identity.linguistic_pack.vocabulary.dotted_abbreviations``. They are forwarded **only** to the
    GLiNER backend — whose ``complete()`` pre-splits text into
    384-token-window-aligned sentences — because vendor LLM backends reject
    unknown kwargs. Explicit (not ``**kwargs``) so a caller may pass them
    unconditionally without breaking a non-GLiNER dispatch.

    Raises ``ValueError`` if the requested backend name is not registered;
    the error message lists every currently-registered backend name.

    Returns a ``ModelBackend`` instance ready to use.
    """
    b_type = (backend_type or os.getenv("KGEN_LLM_BACKEND", "gliner")).lower()

    if b_type not in _BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown backend type: '{b_type}'. "
            f"Registered backends: {get_registered_backends()}"
        )

    cls = _BACKEND_REGISTRY[b_type]
    # The GLiNER backend's internal sentence
    # pre-split consumes the bundle-sourced abbreviation sets. Forward
    # them only to GLiNER — vendor LLM backends reject unknown kwargs.
    # Forward
    # the bundle too so GLiNER can derive its zero-shot label vocabulary
    # at construction (no silent hardcoded fallback).
    if b_type == "gliner":
        kwargs["dotless_abbreviations"] = dotless_abbreviations
        kwargs["dotted_abbreviations"] = dotted_abbreviations
        if bundle is not None:
            kwargs["bundle"] = bundle
    return cls(**kwargs)


__all__: List[str] = [
    # Protocol + base + result dataclass
    "ModelBackend",
    "BaseModelBackend",
    "BackendResult",
    # Registry primitives
    "register_backend",
    "get_registered_backends",
    # Vendor classes (re-exported for callers that import them directly)
    "AnthropicBackend",
    "GeminiBackend",
    "GLiNERBackend",
    "MistralBackend",
    "NexaBackend",
    "OllamaBackend",
    "OpenAIBackend",
    # Factory
    "create_backend",
]
