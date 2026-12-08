"""Per-call-site LLM override plumbing.

Shared helper for the five agent classes that accept ``llm_alias`` /
``llm_provider`` / ``llm_model`` kwargs on their public methods
(``HModuleAgent``, ``PatternCompilerAgent``, ``QHeadValidator``,
``HModuleResolver``; ``create_h_module_agent`` factory as well).

Each method's call-time override flow:

    backend = resolve_call_backend(
        self._backend,
        llm_alias=llm_alias,
        llm_provider=llm_provider,
        llm_model=llm_model,
        factory=self._factory,
        resolver=self._resolver,
    )

When no overrides are passed, the agent falls back to its ctor-set
backend (preserving backwards compatibility). When overrides are
passed, the factory produces a fresh backend for that call —
concurrent call sites (map-reduce workers, dockerized per-document
agents) each get isolated backend instances. Legacy fleet_aliases is
still honoured at the stage-runner layer (with DeprecationWarning),
not here.
"""

from __future__ import annotations

from typing import Any

from kgspin_interface import (
    BackendFactory,
    LLMAliasResolver,
    ModelBackend,
)

from kgspin_core.agents.backend_factory import (
    BackendFactoryError,
    DefaultBackendFactory,
)


def validate_call_overrides(
    *,
    llm_alias: str | None,
    llm_provider: str | None,
    llm_model: str | None,
    where: str,
) -> None:
    """Check the mutex contract for call-time override kwargs.

    ``llm_alias`` is mutually exclusive with the ``llm_provider`` +
    ``llm_model`` pair. ``llm_provider`` / ``llm_model`` without the
    matching half is also rejected (direct mode needs both, no null
    contract).

    Args:
        where: Call-site tag for the error message (e.g.
            ``"HModuleAgent.extract"``). Makes misuse easy to locate.
    """
    if llm_alias and (llm_provider or llm_model):
        raise BackendFactoryError(
            f"{where}: `llm_alias` is mutually exclusive with "
            f"`llm_provider`/`llm_model`. Pass exactly one."
        )
    if llm_provider and not llm_model:
        raise BackendFactoryError(
            f"{where}: `llm_provider={llm_provider!r}` was passed "
            f"without `llm_model`. Direct mode requires both."
        )
    if llm_model and not llm_provider:
        raise BackendFactoryError(
            f"{where}: `llm_model={llm_model!r}` was passed without "
            f"`llm_provider`. Direct mode requires both."
        )


def resolve_call_backend(
    default_backend: ModelBackend | None,
    *,
    llm_alias: str | None,
    llm_provider: str | None,
    llm_model: str | None,
    where: str,
    factory: type[BackendFactory] | BackendFactory | None = None,
    resolver: LLMAliasResolver | None = None,
    factory_opts: dict[str, Any] | None = None,
) -> ModelBackend:
    """Resolve the effective backend for one agent-method call.

    Returns the ctor-set ``default_backend`` when no overrides are
    passed. Raises if every fallback is exhausted (no override, no
    ctor backend, no startup default bound on the factory).

    Args:
        default_backend: The agent's ctor-set backend, or ``None`` if
            the agent only ran in rules-only / heuristic mode before.
        where: Call-site tag for error messages.
        factory: BackendFactory impl; defaults to `DefaultBackendFactory`.
        resolver: Alias resolver; required when `llm_alias` is passed.
        factory_opts: Forwarded to ``factory.get(...)`` (e.g.
            ``base_url`` for Ollama/Nexa).
    """
    validate_call_overrides(
        llm_alias=llm_alias,
        llm_provider=llm_provider,
        llm_model=llm_model,
        where=where,
    )

    # No overrides — fall back to the ctor-set backend.
    if not (llm_alias or llm_provider or llm_model):
        if default_backend is None:
            raise BackendFactoryError(
                f"{where}: no backend passed at construction and no "
                f"call-time override (`llm_alias` or "
                f"`llm_provider`+`llm_model`). The no-null "
                f"contract forbids silent fallback."
            )
        return default_backend

    chosen_factory = factory or DefaultBackendFactory
    opts = factory_opts or {}
    return chosen_factory.get(  # type: ignore[union-attr]
        alias=llm_alias,
        provider=llm_provider,
        model=llm_model,
        resolver=resolver,
        **opts,
    )


__all__ = [
    "resolve_call_backend",
    "validate_call_overrides",
]
