"""DefaultBackendFactory — the concrete backend factory.

Implements the `kgspin_interface.BackendFactory` Protocol. Every LLM
call site in the fleet resolves a backend instance through this class
(the fleet invariant: no call site hardcodes provider/model).

Resolution precedence (``get()``):

1. ``alias`` — via admin-registry resolution (preferred).
   Requires either an injected ``resolver`` or a pre-fetched record.
2. ``provider`` + ``model`` — direct vendor/model pair (escape hatch).
3. ``provider`` alone — legacy path, falls back to the vendor's default
   model (its ``*_MODEL`` env var, else built in) + emits DeprecationWarning.
4. ``alias`` AND ``provider``/``model`` — ValueError (ambiguous).
5. neither — ValueError (no null contract).

The factory is deliberately stateless beyond the resolver reference:
every consumer (stage runner, agent, sub-agent) gets its own
fresh backend instance..5.2's per-call ``model`` override lets
a single instance serve multiple models if a call site wants to
amortize backend construction cost, but the default is one instance
per call-site role.
"""

from __future__ import annotations

import warnings
from typing import Any

from kgspin_interface import (
    AliasNotFoundError,
    AliasRegistryUnreachableError,
    BackendFactory,
    LLMAliasRecord,
    LLMAliasResolver,
    ModelBackend,
)

from kgspin_core.agents.backends import create_backend


class BackendFactoryError(ValueError):
    """Raised for contract violations at ``BackendFactory.get()``.

    Kept as a ValueError subtype so callers that catch ``ValueError``
    (stage runners, CLI dispatch) still pick it up.
    """


class DefaultBackendFactory:
    """Default implementation of the `BackendFactory` Protocol.

    Concrete instances are rare — most call sites use the static
    ``DefaultBackendFactory.get(...)`` form. The resolver and default
    model registry are threaded through module-level state because
    they're startup-bootstrapped once per process (see
    `bind_resolver` / `bind_default_models`). Tests rebind via the
    same functions.
    """

    @staticmethod
    def get(
        *,
        alias: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        resolver: LLMAliasResolver | None = None,
        alias_record: LLMAliasRecord | None = None,
        default_model_for_provider: dict[str, str] | None = None,
        **opts: Any,
    ) -> ModelBackend:
        """Build a backend per the resolution precedence chain.

        Args:
            alias: Alias id to resolve via admin. Mutually exclusive
                with ``provider``/``model``.
            provider: Vendor name (``"gemini"``, ``"anthropic"``, etc.).
                When combined with ``model``, constructs directly.
            model: Vendor's model string (``"gemini-3.1-flash"`` etc.).
            resolver: Optional pre-built :class:`LLMAliasResolver`.
                Required when ``alias`` is set unless ``alias_record``
                short-circuits resolution.
            alias_record: Pre-resolved record (test injection / cache
                warm-up). When present, takes precedence over
                ``resolver`` for the given ``alias``.
            default_model_for_provider: Map ``provider -> default_model``
                used only by the legacy ``provider``-alone path.
            **opts: Forwarded to the vendor backend constructor
                (``base_url``, etc.).

        Raises:
            BackendFactoryError: on any precedence violation.
            AliasNotFoundError / AliasRegistryUnreachableError: on
                admin-side resolution failure.
        """
        # 4 — ambiguous: alias AND provider/model.
        if alias and (provider or model):
            raise BackendFactoryError(
                "BackendFactory.get: `alias` is mutually exclusive with "
                "`provider`/`model`. Pass exactly one of "
                "the two selector modes."
            )

        # 5 — neither: null contract violation.
        if not alias and not provider and not model:
            raise BackendFactoryError(
                "BackendFactory.get: no alias and no provider/model "
                "supplied. The no-null contract forbids silent "
                "defaults — every call site must resolve to a concrete "
                "backend. Pass `alias=...` or `provider=..., model=...`."
            )

        # Direct mode: `model` alone (no provider) is also invalid —
        # the model string is vendor-specific.
        if model and not provider and not alias:
            raise BackendFactoryError(
                "BackendFactory.get: `model` was passed without "
                "`provider`. Direct mode requires both."
            )

        # 1 — alias resolution.
        if alias:
            record = alias_record or _resolve_alias(alias, resolver)
            return _build_from_record(record, extra_opts=opts)

        # 2 — direct provider+model.
        if provider and model:
            return _build_direct(
                provider=provider, model=model, extra_opts=opts,
            )

        # 3 — legacy provider-alone path (DeprecationWarning).
        assert provider is not None  # narrowed by checks above
        return _build_legacy_provider_only(
            provider=provider,
            default_model_for_provider=default_model_for_provider or {},
            extra_opts=opts,
        )


def _resolve_alias(
    alias: str,
    resolver: LLMAliasResolver | None,
) -> LLMAliasRecord:
    if resolver is None:
        raise BackendFactoryError(
            f"BackendFactory.get(alias={alias!r}): no resolver supplied. "
            f"Pass `resolver=LLMAliasResolver(admin_url=...)` or a "
            f"pre-fetched `alias_record=...`."
        )
    try:
        return resolver.resolve(alias)
    except (AliasNotFoundError, AliasRegistryUnreachableError):
        # Let the specific errors propagate — callers distinguish
        # configuration errors (not found) from operational errors
        # (unreachable).
        raise


def _build_from_record(
    record: LLMAliasRecord,
    extra_opts: dict[str, Any],
) -> ModelBackend:
    """Construct a backend from an alias record + caller extras.

    ``record.provider_options`` merges under ``extra_opts`` — an
    explicit kwarg at the call site wins over the registry's default
    (lets a stage override ``base_url`` for a partner deployment
    without editing the alias record).
    """
    kwargs: dict[str, Any] = dict(record.provider_options)
    if record.base_url is not None:
        kwargs.setdefault("base_url", record.base_url)
    kwargs.update(extra_opts)
    # Strip alias-level metadata not consumed by vendor __init__'s —
    # `max_tokens` and `temperature_default` travel with the record
    # for call-time use (see stage runner), not backend construction.
    kwargs.pop("max_tokens", None)
    kwargs.pop("temperature_default", None)
    return create_backend(
        backend_type=record.provider,
        model=record.model,
        **kwargs,
    )


def _build_direct(
    *,
    provider: str,
    model: str,
    extra_opts: dict[str, Any],
) -> ModelBackend:
    return create_backend(
        backend_type=provider,
        model=model,
        **extra_opts,
    )


def _build_legacy_provider_only(
    *,
    provider: str,
    default_model_for_provider: dict[str, str],
    extra_opts: dict[str, Any],
) -> ModelBackend:
    """Legacy path: provider supplied without model.

    Uses the caller's ``default_model_for_provider`` entry when there is
    one; otherwise lets the backend's env/hardcoded fallback handle it.
    Either way, emit a DeprecationWarning so call sites migrate to
    alias-based resolution.
    """
    msg = (
        f"BackendFactory.get(provider={provider!r}) without `model` uses "
        f"the legacy per-vendor default path. The factory requires an "
        f"explicit alias or (provider, model) pair. Migrate the call "
        f"site; the legacy path is removed after the alpha compat window."
    )
    warnings.warn(msg, DeprecationWarning, stacklevel=3)
    model = default_model_for_provider.get(provider)
    # Pass model=None to preserve the pre-ADR behaviour when no default
    # is available — the vendor backend's env-var + hardcoded fallback
    # kicks in.
    return create_backend(
        backend_type=provider,
        model=model,
        **extra_opts,
    )


# Protocol conformance check — DefaultBackendFactory must satisfy
# `BackendFactory`. This is a cheap typing check; structural
# conformance is verified by tests.
_: BackendFactory = DefaultBackendFactory


__all__ = [
    "BackendFactoryError",
    "DefaultBackendFactory",
]
