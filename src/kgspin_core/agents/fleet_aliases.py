"""Fleet-alias resolution for backend strings in YAML pipeline configs.

(2026-04-19) closes REQ-006 Q2 (admin's answer): pipeline
YAML authors use abstract aliases (``backend: primary_llm``) instead of
literal vendor names. Deployers resolve the alias via env var
(``KGSPIN_PRIMARY_BACKEND=<vendor>``) or an explicit dict at dispatch
time. Admin never resolves — that's core's runtime concern.

No default vendor is introduced by this module. If the alias is unknown
AND no env override is set AND no explicit dict entry exists, resolution
fails fast via :class:`FleetAliasResolutionError` with a three-path
recovery message naming the exact env vars.

The existing process-wide ``KGEN_LLM_BACKEND`` selector in
:mod:`kgspin_core.agents.backends` is distinct — that selector drives
:func:`create_backend` default when callers don't specify; this module
handles per-stage alias resolution inside a single process.
"""

from __future__ import annotations

import os
import sys
import threading
import warnings
from typing import Mapping

# Known literal vendor names. Anything in this set is a valid
# ``create_backend(name)`` argument today.
_SUPPORTED_VENDORS: frozenset[str] = frozenset(
    {"anthropic", "gemini", "ollama", "openai", "mistral", "nexa", "gliner"}
)


# Module-level latch so the Deprecation
# stderr line is only emitted on the first call in a process. Matches
# the ``_warned_envs`` pattern in ``config.py``. The Python-level
# DeprecationWarning is emitted every call so pytest's
# ``pytest.warns(DeprecationWarning)`` still catches the first one.
#
# Wave-A (2026-04-22) — guarded by a threading.Lock since dockerized
# map-reduce workers may parallelize imports / first-call resolution.
_DEPRECATION_STDERR_EMITTED = False
_DEPRECATION_LATCH_LOCK = threading.Lock()


def _emit_deprecation_warning(alias_or_literal: str) -> None:
    """Emit the legacy-path deprecation signal.

    Python ``DeprecationWarning`` (caught by pytest) + a one-shot stderr
    line (visible to operators running ``kgspin`` in a shell) — matches
    the admin service's deprecation pattern.
    """
    global _DEPRECATION_STDERR_EMITTED
    msg = (
        f"fleet_aliases.resolve_backend({alias_or_literal!r}) is deprecated "
        f"in favor of the LLM alias registry. Migrate callers to "
        f"pass `llm_alias` (admin-registry) or `llm_provider`+`llm_model` "
        f"(direct mode) at the call site; the legacy path is removed after "
        f"the alpha compat window."
    )
    warnings.warn(msg, DeprecationWarning, stacklevel=3)
    should_emit = False
    with _DEPRECATION_LATCH_LOCK:
        if not _DEPRECATION_STDERR_EMITTED:
            _DEPRECATION_STDERR_EMITTED = True
            should_emit = True
    if should_emit:
        sys.stderr.write(
            f"DEPRECATION: fleet_aliases legacy path in use "
            f"(alias_or_literal={alias_or_literal!r}).\n"
        )

# Alias → env var lookup. Order is informational: ``primary_llm`` is
# the most common alias in pipeline YAML today.
_ALIAS_ENV_VARS: Mapping[str, str] = {
    "primary_llm": "KGSPIN_PRIMARY_BACKEND",
    "fallback_llm": "KGSPIN_FALLBACK_BACKEND",
    "fast_llm": "KGSPIN_FAST_BACKEND",
}


class FleetAliasResolutionError(RuntimeError):
    """Raised when an abstract backend alias cannot be resolved.

    Three-path recovery in the message (env var / explicit dict /
    literal-in-YAML) matches the
    :class:`AdminServiceUnreachableError` pattern so operators have a
    consistent fix shape across core-layer errors.

    Attributes:
        alias: the string that could not be resolved.
        stage_name: the ``PipelineStage.name`` where the alias appeared
            (informational; may be ``None`` for direct calls).
    """

    def __init__(
        self,
        alias: str,
        stage_name: str | None = None,
        message: str | None = None,
    ) -> None:
        self.alias = alias
        self.stage_name = stage_name
        if message is None:
            message = self._build_message(alias, stage_name)
        super().__init__(message)

    @staticmethod
    def _build_message(alias: str, stage_name: str | None) -> str:
        stage_ref = f"Stage {stage_name!r} " if stage_name else ""
        env_var = _ALIAS_ENV_VARS.get(alias)
        env_hint = (
            f"export {env_var}=<vendor>"
            if env_var is not None
            else "export one of KGSPIN_PRIMARY_BACKEND / KGSPIN_FALLBACK_BACKEND / KGSPIN_FAST_BACKEND"
        )
        vendors = ", ".join(sorted(_SUPPORTED_VENDORS))
        return (
            f"{stage_ref}backend {alias!r} is not a known vendor and "
            f"no fleet alias is configured. To fix: "
            f"(1) {env_hint} to map the alias to a literal vendor; "
            f"OR (2) pass aliases={{{alias!r}: '<vendor>'}} to "
            f"resolve_backend(); "
            f"OR (3) change the pipeline YAML to a literal vendor name "
            f"from the supported set: {vendors}."
        )


def resolve_backend(
    alias_or_literal: str,
    *,
    aliases: Mapping[str, str] | None = None,
    stage_name: str | None = None,
) -> str:
    """Resolve a ``PipelineStage.backend`` string to a literal vendor.

    Resolution order:
        1. If the input is already a known literal vendor — return it.
        2. If an explicit ``aliases`` dict maps it — return that.
        3. If the input has an env-var mapping (``primary_llm`` →
           ``KGSPIN_PRIMARY_BACKEND``) and the env var is set to a known
           vendor — return that vendor.
        4. Raise :class:`FleetAliasResolutionError` with the 3-path
           recovery message.

    Args:
        alias_or_literal: the raw ``backend`` string from a pipeline YAML.
            May be a literal vendor name (``"anthropic"``) or an
            abstract alias (``"primary_llm"``).
        aliases: optional explicit mapping alias → vendor. Takes
            precedence over env-var resolution. Useful for tests and
            deployments that prefer declarative configuration over env.
        stage_name: optional ``PipelineStage.name`` for error context.
            Included in the ``FleetAliasResolutionError`` message so
            operators know which pipeline step triggered the failure.

    Returns:
        A literal vendor name suitable for ``create_backend(name=...)``.

    Raises:
        FleetAliasResolutionError: when the alias is unknown and no
            resolution path is configured.

    Deprecated:
        Migrate callers to
        ``LLMAliasResolver`` + ``DefaultBackendFactory`` or the stage-level
        ``llm_alias`` / ``llm_provider`` + ``llm_model`` fields on
        ``PipelineStage``. Every call emits a ``DeprecationWarning`` and
        the first call per-process also writes a ``DEPRECATION: ...``
        stderr line (matches admin's deprecation pattern).
    """
    _emit_deprecation_warning(alias_or_literal)

    # Path 1: literal vendor — return as-is.
    if alias_or_literal in _SUPPORTED_VENDORS:
        return alias_or_literal

    # Path 2: explicit aliases dict wins if it has an entry.
    if aliases is not None and alias_or_literal in aliases:
        resolved = aliases[alias_or_literal]
        if resolved not in _SUPPORTED_VENDORS:
            raise FleetAliasResolutionError(
                alias=alias_or_literal,
                stage_name=stage_name,
                message=(
                    f"Alias {alias_or_literal!r} resolved to {resolved!r} "
                    f"via aliases dict, but {resolved!r} is not a known "
                    f"vendor. Supported vendors: "
                    f"{', '.join(sorted(_SUPPORTED_VENDORS))}."
                ),
            )
        return resolved

    # Path 3: env-var resolution for well-known alias names.
    env_var = _ALIAS_ENV_VARS.get(alias_or_literal)
    if env_var is not None:
        env_value = os.environ.get(env_var)
        if env_value:
            env_value = env_value.strip().lower()
            if env_value in _SUPPORTED_VENDORS:
                return env_value
            raise FleetAliasResolutionError(
                alias=alias_or_literal,
                stage_name=stage_name,
                message=(
                    f"Alias {alias_or_literal!r} env var {env_var}="
                    f"{env_value!r} does not name a supported vendor. "
                    f"Supported vendors: "
                    f"{', '.join(sorted(_SUPPORTED_VENDORS))}."
                ),
            )

    # Path 4: fail-fast with the 3-path recovery message.
    raise FleetAliasResolutionError(alias=alias_or_literal, stage_name=stage_name)


def supported_vendors() -> frozenset[str]:
    """Return the set of known literal vendor names.

    Admin's ``doctor.admin.pipeline_config_backend_aliases`` check can
    import this to surface pipelines whose ``backend:`` value is neither
    a literal nor a known alias.
    """
    return _SUPPORTED_VENDORS


def known_aliases() -> frozenset[str]:
    """Return the set of well-known alias names core resolves via env.

    Admin's doctor check uses this to distinguish "unknown alias" (bad)
    from "literal vendor" (fine) from "known alias, env unset"
    (operator-action-needed).
    """
    return frozenset(_ALIAS_ENV_VARS.keys())
