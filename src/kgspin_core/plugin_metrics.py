"""Plugin-hook failure counters (+ OTel egress).

WARNING-level logs around plugin failures can be suppressed
by operators; this module's in-memory counter surfaces systemic
breakage regardless of log-level config.

WARNING was upgraded to
ERROR at the log site (see ``kgspin_core.registry``) AND this counter
now emits through OpenTelemetry when ``opentelemetry-api`` is
installed (opt-in via the ``[observability]`` extra in
``pyproject.toml``).

Trust model / isolation:
    Importing this module never requires ``opentelemetry``. The OTel
    integration is lazy — if the package isn't installed, the
    in-memory counter behaves exactly as in, and no
    ``opentelemetry`` name ever lands in ``sys.modules``. Tests in
    ``test_plugin_metrics_otel_isolation.py`` verify this.
"""

from __future__ import annotations

import logging
from collections import Counter
from threading import Lock
from typing import Any

logger = logging.getLogger(__name__)

_lock = Lock()
_plugin_failures: Counter[tuple[str, str]] = Counter()
_otel_export_failures: Counter[tuple[str, str]] = Counter()

# OTel handle — populated lazily on first call to
# ``increment_plugin_failure`` when ``opentelemetry-api`` is importable.
# ``_otel_state`` values:
#   None    — not yet attempted to import
#   False   — attempted and not available
#   <obj>   — the OTel Counter instrument
_otel_state: Any = None


def _lazy_otel_counter() -> Any:
    """Return the OTel Counter instrument, or ``False`` if OTel isn't
    installed. Called from ``increment_plugin_failure`` only; never at
    import time. A wide exception catch handles partial installs where
    ``opentelemetry-api`` is present but the metrics subsystem isn't
    configured."""
    global _otel_state
    if _otel_state is not None:
        return _otel_state
    try:
        from opentelemetry import metrics as _otel_metrics  # type: ignore[import-not-found]

        meter = _otel_metrics.get_meter("kgspin.plugins")
        counter = meter.create_counter(
            "kgspin.plugin.failures",
            description="Plugin hook failures by (plugin_name, hook).",
        )
        _otel_state = counter
    except (ImportError, AttributeError, RuntimeError):
        # ImportError: opentelemetry-api not installed.
        # AttributeError / RuntimeError: partial / broken install.
        _otel_state = False
    return _otel_state


def increment_plugin_failure(plugin_name: str, hook: str) -> None:
    """Record one plugin-hook failure keyed by ``(plugin_name, hook)``.

    ``hook`` is one of ``"preprocess_document"``, ``"normalize_entity"``,
    ``"synthesize_entities"``, ``"filter_triple"``.

    Both the in-memory counter and (if installed) the OTel instrument
    are incremented. External collectors receive the same signal as
    the in-memory counter.
    """
    with _lock:
        _plugin_failures[(plugin_name, hook)] += 1

    otel_counter = _lazy_otel_counter()
    if otel_counter:  # non-False instrument
        try:
            otel_counter.add(
                1, {"plugin_name": plugin_name, "hook": hook},
            )
        except Exception as exc:
            # Do not let OTel export errors escape into the plugin
            # dispatch path — metrics is best-effort. But we still
            # count them internally and log at WARNING once per new
            # failure class so systemic OTel breakage doesn't hide.
            with _lock:
                new_failure = _otel_export_failures[(plugin_name, hook)] == 0
                _otel_export_failures[(plugin_name, hook)] += 1
            if new_failure:
                logger.warning(
                    "OTel export failed for plugin_failure counter "
                    "plugin=%s hook=%s (%s: %s); subsequent failures "
                    "for this (plugin, hook) tuple will be counted "
                    "silently via _otel_export_failures.",
                    plugin_name, hook, type(exc).__name__, exc,
                )


def plugin_failure_count(plugin_name: str, hook: str) -> int:
    """Return the current in-memory failure count for ``(plugin_name,
    hook)``. OTel state is independent; this reads the local counter
    only."""
    with _lock:
        return _plugin_failures[(plugin_name, hook)]


def reset_plugin_failures() -> None:
    """Test helper. Zero the in-memory counter. Does not reset OTel."""
    with _lock:
        _plugin_failures.clear()


def _reset_otel_state_for_tests() -> None:
    """Test helper. Forces the lazy-import check to re-run on the next
    ``increment_plugin_failure`` call. Use only from tests that
    monkey-patch ``sys.modules['opentelemetry']``."""
    global _otel_state
    _otel_state = None
