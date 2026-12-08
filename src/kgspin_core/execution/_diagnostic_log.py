"""Env-var-gated diagnostic logging for the extraction-disconnect investigation.

Diagnostic-only instrumentation. Every helper here is a no-op when its
controlling env var is unset, so the production code path is identical
whether the diagnostic is requested or not.

Three independent gates, one per investigation thread:

- ``KGSPIN_DIAG_SEGMENTATION=1`` — Thread A. Per-anchor side-by-side
  ``(sentence_index, anchor_text, chunker_text, normalized_equal?)``
  emitted from the GLiREL anchor-binding loop.
- ``KGSPIN_DIAG_RELATIONSHIP_RULE=1`` — Thread B. Rule build /
  registration / evaluation / post-dispatch-merge lifecycle.
- ``KGSPIN_DIAG_DISCOVERY_FUNNEL=1`` — Thread C. Per-stage funnel
  counters (sentences scanned, entity-pair candidates surfaced,
  type-filter passes, emissions) for the discovery-tier passes.

Each gate emits to the module logger at INFO level, prefixed
``[DIAG:SEG]`` / ``[DIAG:REL]`` / ``[DIAG:FUNNEL]`` for grep-ability.
Default behavior (env unset) is a single ``os.environ.get`` check + early
return — measured overhead on the kgspin-core suite is < 0.5% (within
test-run noise).

Per the sprint's strict no-fix policy, **no helper in this module
mutates production data**. Every function either logs or returns
``None``.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict

logger = logging.getLogger("kgspin_core.diagnostic")


# Sentinel env-var values that count as "enabled". Anything else (including
# "0" / "false" / missing) is disabled. Kept narrow on purpose: an operator
# who typoes the value sees the diagnostic stay OFF rather than half-on.
_ENABLED_VALUES = frozenset({"1", "true", "yes", "on"})


def _enabled(env_var: str) -> bool:
    """True iff the env var is set to one of the recognized enable values.

    Cheap: a single dict lookup + frozenset membership check. The
    ``os.environ`` read is the dominant cost (~150 ns on Apple Silicon),
    which is the per-call budget the sprint's "no overhead when unset"
    condition implicitly accepts.
    """
    val = os.environ.get(env_var)
    if val is None:
        return False
    return val.strip().lower() in _ENABLED_VALUES


def segmentation_enabled() -> bool:
    """True when Thread-A segmentation diff logging is requested."""
    return _enabled("KGSPIN_DIAG_SEGMENTATION")


def relationship_rule_enabled() -> bool:
    """True when Thread-B relationship-rule lifecycle logging is requested."""
    return _enabled("KGSPIN_DIAG_RELATIONSHIP_RULE")


def discovery_funnel_enabled() -> bool:
    """True when Thread-C discovery-funnel logging is requested."""
    return _enabled("KGSPIN_DIAG_DISCOVERY_FUNNEL")


def diag_log(stream: str, payload: Dict[str, Any]) -> None:
    """Emit a single JSON-line diagnostic record under the named stream.

    Caller is responsible for the gate check (early return when the
    relevant ``*_enabled()`` is False) — keeping the gate at the call
    site means the payload-build cost is skipped when diagnostics are
    off.

    Stream tags are stable: ``seg`` / ``rel`` / ``funnel``. Downstream
    parsers grep on ``[DIAG:<TAG>]`` and then ``json.loads`` the tail.
    """
    try:
        body = json.dumps(payload, default=_json_safe, sort_keys=True)
    except (TypeError, ValueError) as exc:
        # Never let a logging helper crash extraction. The payload is
        # diagnostic; a failure to serialize it is itself a finding the
        # operator should see, but it must not propagate.
        logger.info(
            "[DIAG:%s] serialization_failed type=%s msg=%s",
            stream.upper(), type(exc).__name__, exc,
        )
        return
    logger.info("[DIAG:%s] %s", stream.upper(), body)


def _json_safe(obj: Any) -> Any:
    """Best-effort JSON fallback for objects we accidentally hand the encoder.

    Logging is best-effort — if an unserializable object slips through we
    fall back to ``repr`` so the line still emits a recognizable tag for
    grep. Production code never reads these lines.
    """
    if hasattr(obj, "value"):
        # Enum-like
        return obj.value
    return repr(obj)


__all__ = [
    "segmentation_enabled",
    "relationship_rule_enabled",
    "discovery_funnel_enabled",
    "diag_log",
]
