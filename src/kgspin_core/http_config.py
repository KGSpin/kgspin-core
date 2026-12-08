"""HTTP client configuration — single source of truth.

Wave-A (2026-04-22) — the audit flagged ``_HTTP_TIMEOUT_SECONDS = 30.0``
duplicated across four modules (``plugin_fetcher``, ``registry_client``,
``pointers``, ``execution.pipeline_resolver``). This module
canonicalizes the value and exposes an env override.

Usage::

    from kgspin_core.http_config import HTTP_TIMEOUT_SECONDS
    with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_SECONDS) as resp:
        ...

Env override: ``KGSPIN_HTTP_TIMEOUT`` (float seconds). Value is read
once at import; set it before importing any of the modules listed
above if you need a non-default.
"""

from __future__ import annotations

import os

_DEFAULT = 30.0

try:
    HTTP_TIMEOUT_SECONDS: float = float(
        os.environ.get("KGSPIN_HTTP_TIMEOUT", str(_DEFAULT))
    )
except ValueError:
    HTTP_TIMEOUT_SECONDS = _DEFAULT


__all__ = ["HTTP_TIMEOUT_SECONDS"]
