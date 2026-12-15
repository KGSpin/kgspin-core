"""Fan-out diagnostic logger — JSON-lines structured trace, env-gated.

Used by the UHC-V2 type-coalescence diagnostic.

Default off. Enable via env:

    KGSPIN_FANOUT_DIAGNOSTIC=1
    KGSPIN_FANOUT_DIAGNOSTIC_PATH=<a file of your own>   # default: ~/.cache/kgspin/traces/
    KGSPIN_FANOUT_DIAGNOSTIC_MODE=high_signal | full | aliases_only
    KGSPIN_FANOUT_DIAGNOSTIC_ALIASES=acme,acme health,acmerx

Single bool short-circuit at the gate keeps no-op overhead under 2%
(VP-Eng acceptance criterion 1).
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Optional


_ENV_FLAG = "KGSPIN_FANOUT_DIAGNOSTIC"
_ENV_PATH = "KGSPIN_FANOUT_DIAGNOSTIC_PATH"
_ENV_MODE = "KGSPIN_FANOUT_DIAGNOSTIC_MODE"

#: The default trace file: under the data root, ``<root>/kgspin-core/<namespace>/logs/traces`` (``kgspin_core.data_root``;
#: ``<tmp>/kgspin-<uid>`` when the built-in root cannot be written), never a fixed name in the shared temp folder. The
#: trace holds document text. Resolved when the trace is first opened, not at import; the folder is 0700 and the file
#: 0600 (``kgspin_core.private_dirs``), wherever the data root came from.
_DEFAULT_NAME = "kgspin-fanout-diagnostic-trace.jsonl"


def _default_path() -> str:
    from kgspin_core.data_root import own_dir
    return str(own_dir("logs") / "traces" / _DEFAULT_NAME)

# Alias surfaces used by the ``aliases_only`` / ``high_signal`` diagnostic
# filters. Lowercased; substring-matched against span_text.
#
# Supplied by the operator alongside the other diagnostic env vars, as a
# comma-separated list, with an EMPTY default. With none declared the
# alias filters match nothing — ``full`` mode (the default) is unaffected.
_ENV_ALIASES = "KGSPIN_FANOUT_DIAGNOSTIC_ALIASES"

_alias_cache: Optional[tuple] = None


def _aliases() -> tuple:
    """Operator-declared alias surfaces, lowercased. Cached after first read."""
    global _alias_cache
    if _alias_cache is None:
        raw = os.environ.get(_ENV_ALIASES, "")
        _alias_cache = tuple(
            part.strip().lower() for part in raw.split(",") if part.strip()
        )
    return _alias_cache

_lock = threading.Lock()
_handle = None
_enabled_cache: Optional[bool] = None
_mode_cache: Optional[str] = None


def is_enabled() -> bool:
    """Single bool short-circuit gate. Cached after first read."""
    global _enabled_cache
    if _enabled_cache is None:
        _enabled_cache = os.environ.get(_ENV_FLAG, "0") == "1"
    return _enabled_cache


def _mode() -> str:
    global _mode_cache
    if _mode_cache is None:
        _mode_cache = os.environ.get(_ENV_MODE, "full").lower()
    return _mode_cache


def _matches_alias(span_text: Optional[str]) -> bool:
    if not span_text:
        return False
    lower = span_text.lower()
    return any(alias in lower for alias in _aliases())


def _should_emit(record: Dict[str, Any]) -> bool:
    """Apply mode filter. Returns True iff record should hit disk."""
    mode = _mode()
    if mode == "full":
        return True
    surface = record.get("surface", "")
    if mode == "aliases_only":
        return _matches_alias(record.get("span_text"))
    if mode == "high_signal":
        # Keep all A/C/D/E/CSP records.
        if not surface.startswith("B_"):
            return True
        # B records: require alias match OR ANCHOR tier OR a meaningful type
        # prior.
        #
        # The arm is domain-neutral:
        # the last arm was ``type_scores.get("COMPANY", 0.0) > 0.1``. A trace
        # filter is not extraction behaviour, but it is behaviour — it decides
        # which records a debugging session can see, and keyed to one
        # consumer's type it made every other consumer's B records invisible
        # while looking like a generic noise filter. The generic form (does the
        # candidate carry ANY meaningful type prior) preserves the intent for
        # the finance corpus it was written on and restores it everywhere else.
        if _matches_alias(record.get("span_text")):
            return True
        extra = record.get("extra") or {}
        if extra.get("recall_tier") == "ANCHOR":
            return True
        type_scores = extra.get("type_scores") or {}
        if type_scores and max(type_scores.values()) > 0.1:
            return True
        return False
    return True


def _open_handle():
    global _handle
    if _handle is not None:
        return _handle
    from kgspin_core.private_dirs import ensure_private_dir, open_private_append
    path = os.path.expanduser(os.environ.get(_ENV_PATH) or "") or _default_path()   # "~/trace.jsonl" as written
    if not os.environ.get(_ENV_PATH):
        ensure_private_dir(os.path.dirname(path))   # the default folder: created 0700, or made this user's alone
    _handle = open_private_append(path)
    return _handle


def emit(
    surface: str,
    event: str,
    span_text: Optional[str] = None,
    type_in: Optional[str] = None,
    type_out: Optional[str] = None,
    reason_code: Optional[str] = None,
    reason_message: Optional[str] = None,
    chunk_id: Optional[str] = None,
    char_offset: Optional[Any] = None,
    predicate: Optional[str] = None,
    counterpart_text: Optional[str] = None,
    ner_tag: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Emit one diagnostic record. No-op when env flag is unset.

    Hot-path fast: single bool check gates the call. Once gated in,
    json.dumps + write happens; mode filter applies before write.
    """
    if not is_enabled():
        return

    record: Dict[str, Any] = {
        "ts": _iso_now(),
        "surface": surface,
        "event": event,
    }
    if span_text is not None:
        record["span_text"] = span_text
    if ner_tag is not None:
        record["ner_tag"] = ner_tag
    if type_in is not None:
        record["type_in"] = type_in
    if type_out is not None:
        record["type_out"] = type_out
    if reason_code is not None:
        record["reason_code"] = reason_code
    if reason_message is not None:
        record["reason_message"] = reason_message
    if chunk_id is not None:
        record["chunk_id"] = chunk_id
    if char_offset is not None:
        record["char_offset"] = char_offset
    if predicate is not None:
        record["predicate"] = predicate
    if counterpart_text is not None:
        record["counterpart_text"] = counterpart_text
    if extra is not None:
        record["extra"] = extra

    if not _should_emit(record):
        return

    line = json.dumps(record, default=str)
    with _lock:
        h = _open_handle()
        h.write(line)
        h.write("\n")


def reset_for_tests() -> None:
    """Test hook — clears caches so unit tests can re-read the env var."""
    global _enabled_cache, _mode_cache, _alias_cache, _handle
    if _handle is not None:
        try:
            _handle.close()
        # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
        except Exception:
            pass
    _enabled_cache = None
    _mode_cache = None
    _alias_cache = None
    _handle = None


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + ".000Z"


__all__ = ["emit", "is_enabled", "reset_for_tests"]
