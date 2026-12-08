"""Generic per-candidate stage trace — JSON-lines, env-gated, consumer-agnostic.

This is the C0b instrumentation for the deterministic failure-stage localizer
It emits a GENERIC
state-machine trace of relation-candidate lifecycle events so an external
consumer (e.g. a tuning tool) can reconstruct *which pipeline stage* dropped a given
(subject, predicate, object) fact — without core knowing anything about the
consumer's failure-profile schema.

Design constraints:
  * BOUNDED. We only ever emit for candidates the pipeline actually forms
    (the existing candidate pool) — never the O(N^2) cross-product of all
    entity pairs. Optionally, a consumer-injected target list
    (KGSPIN_CANDIDATE_TRACE_TARGETS) narrows emission to a handful of
    (subject, object) pairs for a focused diagnostic run.
  * TUNER-AGNOSTIC. Core emits generic events (CANDIDATE_FORMED,
    CANDIDATE_DROPPED, RELATION_EMITTED) with generic reason_codes. The consumer
    parses these into its own {anchor:x, object_type:x, ...} profile. No consumer
    schema leaks into core data models.
  * FAIL-LOUD CONTRACT. Every record carries the schema version `v`. The consumer
    asserts on it and refuses to silently degrade to an empty profile if the
    format changes.

Default off. Enable via env:

    KGSPIN_CANDIDATE_TRACE=1
    KGSPIN_CANDIDATE_TRACE_PATH=/tmp/candidate-trace.jsonl
    KGSPIN_CANDIDATE_TRACE_TARGETS=/tmp/targets.json   # optional; JSON list of
        # {"subject": "...", "object": "...", "predicate": "..."} (substring,
        # case-insensitive). When set, only matching candidates are emitted.

A single bool short-circuit at the gate keeps no-op overhead negligible
(mirrors `_diagnostic_logger.py`).
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

# Bump when the on-disk record schema changes. A consumer pins this
# value and fails loud on mismatch (no silent empty-profile degradation).
TRACE_SCHEMA_VERSION = 1

_ENV_FLAG = "KGSPIN_CANDIDATE_TRACE"
_ENV_PATH = "KGSPIN_CANDIDATE_TRACE_PATH"
_ENV_TARGETS = "KGSPIN_CANDIDATE_TRACE_TARGETS"

_DEFAULT_PATH = "/tmp/kgspin-candidate-trace.jsonl"

# Generic event vocabulary (consumer-agnostic state machine).
EVENT_FORMED = "CANDIDATE_FORMED"
EVENT_DROPPED = "CANDIDATE_DROPPED"
EVENT_EMITTED = "RELATION_EMITTED"

_lock = threading.Lock()
_handle = None
_enabled_cache: Optional[bool] = None
_targets_cache: Optional[List[Dict[str, str]]] = None
_targets_loaded = False


def is_enabled() -> bool:
    """Single bool short-circuit gate. Cached after first read."""
    global _enabled_cache
    if _enabled_cache is None:
        _enabled_cache = os.environ.get(_ENV_FLAG, "0") == "1"
    return _enabled_cache


def _targets() -> Optional[List[Dict[str, str]]]:
    """Load the optional consumer-injected target list (cached).

    Returns None when no target file is configured (emit all formed
    candidates). Returns a (possibly empty) list otherwise.
    """
    global _targets_cache, _targets_loaded
    if _targets_loaded:
        return _targets_cache
    _targets_loaded = True
    path = os.environ.get(_ENV_TARGETS)
    if not path:
        _targets_cache = None
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except FileNotFoundError:
        _targets_cache = None
        return None
    targets: List[Dict[str, str]] = []
    for item in raw or []:
        targets.append({
            "subject": str(item.get("subject", "")).lower().strip(),
            "object": str(item.get("object", "")).lower().strip(),
            "predicate": str(item.get("predicate", "")).lower().strip(),
        })
    _targets_cache = targets
    return targets


def _passes_target_filter(
    predicate: Optional[str],
    subject_text: Optional[str],
    object_text: Optional[str],
) -> bool:
    targets = _targets()
    if targets is None:
        return True
    s = (subject_text or "").lower()
    o = (object_text or "").lower()
    p = (predicate or "").lower()
    for t in targets:
        if t["predicate"] and t["predicate"] != p:
            continue
        if t["subject"] and t["subject"] not in s:
            continue
        if t["object"] and t["object"] not in o:
            continue
        return True
    return False


def _open_handle():
    global _handle
    if _handle is not None:
        return _handle
    path = os.environ.get(_ENV_PATH, _DEFAULT_PATH)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    _handle = open(path, "a", buffering=1, encoding="utf-8")
    return _handle


def emit(
    event: str,
    *,
    predicate: Optional[str] = None,
    subject_text: Optional[str] = None,
    object_text: Optional[str] = None,
    subject_type: Optional[str] = None,
    object_type: Optional[str] = None,
    source: Optional[str] = None,
    reason_code: Optional[str] = None,
    reason_message: Optional[str] = None,
    sentence_index: Optional[Any] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Emit one generic candidate-lifecycle record. No-op when disabled.

    `source` is the pipeline sub-path that formed the candidate
    ("signature", "table", "fingerprint", "anchor", ...). `reason_code` is a
    generic drop reason on CANDIDATE_DROPPED events (e.g. "type_saw",
    "self_reference_surface_token", "subject_unresolved", "ghost_grounding").
    """
    if not is_enabled():
        return
    if not _passes_target_filter(predicate, subject_text, object_text):
        return

    record: Dict[str, Any] = {
        "v": TRACE_SCHEMA_VERSION,
        "ts": _iso_now(),
        "event": event,
    }
    if predicate is not None:
        record["predicate"] = predicate
    if subject_text is not None:
        record["subject_text"] = subject_text
    if object_text is not None:
        record["object_text"] = object_text
    if subject_type is not None:
        record["subject_type"] = subject_type
    if object_type is not None:
        record["object_type"] = object_type
    if source is not None:
        record["source"] = source
    if reason_code is not None:
        record["reason_code"] = reason_code
    if reason_message is not None:
        record["reason_message"] = reason_message
    if sentence_index is not None:
        record["sentence_index"] = sentence_index
    if extra is not None:
        record["extra"] = extra

    line = json.dumps(record, default=str)
    with _lock:
        h = _open_handle()
        h.write(line)
        h.write("\n")


def reset_for_tests() -> None:
    """Test hook — clears caches so unit tests can re-read the env var."""
    global _enabled_cache, _targets_cache, _targets_loaded, _handle
    if _handle is not None:
        try:
            _handle.close()
        # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
        except Exception:
            pass
    _enabled_cache = None
    _targets_cache = None
    _targets_loaded = False
    _handle = None


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + ".000Z"


__all__ = [
    "emit",
    "is_enabled",
    "reset_for_tests",
    "TRACE_SCHEMA_VERSION",
    "EVENT_FORMED",
    "EVENT_DROPPED",
    "EVENT_EMITTED",
]
