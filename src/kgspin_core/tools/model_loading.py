"""Offline-first model loading: cache hit = no network, cache miss = a loud error.

Why: a GLiNER load hit the model hub's rate limiter (HTTP 429) during a
tuning sweep; the backend swallowed it, returned ``[]``, and five baselines
read as empty documents (C4 RCA, engine 8db25b5 made that ledgered rather than
silent). Making it honest is not the same as preventing it: the rate limit
itself is a bug to fix. Four properties, all enforced here so the
three model families cannot drift apart:

1. **OFFLINE FIRST.** The weights a run needs are almost always already in the
   local hub cache. When they are, the load runs with the hub's offline flags
   set, so it makes NO network call at all and cannot be rate-limited. A
   network call is the exception, not the default.
2. **A cache miss is an error, never a degradation.** ``ModelUnavailable`` names
   the model, says whether the cache was consulted and what the last transport
   failure was. Nothing downstream may read it as "this document has no
   entities" — that is the whole C4 defect class.
3. **ONE load per process, including a FAILED one.** The tools are singletons,
   but a failed load left ``_model is None`` and every later sentence retried
   the network — the run hammered the hub it had just been throttled by. A
   terminal failure is remembered and re-raised without touching the network.
4. **Bounded retry at the LOAD site only.** Inference is local; only the load
   can be throttled. Exponential backoff with jitter, a small bounded number of
   attempts, and EVERY attempt recorded so a run can say what it waited for.
"""
from __future__ import annotations

import contextlib
import os
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = [
    "ModelUnavailable",
    "load_attempts",
    "load_offline_first",
    "preflight_models",
    "reset_load_state",
    "snapshot_if_cached",
]

#: Hub/library flags that force a purely local load. Set together: the three
#: model families reach the hub through different wrappers, and the env var is
#: the one lever all of them honour.
_OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")

#: Bounded by default; a sweep that wants to fail faster can lower it.
ATTEMPTS_ENV = "KGSPIN_MODEL_LOAD_ATTEMPTS"
BASE_DELAY_ENV = "KGSPIN_MODEL_LOAD_BACKOFF_S"
DEFAULT_ATTEMPTS = 3
DEFAULT_BASE_DELAY_S = 1.0

_LOCK = threading.Lock()
#: model name -> the terminal failure that already exhausted its attempts.
_FAILED: Dict[str, "ModelUnavailable"] = {}
#: every load attempt this process made, in order, for the ledger.
_ATTEMPTS: List[Dict[str, Any]] = []


class ModelUnavailable(RuntimeError):
    """A model could not be loaded. Explicit by construction — it names the
    model, whether the local cache held it, and the last transport failure."""

    def __init__(self, model_name: str, *, kind: str, cached: bool,
                 attempts: int, last_error: Optional[BaseException]) -> None:
        self.model_name = model_name
        self.kind = kind
        self.cached = cached
        self.attempts = attempts
        self.last_error = last_error
        detail = f"{type(last_error).__name__}: {last_error}" if last_error else "no transport error recorded"
        super().__init__(
            f"{kind} model {model_name!r} could not be loaded after {attempts} attempt(s). "
            f"Local hub cache: {'HIT (the failure is not the network)' if cached else 'MISS — the weights are not on this machine'}. "
            f"Last error: {detail}. This is an ERROR, not an empty result: a model that "
            f"could not answer is not evidence that the document holds nothing. "
            f"Pre-cache with `huggingface-cli download {model_name}`, or set HF_TOKEN if the hub is rate-limiting."
        )


def load_attempts() -> List[Dict[str, Any]]:
    """Every load attempt made in this process, oldest first."""
    with _LOCK:
        return [dict(a) for a in _ATTEMPTS]


def reset_load_state() -> None:
    """Forget remembered failures and attempts (tests; a new document never needs this)."""
    with _LOCK:
        _FAILED.clear()
        _ATTEMPTS.clear()


@contextlib.contextmanager
def _offline():
    """Force a local-only load for the duration of the block."""
    previous = {k: os.environ.get(k) for k in _OFFLINE_ENV}
    for k in _OFFLINE_ENV:
        os.environ[k] = "1"
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def snapshot_if_cached(model_name: str) -> Optional[str]:
    """The local snapshot path when the model is fully cached, else None.

    Makes no network call: ``local_files_only=True`` is a pure cache lookup.
    A local directory (an ONNX export, a path-pinned model) counts as cached.
    """
    if os.path.isdir(model_name):
        return model_name
    try:
        from huggingface_hub import snapshot_download
    # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
    except Exception:  # noqa: BLE001 — no hub library: treat as uncached, the loader decides
        return None
    try:
        return snapshot_download(model_name, local_files_only=True)
    # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
    except Exception:  # noqa: BLE001 — any miss/partial cache is simply "not cached"
        return None


def load_offline_first(model_name: str, loader: Callable[[], Any], *, kind: str) -> Any:
    """Load ``model_name`` via ``loader()``, offline when it is already cached.

    ``loader`` is the family's own call (``GLiNER.from_pretrained`` etc.); this
    wrapper decides WHERE it may read from and how often it may try.
    """
    with _LOCK:
        remembered = _FAILED.get(model_name)
    if remembered is not None:
        # property 3: one load per process, including a failed one — no second
        # trip to a hub that already refused us
        raise remembered

    cached = snapshot_if_cached(model_name) is not None
    attempts = max(1, int(os.getenv(ATTEMPTS_ENV, DEFAULT_ATTEMPTS)))
    base_delay = float(os.getenv(BASE_DELAY_ENV, DEFAULT_BASE_DELAY_S))
    if cached:
        attempts = 1          # a local read does not need a retry policy
    for attempt in range(1, attempts + 1):
        started = time.perf_counter()
        try:
            if cached:
                with _offline():
                    model = loader()
            else:
                model = loader()
        except Exception as exc:  # noqa: BLE001 — recorded, then retried or raised
            record = {"model": model_name, "kind": kind, "attempt": attempt,
                      "attempts_allowed": attempts, "cached": cached, "ok": False,
                      "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                      "elapsed_s": round(time.perf_counter() - started, 3)}
            if attempt < attempts:
                # exponential backoff with jitter: a throttled hub is shared, so
                # two workers must not retry in lockstep
                delay = base_delay * (2 ** (attempt - 1)) * (0.5 + random.random())
                record["backoff_s"] = round(delay, 3)
                with _LOCK:
                    _ATTEMPTS.append(record)
                time.sleep(delay)
                continue
            with _LOCK:
                _ATTEMPTS.append(record)
            failure = ModelUnavailable(model_name, kind=kind, cached=cached,
                                       attempts=attempts, last_error=exc)
            with _LOCK:
                _FAILED[model_name] = failure
            raise failure from exc
        with _LOCK:
            _ATTEMPTS.append({"model": model_name, "kind": kind, "attempt": attempt,
                              "attempts_allowed": attempts, "cached": cached, "ok": True,
                              "network": not cached,
                              "elapsed_s": round(time.perf_counter() - started, 3)})
        return model
    raise AssertionError("unreachable")   # pragma: no cover


def preflight_models(models: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Resolve every model a run needs from cache BEFORE the first document.

    Returns one row per model with ``cached``. The caller decides what to do;
    the harness fails at second zero rather than producing degraded cells.
    """
    rows: List[Dict[str, Any]] = []
    for entry in models:
        name = entry["name"]
        path = snapshot_if_cached(name)
        rows.append({"name": name, "kind": entry.get("kind", "model"),
                     "cached": path is not None, "path": path})
    return rows
