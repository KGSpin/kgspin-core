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
3. **ONE load per process, including a FAILED one.** A tool is shared by
   every caller that asks for the same model, but a failed load left
   ``_model is None`` and every later sentence retried the network — the run
   hammered the hub it had just been throttled by. A terminal failure is
   remembered per model name and revision and re-raised without touching the
   network; a request for another revision of the same model is its own load.
4. **Bounded retry at the LOAD site only.** Inference is local; only the load
   can be throttled. Exponential backoff with jitter, a small bounded number of
   attempts, and EVERY attempt recorded so a run can say what it waited for.
"""
from __future__ import annotations

import contextlib
import json
import os
import random
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "ALLOW_REMOTE_CODE_ENV",
    "ModelRemoteCodeRefused",
    "ModelUnavailable",
    "assert_no_remote_code",
    "backbone_repos",
    "check_before_build",
    "download_hint",
    "load_attempts",
    "load_offline_first",
    "models_for_run",
    "offline_now",
    "preflight_models",
    "remote_code_requests",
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
#: (model name, revision) -> the terminal failure that already exhausted its attempts. A failure is remembered for
#: the revision that failed only: a later load of another revision of the same model is tried.
_FAILED: Dict[Tuple[str, Optional[str]], "ModelUnavailable"] = {}
#: every load attempt this process made, in order, for the ledger.
_ATTEMPTS: List[Dict[str, Any]] = []


class ModelUnavailable(RuntimeError):
    """A model could not be loaded. Explicit by construction — it names the
    model, whether the local cache held it, and the last transport failure."""

    def __init__(self, model_name: str, *, kind: str, cached: bool,
                 attempts: int, last_error: Optional[BaseException], revision: Optional[str] = None) -> None:
        self.model_name = model_name
        self.revision = revision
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
            f"Pre-cache with `{download_hint(model_name, revision)}`, or set HF_TOKEN if the hub is rate-limiting."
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


#: Set inside a cached load (thread-local): a loader passes it as ``local_files_only`` so the load reads the local
#: cache only, its backbone config and tokenizer included (:func:`offline_now`).
_OFFLINE_STATE = threading.local()


def offline_now() -> bool:
    """True while :func:`load_offline_first` runs a CACHED load. Loaders pass it on as ``local_files_only``.

    Why: the hub library reads ``HF_HUB_OFFLINE`` ONCE, when it is imported (huggingface_hub ``constants``;
    transformers copies it at its own import), and it is always imported before a model loads. Setting the
    variable at load time therefore changed nothing, and a cached model still asked the hub for its latest version.
    ``local_files_only=True`` is read at call time by every layer the load goes through, so it is the switch that
    works."""
    return bool(getattr(_OFFLINE_STATE, "on", False))


def _library_offline_flags() -> List[Any]:
    """``(module, attribute)`` for each already-imported library flag that froze ``HF_HUB_OFFLINE`` at import."""
    flags = []
    for mod_name, attr in (("huggingface_hub.constants", "HF_HUB_OFFLINE"),
                           ("transformers.utils.hub", "_is_offline_mode")):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, attr):
            flags.append((mod, attr))
    return flags


def _reset_hub_sessions() -> None:
    """Drop huggingface_hub's cached HTTP sessions, so the next one is built under the current offline flag."""
    mod = sys.modules.get("huggingface_hub.utils._http")
    reset = getattr(mod, "reset_sessions", None) if mod is not None else None
    if callable(reset):
        reset()


@contextlib.contextmanager
def _offline():
    """Force a local-only load for the duration of the block.

    Three layers, because no single one is enough: :func:`offline_now` (the loaders pass it as
    ``local_files_only``, read at call time); the environment flags, for a library not yet imported; and the flags
    the already-imported libraries froze at import, set for the block and restored after, with huggingface_hub's
    cached HTTP sessions rebuilt so a request that slips through is refused instead of sent."""
    previous = {k: os.environ.get(k) for k in _OFFLINE_ENV}
    for k in _OFFLINE_ENV:
        os.environ[k] = "1"
    frozen = [(mod, attr, getattr(mod, attr)) for mod, attr in _library_offline_flags()]
    for mod, attr, _ in frozen:
        setattr(mod, attr, True)
    _reset_hub_sessions()
    was_on = offline_now()
    _OFFLINE_STATE.on = True
    try:
        yield
    finally:
        _OFFLINE_STATE.on = was_on
        for mod, attr, value in frozen:
            setattr(mod, attr, value)
        _reset_hub_sessions()
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def download_hint(model_name: str, revision: Optional[str] = None) -> str:
    """The command that pre-caches ``model_name`` at the revision the engine loads."""
    return f"huggingface-cli download {model_name}" + (f" --revision {revision}" if revision else "")


def snapshot_if_cached(model_name: str, revision: Optional[str] = None) -> Optional[str]:
    """The local snapshot path when the model is cached AT ``revision``, else None.

    Makes no network call: ``local_files_only=True`` is a pure cache lookup.
    A local directory (an ONNX export, a path-pinned model) counts as cached.
    ``revision=None`` asks for the hub's ``main`` ref. Why it matters: a model pinned to a commit is cached under that
    commit and its cache holds no ``main`` ref, so asking without the revision read a cached pinned model as
    uncached, and it then loaded with the network allowed on every run.
    """
    if os.path.isdir(model_name):
        return model_name
    try:
        from huggingface_hub import snapshot_download
    # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
    except Exception:  # noqa: BLE001 — no hub library: treat as uncached, the loader decides
        return None
    try:
        return snapshot_download(model_name, revision=revision, local_files_only=True)
    # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
    except Exception:  # noqa: BLE001 — any miss/partial cache is simply "not cached"
        return None


def _cached(model_name: str, revision: Optional[str]) -> Optional[str]:
    # a call without a revision keeps the one-argument form (callers and tests replace this function)
    return snapshot_if_cached(model_name) if revision is None else snapshot_if_cached(model_name, revision)


def load_offline_first(model_name: str, loader: Callable[[], Any], *, kind: str,
                       revision: Optional[str] = None) -> Any:
    """Load ``model_name`` via ``loader()``, offline when it is already cached at ``revision``.

    ``loader`` is the family's own call (``GLiNER.from_pretrained`` etc.); this
    wrapper decides WHERE it may read from and how often it may try. A loader
    that can read the cache only passes ``local_files_only=offline_now()``.
    """
    with _LOCK:
        remembered = _FAILED.get((model_name, revision))
    if remembered is not None:
        # property 3: one load per process, including a failed one — no second
        # trip to a hub that already refused us
        raise remembered

    cached = _cached(model_name, revision) is not None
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
        except ModelRemoteCodeRefused:
            raise   # a refusal by rule, not a load failure: never retried, never reworded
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
                                       attempts=attempts, last_error=exc, revision=revision)
            with _LOCK:
                _FAILED[(model_name, revision)] = failure
            raise failure from exc
        with _LOCK:
            _ATTEMPTS.append({"model": model_name, "kind": kind, "attempt": attempt,
                              "attempts_allowed": attempts, "cached": cached, "ok": True,
                              "network": not cached,
                              "elapsed_s": round(time.perf_counter() - started, 3)})
        return model
    raise AssertionError("unreachable")   # pragma: no cover




def preflight_models(models: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Resolve every model a run needs from cache BEFORE the first document.

    Returns one row per model with ``cached``; an entry's ``revision`` (when given) is the revision that must be
    cached. The caller decides what to do; the harness fails at second zero rather than producing degraded cells.
    """
    rows: List[Dict[str, Any]] = []
    for entry in models:
        name = entry["name"]
        revision = entry.get("revision")
        path = _cached(name, revision)
        rows.append({"name": name, "kind": entry.get("kind", "model"), "revision": revision,
                     "cached": path is not None, "path": path})
    return rows


# ── What a run will load, as the bundle resolves it ──────────────────────────────────────────────────────────────

#: GLiNER's engine default (``tools/gliner_tool.py``), loaded when a detect step lists the ``gliner`` component.
GLINER_DEFAULT_MODEL = "urchade/gliner_medium-v2.1"
#: The hub commit GLiNER's default model is loaded at. A default in code: no bundle field names GLiNER's model or
#: revision. Another model id passed to the tool is loaded at the revision the caller gives (none = the hub's latest).
GLINER_DEFAULT_REVISION = "40ec419335d09393f298636f471328b722c6da9e"
#: The relation-model backends that load through GLiNER and so may read a backbone repository.
_GLINER_FAMILY = ("gliner", "relex")


def _read_json(path: Any) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def backbone_repos(model_name: str, revision: Optional[str] = None) -> List[str]:
    """The other repositories a cached GLiNER-family checkpoint reads when it loads, from its ``gliner_config.json``.

    gliner builds the encoder from the checkpoint's embedded ``encoder_config``; when there is none it fetches the
    config of ``model_name`` (a backbone such as a DeBERTa repository) by name. Its tokenizer comes from the
    checkpoint when the checkpoint ships one (``tokenizer_config.json``), else from ``model_name``. A labels encoder
    or decoder named by repository (``labels_encoder``, ``labels_decoder``) is read the same way. Empty when the
    checkpoint is not cached (the checkpoint itself is then what the gate reports)."""
    snap = _cached(model_name, revision)
    if snap is None:
        return []
    cfg = _read_json(os.path.join(snap, "gliner_config.json")) or {}
    repos: List[str] = []
    backbone = cfg.get("model_name")
    has_tokenizer = os.path.isfile(os.path.join(snap, "tokenizer_config.json"))
    if isinstance(backbone, str) and backbone and (cfg.get("encoder_config") is None or not has_tokenizer):
        repos.append(backbone)
    for key in ("labels_encoder", "labels_decoder"):
        repo = cfg.get(key)
        if isinstance(repo, str) and repo and repo not in repos:
            repos.append(repo)
    return repos


def models_for_run(flow: Any, bundle: Any = None) -> List[Dict[str, Any]]:
    """Every model a run of ``flow`` on ``bundle`` will load, with the revision each must be cached at.

    - GLiNER's default, when a ``detect_entities`` / ``evidence_model_ner`` step lists the ``gliner`` component;
    - the relation model AS THE BUNDLE RESOLVES IT (``bundle.relation_model``: backend, model id or local path,
      revision; the engine default when the bundle declares none), when the flow has a relation-model step;
    - each GLiNER-family checkpoint's backbone repositories (:func:`backbone_repos`).

    Why: the runner's gate listed only the engine defaults, so a bundle that named another relation model, and
    the backbone GLiNER fetches its config and tokenizer from, were downloaded without ``--allow-model-download``.
    """
    steps = {s.capability.name for s in flow.steps}
    components: set = set()
    for step in flow.steps:
        if step.capability.name in ("detect_entities", "evidence_model_ner"):
            components |= {str(c) for c in (step.knobs.get("components") or ())}
    needed: List[Dict[str, Any]] = []
    if "gliner" in components:
        needed.append({"name": GLINER_DEFAULT_MODEL, "kind": "gliner", "revision": GLINER_DEFAULT_REVISION})
    if steps & {"extract_relationships_hmodule", "enrich_relation_model"}:
        from kgspin_core.tools.relation_model import resolve
        cfg = bundle.relation_model if bundle is not None and hasattr(bundle, "relation_model") else resolve(None)
        needed.append({"name": cfg["model"], "kind": cfg["backend"], "revision": cfg.get("revision")})
    for entry in list(needed):
        if entry["kind"] in _GLINER_FAMILY:
            for repo in backbone_repos(entry["name"], entry["revision"]):
                if not any(n["name"] == repo for n in needed):
                    needed.append({"name": repo, "kind": f"{entry['kind']}-backbone", "revision": None,
                                   "for": entry["name"]})
    return needed


# ── A model may not bring code of its own ────────────────────────────────────────────────────────────────────────

#: The opt-in: set to 1 to load a model whose config asks for code from its repository.
ALLOW_REMOTE_CODE_ENV = "KGSPIN_ALLOW_MODEL_REMOTE_CODE"


class ModelRemoteCodeRefused(RuntimeError):
    """A model's config asks for code from its repository (``auto_map``) and no opt-in was given.

    gliner (0.2.30) builds any backbone it has no built-in class for with ``trust_remote_code=True``, so such a
    config would run that code. Refused before gliner is called."""

    def __init__(self, model_name: str, requests: Sequence[str]) -> None:
        self.model_name = model_name
        self.requests = list(requests)
        super().__init__(
            f"model {model_name!r} asks for code from a model repository ({'; '.join(self.requests)}). "
            f"Loading it would run that code. Refused: set {ALLOW_REMOTE_CODE_ENV}=1 to allow it, only for a model "
            f"whose code you have read.")


def _auto_maps(obj: Any, where: str) -> List[str]:
    """Each place in a config that names code to load (``auto_map``), as ``where:path``."""
    found: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "auto_map" and v:
                found.append(f"{where}: auto_map {json.dumps(v, sort_keys=True)[:160]}")
            else:
                found.extend(_auto_maps(v, f"{where}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_auto_maps(v, f"{where}[{i}]"))
    return found


def remote_code_requests(model_name: str, revision: Optional[str] = None) -> List[str]:
    """Where a cached GLiNER-family checkpoint, or a backbone it reads, asks for repository code. Empty = none.

    Reads the checkpoint's ``gliner_config.json`` and, for each backbone it fetches by name
    (:func:`backbone_repos`), that repository's cached ``config.json``. Reads the cache only."""
    snap = _cached(model_name, revision)
    if snap is None:
        return []
    found = _auto_maps(_read_json(os.path.join(snap, "gliner_config.json")) or {}, f"{model_name}/gliner_config.json")
    for repo in backbone_repos(model_name, revision):
        rsnap = _cached(repo, None)
        if rsnap is not None:
            found.extend(_auto_maps(_read_json(os.path.join(rsnap, "config.json")) or {}, f"{repo}/config.json"))
    return found


def assert_no_remote_code(model_name: str, revision: Optional[str] = None, *, allow: Optional[bool] = None) -> None:
    """Raise :class:`ModelRemoteCodeRefused` when the model's configs ask for repository code, unless allowed.

    ``allow=None`` reads the opt-in from :data:`ALLOW_REMOTE_CODE_ENV`. Called by the GLiNER-family loaders before
    gliner builds the model (``gliner_tool``, ``relex_tool``)."""
    if allow is None:
        allow = os.environ.get(ALLOW_REMOTE_CODE_ENV, "") == "1"
    if allow:
        return
    found = remote_code_requests(model_name, revision)
    if found:
        raise ModelRemoteCodeRefused(model_name, found)


def check_before_build(model_name: str, revision: Optional[str] = None) -> None:
    """The GLiNER-family loaders' step before ``GLiNER.from_pretrained``: refuse repository code.

    A cached load (:func:`offline_now`) reads the configs from the cache. A load that is allowed the network (the
    model was not cached and the caller opted into downloading) first fetches the checkpoint and each backbone's
    ``config.json``, so the check reads what gliner would build from, BEFORE gliner builds it."""
    if not offline_now() and not os.path.isdir(model_name) and _cached(model_name, revision) is None:
        from huggingface_hub import hf_hub_download, snapshot_download
        snapshot_download(model_name, revision=revision)
        for repo in backbone_repos(model_name, revision):
            if _cached(repo, None) is None:
                hf_hub_download(repo, "config.json")
    assert_no_remote_code(model_name, revision)
