"""Loud failure.

Every hard limit that cuts an input (a CAP) and every broad ``except`` that carries on (a SWALLOW)
says so in the run's ledger. The L3 class — 318, 411, 426, 445, 438, 482, 500, 729, 637, 705 — was
one mechanism every time: a limit or an error path with no refusal record.

Two record kinds, written into the bound run ledger's TRACE (``SignalLedger.note``), never into its
mechanism-event stream, so recording moves neither a graph fact nor a mechanism event's ``seq``:

* ``{"_record": "cap", "outcome": "refused", "reason_code": "cap", "site", "limit", "observed",
  "dropped", "count_unit", …}`` — written only when the limit actually cut something;
* ``{"_record": "swallow", "outcome": "refused", "reason_code": "swallow", "site", "error", …}``.

Each record also bumps the run's DEGRADED count (:func:`degraded_count`; records linked to one mechanism event by
``event_seq`` count once) and logs at WARNING with a
``[DEGRADED]`` prefix. Outside a run (no ledger bound — a CLI, a test helper) the record is the
WARNING line alone.

SUPPRESSION RECORDS (R10 completion). A trace
record is not a mechanism event, so the census counted caps and swallows nowhere. Each cut and each
swallow now ALSO adds an item to the run's suppression record for the step it happened in
(``input_cap`` / ``hook_swallow``; :meth:`SignalLedger.suppress`), and the trace record stays.
:func:`record_suppression` is the same sink for the other mechanisms that cannot reach the flow
state -- a model wrapper's hard-coded threshold, a label it never asks for. The executor names the
running step with :func:`stepping`; outside a step the record's step is ``run``.

The executor binds the run's ledger with :func:`bind`; a call site never needs the ledger in hand.
Recording is OUTSIDE the ``surface: v1 | v2`` knob: v1 runs record too (loud failure
is the point).
"""
from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Hashable, Iterator, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

CAP = "cap"
SWALLOW = "swallow"
RECORD_KINDS = (CAP, SWALLOW)
#: The roster names a cap's and a swallow's suppression record carries (census #82, #83).
CAP_MECHANISM = "input_cap"
SWALLOW_MECHANISM = "hook_swallow"
#: The step name of a record written while no step runs (a bound run, between steps).
RUN_STEP = "run"

_SINK: ContextVar[Optional[Any]] = ContextVar("kgspin_surface_refusal_sink", default=None)
#: per bound run: ``(site, once)`` -> the trace record a repeated cut folds into (:func:`record_cap`'s ``once``)
_ONCE: ContextVar[Optional[Dict[Tuple[str, Hashable], dict]]] = ContextVar("kgspin_surface_refusal_once",
                                                                            default=None)
#: per bound run: ``(site, once)`` -> the suppression item a repeated cut folds into
_ONCE_ITEM: ContextVar[Optional[Dict[Tuple[str, Hashable], dict]]] = ContextVar(
    "kgspin_surface_refusal_once_item", default=None)
#: the step the executor is running, for the suppression record's ``step``
_STEP: ContextVar[str] = ContextVar("kgspin_surface_refusal_step", default=RUN_STEP)


@contextmanager
def bind(ledger: Any) -> Iterator[None]:
    """Record caps and swallows raised inside the block into ``ledger`` (a ``SignalLedger``)."""
    token, once, once_item = _SINK.set(ledger), _ONCE.set({}), _ONCE_ITEM.set({})
    try:
        yield
    finally:
        _ONCE_ITEM.reset(once_item)
        _ONCE.reset(once)
        _SINK.reset(token)


@contextmanager
def stepping(step: str) -> Iterator[None]:
    """Name the running step for the suppression records written inside the block."""
    token = _STEP.set(str(step))
    try:
        yield
    finally:
        _STEP.reset(token)


def current_step() -> str:
    return _STEP.get()


def record_suppression(mechanism: str, reason: str, items: Any = (), *,
                       step: Optional[str] = None, dedupe: bool = False, **inputs: Any) -> bool:
    """Add ``items`` to the bound run's suppression record for ``mechanism``.

    For sites that hold no flow state (model wrappers). Unbound (no run: a CLI, a unit test of
    the wrapper alone) it records nothing and returns False. Never raises on the run's behalf
    except for a malformed record (an undeclared mechanism or a chain-visible key), which is a
    defect at the call site, not a run condition."""
    ledger = _SINK.get()
    if ledger is None or not hasattr(ledger, "suppress"):
        return False
    ledger.suppress(step or _STEP.get(), mechanism, reason, items, dedupe=dedupe, **inputs)
    return True


def _write(record: dict, message: str) -> Optional[dict]:
    """Log ``record`` and note it into the bound ledger; returns the trace entry as stored (``None`` unbound)."""
    logger.warning("[DEGRADED] %s", message)
    ledger = _SINK.get()
    if ledger is None:
        return None
    ledger.note(record)
    return ledger.trace[-1]


def record_cap(site: str, *, limit: int, observed: int, dropped: Optional[int] = None,
               unit: str = "items", once: Optional[Hashable] = None, repeat_unit: str = "calls",
               **detail: Any) -> bool:
    """A limit of ``limit`` met ``observed``. Records (and returns True) only when it cut:
    ``observed > limit``. ``dropped`` defaults to ``observed - limit``.

    ``once`` names the cut (e.g. the sentence a producer cuts): the first cut under one ``(site, once)`` in a bound
    run writes the record with ``repeats: 1``; every later one adds 1 to that record's ``repeats`` and writes and
    logs nothing (a producer that cuts one sentence once per pair it forms wrote 5,064 records for
    8 cuts). ``repeat_unit`` says what a repeat is."""
    try:
        limit_i, observed_i = int(limit), int(observed)
    except (TypeError, ValueError):
        return False
    if observed_i <= limit_i:
        return False
    seen = _ONCE.get() if once is not None else None
    if seen is not None and (site, once) in seen:
        seen[(site, once)]["repeats"] += 1
        folded = (_ONCE_ITEM.get() or {}).get((site, once))
        if folded is not None:          # the suppression item folds the same way: one cut, one item
            folded["repeats"] += 1
        return True
    cut = int(dropped) if dropped is not None else observed_i - limit_i
    extra = {"repeats": 1, "repeat_unit": repeat_unit} if once is not None else {}
    stored = _write({"_record": CAP, "outcome": "refused", "reason_code": CAP, "site": site,
                     "limit": limit_i, "observed": observed_i, "dropped": cut, "count_unit": unit, **extra,
                     **detail},
                    f"cap {site}: {observed_i} {unit} met a limit of {limit_i}; {cut} dropped")
    item: Dict[str, Any] = {"stage": _STEP.get(), "rule": site, "reason_code": CAP, "limit": limit_i,
                            "observed": observed_i, "dropped": cut, "count_unit": unit, **extra,
                            **_json_safe(detail)}
    ledger = _SINK.get()
    rec = (ledger.suppress(_STEP.get(), CAP_MECHANISM,
                           "a hard limit cut its input (cap); the trace record stays and "
                           "this is its per-item record", [item])
           if ledger is not None and hasattr(ledger, "suppress") else None)
    if seen is not None and stored is not None:
        seen[(site, once)] = stored
        folds = _ONCE_ITEM.get()
        if folds is not None and rec is not None:
            folds[(site, once)] = rec.items[-1]     # the ledger's copy of the item
    return True


def _json_safe(detail: Mapping[str, Any]) -> Dict[str, Any]:
    """A cap's or swallow's ``detail`` as a suppression item can carry it (JSON scalars and
    lists of them kept, anything else by ``repr``)."""
    out: Dict[str, Any] = {}
    for k, v in detail.items():
        if v is None or isinstance(v, (bool, int, str)) or (isinstance(v, float) and math.isfinite(v)):
            out[str(k)] = v
        elif isinstance(v, (list, tuple)) and all(
                x is None or isinstance(x, (bool, int, str)) or (isinstance(x, float) and math.isfinite(x))
                for x in v):
            out[str(k)] = list(v)
        else:
            out[str(k)] = repr(v)[:200]
    return out


def record_swallow(site: str, exc: BaseException, **detail: Any) -> None:
    """A broad ``except`` at ``site`` caught ``exc`` and carries on."""
    error = f"{type(exc).__name__}: {str(exc)[:200]}"
    _write({"_record": SWALLOW, "outcome": "refused", "reason_code": SWALLOW, "site": site,
            "error": error, **detail},
           f"swallow {site}: {error}")
    record_suppression(SWALLOW_MECHANISM,
                       "a broad except caught an error and the run carried on without the work the "
                       "failing code would have done (swallow); the trace record stays "
                       "and this is its per-item record",
                       [{"stage": _STEP.get(), "rule": site, "reason_code": SWALLOW, "error": error,
                         **_json_safe(detail)}])


def degraded_count(ledger: Any) -> int:
    """How many cuts and swallows the run met: one per cap or swallow record, except that the records linked to one
    mechanism event (``event_seq`` — a declared policy cut the mechanism stream already reports, e.g. the flow's
    ``top_k`` as ``policy_cap``) count ONCE together."""
    n, linked = 0, set()
    for r in getattr(ledger, "trace", ()) or ():
        if not (isinstance(r, dict) and r.get("_record") in RECORD_KINDS):
            continue
        seq = r.get("event_seq")
        if seq is None:
            n += 1
        elif seq not in linked:
            linked.add(seq)
            n += 1
    return n
