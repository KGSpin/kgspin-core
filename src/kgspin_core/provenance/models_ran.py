"""The models a run used, written when each is first used, and how they differ from the bundle's tuning record.

:func:`bind` opens the record for one run and :func:`stepping` names the running step, whose models a call site uses
(:func:`named_model`). A call site says :func:`note` once the model has answered, so a model that was named and never
used is not on the list. Each entry carries the revision that was loaded, read from the local model cache, beside the
one the flow wrote. An LLM's entry keeps what was asked for apart from what the reply says answered.

:func:`differences` compares the list with ``tuned_with``, the record a tuning tool writes into a bundle. It reports
and decides nothing: no result of it stops a run or changes its exit status.
"""
from __future__ import annotations

import contextlib
import importlib.metadata
import os
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from kgspin_core.capabilities.model_ref import ModelRef, step_models

__all__ = ["DIFFERENT", "ModelNotNamed", "ModelsRan", "NOT_IN_STAMP", "NO_STAMP", "SAME", "asks_no_model", "bind", "carried",
           "difference_line", "differences", "named_model", "note", "note_llm", "note_unmapped_label", "recording", "stepping"]

PARSER, DETECTOR, RELATION_MODEL, ENTAILMENT, EMBEDDER, LLM = (
    "parser", "detector", "relation_model", "entailment", "embedder", "llm")

SAME, DIFFERENT, NOT_IN_STAMP, NO_STAMP = "same", "different", "not_in_stamp", "no_stamp"


class ModelNotNamed(RuntimeError):
    """A running step asked for a kind of model that the flow does not name on it."""


class ModelsRan:
    """One run's record, in the order the models were first used."""

    def __init__(self, earlier: Sequence[Mapping[str, Any]] = ()) -> None:
        self.records: List[Dict[str, Any]] = [dict(r) for r in earlier]
        self._at: Dict[tuple, Dict[str, Any]] = {}

    def entry(self, key: tuple, make: Any) -> Dict[str, Any]:
        if key not in self._at:
            self._at[key] = make()
            self.records.append(self._at[key])
        return self._at[key]


_RUN: ContextVar[Optional[ModelsRan]] = ContextVar("kgspin_models_ran", default=None)
_STEP: ContextVar[Any] = ContextVar("kgspin_models_step", default=None)


@contextlib.contextmanager
def bind(run: Optional[ModelsRan] = None) -> Iterator[ModelsRan]:
    run = ModelsRan() if run is None else run
    token = _RUN.set(run)
    try:
        yield run
    finally:
        _RUN.reset(token)


@contextlib.contextmanager
def stepping(step: Any) -> Iterator[None]:
    """Make ``step`` (a compiled step) the one whose named models are used."""
    token = _STEP.set(step)
    try:
        yield
    finally:
        _STEP.reset(token)


def recording() -> bool:
    """True inside a run that keeps the record."""
    return _RUN.get() is not None


def named_model(family: str) -> ModelRef:
    """The one model of ``family`` the running step names (``models.<family>``), or :class:`ModelNotNamed`."""
    step = _STEP.get()
    named = step_models(step).get(family) or ()
    if len(named) != 1:
        where = getattr(step, "label", None) or "no running step"
        raise ModelNotNamed(f"{where}: no {family} model is named (`models: {{{family}: [name@revision]}}` on the "
                            f"step); the engine has none of its own")
    return named[0]


def asks_no_model() -> bool:
    """True where the running step writes an empty ``models`` map: it asks no detector."""
    models = (getattr(_STEP.get(), "knobs", None) or {}).get("models")
    return models is not None and not models


def _version(package: str) -> str:
    try:
        return f"{package} {importlib.metadata.version(package)}"
    except importlib.metadata.PackageNotFoundError:
        return f"{package} (not installed)"


def loaded_revision(name: str, revision: Optional[str]) -> Optional[str]:
    """The hub commit ``name`` is cached at for ``revision``; None for a local folder or where the cache has none."""
    from kgspin_core.tools.model_loading import snapshot_if_cached
    if os.path.isdir(name):
        return None
    path = snapshot_if_cached(name, revision)
    return os.path.basename(os.path.normpath(path)) if path else None


def _hub_facts(model: ModelRef) -> Dict[str, Any]:
    from kgspin_core.tools.model_loading import backbone_repos
    reads = [f"{repo}@{loaded_revision(repo, None)}" for repo in backbone_repos(model.name, model.revision)]
    return {"revision": loaded_revision(model.name, model.revision), **({"reads": reads} if reads else {})}


def note(role: str, model: ModelRef, *, library: str, device: Optional[str] = None,
         from_saved_record: bool = False, facts: Optional[Mapping[str, Any]] = None) -> None:
    """Record that ``model`` answered in the running step. ``facts``: what the caller read off the model itself, its
    ``revision`` among them; absent, the model comes from the hub cache and is looked up there. ``from_saved_record``:
    a recorded answer was served and the model did not run. Outside a run this does nothing."""
    run = _RUN.get()
    if run is None:
        return
    step = getattr(_STEP.get(), "name", None)
    # the parse is shared by every step that reads it, so the parser has one entry, at its first reader
    key = (role, None if role == PARSER else step, model.ref, from_saved_record)
    run.entry(key, lambda: {
        "role": role, "step": step, "model": model.name, "named_revision": model.revision,
        **(dict(facts) if facts is not None else _hub_facts(model)),
        "library": _version(library), "device": device, "from_saved_record": bool(from_saved_record)})


def note_unmapped_label(model: ModelRef, label: str) -> None:
    """Count a hit dropped because the bundle's label map does not name the label the model gave it."""
    run = _RUN.get()
    if run is None:
        return
    step = getattr(_STEP.get(), "name", None)
    for row in run.records:
        if row["role"] == DETECTOR and row["step"] == step and (row["model"], row["named_revision"]) == (
                model.name, model.revision):
            counts = row.setdefault("unmapped_labels", {})
            counts[label] = counts.get(label, 0) + 1
            return


def note_llm(*, provider: str, model: str, upstream: Optional[str], slot: Optional[str] = None,
             answers: Sequence[Mapping[str, Any]] = (), from_saved_record: bool = False) -> None:
    """Record an LLM's calls in the running step. ``answers``: one ``{provider, model}`` per answered call, as the
    reply says; null where it does not say."""
    run = _RUN.get()
    if run is None or not answers:
        return
    step = getattr(_STEP.get(), "name", None)
    row = run.entry((LLM, step, slot, provider, model, upstream, from_saved_record), lambda: {
        "role": LLM, "step": step, **({"slot": slot} if slot else {}), "provider": provider, "model": model,
        "upstream": upstream, "answered_by": [], "from_saved_record": bool(from_saved_record)})
    for answer in answers:
        who = {"provider": answer.get("provider"), "model": answer.get("model")}
        at = next((a for a in row["answered_by"] if {k: a[k] for k in who} == who), None)
        if at is None:
            row["answered_by"].append({**who, "calls": 1})
        else:
            at["calls"] += 1


def carried(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The entries of a saved state, for the run that resumes from it: its answers come from the saved record."""
    return [{**dict(r), "from_saved_record": True} for r in records]


# ---------------------------------------------------------------------------
# the comparison with the bundle's tuning record
# ---------------------------------------------------------------------------

def _named(row: Mapping[str, Any]) -> str:
    rev = row.get("revision") or row.get("named_revision")
    name = f"{row.get('model')}@{rev}" if rev else str(row.get("model"))
    return name + (f" (reads {', '.join(row['reads'])})" if row.get("reads") else "")


def differences(ran: Sequence[Mapping[str, Any]], tuned_with: Any, flow: str) -> List[Dict[str, Any]]:
    """One row per model that ran: ``{role, step, result, ran, tuned_with}``. ``result`` is ``same``, ``different``,
    ``not_in_stamp`` (this role did not run in tuning, on this flow) or ``no_stamp``. A model is the same when its name,
    its revision and the revision of every model it reads (the text encoder of a name detector) are."""
    stamp = tuned_with.get("models") if isinstance(tuned_with, Mapping) else None
    out: List[Dict[str, Any]] = []
    for row in ran:
        here = {"role": row.get("role"), "step": row.get("step"), "ran": _named(row)}
        if not isinstance(stamp, (list, tuple)):
            out.append({**here, "result": NO_STAMP, "tuned_with": []})
            continue
        tuned = [m for m in stamp if isinstance(m, Mapping) and m.get("role") == row.get("role")
                 and (not m.get("flows") or flow in m["flows"])]
        loaded = row.get("revision") or row.get("named_revision")
        same = any(m.get("model") == row.get("model") and m.get("revision") == loaded
                   and sorted(m.get("reads") or ()) == sorted(row.get("reads") or ()) for m in tuned)
        out.append({**here, "result": SAME if same else DIFFERENT if tuned else NOT_IN_STAMP,
                    "tuned_with": [_named(m) for m in tuned]})
    return out


def difference_line(rows: Sequence[Mapping[str, Any]]) -> str:
    """The one line a run prints."""
    if not rows:
        return "models: no model ran"
    if all(r["result"] == NO_STAMP for r in rows):
        return "models: no tuned record in the bundle"
    said = []
    for r in rows:
        if r["result"] == DIFFERENT:
            said.append(f"{r['role']} differs (tuned with {', '.join(r['tuned_with'])}, ran {r['ran']})")
        elif r["result"] == NOT_IN_STAMP:
            said.append(f"{r['role']} did not run in tuning on this flow (ran {r['ran']})")
    return "models: " + ("; ".join(dict.fromkeys(said)) if said else "the same as the bundle's tuning record")
