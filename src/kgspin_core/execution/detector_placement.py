"""ONE vocabulary for "a declared detector did not run", shared by every site.

## The defect this closes

Losing a detector and reading an empty document produce the same visible
result: zero candidates from that producer. A tuning sweep once
ran with GLiNER intermittently unplaced
(``inference_backend.gliner: None``) and every affected run reported success,
because spaCy still births candidates and the count is unremarkable. Five
cell/fixture pairs of rubric readings were taken that way.

``d2c06bb`` closed it on the **flow spine**. A later verification
found the production path still blind: the six tiers run
``kg_orchestrator`` -> ``execution/fan_out`` / ``execution/slug_fan_out``,
which report NOTHING if GLiNER never placed, and ``preflight_models`` — the
model-preflight gate — has no caller in ``src/`` at all. The spine also had GAP-3:
``detect_entities``'s guard is ``if "gliner" in components and labels:`` with
no ``else``, so a declared detector with an empty label vocabulary is skipped
in SILENCE, while ``evidence_model_ner`` refuses the same condition by name.

Two sites reporting the same condition in two vocabularies — or one of them
not at all — is how a reader ends up trusting whichever site happened to say
the most. So the vocabulary, the placement read, and the event SHAPE live
here, once, and every site calls in.

## The vocabulary

``not_placed``  the detector was declared, a load was attempted, and no model
                is on a backend (``effective_backend is None``).
``no_labels``   the detector was declared and the bundle yields an EMPTY label
                vocabulary, so it is never invoked. Distinct from ``not_placed``
                on purpose: nobody asked the model to load, and reporting a load
                failure for it is the false-positive class MINE-1 fixed.
``refused``     the detector was invoked and raised. Reported at the invocation
                site, which is the only place that knows what it was given.

Each is a record carrying ``component``, ``declared``, ``placement``,
``effective_backend`` and a one-line ``reason``. The two ledgers differ — the
spine emits ``FlowState`` mechanism events, production records on the
``DetectionErrorLedger`` — but the PAYLOAD is this module's, so the same
condition reads the same at both.

## Domain-agnostic

Nothing here names a domain, a corpus or a consumer. ``component`` values are
engine detector ids; the label vocabulary is read from the bundle by the
caller and only its EMPTINESS reaches this module.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

__all__ = [
    "NOT_PLACED",
    "NO_LABELS",
    "REFUSED",
    "PLACEMENT_OUTCOMES",
    "DETECTOR_SINGLETONS",
    "DETECTOR_LOADERS",
    "detector_backend",
    "place_detector",
    "not_placed_event",
    "no_labels_event",
    "placement_events_for",
    "is_placement_record",
    "model_detectors_in_mode",
    "assert_declared_detectors_placed",
]


#: A declared detector that a load was attempted for, and which is on no backend.
NOT_PLACED = "not_placed"
#: A declared detector with an empty label vocabulary — never invoked (GAP-3).
NO_LABELS = "no_labels"
#: A detector that was invoked and raised.
REFUSED = "refused"

#: The closed set. A site that needs a fourth adds it HERE, or the vocabulary
#: has forked again and the reader is back to grepping.
PLACEMENT_OUTCOMES: Tuple[str, ...] = (NOT_PLACED, NO_LABELS, REFUSED)


#: How to reach the tool of the model a step names for each declarable detector
#: (``name, revision`` -> the tool, or None), to ask whether THAT model was
#: actually PLACED on a backend; another model's tool says nothing about it. ``effective_backend`` is None until a
#: load succeeds, so it is the honest "did this model run" flag.
#:
#: Moved here from ``flow/spine_bindings`` (d2c06bb) so production reads the
#: same map. A second copy in the orchestrator is how the two sites drift.
DETECTOR_SINGLETONS: Dict[str, Tuple[str, str]] = {
    "gliner": ("kgspin_core.tools.gliner_tool", "resident_tool"),
}


#: How to ATTEMPT a load for each declarable detector. Reached only by the
#: BIND-time production check: ``effective_backend`` is ``None`` until a load
#: succeeds, so asking about placement before anything tried to load would
#: report ``not_placed`` for every healthy run — a check whose false-positive
#: rate is 100% teaches readers to filter it out, which is worse than the
#: blindness it was written to cure.
#:
#: The per-cell SPINE check deliberately does NOT use this: it runs after the
#: detectors it is asking about have already been invoked, and forcing a load
#: there would place a model the step failed to place and report success.
DETECTOR_LOADERS: Dict[str, Tuple[str, str]] = {
    "gliner": ("kgspin_core.tools.gliner_tool", "get_gliner_tool"),
}


def _named(component: str) -> Any:
    """The model the running step names for ``component``, or None."""
    from kgspin_core.provenance.models_ran import ModelNotNamed, named_model
    try:
        return named_model(component)
    except ModelNotNamed:
        return None


def place_detector(component: str) -> None:
    """Attempt to place ``component`` on a backend. NEVER raises.

    Idempotent: each tool's ``_load_model`` returns the resident model when it
    already has one, so calling this at bind costs one load that the first
    document would have paid for anyway — it only moves WHEN the operator finds
    out, which is the entire point of a preflight.

    A failure is not reported here. It is reported by reading
    :func:`detector_backend` afterwards, so a load that fails and a tool that
    was never constructed reach the reader as the same finding — "this detector
    is on no backend" — rather than as two conditions they must learn to unify.
    """
    target = DETECTOR_LOADERS.get(component)
    if target is None:
        return
    module_name, factory = target
    model = _named(component)
    if model is None:
        return
    try:
        import importlib
        make = getattr(importlib.import_module(module_name), factory, None)
        if make is None:
            return
        tool = make(model.name, model.revision)
        loader = getattr(tool, "_load_model", None)
        if loader is not None:
            loader()
    except Exception as _swallowed:  # noqa: BLE001 — the preflight never breaks a run
        from kgspin_core.surface.refusal import record_swallow
        record_swallow('execution.detector_placement.place_detector', _swallowed)
        return


def detector_backend(component: str) -> Tuple[Optional[str], str]:
    """``(effective_backend, why)`` for ``component``. NEVER raises.

    ``effective_backend`` is ``None`` when no model was placed; ``why`` names
    which of the two ways that happened, in the wording the existing pins read.

    A diagnostic that can take down extraction is worse than the blindness it
    cures, so an undeclared component and an import that explodes both read as
    "nothing to say" — ``(None, "")`` — and the caller emits nothing.
    """
    target = DETECTOR_SINGLETONS.get(component)
    if target is None:
        return None, ""
    module_name, attr = target
    model = _named(component)
    if model is None:
        return None, "the running step names no model for it"
    try:
        import importlib
        tool = getattr(importlib.import_module(module_name), attr)(model.name, model.revision)
    except Exception as _swallowed:  # noqa: BLE001 — never let the check itself break a run
        from kgspin_core.surface.refusal import record_swallow
        record_swallow('execution.detector_placement.detector_backend', _swallowed)
        return None, ""
    if tool is None:
        return None, f"no tool was constructed for {model}"
    placed = getattr(tool, "effective_backend", None)
    if placed:
        return str(placed), ""
    return None, f"the tool for {model} was constructed but the model was never placed on a backend"


def _record(component: str, placement: str, reason: str,
            effective_backend: Optional[str]) -> Dict[str, Any]:
    """THE shape. Every site's record is this dict and nothing else.

    ``declared`` is always True here: a detector nobody declared is not a
    subject of this vocabulary, and a record that could be about an undeclared
    component would make the count unreadable.
    """
    return {
        "component": component,
        "declared": True,
        "placement": placement,
        "effective_backend": effective_backend,
        "reason": reason,
    }


def not_placed_event(component: str, why: str) -> Dict[str, Any]:
    """A declared detector, load attempted, on no backend.

    The reason carries the per-PROCESS / per-CELL distinction because that is
    the whole argument for this check existing: ``4ed7cfe``'s preflight
    verifies models once per process, and a sweep is many cells in one
    process, so a model placed for cell 1 and lost by cell 40 passes the
    preflight and fails silently thereafter.
    """
    return _record(
        component, NOT_PLACED,
        f"{component} is DECLARED by this run's components but was never placed on a "
        f"backend ({why}). Whatever this step emitted is what survived WITHOUT "
        f"{component} — a detector that did not run is not evidence of absence, and "
        f"this run is not comparable with one where it ran. Checked per document: "
        f"the model preflight runs once per PROCESS, and one process can run many "
        f"documents.",
        None,
    )


def no_labels_event(component: str) -> Dict[str, Any]:
    """A declared detector with an empty label vocabulary — GAP-3.

    NOT a load failure, and deliberately not reported as one: the model was
    never asked to load, so ``not_placed`` here would mislabel an
    already-reported condition as a load failure — the precise error class the
    placement check exists to prevent (MINE-1).

    ``effective_backend`` is ``None`` and stays unread: whether the model
    happens to be resident is irrelevant when nothing will be asked of it.
    """
    return _record(
        component, NO_LABELS,
        f"{component} needs labels from the bundle's entity_types; none declared, so "
        f"it was never invoked. What this step emitted is what survived WITHOUT "
        f"{component} — a detector that did not run is not evidence of absence.",
        None,
    )


def placement_events_for(
    components: Iterable[str],
    *,
    has_labels: bool = True,
    place: bool = False,
) -> List[Dict[str, Any]]:
    """The records for a set of DECLARED detectors, in one order at every site.

    ``has_labels=False`` short-circuits to ``no_labels``: a detector with no
    vocabulary is never invoked, so its placement is not the finding.

    ``place=True`` attempts the load first — the BIND-time posture, where
    nothing has loaded yet. The per-cell spine check leaves it False: there the
    detectors have already run, and placing one on the check's behalf would
    hide the very failure it is asking about.

    Sorted, so two sites reporting the same condition also report it in the
    same order — an unstable order is a diff a reader has to explain away.
    """
    out: List[Dict[str, Any]] = []
    for component in sorted(set(components)):
        if component not in DETECTOR_SINGLETONS:
            # Not a model detector this engine can ask about (``greedy`` is
            # deterministic; ``spacy`` exposes no placement flag). Silence is
            # correct — a record we cannot substantiate is noise.
            continue
        if not has_labels:
            out.append(no_labels_event(component))
            continue
        if place:
            place_detector(component)
        backend, why = detector_backend(component)
        if backend or not why:
            continue
        out.append(not_placed_event(component, why))
    return out


def is_placement_record(entry: Any) -> bool:
    """Does this ledger entry belong to the placement vocabulary?

    The predicate the run summary's ``degradations`` count is built on, so
    "how many declared detectors did not run" has ONE definition rather than
    one per reader.
    """
    if not isinstance(entry, dict):
        return False
    return entry.get("placement") in (NOT_PLACED, NO_LABELS)


def model_detectors_in_mode(mode: Any) -> "frozenset[str]":
    """The MODEL detectors named by a ``+``-joined entity-discovery mode.

    ``greedy`` is deterministic and has no model to place; ``spacy`` exposes no
    placement flag this engine can read (it is not in
    :data:`DETECTOR_SINGLETONS`), so it drops out here rather than producing a
    record nothing can substantiate. The day spaCy carries an
    ``effective_backend``, adding it to the singleton map is the whole change.

    Parsing lives HERE rather than in each fan-out tier so the three tiers
    cannot disagree about what their own mode string declares.
    """
    tokens = {t.strip() for t in str(mode or "").split("+") if t.strip()}
    return frozenset(tokens & set(DETECTOR_SINGLETONS))


def assert_declared_detectors_placed(
    components: Iterable[str],
    *,
    has_labels: bool = True,
    bundle: Any = None,  # noqa: ARG001 — kept so existing callers keep working; the ledger entry does not take it
) -> List[Dict[str, Any]]:
    """The PRODUCTION half of the check: record placement on the detection-error ledger.

    Called at bundle+model BIND, before the first document — the preflight
    shape the model preflight established — so an operator sees a lost detector before any
    extraction rather than inferring it from a thin graph afterwards. Mid-flight
    load failures stay ledgered at their invocation sites, which is the only
    place that knows what the model was given.

    RECORDING, not raising, per the ratified policy: making it fatal would stop
    a sweep mid-flight and is a behaviour change beyond what was authorised.
    The run summary's ``degradations`` count is what makes it visible without
    grepping (``DetectionErrorLedger.exception_counts``).

    Returns the LEDGER ENTRIES it wrote — not the bare records — so a caller
    that must also carry the finding onto the run's result stamps the identical
    entry rather than assembling a second one beside it.
    """
    from .detection_errors import DetectionErrorKind, record_degradation

    entries: List[Dict[str, Any]] = []
    for record in placement_events_for(components, has_labels=has_labels, place=True):
        # The prose lives in ``reason`` and NOWHERE else. Passing it as
        # ``detail`` too — and letting it become the synthetic exception's
        # ``message`` on top — wrote the same paragraph into one entry three
        # times, which triples a payload readers already find long and makes a
        # later edit to one copy silently disagree with the other two.
        entries.append(record_degradation(
            kind=DetectionErrorKind.MODEL_LOAD,
            stage=f"detector_{record['placement']}",
            exc=RuntimeError(f"{record['component']} {record['placement']}"),
            context=record,
        ))
    return entries
