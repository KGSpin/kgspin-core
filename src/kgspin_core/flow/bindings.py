"""Production step bindings shipped by this sprint.

**What is here, and what is deliberately not.**

Bound: ``observe_type`` and ``re_observe`` -- the two capabilities the v6.3
design specifies precisely enough to implement without inventing semantics, and
the two the convergence work-list names first ("marker arrays +
calibration-at-observation + the observe policy").  Plus the
``provenance_stamping`` decorator, which all eight flows wire.

NOT bound: the other twenty capabilities.  Binding them is engine-convergence
work (read-site re-pointing under the migration map), and a handler written
ahead of that work would be a stub wearing a capability's name.  WS-A A2 spent a
whole test battery on why that is worse than an absent one, and
:class:`~kgspin_core.flow.executor.UnboundCapabilityError` names the gap loudly
at the top of any run instead.

``admit`` is unbound for a second, sharper reason: the design says "consumes
verdicts; graduation rules; entityhood vetoes land here" and gives one knob
(``min_rel_support``), but it does not say whether an ABSTAINING candidate may
graduate, nor what an entityhood veto is.  Both are behaviour boundaries, not
implementation details.  See divergence ledger D-13.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.algebra.observation import observe
from kgspin_core.flow.declared_input import declared_input as _declared_input
from kgspin_core.calibration_log import CalibrationLogTap
from kgspin_core.capabilities import ContractKind
from kgspin_core.flow.compiler import CompiledFlow, CompiledStep
from kgspin_core.flow.executor import Bindings, ExecutionError, RunContext, StepHandler
from kgspin_core.flow.state import FlowState

#: D6 — the R10 mechanism the raw-score
#: substitution is ledgered under.
FAMILY_NORMALIZATION_MECHANISM = "family_normalization"
EVIDENCE_WEIGHT_MECHANISM = "evidence_weight_applied"

__all__ = ["ALGEBRA_BINDINGS", "observe_type", "re_observe_step", "provenance_stamping"]

#: The service key a flow's observation steps read the calibrator from.
CALIBRATOR = "calibrator"

#: The service key the calibration-log tap arrives under.  ABSENT BY DEFAULT --
#: no tap means no log, and the observation does not branch on a flag, it simply
#: has nothing to hand its markers to.
CALIBRATION_LOG = "calibration_log"

#: The service key the document id arrives under.  The log needs one; the
#: algebra does not, so it is a service rather than a parameter threaded through
#: every capability that never reads it.
DOC_ID = "doc_id"


def _objects(state: FlowState) -> List[TypedObject]:
    candidates = state.get("entity_candidate")
    for candidate in candidates:
        if not isinstance(candidate, TypedObject):
            raise ExecutionError(
                f"a step emitted an entity_candidate that is not a TypedObject "
                f"({type(candidate).__name__}).  The typing capabilities read "
                f"marker arrays off the object; a candidate without one cannot "
                f"be observed."
            )
    return list(candidates)


def _oracle_held(obj: TypedObject) -> bool:
    """A candidate whose verdict an oracle resume supplied
    (``typed_by: oracle``; :mod:`kgspin_core.flow.oracle_typing`). Only an
    oracle resume sets the attribute, so every other run reads False here."""
    return obj.attributes.get("typed_by") == "oracle"


def _eligibility(state: FlowState) -> OntologyEligibility:
    ontology = state.one("children_by_parent")
    if not isinstance(ontology, OntologyEligibility):
        raise ExecutionError(
            f"the children_by_parent input must be an OntologyEligibility, got "
            f"{type(ontology).__name__}"
        )
    return ontology


def _type_confidence_floor(ctx: RunContext) -> Mapping[str, float]:
    """AMENDMENT-3 — ``ontology.<T>.confidence_floor``, for the quorum's mass half.

    Read through ``NativeBundle`` and nowhere else, like every other artifact
    value: the accessor already refuses a malformed floor at load, so a value
    that reached the gate has been seen whole.

    A run with NO BUNDLE SERVICE AT ALL returns ``{}`` — no floor for any type,
    which is the mass test admitting anything, which is the pre-AMENDMENT-3
    behaviour on the count alone. That is a service-absence case (the algebra
    suites compose observation steps without an artifact), and it is the only
    one: where a bundle IS present the accessor is read DIRECTLY and an absent
    accessor RAISES, per the no-defaulted-bundle-reads gate. A
    `getattr(bundle, ..., None)` here would swallow `NativeBundle.__getattr__`'s
    AttributeError and turn a missing accessor into "no type has a floor",
    which is a mass test that silently admits everything — the exact shape that
    gate exists to forbid, and a bad one to have under a precision rule.

    The read is a BARE-NAME call on the accessor, so the registry's taint
    tracker keeps `ontology.<T>.confidence_floor` visible as an on-path bundle
    key rather than losing it to an `alias.fn(...)` it cannot resolve.
    """
    # The service KEY comes from the one module that owns it, imported at the
    # call for the reason `_ledger_family_normalization` does: a top-level
    # import of `spine_bindings` here closes a cycle. A private `"bundle"`
    # literal would not close a cycle and would be worse — a second spelling of
    # a service name is how a reader ends up looking at two keys and guessing.
    from kgspin_core.flow.spine_bindings import BUNDLE

    services = getattr(ctx, "services", None) or {}
    bundle = services.get(BUNDLE)
    if bundle is None:
        return {}
    return {t: spec.confidence_floor for t, spec in bundle.ontology.items()
            if spec.confidence_floor is not None}


def _tap(ctx: RunContext) -> Optional[CalibrationLogTap]:
    """The calibration-log tap, or ``None`` -- which is the default.

    Not a flag: an unconfigured run has no tap object, so the emission path does
    not exist rather than being skipped.
    """
    tap = ctx.services.get(CALIBRATION_LOG)
    if tap is None:
        return None
    if not isinstance(tap, CalibrationLogTap):
        raise ExecutionError(
            f"the {CALIBRATION_LOG!r} service must be a CalibrationLogTap, got "
            f"{type(tap).__name__}"
        )
    return tap


def _log_observation(ctx: RunContext, obj: TypedObject, verdict, policy) -> None:
    """Hand one observation's counted markers to the tap, if there is one.

    Reads the object's ``span`` and ``surface`` attributes when it carries them.
    Markers themselves have no span -- a marker is
    ``(source_id, family, type, raw_score, derivation)`` and nothing else -- so
    the emission's location comes from the object the markers are about, which
    is also why two families emitting on one span is expressible.
    """
    tap = _tap(ctx)
    if tap is None:
        return
    tap.record_observation(
        doc_id=str(ctx.services.get(DOC_ID, "")),
        verdict=verdict,
        policy=policy,
        span=obj.attributes.get("span"),
        surface=str(obj.attributes.get("surface", obj.object_id)),
    )


def _calibrator(ctx: RunContext) -> Calibrator:
    calibrator = ctx.service(CALIBRATOR)
    if not isinstance(calibrator, Calibrator):
        raise ExecutionError(
            f"the {CALIBRATOR!r} service must be a Calibrator, got "
            f"{type(calibrator).__name__}"
        )
    # Every weight/floor key the calibrator stamps
    # is the FULLY-QUALIFIED YAML path. The run's own artifact knows each type's
    # spaCy parent; a calibrator built without those paths gets them here.
    from kgspin_core.flow.spine_bindings import BUNDLE

    bundle = (getattr(ctx, "services", None) or {}).get(BUNDLE)
    if bundle is not None:
        calibrator.bind_type_paths(
            {t: spec.key_path for t, spec in bundle.ontology.items()})
    return calibrator


#: The six observation coordinates a flow declares under
#: `observe_type.policy`, paired with the validated field that carries each.
#: `dominance` is TWO coordinates in the flow file and two fields here, and
#: that is exactly why they cannot be stamped onto the `dominance_test` event:
#: contract 1.3 admits one key per event, and a value claiming two homes is the
#: conflict the placement rule refuses.
_OBSERVATION_COORDINATES: tuple = (
    ("quorum_min_families", "quorum_min_families"),
    ("dominance.test", "dominance_test"),
    ("dominance.threshold", "dominance_threshold"),
    ("abstention", "abstention"),
    ("protection", "protection"),
    ("k_truncation", "k_truncation"),
)


def _stamp_observation_policy(state, step, policy, lead: str) -> None:
    """Name every observation coordinate this step consumed.

    Once per step execution, not once per candidate: a flow-declared value is a
    RUN CONSTANT and stamping it onto each of 600 verdicts would multiply one
    fact by the population it governed without making it any more joinable.
    """
    owner = "observe_type"
    for name, field in _OBSERVATION_COORDINATES:
        value = getattr(policy, field)
        if isinstance(value, tuple):
            value = list(value)
        _declared_input(
            state, step, policy_key=f"{owner}.policy.{name}", value_used=value,
            reason=f"{lead} {name}={value!r}")


def observe_type(
    state: FlowState, step: CompiledStep, ctx: RunContext
) -> Mapping[str, Sequence[Any]]:
    """The observation step: collapse each candidate's marker array.

    Calibration is applied HERE, per MODEL s4, using the domain's per-type
    ``evidence_weights`` carried by the injected calibrator.  The engine holds
    no weights of its own.
    """
    if step.policy is None:  # pragma: no cover - compile guarantees this
        raise ExecutionError(f"{step.label}: no compiled policy")
    _stamp_observation_policy(state, step, step.policy,
                              "observation ran under")
    calibrator = _calibrator(ctx)
    # D6 — this document's substitutions, not the previous document's. A
    # Calibrator is a service and one instance serves many documents; `admit`
    # would otherwise inherit a record from a document that is no longer on the
    # wire. `re_observe` deliberately does NOT reset: it is the declared SECOND
    # observation of the SAME document.
    calibrator.begin_document()
    # Read ONCE per step, not once per candidate: the floor map is a run
    # constant and re-reading it per object would multiply one artifact fact by
    # the population it governs.
    _floors = _type_confidence_floor(ctx)
    # dropped-label vote: the votes reach every candidate the collapse reads (a no-op, with no
    # event, when the artifact declares no `model_label_drop` row)
    # A run with no bundle service declares no row, so the vote costs nothing
    # and the bundle service is never asked for (an algebra-only flow carries none; `spine_bindings._bundle`
    # would refuse it)
    from kgspin_core.flow.spine_bindings import BUNDLE as _SB_BUNDLE
    from kgspin_core.flow.spine_bindings import _cast_label_votes, _refuse_types_by_last_word
    _label_bundle = ctx.services.get(_SB_BUNDLE)
    if _label_bundle is not None:
        _cast_label_votes(state, step, _label_bundle, list(_objects(state)))
        _refuse_types_by_last_word(state, step, _label_bundle, _objects(state))
    verdicts = []
    for obj in _objects(state):
        if _oracle_held(obj):
            # An oracle resume SUPPLIED this verdict; no
            # pooling, quorum or dominance test runs for it
            state.record(
                {
                    "step_index": step.index,
                    "step": step.capability.name,
                    "object_id": obj.object_id,
                    "typed_by": "oracle",
                    "signal_ledger": obj.verdict.to_ledger(),
                }
            )
            continue
        verdict = observe(
            obj.markers,
            step.policy,
            calibrator,
            generation=obj.generation,
            step=step.capability.name,
            object_id=obj.object_id,
            eligibility=_eligibility(state),
            type_confidence_floor=_floors,
        )
        obj.verdict = verdict
        verdicts.append(verdict)
        _log_observation(ctx, obj, verdict, step.policy)
        for emitted in verdict.events:
            state.emit(emitted)
        state.record(
            {
                "step_index": step.index,
                "step": step.capability.name,
                "object_id": obj.object_id,
                "signal_ledger": verdict.to_ledger(),
            }
        )
    _ledger_family_normalization(state, step, calibrator)
    _ledger_evidence_weights(state, step, calibrator)
    # The verdict is an ATTRIBUTE of the candidate now, not a wire kind
    # (registry amendment 2026-08-30). It is already on ``obj.verdict``; this
    # declares the mutation for the contract check.
    return {"type_verdict": verdicts}


def _cell_path(calibrator: Any, type_name: str) -> str:
    """The type's fully-qualified YAML path, from the calibrator the run built
    (``Calibrator(type_paths=...)``); the schema's wildcard tier otherwise."""
    key_path = getattr(calibrator, "key_path", None)
    return key_path(type_name) if callable(key_path) else f"ontology.<SPACY_TYPE>.{type_name}"


def _ledger_family_normalization(state, step, calibrator) -> None:
    """D6 — say, ONCE PER FAMILY PER DOCUMENT, that a raw score was substituted.

    A family that publishes no per-observation confidence emits a constant, and
    a constant outvotes a scored family by construction: measured on a real
    filing, the surface "Notes" carried nine spaCy votes at a calibrated 0.7
    against GLiNER's 0.46-0.59. The pack's
    ``evidence_weights.<T>.<family>.normalization`` is what the constant is
    replaced with (AMENDMENT-2 §5 moved the read there from the pack), and this
    is where the replacement becomes visible.

    ONCE PER FAMILY, not once per marker. The substitution is one fact about
    the run — 'spaCy has no scores and the pack values one of its observations
    at 0.5' — and emitting it beside each of nine hundred markers would bury
    the fact in the population it governed. The same judgement
    ``_stamp_observation_policy`` makes one function up.

    A pack that declares no normalization emits the ``no_op``: "the block is
    absent" and "the block is present and substituted nothing" are different
    runs, and only one of them means the constant is still winning.
    """
    # Imported at the call, not at module scope: `spine_bindings` imports THIS
    # module, so a top-level import of it here would close the cycle.
    from kgspin_core.flow.spine_bindings import _bundle_input, _mark

    # B1: ONCE PER (TYPE,
    # FAMILY), keyed by the INSTANTIATED leaf. The cell is declared per type, and
    # the event used to spell `evidence_weights.<T>.spacy.normalization` with the
    # `<T>` left in — a key no read-site check can join on.
    applied = dict(getattr(calibrator, "normalized_cells", {}) or {})
    said = _said(state, "_family_normalization_said")
    for (type_name, family), value in sorted(applied.items(),
                                             key=lambda kv: (str(kv[0][0]), kv[0][1])):
        if (type_name, family) in said:
            continue
        said.add((type_name, family))
        _mark(state, step, FAMILY_NORMALIZATION_MECHANISM, "applied",
              f"{family!r} publishes no per-observation score, so the "
              f"artifact's declared normalization {value} was substituted as the RAW "
              f"score for every {type_name} {family!r} marker in this document. "
              f"Without it the family's constant outvotes a scored family by "
              f"construction (nine spaCy votes at 1.0 would outweigh GLiNER "
              f"scores of 0.46-0.59). The per-type evidence weight "
              f"still scales it",
              family=family, type_name=type_name, normalization=value,
              reason_code=FAMILY_NORMALIZATION_MECHANISM,
              **_bundle_input(f"{_cell_path(calibrator, type_name)}.evidence_weights.{family}.normalization",
                              value))
    if not applied and "__none__" not in said:
        said.add("__none__")
        # No bundle_key: no leaf was read. The statement is about the absence of
        # every cell, and a templated key would name a leaf that does not exist.
        _mark(state, step, FAMILY_NORMALIZATION_MECHANISM, "no_op",
              "no evidence_weights.<T>.<family> cell declares a "
              "`normalization`, so every family calibrates on the raw score "
              "its producer emitted — including the families that emit a "
              "CONSTANT because they publish nothing. A statement, not a pass",
              reason_code=FAMILY_NORMALIZATION_MECHANISM)


def _said(state, attr: str) -> set:
    said = getattr(state, attr, None)
    if said is None:
        said = set()
        try:
            setattr(state, attr, said)
        # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
        except Exception:                       # a FlowState refusing attributes
            said = set()
    return said


def _ledger_evidence_weights(state, step, calibrator) -> None:
    """B1 — every evidence-weight cell that became MASS names its full leaf.

    ``Calibrator.calibrate`` is the one place a family weight is multiplied into
    calibrated mass, for every family, and it has no ledger. So at pin 42d7018 the
    surface declared ``evidence_weights.<T>.<family>.value`` TUNABLE and no run ever
    named one: entry could only be inferred from ``quorum_gate.active_families``.
    This emits ONE event per (type, family) per document — the first use, with the
    value and lineage used — at the step that drove the calibration. A cell that
    was declared and never multiplied into anything emits nothing, which is the
    point: "read" and "declared" stop reading the same.
    """
    from kgspin_core.flow.spine_bindings import _bundle_input, _mark

    cells = dict(getattr(calibrator, "consumed_cells", {}) or {})
    said = _said(state, "_evidence_weight_said")
    for (type_name, family), cell in sorted(cells.items(),
                                            key=lambda kv: (str(kv[0][0]), kv[0][1])):
        if (type_name, family) in said:
            continue
        said.add((type_name, family))
        leaf = cell.get("leaf")
        key = f"{_cell_path(calibrator, type_name)}.evidence_weights.{family}" + (f".{leaf}" if leaf else "")
        _mark(state, step, EVIDENCE_WEIGHT_MECHANISM, "applied",
              f"{key} = {cell.get('value')!r} (lineage {cell.get('lineage')}) "
              f"multiplied every {type_name} {family!r} marker into calibrated "
              f"mass in this document",
              family=family, type_name=type_name, lineage=cell.get("lineage"),
              reason_code=EVIDENCE_WEIGHT_MECHANISM,
              **_bundle_input(key, cell.get("value")))


def re_observe_step(
    state: FlowState, step: CompiledStep, ctx: RunContext  # noqa: ARG001 — retired
) -> Mapping[str, Sequence[Any]]:
    """RETIRED: a ledgered no-op (see below).

    It was the declared SECOND observation: bounded monotone passes under the three leashes, under the policy of
    the nearest preceding observation step. The collapse order has one observation.
    """
    if step.leashes is None:  # pragma: no cover - compile guarantees this
        raise ExecutionError(f"{step.label}: no compiled leashes")
    # There is
    # ONE collapse, `observe_type`. Every vote is cast before it; the seating steps read its final types; the
    # co-member decision moved to `admit` (D4). A flow that still declares `re_observe` runs it as a LEDGERED NO-OP
    # (no refusal): nothing is rescored, nothing removed, and its leashes and inherited policy are read by nothing.
    from kgspin_core.algebra.ledger import event as _event
    state.emit(_event(step.capability.name, "re_entry_fixed_point", "no_op",
                      "re_observe left the flows: there is one collapse, observe_type; "
                      "the declared leashes are not read and no verdict moves",
                      reason_code="collapse_order", retired=True))
    return {"type_verdict": [obj.verdict for obj in _objects(state) if obj.verdict is not None]}


def _preceding_policy(flow: CompiledFlow, step: CompiledStep):
    for earlier in reversed(flow.steps[: step.index]):
        if earlier.capability.implements(ContractKind.OBSERVATION):
            if earlier.policy is None:  # pragma: no cover
                break
            return earlier.policy
    raise ExecutionError(
        f"{step.label}: no observation step precedes this re-entry step, so "
        f"there is no declared policy for it to be the SECOND observation of.  "
        f"(This is reachable only if the registry's ordering contracts stop "
        f"requiring a type_verdict here.)"
    )


def provenance_stamping(handler: StepHandler, decorator) -> StepHandler:
    """Stamp each step's emissions with the derivation record of the run.

    Wired ``decorates: pipeline`` by all eight flows.  It writes a ledger entry
    per step rather than mutating the artifacts: provenance that rewrote what it
    stamped could not be distinguished from the thing it was recording.
    """

    def stamped(state: FlowState, step: CompiledStep, ctx: RunContext):
        emissions = handler(state, step, ctx) or {}
        state.record(
            {
                "decorator": decorator.name,
                "step_index": step.index,
                "step": step.capability.name,
                "stamped": {kind: len(items) for kind, items in emissions.items()},
                "flow": ctx.flow.name,
                "flow_version": ctx.flow.identity.get("version"),
                "engine_release": ctx.flow.identity.get("engine_release"),
            }
        )
        return emissions

    return stamped


ALGEBRA_BINDINGS = (
    Bindings()
    .bind("observe_type", observe_type)
    .bind("re_observe", re_observe_step)
    .bind_decorator("provenance_stamping", provenance_stamping)
)
