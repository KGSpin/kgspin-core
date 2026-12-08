"""Execute a compiled flow -- the ordered list, one step at a time.

    "Order is contract; a step not declared does not run.  No loop constructs
    ever -- iteration is the engine's business; the ONLY declared loop is a
    re-entry step."

So the executor is a for-loop over ``flow.steps`` and nothing else.  There is no
scheduler, no dependency solver and no conditional: those would let the ordered
list stop being the file.

WHAT THE EXECUTOR ENFORCES AT RUN TIME (beyond what compile already proved):

  * **Cardinality on emission.**  A step that declared ``emits: chunk (1..n)``
    and produced nothing fails HERE, naming the step.  Compile can prove a flow
    is well-ordered; only the run can prove a step honoured its contract.
  * **No undeclared output.**  A handler that emits a kind, or writes an
    attribute, its capability does not declare fails -- the ordering proof was
    computed from both sets, so anything else makes that proof describe a
    different flow than the one running.
  * **Attribute obligations on emitted objects.**  A capability emitting an
    ``entity_candidate`` into a flow that OBSERVES must give it the attributes
    the registry declares for that kind (C5).  Scoped to observing flows on
    purpose: the obligation exists so a calibration-log row can be located for
    human adjudication, and a flow with no observation writes no rows -- so
    requiring spans of the agentic family, whose model output need not carry
    offsets, would be inventing a constraint the design does not have.
  * **R10 mechanism declarations.**  An event whose mechanism the emitting
    capability does not declare is a contract breach.  The T2 probe suite
    asserts on mechanism NAMES, so an undeclared name is a probe silently
    watching nothing.
  * **Binding completeness, up front.**  An unbound capability fails BEFORE any
    step runs, so a partial run never leaves half-built state that looks like a
    result.  WS-A A2's finding, applied: "a declared-but-undispatchable
    capability is worse than an absent one, because it reads as shipped."
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence

from kgspin_core.algebra.attribution import DEFAULT_LOG_LEVEL, normalize_log_level
from kgspin_core.capabilities import Capability, ContractKind
from kgspin_core.flow.compiler import CompiledDecorator, CompiledFlow, CompiledStep
from kgspin_core.flow.state import FlowState

__all__ = [
    "RunContext",
    "StepHandler",
    "Bindings",
    "Executor",
    "ExecutionError",
    "UnboundCapabilityError",
    "ContractBreach",
    "UnservedPolicy",
    "UNSERVED_POLICY_SUNSET",
    "unserved_policy_refuses",
]


class ExecutionError(RuntimeError):
    """A flow that could not be run as compiled."""


class UnboundCapabilityError(ExecutionError):
    """The flow names capabilities this executor has no implementation for."""


class ContractBreach(ExecutionError):
    """A handler produced something its capability's registry contract forbids."""


#: WHEN THE WARN BRIDGE ENDS.
#:
#: Before this instant an unserved cleaning rule is announced ONCE at load, per
#: absent block, and the run proceeds without it. On and after it the load
#: REFUSES with :class:`UnservedPolicy`.
#:
#: The bridge exists because the two halves of the fix could not land together:
#: core's half refuses the pairing, and kgspin-blueprint's half CANNOT inline
#: ``determiners`` until a pack proposal is ratified through the governance
#: channel (``PACK-PROPOSAL-determiners.md``), while ``financial-v6.3.3`` is
#: frozen for a running tuning grid and all six flows of record declare
#: ``zero_determiner``. Landing the refusal alone measured at 132 of core's own
#: tests and every ``discovery_*`` / ``fan_out_*`` run in the fleet.
#:
#: IT IS A DATE AND NOT A FLAG, and that is the whole point. A warn mode with no
#: end is how a silent no-op comes back wearing a ledger line: everybody reads
#: the warning once, nobody reads it twice, and the pairing stays broken because
#: nothing ever forces the question. The date forces it. Moving it is a
#: decision, not a convenience — and the event names it on every run in between,
#: so no operator can be surprised by the day it lands.
UNSERVED_POLICY_SUNSET = "2026-09-24T00:00Z"


def unserved_policy_refuses(now: Optional[str] = None) -> bool:
    """Has the unserved-policy warn bridge ended? ``now`` is an ISO-8601 UTC string.

    A seam rather than a bare ``datetime.now()`` comparison at the call site,
    so both branches are testable against a FROZEN CLOCK. A gate whose only
    reachable branch is "today" is a gate with one tested half.
    """
    from datetime import datetime, timezone

    stamp = now if now is not None else datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%MZ")
    return str(stamp) >= UNSERVED_POLICY_SUNSET


class UnservedPolicy(ExecutionError):
    """The FLOW declares a policy entry this ARTIFACT cannot serve.

    Neither file is wrong on its own, and that is why this is its own class:
    the flow declares a cleaning rule, the artifact carries no vocabulary block
    for it, and the PAIRING cannot run as compiled. Before this existed the
    engine reported a per-candidate ``no_op`` — twelve lines on a
    three-sentence probe, in prose about the missing block, on a document with
    six candidates — and the run completed, was measured, and was compared with
    other runs as if the rule had cleaned it.

    A rule that could not be evaluated is not evidence of a clean candidate,
    and a run whose declared roster was half-served is not the run the flow
    describes. So the pairing refuses, ONCE, at load, naming the block.
    """


@dataclass
class RunContext:
    """Everything a handler needs that is not the state or the step.

    Services are passed in, never imported by handlers: an engine repo that
    reached out for a domain bundle or a pack would be reading domain content,
    which this repo declares it does not do.
    """

    flow: CompiledFlow
    services: Mapping[str, Any] = field(default_factory=dict)
    #: THIS RUN'S LOGGING LEVEL.  ``default`` or
    #: ``verbose``; OFF unless the entry point asked for it.  It lives on the
    #: context rather than in the services map because it is not a service --
    #: no handler may reach for it to decide anything, and a run whose caller
    #: supplied no services at all still has a level.
    #:
    #: It is a LOGGING level and nothing else.  Every read of it in this engine
    #: guards a ledger write; a read that guarded a verdict would make the
    #: observability flag a behaviour knob, which the invariance pin exists to
    #: catch.
    log_level: str = DEFAULT_LOG_LEVEL

    def service(self, name: str) -> Any:
        try:
            return self.services[name]
        except KeyError:
            raise ExecutionError(
                f"this run has no {name!r} service.  The flow declares steps that "
                f"need it; supply it in RunContext.services."
            ) from None


class StepHandler(Protocol):
    """One capability's implementation.

    Returns its EMISSIONS keyed by data kind.  A handler may also mutate objects
    in place (an evidence step appends to marker arrays); the returned mapping
    is its DECLARATION of what it emitted, and the executor checks that
    declaration against the registry contract.  Declaring emissions separately
    from making them is deliberate: it is what lets the contract be checked at
    all for kinds that live on objects rather than on the wire.
    """

    def __call__(
        self, state: FlowState, step: CompiledStep, ctx: RunContext
    ) -> Mapping[str, Sequence[Any]]:  # pragma: no cover - protocol
        ...


#: Wraps a handler.  Wired decorators compose in ``priority`` order.
Decorator = Callable[[StepHandler, CompiledDecorator], StepHandler]


class Bindings:
    """capability name -> handler.  A closed, explicit table.

    Deliberately not auto-discovered.  An implementation that registers itself
    by import side effect can be missing without anyone noticing until a flow
    silently skips a step.
    """

    def __init__(self, handlers: Optional[Mapping[str, StepHandler]] = None) -> None:
        self._handlers: Dict[str, StepHandler] = dict(handlers or {})
        self._decorators: Dict[str, Decorator] = {}

    def bind(self, capability: str, handler: StepHandler) -> "Bindings":
        from kgspin_core.capabilities import CAPABILITIES

        if capability not in CAPABILITIES:
            raise ExecutionError(
                f"cannot bind unknown capability {capability!r} (R1)"
            )
        self._handlers[capability] = handler
        return self

    def bind_decorator(self, name: str, decorator: Decorator) -> "Bindings":
        from kgspin_core.capabilities import DECORATORS

        if name not in DECORATORS:
            raise ExecutionError(f"cannot bind unknown decorator {name!r} (R5)")
        self._decorators[name] = decorator
        return self

    def handler(self, capability: str) -> Optional[StepHandler]:
        return self._handlers.get(capability)

    def decorator(self, name: str) -> Optional[Decorator]:
        return self._decorators.get(name)

    def bound(self) -> frozenset:
        return frozenset(self._handlers)

    def extend(self, other: "Bindings") -> "Bindings":
        merged = Bindings(self._handlers)
        merged._handlers.update(other._handlers)
        merged._decorators = dict(self._decorators)
        merged._decorators.update(other._decorators)
        return merged


@dataclass
class StepResult:
    step: CompiledStep
    emitted: Mapping[str, int]
    elapsed_ms: float


def ner_model_binding(services: Mapping[str, Any]):
    """The run's EFFECTIVE NER model set.

    Resolved ONCE per run, from the artifact's ``ner_models`` block and the
    document's bound genre (a genre's override replaces the domain's list
    wholesale), and bound for every step and every deep helper the steps reach
    (``utils.nlp``, the discovery tool, the harvester). A malformed block is
    refused HERE, before any work. An artifact that declares no block binds
    nothing: the first model use then refuses ``missing_block`` — there is no
    in-code default model, and a flow that uses no model still runs.
    """
    import contextlib

    bundle = (services or {}).get("bundle")
    try:
        block = bundle.ner_models if bundle is not None else None
    except AttributeError:
        # not a v6.3 artifact (a legacy bundle, a partial test double): it declares
        # nothing, so nothing is bound and the first model use refuses missing_block
        block = None
    if not block:
        return contextlib.nullcontext()
    from kgspin_core.execution.ner_models import bind_model_set, declaration_of

    genre = (services or {}).get("genre")
    # a NativeGenre (F13) or the raw mapping an older harness hands the slot
    if isinstance(genre, Mapping):
        genre_name = str((genre.get("identity") or {}).get("name") or "") or None
    else:
        genre_name = str(getattr(genre, "name", "") or "") or None
    return bind_model_set(declaration_of(bundle).effective(genre_name))



def require_list_fields(flow: Any, steps: Sequence[Any], services: Optional[Mapping[str, Any]]) -> None:
    """FLEET-ADR-114 §7/§8 at RUN ENTRY: compute, from ``flow/list_fields.LIST_FIELDS``, the list fields the given
    steps' mechanisms read, and refuse a missing one by name (``ListFieldMissing``: field, reader, step) before the
    first document. A run with no bundle, or a bundle with no list fields (a partial double), checks nothing; an
    old-shape bundle is not checked (its readers keep their own behaviour until the old shape is deleted)."""
    bundle = (services or {}).get("bundle")
    if bundle is None:
        return
    try:
        check = bundle.lists.check_run_entry
    except AttributeError:
        # not a v6.3 artifact (a partial test double): nothing to check; a reader refuses by name where it reads
        return
    check([s.capability.name for s in steps], surface=getattr(flow, "surface", "v2"),
          flow=str(getattr(flow, "name", "")))


class Executor:
    def __init__(self, bindings: Bindings) -> None:
        self._bindings = bindings

    def missing_bindings(self, flow: CompiledFlow) -> tuple:
        return tuple(
            sorted(
                {
                    s.capability.name
                    for s in flow.steps
                    if self._bindings.handler(s.capability.name) is None
                }
            )
        )

    def run(
        self,
        flow: CompiledFlow,
        document: Any,
        *,
        ontology: Any = None,
        services: Optional[Mapping[str, Any]] = None,
        state: Optional[FlowState] = None,
        log_level: Any = None,
        checkpoint: Optional[Callable[[FlowState, CompiledStep, "RunContext"], None]] = None,
        normalizer_record: Any = None,
    ) -> FlowState:
        """Run ``flow`` over ``document``.

        ``checkpoint`` (state export, default None): called with the
        state BEFORE each step runs; it reads, never writes. ``None`` is the
        run exactly as it was before the hook existed.

        ``normalizer_record`` (default None): the record of
        the normalizer that produced ``document`` (a JSON path or a plain
        mapping, :mod:`kgspin_core.provenance.normalizer_record`). It is checked
        for shape and against the digest of ``document`` BEFORE any work, and
        refused by name; the returned state's ``normalizer_stamp`` carries it,
        or ``{"status": "unrecorded"}`` when none is given. No step reads it.
        """
        missing = self.missing_bindings(flow)
        if missing:
            raise UnboundCapabilityError(
                f"flow {flow.name!r} names capabilities with no bound "
                f"implementation: {list(missing)}.  Refusing to run a partial "
                f"flow -- a run that skipped a declared step would produce "
                f"output indistinguishable from a complete one."
            )

        from kgspin_core.provenance.normalizer_record import normalizer_stamp
        stamp = normalizer_stamp(normalizer_record, document)
        state = state or FlowState()
        state.normalizer_stamp = stamp  # type: ignore[attr-defined]
        # The level is declared BEFORE the first step, and the declaration is
        # itself a ledger fact: "the run was asked for verbose" and "the run
        # produced no attributions" are different findings, and a ledger that
        # recorded only the second could not tell them apart.  An unknown level
        # raises here, before any work, rather than degrading to default.
        level = normalize_log_level(log_level)
        state.signals.set_log_level(level)
        state.record({"_record": "log_level", "log_level": level,
                      "attribution_cap": state.signals.attributions.cap,
                      "flow": flow.name})
        state.put("document", [document])

        observes = any(
            s.capability.implements(ContractKind.OBSERVATION) for s in flow.steps
        )

        needs_ontology = any(
            "children_by_parent" in s.capability.consumed_kinds(required_only=True)
            for s in flow.steps
        )
        if needs_ontology:
            if ontology is None:
                raise ExecutionError(
                    f"flow {flow.name!r} has steps that consume "
                    f"'children_by_parent' and none was supplied.  The K-9 "
                    f"decision makes it a compiler-supplied INPUT, so an absent "
                    f"one is a caller error, not a default: silently passing an "
                    f"empty ontology would make every 'considered and refused' "
                    f"event disappear while the run still looked complete."
                )
            state.put("children_by_parent", [ontology])
        # `interval_lb` REFUSES against an all-bootstrap bundle.
        #
        # An interval lower bound built on unmeasured weights is a confidence
        # claim with nothing behind it -- it would read as rigour while being
        # arithmetic over guesses. The refusal fires here because this is the
        # earliest point where the FLOW (which declares the aggregation) and the
        # BUNDLE (which declares the lineages) are both known: the compiler
        # never sees a bundle.
        interval_steps = [
            s.name for s in flow.steps
            if getattr(getattr(s, "policy", None), "aggregation", None) == "interval_lb"
        ]
        if interval_steps:
            calibrator = (services or {}).get("calibrator")
            lineages = (calibrator.declared_lineages()
                        if hasattr(calibrator, "declared_lineages") else frozenset())
            if lineages and lineages == {"bootstrap"}:
                raise ExecutionError(
                    f"flow {flow.name!r} declares aggregation 'interval_lb' on "
                    f"{interval_steps}, but every evidence-weight cell in this "
                    f"bundle declares lineage 'bootstrap'.  An interval lower "
                    f"bound over unmeasured weights is a confidence claim with "
                    f"nothing measured behind it.  Supply a bundle with "
                    f"measured or universal_row cells, or declare "
                    f"'family_collapsed' / 'span_pooled_bounded'."
                )

        ctx = RunContext(flow=flow, services=dict(services or {}),
                         log_level=level)
        # FLEET-ADR-114 §7: the list fields the flow's mechanisms read, refused by name before the first document
        require_list_fields(flow, flow.steps, services)
        # Caps and swallows inside the run are recorded in its ledger.
        from kgspin_core.surface.refusal import bind as _bind_refusals
        from kgspin_core.surface import dispatch as _surface
        from kgspin_core.surface import patterns as _patterns
        from kgspin_core.surface import parser_facts as _parser_facts
        # The run's parser facts (dependency labels, clause punctuation, clitics, word order)
        with _bind_refusals(state.signals), ner_model_binding(ctx.services), \
                _surface.bind(flow, services), _patterns.binding(ctx.services), \
                _parser_facts.binding(ctx.services):
            self._run_steps(flow, flow.steps, state, ctx, observes, checkpoint)
        return state

    def resume(
        self,
        flow: CompiledFlow,
        state: FlowState,
        *,
        start_at: int,
        services: Optional[Mapping[str, Any]] = None,
        log_level: Any = None,
        stop_at: Optional[int] = None,
    ) -> FlowState:
        """Re-enter ``flow`` at step index ``start_at`` over a state
        that already holds what steps ``[0, start_at)`` produced (a state
        export, rehydrated by ``flow.state_export``). The steps run exactly as
        ``run`` runs them; nothing before ``start_at`` is re-executed.
        ``stop_at`` (a unit's declared step range) ends the
        run before that index; absent, the flow runs to its end."""
        missing = self.missing_bindings(flow)
        if missing:
            raise UnboundCapabilityError(
                f"flow {flow.name!r} names capabilities with no bound "
                f"implementation: {list(missing)}.  Refusing to resume a partial flow.")
        if not 0 <= start_at <= len(flow.steps):
            raise ExecutionError(f"resume index {start_at} is outside flow {flow.name!r}")
        stop = len(flow.steps) if stop_at is None else stop_at
        if not start_at <= stop <= len(flow.steps):
            raise ExecutionError(f"resume range [{start_at}, {stop}) is outside flow {flow.name!r}")
        level = normalize_log_level(log_level)
        state.signals.set_log_level(level)
        observes = any(
            s.capability.implements(ContractKind.OBSERVATION) for s in flow.steps
        )
        ctx = RunContext(flow=flow, services=dict(services or {}), log_level=level)
        require_list_fields(flow, flow.steps[start_at:stop], services)
        from kgspin_core.surface.refusal import bind as _bind_refusals
        from kgspin_core.surface import dispatch as _surface
        from kgspin_core.surface import patterns as _patterns
        from kgspin_core.surface import parser_facts as _parser_facts
        with _bind_refusals(state.signals), ner_model_binding(ctx.services), \
                _surface.bind(flow, services), _patterns.binding(ctx.services), \
                _parser_facts.binding(ctx.services):
            self._run_steps(flow, flow.steps[start_at:stop], state, ctx, observes, None)
        return state

    def _run_steps(self, flow: CompiledFlow, steps: Sequence[CompiledStep], state: FlowState,
                   ctx: "RunContext", observes: bool,
                   checkpoint: Optional[Callable[[FlowState, CompiledStep, "RunContext"], None]]) -> None:
        with state.signals.sequencing():
            self._run_steps_sequenced(flow, steps, state, ctx, observes, checkpoint)

    def _run_steps_sequenced(self, flow: CompiledFlow, steps: Sequence[CompiledStep], state: FlowState,
                             ctx: "RunContext", observes: bool,
                             checkpoint: Optional[Callable[[FlowState, CompiledStep, "RunContext"], None]]) -> None:
        for step in steps:
            if checkpoint is not None:
                checkpoint(state, step, ctx)
            handler = self._wrap(self._bindings.handler(step.capability.name), flow, step)
            started = time.perf_counter()
            before_events = len(state.signals.events)
            from kgspin_core.surface.refusal import stepping as _stepping
            with _stepping(step.capability.name):
                emissions = handler(state, step, ctx) or {}
            elapsed = (time.perf_counter() - started) * 1000.0
            self._check_emissions(step, emissions)
            self._check_mechanisms(step, state.signals.events[before_events:])
            self._check_mechanisms(step, [r for r in state.signals.suppressions
                                          if r.step == step.capability.name])
            if observes:
                self._check_attribute_obligations(step, emissions)
            state.record(
                {
                    "step_index": step.index,
                    "step": step.capability.name,
                    "tags": list(step.tags),
                    "emitted": {k: len(v) for k, v in emissions.items()},
                    "mechanism_events": len(state.signals.events) - before_events,
                    "elapsed_ms": round(elapsed, 3),
                }
            )

    # -- decorators --------------------------------------------------------

    def _wrap(
        self, handler: StepHandler, flow: CompiledFlow, step: CompiledStep
    ) -> StepHandler:
        applicable: List[CompiledDecorator] = []
        for decorator in flow.decorators.values():
            if not decorator.wired:
                continue
            if not self._targets(decorator, step):
                continue
            applicable.append(decorator)

        # Lowest priority number applied innermost, so a decorator with
        # priority 1 runs closest to the step.  Absent priorities sort last and
        # tie only when the compiler already proved there is no stacking.
        applicable.sort(key=lambda d: (d.priority is None, d.priority or 0, d.name))
        for decorator in applicable:
            impl = self._bindings.decorator(decorator.name)
            if impl is None:
                raise UnboundCapabilityError(
                    f"decorator {decorator.name!r} is wired in flow {flow.name!r} "
                    f"but has no bound implementation.  A wired decorator that "
                    f"does nothing is a feature that reads as shipped."
                )
            handler = impl(handler, decorator)
        return handler

    @staticmethod
    def _targets(decorator: CompiledDecorator, step: CompiledStep) -> bool:
        from kgspin_core.capabilities import PIPELINE_TARGET

        for target in decorator.targets:
            if target == PIPELINE_TARGET:
                return True
            if target == step.capability.name or target in step.tags:
                return True
        return False

    # -- contract enforcement ---------------------------------------------

    @staticmethod
    def _check_attribute_obligations(
        step: CompiledStep, emissions: Mapping[str, Sequence[Any]]
    ) -> None:
        """C5: an emitted object must carry the attributes its kind declares."""
        from kgspin_core.capabilities.data_kinds import (
            obligations_for,
            resolve_attribute,
        )

        for kind, items in emissions.items():
            required = obligations_for(kind)
            if not required:
                continue
            for item in items:
                # Read through the declared ALIAS TABLE rather than reaching for
                # attributes directly. That makes the table load-bearing: a
                # wrong alias breaks core's own contract check here, not only a
                # cross-repo consumer's matrix.
                missing = [
                    name for name in required
                    if resolve_attribute(item, name) is None
                ]
                if missing:
                    raise ContractBreach(
                        f"{step.label} emitted a {kind!r} missing {missing}.  The "
                        f"registry declares these attributes for the kind (C5): a "
                        f"marker carries no span, so a calibration-log row is "
                        f"located by its candidate's -- and a row that cannot be "
                        f"located cannot be adjudicated, which is what the log is "
                        f"feedstock for."
                    )

    @staticmethod
    def _check_mechanisms(step: CompiledStep, events) -> None:
        """R10: a step may only emit mechanisms its capability declares."""
        from kgspin_core.capabilities.mechanisms import RUN_WIDE_MECHANISMS
        # The loud-failure sink's two records (a cap, a swallow) are
        # written by whichever step cuts or swallows, so they are declared run-wide, once.
        declared = set(step.capability.mechanisms) | set(RUN_WIDE_MECHANISMS)
        for emitted in events:
            if emitted.mechanism not in declared:
                raise ContractBreach(
                    f"{step.label} emitted mechanism {emitted.mechanism!r}, which "
                    f"its registry entry does not declare (declares "
                    f"{sorted(declared) or '[]'}).  R10 binds mechanisms to "
                    f"capabilities so a probe asserting on a name is asserting "
                    f"on something the registry promised."
                )

    @staticmethod
    def _check_emissions(step: CompiledStep, emissions: Mapping[str, Sequence[Any]]) -> None:
        """A handler's declared output must match its registry contract.

        Two vocabularies share this mapping since the registry amendment:
        KINDS the step emits onto the wire, and ATTRIBUTES it
        writes onto objects it consumes. Markers and verdicts became the second
        kind of thing, and the check follows them rather than being dropped --
        "this step actually contributed markers" is exactly the property that
        would otherwise have been lost with the port.

        Cardinality applies to kinds only. An attribute's count is
        informational: a document with no matching anchors legitimately produces
        zero markers, and a contract that forbade that would make an empty
        document a failure.
        """
        capability: Capability = step.capability
        declared_kinds = {p.kind: p for p in capability.emits}
        declared_attributes = set(capability.mutates)

        undeclared = sorted(
            set(emissions) - set(declared_kinds) - declared_attributes
        )
        if undeclared:
            raise ContractBreach(
                f"{step.label} declared output {undeclared} that its registry "
                f"contract does not: it emits {sorted(declared_kinds) or '[]'} "
                f"and mutates {sorted(declared_attributes) or '[]'}.  The "
                f"compile ordering proof was computed from those two sets, so "
                f"anything else means the proof describes a different flow."
            )

        for kind, port in declared_kinds.items():
            count = len(emissions.get(kind, ()))
            if count < port.cardinality.minimum:
                raise ContractBreach(
                    f"{step.label} emitted {count} {kind!r} but its contract "
                    f"declares {port.cardinality} (minimum "
                    f"{port.cardinality.minimum})."
                )
            maximum = port.cardinality.maximum
            if maximum is not None and count > maximum:
                raise ContractBreach(
                    f"{step.label} emitted {count} {kind!r} but its contract "
                    f"declares {port.cardinality} (maximum {maximum})."
                )
