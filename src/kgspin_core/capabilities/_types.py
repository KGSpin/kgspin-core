"""Type vocabulary for the engine capability registry (v6.3, R1-R3).

Authority chain: the v6.3 capability-registry requirements (R1-R9) over the
pipeline-file schema over the engine model.  Nothing in this module carries a value that the ratified set
does not evidence; every table entry that is a reading rather than a quotation
carries a ``provenance`` string saying so.

Why these are dataclasses and not a schema library: the registry is READ at
compile time by the flow compiler and at import time by the AST gates, in a
per-document worker process that pays the import cost once per container.  A
frozen dataclass table is the cheapest thing that can be both machine-readable
and diffable in review.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Tuple

__all__ = [
    "Cardinality",
    "ContractKind",
    "KnobType",
    "KnobSpec",
    "Port",
    "Capability",
]


class Cardinality(enum.Enum):
    """How many of a data kind a step consumes or emits.

    R1 requires I/O contracts "with cardinality"; ordering validity derives
    ONLY from these.  The load-bearing distinction is ``min``: a port with
    ``min >= 1`` is REQUIRED and therefore constrains order, a port with
    ``min == 0`` is optional and constrains nothing.
    """

    EXACTLY_ONE = ("1", 1, 1)
    ZERO_OR_ONE = ("0..1", 0, 1)
    ONE_OR_MORE = ("1..n", 1, None)
    ZERO_OR_MORE = ("0..n", 0, None)

    def __init__(self, notation: str, minimum: int, maximum: Optional[int]) -> None:
        self.notation = notation
        self.minimum = minimum
        self.maximum = maximum

    @property
    def required(self) -> bool:
        return self.minimum >= 1

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.notation


class ContractKind(enum.Enum):
    """The three special entry shapes the pipeline schema declares.

    R3: the registry says WHICH capabilities implement each contract, and that
    binding is the M3 enforcement point -- a ``policy:`` block on a step whose
    capability does not implement OBSERVATION is a compile error.
    """

    OBSERVATION = "observation"
    RE_ENTRY = "re_entry"
    ADMISSION = "admission"


class KnobType(enum.Enum):
    """R2 knob value types.  A knob whose value does not type-check fails compile."""

    INTEGER = "integer"
    FLOAT = "float"
    STRING = "string"
    BOOLEAN = "boolean"
    ENUM = "enum"
    LIST_OF_ENUM = "list of enum"
    LIST_OF_STRING = "list of strings"
    LIST_OF_URI = "list of uris"
    MAP = "map"
    #: one named model, ``name@revision``
    MODEL = "model"
    #: detector family -> the models that run for it: ``{<family>: [name@revision, ...]}``
    MODELS_BY_FAMILY = "models by detector family"
    #: A knob whose value is a nested block with its own registry-declared
    #: validator (observation ``policy``, admission ``graduation``).  The
    #: contract validators in :mod:`kgspin_core.capabilities.contracts` own
    #: these; ``KnobType.BLOCK`` only says "not a scalar, do not coerce".
    BLOCK = "block"


@dataclass(frozen=True)
class KnobSpec:
    """One knob a capability declares (R2: namespace, type, enum).

    ``minimum``/``maximum`` are inclusive bounds for numeric knobs.  ``members``
    is the legal set for ENUM / LIST_OF_ENUM.  ``members_are_provisional``
    records that the set was read off the ratified flows rather than declared by
    the design -- the registry still REJECTS anything outside it (a typo must
    fail), but the ledger knows the roster may grow on demonstrated need.
    """

    name: str
    type: KnobType
    description: str
    provenance: str
    members: Tuple[str, ...] = ()
    members_are_provisional: bool = False
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    #: The flow must write it on the step. A missing one is refused at load; nothing fills it in.
    required: bool = False
    #: A map of models may be written empty: the step then asks no model. Leaving the knob out is still refused.
    may_be_empty: bool = False
    #: Required only on a step that writes this other knob.
    required_with: Optional[str] = None
    #: The value the bootstrap WRITES into a new flow. A tool reads it; the engine never does.
    #: ``None`` = no starting value is stated.
    bootstrap: Any = None


@dataclass(frozen=True)
class Port:
    """One data kind on a capability's consume or emit side."""

    kind: str
    cardinality: Cardinality
    description: str = ""
    #: CONSUME-SIDE attribute requirements (registry amendment).
    #:
    #: Distinct from ``data_kinds.ATTRIBUTE_OBLIGATIONS``, which is the EMIT-side
    #: obligation on a kind (every emitted entity_candidate carries surface and
    #: span). This is the other direction: what a consumer needs to ALREADY be on
    #: the object it receives.
    #:
    #: The two cannot be one table. ``detect_entities`` emits candidates before
    #: any evidence step has run, so an emit-side obligation to carry populated
    #: markers would fail the very step that creates them.
    #:
    #: These participate in ORDERING: an attribute is available once an earlier
    #: step declares it in ``Capability.mutates``. That is what preserves the
    #: ordering proof after markers and verdicts stopped being wire kinds.
    requires_attributes: Tuple[str, ...] = ()

    @property
    def required(self) -> bool:
        return self.cardinality.required


@dataclass(frozen=True)
class EngineConstant:
    """A number the engine holds, accepted as NOT a lever, with the reason.

    ``reason`` is mandatory and is the whole point: the difference between an
    accepted constant and a defect is an argument someone made and wrote down.
    """

    name: str
    value: Any
    reason: str
    provenance: str


@dataclass(frozen=True)
class Capability:
    """One engine capability -- the unit a flow step invokes (R1).

    ``provenance`` is mandatory and is the honesty surface of this table: it
    says which ratified artifact the contract was read from, and flags any part
    that is an engineering reading rather than a quotation.
    """

    name: str
    summary: str
    consumes: Tuple[Port, ...]
    emits: Tuple[Port, ...]
    provenance: str
    knobs: Mapping[str, KnobSpec] = field(default_factory=dict)
    #: R3 second shape — the step's ``policy:`` block for a capability that
    #: does NOT implement the OBSERVATION contract (SPEC-feature-parity-v632
    #: §A rule 3, rows F3/F4/F8).
    #:
    #: The placement rule puts a value that varies with neither the corpus
    #: template nor the domain into the PIPELINE — "an ordered list of
    #: capabilities and their algorithmic constants" — and the ratified flows
    #: already carry that shape: ``observe_type.policy`` holds
    #: ``quorum_min_families``, ``dominance.threshold``, ``k_truncation``. What
    #: did not exist was the shape for any OTHER capability, so the fan-out
    #: caps and the cleaning sieves had nowhere to live but a bundle attribute,
    #: which made a pipeline constant look like a domain lever.
    #:
    #: Entries are ``KnobSpec``s like the knob table, and their names may be
    #: DOTTED (``promotion.top_k``) to mirror the nesting the flow file writes.
    #: The compiler flattens the authored block onto these names, so a typo is
    #: a compile error exactly as a typo'd knob is (R2).
    #:
    #: **A policy entry declares NO default**, and that is load-bearing rather
    #: than stylistic: the acceptance bar for this whole sprint is that a
    #: behaviour change requires a DECLARED field (AC-6 arm C), so an absent
    #: policy entry must leave the engine doing precisely what it did before.
    #: A registry default would put the constant back in the engine, which is
    #: the thing F8 exists to end ("no knob literal remains in engine code").
    policy: Mapping[str, KnobSpec] = field(default_factory=dict)
    contracts: frozenset = frozenset()
    #: May the capability appear more than once in one flow?  ``agentic_extract``
    #: does (agentic_analyst runs an entity pass then a relationship pass).
    repeatable: bool = False
    #: Flow-level fields this capability reads (e.g. ``scoring_scope``).  A flow
    #: containing the step must declare them; a flow that does not contain it
    #: must not be forced to.
    requires_flow_fields: Tuple[str, ...] = ()
    #: Attributes this capability WRITES onto objects it consumes.
    #:
    #: Registry amendment: markers and verdicts hang ON the
    #: entity_candidate and travel with it, rather than flowing step-to-step as
    #: their own kinds -- "the honest shape; markers are per-candidate". A step
    #: that contributes evidence therefore MUTATES an attribute rather than
    #: emitting a kind, and this is where it says so.
    #:
    #: It is not bookkeeping: ordering validity reads it. An attribute a
    #: consumer requires is available only if an earlier step declares it here.
    mutates: Tuple[str, ...] = ()
    #: Does this capability's own rule read the sentence parse of the run's ``syntax`` model? A flow that holds such a
    #: step parses; one that holds none (the agentic flows) does not. A later reader that needs the parse only as a
    #: by-product (the relationship fields and the mentions record, EXPERIMENTAL) runs only in a flow that parses, so
    #: it never loads a parser a flow would not otherwise load.
    parses: bool = False
    #: Can this capability's handler ask for the sentence parse at all, for its own rule or for a helper it calls? A
    #: flow that holds such a step names its parser (``dependencies.syntax_model``) or is refused when it is compiled.
    reads_syntax: bool = False
    #: R10 -- the mechanism events this capability may emit into the signal
    #: ledger.  A capability that evaluates a gate, an ordering, a suppression,
    #: a registration or a tie-break MUST declare at least one; the executor
    #: refuses an event whose mechanism is not declared here, for the same
    #: reason it refuses an undeclared emission.
    mechanisms: Tuple[str, ...] = ()
    #: ACCEPTED ENGINE CONSTANTS — numbers this capability's handler holds and
    #: that are deliberately NOT flow policy.
    #:
    #: F8's acceptance bar is "no knob literal remains in engine code", and the
    #: honest reading of it is *no LEVER literal*. A parser guard is not a
    #: lever: nobody tunes how many rows a colon-list may run to, and declaring
    #: it as policy would add a field every flow must carry an opinion about in
    #: order to express no opinion.
    #:
    #: But "not a lever" is a JUDGEMENT, and an undeclared number is exactly how
    #: three lifted constants gated quantities this engine does not compute. So
    #: an accepted constant is DECLARED here with its reason, travels in the
    #: capability export, and is read from this table by the handler rather than
    #: written inline — one home, and a reviewer can see the whole set.
    engine_constants: Mapping[str, "EngineConstant"] = field(default_factory=dict)

    @property
    def is_gate_bearing(self) -> bool:
        """Does this capability evaluate something R10 obligates it to report?"""
        return bool(self.mechanisms)

    def knob(self, name: str) -> Optional[KnobSpec]:
        return self.knobs.get(name)

    def policy_spec(self, name: str) -> Optional[KnobSpec]:
        return self.policy.get(name)

    @property
    def takes_step_policy(self) -> bool:
        """May a non-observation step of this capability carry ``policy:``?"""
        return bool(self.policy)

    def consumed_kinds(self, *, required_only: bool = False) -> Tuple[str, ...]:
        return tuple(
            p.kind for p in self.consumes if (p.required or not required_only)
        )

    def emitted_kinds(self) -> Tuple[str, ...]:
        return tuple(p.kind for p in self.emits)

    def implements(self, contract: ContractKind) -> bool:
        return contract in self.contracts


def as_mapping(specs: Sequence[KnobSpec]) -> Mapping[str, KnobSpec]:
    """Build a knob table keyed by name, refusing duplicates loudly."""
    table: dict = {}
    for spec in specs:
        if spec.name in table:
            raise ValueError(f"duplicate knob {spec.name!r} in capability table")
        table[spec.name] = spec
    return table
