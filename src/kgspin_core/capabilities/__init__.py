"""The ENGINE CAPABILITY REGISTRY (v6.3) -- the code round's first deliverable.

    A4 RULED -- the ENGINE CAPABILITY REGISTRY is the FIRST code-round
    deliverable; its requirements spec = lens C verbatim (C1-C8).  Until it
    exists, registry-dependent checks are declared-pending.

Five schema delegations point here.  What each requirement lives in:

    R1  capability names + I/O contracts        registry.py + data_kinds.py
    R2  knob namespaces / types / enums         registry.py (KnobSpec)
    R3  observation / re-entry / admission      registry.py + contracts.py
    R4  evidence-family ids                     evidence_families.py
    R5  decorator names + attachment shapes     decorators.py
    R6  named vocabularies for enum fields      vocabularies.py
    R7  pinned leash semantics                  leashes.py
    R8  adornment DEFAULTS per sugar            adornments.py
    R9  mechanism compositions                  (none declared; see docs/removed-modules.md)
    R10 mechanism EVENTS per capability         mechanisms.py + registry.py

The registry holds CONTRACTS, never content.  It names pack lists by A3 URI and
never copies their tokens; it names evidence families and never embeds a
domain's weights.  That is what keeps it consistent with this repo's
domain-agnostic declaration.
"""

from __future__ import annotations

from kgspin_core.capabilities._types import (
    Capability,
    Cardinality,
    ContractKind,
    KnobSpec,
    KnobType,
    Port,
)
from kgspin_core.capabilities.contracts import (
    ContractViolation,
    Graduation,
    ObservationPolicy,
    ReEntryLeashes,
    validate_graduation,
    validate_observation_policy,
    validate_re_entry,
)
from kgspin_core.capabilities.data_kinds import (
    DATA_KINDS,
    FLOW_INPUT_KINDS,
    OBJECT_ATTRIBUTES,
)
from kgspin_core.capabilities.decorators import DECORATORS, PIPELINE_TARGET
from kgspin_core.capabilities.evidence_families import EVIDENCE_FAMILIES
from kgspin_core.capabilities.mechanisms import MECHANISMS, MechanismSpec
from kgspin_core.capabilities.uri import ARTIFACTS, ArtifactUri, UriError, parse_uri
from kgspin_core.capabilities.registry import (
    CAPABILITIES,
    UNIVERSAL_ENTRY_KEYS,
    UnknownCapabilityError,
    capabilities_implementing,
    get,
    has,
)

#: Bumped when a contract in this registry changes shape.  Flow files pin an
#: ``engine_release``; this is the registry's own revision within one release.
#: 1.1.0 -- R10 added (mechanism events per capability).
REGISTRY_VERSION = "1.1.0"

#: The v6.3 design set this registry was built against.
SPEC_VERSION = "6.3"

__all__ = [
    "REGISTRY_VERSION",
    "SPEC_VERSION",
    "CAPABILITIES",
    "DATA_KINDS",
    "DECORATORS",
    "EVIDENCE_FAMILIES",
    "MECHANISMS",
    "MechanismSpec",
    "FLOW_INPUT_KINDS",
    "OBJECT_ATTRIBUTES",
    "ARTIFACTS",
    "ArtifactUri",
    "PIPELINE_TARGET",
    "UNIVERSAL_ENTRY_KEYS",
    "Capability",
    "Cardinality",
    "ContractKind",
    "ContractViolation",
    "Graduation",
    "KnobSpec",
    "KnobType",
    "ObservationPolicy",
    "Port",
    "ReEntryLeashes",
    "UnknownCapabilityError",
    "UriError",
    "capabilities_implementing",
    "get",
    "has",
    "parse_uri",
    "validate_graduation",
    "validate_observation_policy",
    "validate_re_entry",
]


def self_check() -> None:
    """Assert the registry's internal consistency.  Called by the gate test.

    Four properties that cannot be expressed in the table itself:
      1. every port names a DECLARED data kind,
      2. every non-input kind has at least one producing capability,
      3. every declared mechanism is in the closed R10 roster, and
      4. every attribute a port requires or a capability mutates is a DECLARED
         object attribute, and something writes it.

    (2) is the one that matters most: a kind that nothing produces makes every
    consumer of it uncompilable, which would show up as a mystifying ordering
    error in a flow file rather than as a bug in this table.
    """
    produced = set(FLOW_INPUT_KINDS)
    for cap in CAPABILITIES.values():
        for port in tuple(cap.consumes) + tuple(cap.emits):
            if port.kind not in DATA_KINDS:
                raise ValueError(
                    f"capability {cap.name!r} names undeclared data kind "
                    f"{port.kind!r}"
                )
        for mechanism in cap.mechanisms:
            if mechanism not in MECHANISMS:
                raise ValueError(
                    f"capability {cap.name!r} declares undeclared mechanism "
                    f"{mechanism!r} (R10); the roster is closed because probes "
                    f"assert on mechanism names"
                )
        for attribute in cap.mutates:
            if attribute not in OBJECT_ATTRIBUTES:
                raise ValueError(
                    f"capability {cap.name!r} mutates undeclared attribute "
                    f"{attribute!r}; declared: {sorted(OBJECT_ATTRIBUTES)}"
                )
        for port in cap.consumes:
            for attribute in port.requires_attributes:
                if attribute not in OBJECT_ATTRIBUTES:
                    raise ValueError(
                        f"capability {cap.name!r} requires undeclared attribute "
                        f"{attribute!r}; declared: {sorted(OBJECT_ATTRIBUTES)}"
                    )
        produced.update(cap.emitted_kinds())
    written = {a for cap in CAPABILITIES.values() for a in cap.mutates}
    unwritten = sorted(set(OBJECT_ATTRIBUTES) - written)
    if unwritten:
        raise ValueError(
            f"object attributes nothing writes: {unwritten}.  Every consumer "
            f"requiring one is uncompilable by construction."
        )
    orphans = sorted(set(DATA_KINDS) - produced)
    if orphans:
        raise ValueError(
            f"data kinds with no producing capability: {orphans}.  Every "
            f"consumer of these is uncompilable by construction."
        )
