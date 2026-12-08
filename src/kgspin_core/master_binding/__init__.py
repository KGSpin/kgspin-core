"""Master binding — the post-extract ``bind_master`` stage.

The ONE implementation the persist/load stage, the rebind tool and the migration bind
phase B0 all call (consumers reach it through their own core-contract module). It is
in no flow and adds no step: a run's extract output is bound AFTER the run, against a
master-binding service the caller supplies. Core never mints, originates or retypes a
master, and holds no domain list — authorities, conditions, key kinds and suffix tiers
are the service's data.

The value objects it reads and returns are kgspin-interface 0.50.0's
(:mod:`kgspin_interface.master_binding`).
"""

from kgspin_core.master_binding.bind import BIND_RULE_VERSION, INPUT_TIERS, BindResult, bind_master
from kgspin_core.master_binding.export import (
    IdentifierShape,
    MalformedIdentifierShape,
    attach_binding_export,
    binding_export,
    find_identifier_matches,
    identifier_shapes_of,
)
from kgspin_core.master_binding.service import (
    MalformedMasterBindingService,
    MasterBindingService,
    MasterBindingUnavailable,
    MasterRecord,
    hierarchy_of,
    undirected_of,
)

__all__ = [
    "BIND_RULE_VERSION",
    "INPUT_TIERS",
    "BindResult",
    "IdentifierShape",
    "MalformedIdentifierShape",
    "MalformedMasterBindingService",
    "MasterBindingService",
    "MasterBindingUnavailable",
    "MasterRecord",
    "attach_binding_export",
    "bind_master",
    "binding_export",
    "find_identifier_matches",
    "hierarchy_of",
    "identifier_shapes_of",
    "undirected_of",
]
