"""Master binding — the post-extract ``bind_master`` stage.

The ONE implementation the persist/load stage, the rebind tool and the migration bind
phase B0 all call (consumers reach it through their own core-contract module). It is
in no flow and adds no step: a run's extract output is bound AFTER the run, against a
master-binding service the caller supplies. Core never retypes a master and holds no
domain list — authorities, conditions, key kinds and suffix tiers are the service's data.

Master growth (``grow.py``): for the entity types a growth plan grows, ``bind_master``
decides after the ladder whether each unbound name binds to a master a candidate source
offered, binds as a variant, gets a new master (its id by the interface's grown-id rule),
or is held. It decides only; a candidate source searches and stores
(:func:`bind_with_source`, :mod:`kgspin_interface.candidate_source`).

The value objects it reads and returns are kgspin-interface 0.60.0's
(:mod:`kgspin_interface.master_binding`, :mod:`kgspin_interface.master_growth`).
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
from kgspin_core.master_binding.grow import GrowthEntity, GrowthOutcome, decide_growth
from kgspin_core.master_binding.growth_settings import GrowthPlan, growth_plan, resolve_settings
from kgspin_core.master_binding.service import (
    MalformedMasterBindingService,
    MasterBindingService,
    MasterBindingUnavailable,
    MasterRecord,
    hierarchy_of,
    undirected_of,
)
from kgspin_core.master_binding.with_source import BoundWithSource, bind_with_source, plan_from_source

__all__ = [
    "BIND_RULE_VERSION",
    "INPUT_TIERS",
    "BindResult",
    "BoundWithSource",
    "GrowthEntity",
    "GrowthOutcome",
    "GrowthPlan",
    "IdentifierShape",
    "MalformedIdentifierShape",
    "MalformedMasterBindingService",
    "MasterBindingService",
    "MasterBindingUnavailable",
    "MasterRecord",
    "attach_binding_export",
    "bind_master",
    "bind_with_source",
    "decide_growth",
    "binding_export",
    "find_identifier_matches",
    "growth_plan",
    "hierarchy_of",
    "identifier_shapes_of",
    "plan_from_source",
    "resolve_settings",
    "undirected_of",
]
