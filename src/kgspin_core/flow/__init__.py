"""Pipeline files: compile them against the registry, then execute them.

    "A pipeline file is CONFIG THE ENGINE EXECUTES: step + knobs + tags only."

  compiler.py      parse + validate a v6.3 pipeline file against the registry
  executor.py      run the ordered list; enforce emission contracts
  bindings.py      the step implementations this sprint ships
  state.py         the wire
  placeholders.py  the placeholder contract and its region rule

The A3 URI grammar lives with the registry (``capabilities.uri``): the registry's
R9 compositions are stated as URIs, so the grammar cannot sit downstream of it.
"""

from __future__ import annotations

from kgspin_core.flow.compiler import (
    CompiledDecorator,
    CompiledFlow,
    CompiledStep,
    CompiledTemplate,
    FlowCompileError,
    compile_flow,
    compile_flow_file,
)
from kgspin_core.flow.executor import (
    Bindings,
    ContractBreach,
    ExecutionError,
    Executor,
    RunContext,
    UnboundCapabilityError,
)
from kgspin_core.flow.state import FlowState

__all__ = [
    "Bindings",
    "CompiledDecorator",
    "CompiledFlow",
    "CompiledStep",
    "CompiledTemplate",
    "ContractBreach",
    "ExecutionError",
    "Executor",
    "FlowCompileError",
    "FlowState",
    "RunContext",
    "UnboundCapabilityError",
    "compile_flow",
    "compile_flow_file",
]
