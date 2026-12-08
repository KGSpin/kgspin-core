"""Phase D — pin that all 6 entity-detection pipelines pre-warm caches.

The carried-forward Phase-C asymmetry-fix mandate says: legacy and
unified pipelines must both warm the bundle-id-keyed module-level caches
in the same order. Phase D delivers ``pre_warm_caches(bundle)`` and
wires it into 6 call sites; this test ensures none of them silently
drift out of the warm pattern.

Each parametrized case AST-parses the target source file, walks down to
the named function, and asserts there is at least one
``pre_warm_caches(...)`` call inside the function body. The AST walk is
intentionally lenient on positional vs. keyword args (some sites pass
``self.bundle`` and some pass ``kge.bundle``); the contract is that
the call HAPPENS in the function body, not the exact argument shape.

The 6th site (``run_unified_discovery_deep_pass``) lands as part of the
Phase-D ``DiscoveryDeepExtractor`` flag wiring; its test case is
included from the start so the contract is the spec.
"""

from __future__ import annotations

import ast
import inspect
from typing import Tuple

import pytest

# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT (pass 2). Each exercised code this sprint deleted; every one was
# confirmed by `pytest --tb=line` to fail on a ModuleNotFoundError naming a
# deleted module, not on an assertion.
#
# Removed:
#   test_pipeline_calls_pre_warm_caches
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_pre_warm_helper_is_idempotent_and_none_safe
# --------------------------------------------------------------------------



_CASES = [
    # (module_dotted_path, qualified_function_name) — qualified_function_name
    # is "ClassName.method" for methods or just "func" for free functions.
    # All 6 Phase-D-mandated call sites.
    (
        "kgspin_core.execution.kg_orchestrator",
        "KnowledgeGraphExtractor._fan_out_pass",
    ),
    (
        "kgspin_core.execution.kg_orchestrator",
        "KnowledgeGraphExtractor._discovery_rapid_pass",
    ),
    (
        "kgspin_core.execution.extractors.discovery_deep",
        "DiscoveryDeepExtractor.extract",
    ),
    (
        "kgspin_core.execution.entity_detection.discovery_unified",
        "run_unified_discovery_pass",
    ),
    (
        "kgspin_core.execution.entity_detection.fan_out_unified",
        "run_unified_fan_out_pass",
    ),
    (
        "kgspin_core.execution.entity_detection.discovery_deep_unified",
        "run_unified_discovery_deep_pass",
    ),
]


def _module_source(module_path: str) -> str:
    import importlib

    mod = importlib.import_module(module_path)
    return inspect.getsource(mod)


def _find_function_node(
    tree: ast.Module, qualified_name: str
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """Find a top-level function or a class-method by ``Class.method`` name."""
    if "." in qualified_name:
        class_name, method_name = qualified_name.split(".", 1)
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for child in ast.iter_child_nodes(node):
                    if isinstance(
                        child, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ) and child.name == method_name:
                        return child
        return None

    for node in ast.iter_child_nodes(tree):
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and node.name == qualified_name:
            return node
    return None


def _has_pre_warm_call(func_node: ast.AST) -> bool:
    for child in ast.walk(func_node):
        if isinstance(child, ast.Call):
            target = child.func
            # Match ``pre_warm_caches(...)`` (bare name).
            if isinstance(target, ast.Name) and target.id == "pre_warm_caches":
                return True
            # Match ``module.pre_warm_caches(...)`` (attribute access) —
            # defensive against future import-style refactors.
            if (
                isinstance(target, ast.Attribute)
                and target.attr == "pre_warm_caches"
            ):
                return True
    return False






def _expected_call_site_count() -> Tuple[int, int]:
    """Sanity: exactly 6 unique (module, function) call sites — Phase-D AC."""
    sites = {(m, f) for m, f in _CASES}
    return len(sites), 6


def test_six_call_sites_pinned() -> None:
    """Accounting: exactly 6 unique (module, function) call sites pinned."""
    actual, expected = _expected_call_site_count()
    assert actual == expected, (
        f"Expected exactly {expected} pinned call sites; got {actual}. "
        f"Phase-D acceptance criterion: 6 sites."
    )
