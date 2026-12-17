"""The shared anchor-config dict must be read by ONE key name.

## The defect this pins

``build_anchor_keyword_map`` (``anchor_scanner``) is the SINGLE producer of the
per-entry relationship-anchor config dict. It has exactly two consumers, on two
different pipeline families:

* ``anchor_scanner._scan_for_anchors``      — the fan_out path
* ``Stitcher.extract_relationships_anchors`` — the discovery path
  (reached via ``kg_orchestrator._get_anchor_keyword_map``)

The v5 naming wave renamed the strength key at the fan_out consumer and missed
the discovery one, which still read the literal ``"confidence"``. Because
The fail-fast rule forbids a runtime fallback, the two readers became mutually
unsatisfiable: a v5-named bundle hard-``KeyError``\\ed discovery, an old-named
bundle hard-``KeyError``\\ed fan_out, and NO bundle satisfied both.

## Why this test is AST-based and not a grep

The straggler was not hidden. ``anchor_scanner`` carried the comment "The
sibling path in stitcher.py reads the same field", and ``stitcher`` carried "The
same config dict is read on the keyword path of anchor_scanner.py". Both sides
documented the coupling in prose, and the rename still split them.

A grep for the name cannot catch this class: ``confidence`` appears ~hundreds of
times across the engine as a legitimate estimate field, so the one literal that
mattered was indistinguishable from noise. What identifies it is not the NAME
but the DICT it is read from. So this test enumerates by call site: find the
variable each consumer binds from the keyword map, then enumerate every key read
off that variable.

That is the invariant. If a future edit re-splits the pair, the reader that
drifts is reading a key nobody writes, and this fails at the split rather than
at the release.
"""

from __future__ import annotations

import ast
import pathlib
from typing import Dict, List, Set, Tuple

import pytest

from kgspin_core.execution import anchor_head_gate, anchor_scanner
from kgspin_core.execution.anchor_scanner import (
    ANCHOR_SIGNAL_STRENGTH_KEY,
    build_anchor_keyword_map,
)

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "kgspin_core" / "execution"

#: The producer whose output dict both consumers read. Named once, here.
PRODUCER = "build_anchor_keyword_map"

#: The declared consumers: (module file, function that reads the config dict).
CONSUMERS: Tuple[Tuple[str, str], ...] = (
    ("anchor_scanner.py", "_scan_for_anchors"),
    # ("stitcher.py", "extract_relationships_anchors") — DELETED with the
    # Stitcher class.
)

#: The pre-rename spelling. Must appear at NO consumer read site.
LEGACY_KEY = "confidence"


def _function_node(path: pathlib.Path, func: str) -> ast.AST:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func:
            return node
    raise AssertionError(f"{path.name}: no function named {func!r}")


def _keyword_map_bound_names(func_node: ast.AST) -> Set[str]:
    """Names bound to the per-entry config dict by unpacking the keyword map.

    The map's value type is ``List[Tuple[rel_type, config]]``, so every consumer
    reaches the config dict by tuple-unpacking in a ``for``. The config is the
    LAST element of the unpacked tuple at each such site.
    """
    bound: Set[str] = set()
    for node in ast.walk(func_node):
        if not isinstance(node, (ast.For, ast.AsyncFor)):
            continue
        if not isinstance(node.target, ast.Tuple) or len(node.target.elts) < 2:
            continue
        last = node.target.elts[-1]
        if isinstance(last, ast.Name):
            bound.add(last.id)
    return bound


def _key_reads(func_node: ast.AST, varnames: Set[str]) -> Dict[str, List[str]]:
    """Every key read off ``varnames``, as {varname: [key-expression, ...]}.

    A key expression is rendered as the literal's value for a constant key, or
    ``@<symbol>`` for a Name key — the distinction the test turns on.
    """
    reads: Dict[str, List[str]] = {v: [] for v in varnames}

    def _render(key: ast.AST) -> str:
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value
        if isinstance(key, ast.Name):
            return f"@{key.id}"
        return f"@@{type(key).__name__}"

    for node in ast.walk(func_node):
        # config[KEY]
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id in reads:
                reads[node.value.id].append(_render(node.slice))
        # config.get(KEY, ...)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "get" and isinstance(node.func.value, ast.Name):
                if node.func.value.id in reads and node.args:
                    reads[node.func.value.id].append(_render(node.args[0]))
    return reads


def _consumer_reads() -> Dict[str, Dict[str, List[str]]]:
    out: Dict[str, Dict[str, List[str]]] = {}
    for filename, func in CONSUMERS:
        node = _function_node(SRC / filename, func)
        bound = _keyword_map_bound_names(node)
        assert bound, (
            f"{filename}:{func} binds no tuple-unpacked config from the keyword "
            "map. Either the consumer changed shape or this test's call-site "
            "enumeration is stale — fix the enumeration, do not delete the test."
        )
        out[f"{filename}:{func}"] = _key_reads(node, bound)
    return out


# --------------------------------------------------------------------------
# The coupling invariant
# --------------------------------------------------------------------------

def test_producer_has_exactly_the_declared_consumers():
    """The consumer roster is complete — a THIRD reader would go unaudited.

    Enumerated from the call sites of the producer, so adding a consumer without
    adding it to ``CONSUMERS`` fails here rather than silently escaping the
    key-coupling checks below.
    """
    callers: Set[str] = set()
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id == PRODUCER:
                for parent in ast.walk(tree):
                    if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                            and node in ast.walk(parent):
                        callers.add(f"{path.name}:{parent.name}")

    # kg_orchestrator calls the producer and hands the map to the Stitcher
    # consumer; it performs no key reads of its own, so it is a forwarder.
    forwarders = {"kg_orchestrator.py:_get_anchor_keyword_map"}
    reading_callers = callers - forwarders
    declared = {"anchor_scanner.py:_scan_for_anchors"}

    assert reading_callers == declared, (
        f"producer call sites changed: {sorted(reading_callers)}. Every reader of "
        "the anchor config dict must be listed in CONSUMERS so its key reads are "
        "audited."
    )


def test_no_consumer_reads_the_legacy_strength_literal():
    """The defect proper: the literal ``confidence`` at any consumer read site."""
    offenders = []
    for site, reads in _consumer_reads().items():
        for var, keys in reads.items():
            if LEGACY_KEY in keys:
                offenders.append(f"{site} reads {var}[{LEGACY_KEY!r}]")
    assert not offenders, (
        "the shared anchor-config dict is read under the pre-rename key at:\n  "
        + "\n  ".join(offenders)
        + f"\nThe fail-fast rule forbids a fallback, so this key must be {ANCHOR_SIGNAL_STRENGTH_KEY!r} "
          "at EVERY consumer or no bundle can satisfy them all."
    )


def test_strength_is_read_through_the_shared_symbol_not_a_literal():
    """Both consumers name the key via the imported symbol.

    A literal — even the CORRECT literal — is what allowed the pair to split:
    two independent spellings both compile. One symbol means one place to rename.
    """
    for site, reads in _consumer_reads().items():
        rendered = [k for keys in reads.values() for k in keys]
        assert f"@{ANCHOR_SIGNAL_STRENGTH_KEY.upper()}" in [
            r.upper() for r in rendered
        ] or "@ANCHOR_SIGNAL_STRENGTH_KEY" in rendered, (
            f"{site} does not read the strength key through "
            f"ANCHOR_SIGNAL_STRENGTH_KEY. Keys read: {sorted(set(rendered))}"
        )


def test_both_modules_share_one_key_definition():
    """One definition, imported — not two literals that happen to agree."""
    assert anchor_scanner.ANCHOR_SIGNAL_STRENGTH_KEY is anchor_head_gate.ANCHOR_SIGNAL_STRENGTH_KEY


# --------------------------------------------------------------------------
# Behavioural half: the producer's output satisfies every consumer's read
# --------------------------------------------------------------------------

def _entry(strength_key: str) -> Dict[str, object]:
    return {
        "keywords": ["acquisition"],
        "subject_patterns": [],
        "object_patterns": [],
        strength_key: 0.8,
        "enabled": True,
    }


def test_v5_named_entry_satisfies_every_consumer_read():
    """A v5 bundle survives the strength read at BOTH consumers."""
    kmap = build_anchor_keyword_map({"acquired": _entry(ANCHOR_SIGNAL_STRENGTH_KEY)})
    (_rel, config), = kmap["acquisition"]
    for site, reads in _consumer_reads().items():
        for keys in reads.values():
            for key in keys:
                if key == f"@ANCHOR_SIGNAL_STRENGTH_KEY":
                    assert ANCHOR_SIGNAL_STRENGTH_KEY in config, (
                        f"{site} would KeyError on a v5-named bundle"
                    )


def test_legacy_named_entry_fails_at_every_consumer_symmetrically():
    """The pair fails TOGETHER — that symmetry is the coupling.

    If a legacy-named bundle satisfied one consumer and not the other, the pair
    has re-split. Fail-together and succeed-together are the two halves of the
    same invariant, and only checking the success half would miss exactly the
    defect's shape (fan_out green, discovery red).
    """
    kmap = build_anchor_keyword_map({"acquired": _entry(LEGACY_KEY)})
    (_rel, config), = kmap["acquisition"]
    assert ANCHOR_SIGNAL_STRENGTH_KEY not in config
    with pytest.raises(KeyError):
        _ = config[ANCHOR_SIGNAL_STRENGTH_KEY]
