"""Master growth is pure: no database client, no file, network or environment access.

The growth step (``master_binding.grow`` and its score and settings modules), ``bind_with_source`` and the
in-memory reference source take everything as arguments and return their results; a database or a service
is a candidate source someone else writes against the interface protocols. This test reads the modules'
syntax (nothing is imported) and refuses:

- an import outside the allowed set (a small set of the standard library, ``kgspin_interface``, and the
  core modules growth is built on);
- a call to ``open``, ``exec``, ``eval``, ``compile`` or ``__import__``, or a read of ``os.environ``.

The binder program and the folder program, which read and write files, are outside this boundary by design.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "kgspin_core"
GROWTH_MODULES = [
    SRC / "master_binding" / "grow.py",
    SRC / "master_binding" / "growth_score.py",
    SRC / "master_binding" / "growth_settings.py",
    SRC / "master_binding" / "with_source.py",
    SRC / "master_sources" / "__init__.py",
    SRC / "master_sources" / "in_memory.py",
]
#: ``inspect`` reads a source's ``apply`` signature (whether it takes ``expected_state``); it does no I/O
STDLIB_ALLOWED = {"__future__", "collections", "copy", "dataclasses", "functools", "inspect", "itertools", "re",
                  "typing", "unicodedata"}
CORE_ALLOWED = {"kgspin_core.master_binding.bind", "kgspin_core.master_binding.grow",
                "kgspin_core.master_binding.growth_score", "kgspin_core.master_binding.growth_settings",
                "kgspin_core.master_binding.service", "kgspin_core.master_sources.in_memory"}
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__"}


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            yield node.lineno, node.module or ""


def _allowed(module: str) -> bool:
    if module.split(".")[0] in STDLIB_ALLOWED:
        return True
    if module == "kgspin_interface" or module.startswith("kgspin_interface."):
        return True
    return module in CORE_ALLOWED


@pytest.mark.parametrize("path", GROWTH_MODULES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_growth_module_imports_only_pure_modules(path):
    tree = ast.parse(path.read_text())
    bad = [f"{path.name}:{line} imports {module}" for line, module in _imports(tree) if not _allowed(module)]
    assert not bad, bad


@pytest.mark.parametrize("path", GROWTH_MODULES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_growth_module_does_no_io(path):
    tree = ast.parse(path.read_text())
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            bad.append(f"{path.name}:{node.lineno} calls {node.func.id}")
        if isinstance(node, ast.Attribute) and node.attr in {"environ", "getenv"}:
            bad.append(f"{path.name}:{node.lineno} reads the environment")
    assert not bad, bad


def test_the_boundary_covers_every_growth_module():
    listed = {p.name for p in GROWTH_MODULES}
    on_disk = {p.name for p in (SRC / "master_binding").glob("grow*.py")}
    on_disk |= {"with_source.py"} | {p.name for p in (SRC / "master_sources").glob("*.py")}
    assert on_disk <= listed
