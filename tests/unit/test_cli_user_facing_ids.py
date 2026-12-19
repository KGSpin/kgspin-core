"""`kgspin backends` answers at once and writes no file; help text and run messages carry no internal ticket ids.

* Backends. `kgspin backends` lists the backends without creating a settings file or asking for a re-run.
* Ids. Every string literal in ``src`` and in the extraction runner that is not a docstring is a message a user can
  see (help text, refusals, ledger reasons). None may cite an internal ticket or design record.
"""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path

from kgspin_core.cli.main import main

REPO = Path(__file__).resolve().parents[2]


def test_kgspin_backends_lists_the_backends_and_writes_no_file(tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("KGSPIN_DATA_ROOT", str(tmp_path / "data-root"))
    saved = dict(os.environ)   # the CLI exports its data-root resolution for child processes
    try:
        assert main(["backends"]) == 0
    finally:
        os.environ.clear()
        os.environ.update(saved)
    out = capsys.readouterr().out
    assert "BACKEND" in out and "gliner" in out and "anthropic" in out
    assert list(work.iterdir()) == []


ID = re.compile(r"\b(BUG-\d+|(?:FLEET-)?ADR-\d+|PRD-\d+)")


def _user_facing_ids(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    quiet = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                quiet.add(id(first.value))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            quiet.add(id(node.value))  # a bare string statement is a comment
    return [(node.lineno, m.group(1)) for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in quiet
            for m in ID.finditer(node.value)]


def test_no_internal_ids_in_help_text_or_messages():
    files = sorted((REPO / "src").rglob("*.py")) + [REPO / "scripts/spec/run_extract.py"]
    hits = [f"{f.relative_to(REPO)}:{line} {tag}" for f in files for line, tag in _user_facing_ids(f)]
    assert hits == []
