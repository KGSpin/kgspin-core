"""`kgspin backends` answers on its first run; help text and run messages carry no internal ticket ids.

* First run. The shipped config template has nothing to fill in, yet the first `kgspin <command>` used to create
  config.yaml, exit 1 and ask for a re-run. It now creates the file, says so in one line on stderr, and runs the
  command. A template with ``<CHANGE_ME*>`` fields still stops and names them.
* Ids. Every string literal in ``src`` and in the extraction runner that is not a docstring is a message a user can
  see (help text, refusals, ledger reasons). None may cite an internal ticket or design record.
"""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

from kgspin_core import config as cfg
from kgspin_core.cli.main import main

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def fresh_config(tmp_path, monkeypatch):
    """A config path that does not exist yet; the environment the CLI writes its settings into is restored."""
    saved = dict(os.environ)
    path = tmp_path / "conf" / "config.yaml"
    monkeypatch.setenv(cfg.CONFIG_PATH_ENV, str(path))
    yield path
    os.environ.clear()
    os.environ.update(saved)


def test_kgspin_backends_lists_the_backends_on_its_first_run(fresh_config, capsys):
    assert not fresh_config.exists()
    assert main(["backends"]) == 0
    out, err = capsys.readouterr()
    assert fresh_config.exists()
    assert f"Created {fresh_config}" in err and "no fields to fill in" in err
    assert "BACKEND" in out and "gliner" in out and "anthropic" in out
    # the second run is the same command, without the note
    assert main(["backends"]) == 0
    out2, err2 = capsys.readouterr()
    assert out2 == out and "Created" not in err2


def test_a_template_with_fields_to_fill_still_stops_and_names_them(tmp_path):
    template = tmp_path / "config.template.yaml"
    template.write_text("admin:\n  url: <CHANGE_ME_ADMIN_URL>\n", encoding="utf-8")
    target = tmp_path / "config.yaml"
    with pytest.raises(cfg.ConfigBootstrapError) as info:
        cfg.bootstrap_first_run(target, template)
    assert target.exists() and "admin.url" in info.value.message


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
    files = sorted((REPO / "src").rglob("*.py")) + [REPO / "scripts/spec/run_v63_extract.py"]
    hits = [f"{f.relative_to(REPO)}:{line} {tag}" for f in files for line, tag in _user_facing_ids(f)]
    assert hits == []
