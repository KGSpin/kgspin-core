"""No new hardcoded write locations: every default place kgspin writes comes from ``kgspin_core.data_root``.

The scan reads the code (not docstrings or comments) of every Python file under ``src/``, ``scripts/`` and
``packaging/`` and flags:

- the old cache folders: a string holding ``.cache/kgspin``, ``~/.kgspin`` or ``kgspin-extract-slots``;
- a working-folder output default: the string ``outputs``, ``outputs/...``, ``kgspin-out`` or
  ``kgspin-quickstart-out``;
- a fixed name in the shared temp folder: a string starting ``/tmp/``;
- the home folder: ``Path.home()`` or ``expanduser("~...")``.

``data_root.py`` itself is exempt. Every other hit must be in ``ALLOWED`` with the reason it is not a default write
location. The list can only shrink: an entry that no longer matches anything fails too, so it is removed when its
site goes.
"""
from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCANNED = ("src", "scripts", "packaging")
EXEMPT = {"src/kgspin_core/data_root.py"}

#: (file, rule) -> why this site is not a default write location
ALLOWED: dict[tuple[str, str], str] = {
    ("src/kgspin_core/tools/extract_slots.py", "old-cache-folder"):
        "the extract-slot pool: one pool per machine, so it does not follow the data folder",
    ("scripts/spec/run_v63_extract.py", "working-folder-output"):
        "documented user-facing default: the runner writes to ./kgspin-out unless a data folder is set",
    ("packaging/kgspin/src/kgspin/quickstart.py", "working-folder-output"):
        "documented user-facing default: the quickstart writes to ./kgspin-quickstart-out",
    ("src/kgspin_core/cli/config_show.py", "working-folder-output"):
        "reports the two working-folder defaults above; writes nothing",
    ("src/kgspin_core/config.py", "home-folder"):
        "reads the user-wide config file (~/.config/kgspin/core.yaml); writes nothing there",
}

RULES = ("old-cache-folder", "working-folder-output", "fixed-temp-name", "home-folder")
_CWD_OUTPUTS = {"outputs", "outputs/", "kgspin-out", "./kgspin-out", "kgspin-quickstart-out",
                "./kgspin-quickstart-out"}


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                ids.add(id(body[0].value))
    return ids


def hits_in_source(source: str) -> list[tuple[str, int]]:
    """``(rule, line)`` for every flagged site in ``source``."""
    tree = ast.parse(source)
    skip = _docstring_nodes(tree)
    # a folder kind passed to the data-root layout (own_dir("outputs")) is under the data root, not the working folder
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name in ("own_dir", "shared_dir"):
                skip.add(id(node.args[0]))
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            v = node.value
            if ".cache/kgspin" in v or "~/.kgspin" in v or "kgspin-extract-slots" in v:
                out.append(("old-cache-folder", node.lineno))
            if v in _CWD_OUTPUTS or v.startswith("outputs/"):
                out.append(("working-folder-output", node.lineno))
            if v.startswith("/tmp/"):
                out.append(("fixed-temp-name", node.lineno))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            f = node.func
            if f.attr == "home" and isinstance(f.value, ast.Name) and f.value.id == "Path":
                out.append(("home-folder", node.lineno))
            elif f.attr == "expanduser" and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str) and node.args[0].value.startswith("~"):
                out.append(("home-folder", node.lineno))
    return out


def _scan() -> dict[tuple[str, str], list[int]]:
    found: dict[tuple[str, str], list[int]] = {}
    for top in SCANNED:
        for path in sorted((REPO / top).rglob("*.py")):
            rel = path.relative_to(REPO).as_posix()
            if rel in EXEMPT or "/tests/" in f"/{rel}" or "/.venv/" in rel:
                continue
            for rule, line in hits_in_source(path.read_text(encoding="utf-8")):
                found.setdefault((rel, rule), []).append(line)
    return found


def test_no_new_hardcoded_write_paths():
    found = _scan()
    new = {k: v for k, v in found.items() if k not in ALLOWED}
    assert not new, "hardcoded write locations (use kgspin_core.data_root, or add a reasoned ALLOWED entry):\n" + \
        "\n".join(f"  {f}:{lines} [{rule}]" for (f, rule), lines in sorted(new.items()))


def test_the_allow_list_only_shrinks():
    found = _scan()
    stale = sorted(k for k in ALLOWED if k not in found)
    assert not stale, f"ALLOWED entries that match nothing any more (remove them): {stale}"
    assert all(rule in RULES and reason.strip() for (_, rule), reason in ALLOWED.items())


def test_the_scan_catches_a_planted_old_cache_literal():
    planted = 'from pathlib import Path\nCACHE = Path("~/.cache/kgspin/new-thing").expanduser()\n'
    assert ("old-cache-folder", 2) in hits_in_source(planted)
    assert ("home-folder", 1) in hits_in_source('X = os.path.expanduser("~/x")\n')
    assert hits_in_source('X = own_dir("outputs")\n') == []
    assert ("working-folder-output", 1) in hits_in_source('OUT = Path("outputs")\n')
    assert ("fixed-temp-name", 1) in hits_in_source('P = "/tmp/kgspin-trace.jsonl"\n')
    assert ("home-folder", 1) in hits_in_source("P = Path.home() / 'x'\n")
    # a docstring may describe the old place
    assert hits_in_source('"""Used to live in ~/.cache/kgspin."""\n') == []
