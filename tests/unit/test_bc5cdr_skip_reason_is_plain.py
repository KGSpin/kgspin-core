"""A reason printed when a test is skipped says why in plain words: the reason for a test that loads
en_ner_bc5cdr_md names the lock, and no skip or xfail reason under ``tests/`` carries an identifier-like token
(letters, a hyphen and digits, such as ``ABC-123``, or a date stamp such as ``-20260101``)."""
from __future__ import annotations

import ast
import re
from pathlib import Path

from tests._ner_models_double import BC5CDR_UNLOCKED_REASON

TESTS = Path(__file__).resolve().parents[1]
IDENTIFIER = re.compile(r"\b[A-Z]{2,}-\d|-\d{8}\b")
#: call name -> the positional argument that holds the reason (None: the reason is passed by keyword only)
REASON_ARG = {"skip": 0, "xfail": 0, "skipTest": 0, "skipif": 1, "skipIf": 1, "skipUnless": 1, "importorskip": None}


def test_the_skip_reason_names_the_lock_and_no_tracker_identifier():
    assert "uv.lock" in BC5CDR_UNLOCKED_REASON and "en_ner_bc5cdr_md" in BC5CDR_UNLOCKED_REASON
    assert not IDENTIFIER.search(BC5CDR_UNLOCKED_REASON)


def _module_strings(trees: dict) -> dict:
    """Module-level ``NAME = <expression>`` assignments across the test files, so a reason passed by name is read."""
    found = {}
    for tree in trees.values():
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                found.setdefault(node.targets[0].id, node.value)
    return found


def _texts(node, names: dict, depth: int = 0):
    """The literal text of a reason expression: strings, f-string literal parts, ``+`` and implicit joins, a
    parenthesised tuple of parts, and module-level names."""
    if depth > 5:
        return
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.JoinedStr):
        yield "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
    elif isinstance(node, ast.BinOp):
        yield from _texts(node.left, names, depth + 1)
        yield from _texts(node.right, names, depth + 1)
    elif isinstance(node, ast.Name) and node.id in names:
        yield from _texts(names[node.id], names, depth + 1)
    elif isinstance(node, ast.Attribute) and node.attr in names:
        yield from _texts(names[node.attr], names, depth + 1)


def _reasons(tree: ast.AST):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name not in REASON_ARG:
            continue
        position = REASON_ARG[name]
        if position is not None and len(node.args) > position:
            yield node.lineno, node.args[position]
        for keyword in node.keywords:
            if keyword.arg in ("reason", "msg"):
                yield node.lineno, keyword.value


def test_no_skip_or_xfail_reason_under_tests_carries_an_identifier():
    trees = {path: ast.parse(path.read_text(encoding="utf-8")) for path in sorted(TESTS.rglob("*.py"))}
    names = _module_strings(trees)
    found = [f"{path.relative_to(TESTS.parent)}:{line}: {text[:80]!r}"
             for path, tree in trees.items() for line, reason in _reasons(tree)
             for text in _texts(reason, names) if IDENTIFIER.search(text)]
    assert not found, "skip or xfail reasons with an identifier-like token:\n" + "\n".join(found)


def test_the_scan_reads_the_forms_a_reason_takes():
    source = '''
import pytest
REASON = "waits on ABC-12"
pytestmark = pytest.mark.skipif(True, reason="plain " "and ABC-1")
pytest.importorskip("lorem", reason=f"needs lorem -20260101 {1}")
pytest.skip(REASON)
'''
    tree = ast.parse(source)
    names = _module_strings({"x": tree})
    texts = [text for _, reason in _reasons(tree) for text in _texts(reason, names)]
    assert [bool(IDENTIFIER.search(t)) for t in texts] == [True, True, True]
    assert not IDENTIFIER.search("needs UTF8 and en_core_web_sm-3.8.0")
