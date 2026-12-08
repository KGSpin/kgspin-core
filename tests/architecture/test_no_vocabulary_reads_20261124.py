"""FLEET-ADR-114 (sprint bundle-includes-20261124, T4): no list is read around the list-field table.

Every list core reads goes through ``bundle.lists`` (``flow/list_fields.ListFieldsView``) and its one table
``LIST_FIELDS``. This lint counts, by AST over ``src/kgspin_core``, the reads that go around it:

* ``.vocabulary.get(...)`` / ``.vocabulary[...]`` (and the same on a local bound to ``.vocabulary``);
* any ``.linguistic_pack`` attribute read (the old-shape view);
* a ``"linguistic_packs"`` / ``"linguistic_pack"`` key read off a raw artifact (``x.get("linguistic_packs")``,
  ``x["linguistic_packs"]``).

Outside the allow-list: the table and view (``flow/list_fields.py``), which holds the retired pack-shape key names
its schema check refuses. The old-shape loader (``flow/_linguistic_packs.py``) and the bundle's old views
(``flow/native_bundle.py``) went with the old shape (P3), so neither is exempt any more.

The count is 0 at this sprint (origin/main 1320c20c7: 72 sites in 102 rows), so the test passes only at 0;
:data:`ALLOWED` is the ratchet's form (a site listed with its reason, the list only shrinking) should a later batch
need one.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import List, Tuple

SRC = Path(__file__).resolve().parents[2] / "src" / "kgspin_core"
EXEMPT = {"flow/list_fields.py"}
PACK_KEYS = {"linguistic_packs", "linguistic_pack"}

#: (file, function, what) of every read left, with why. The ratchet's ceiling is its length; 0 at this sprint.
ALLOWED: set = set()
#: matches of the key test that are not a bundle read: a FLOW file's ``dependencies.linguistic_pack`` declaration
NOT_A_BUNDLE_READ = {("flow/compiler.py", "_compile_dependencies", "pack key")}


def _is_vocabulary(node: ast.AST, aliases: set) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "vocabulary":
        return True
    return isinstance(node, ast.Name) and node.id in aliases


def _scopes(tree: ast.Module):
    """(function name, the nodes of that scope, nested functions excluded): one row per site."""
    def own(body):
        stack, nodes = list(body), []
        while stack:
            n = stack.pop()
            nodes.append(n)
            for child in ast.iter_child_nodes(n):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and \
                        not isinstance(child, ast.Lambda):
                    continue
                stack.append(child)
        return nodes
    yield "<module>", own([s for s in tree.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))])
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield fn.name, own(fn.body + fn.decorator_list + list(ast.iter_child_nodes(fn.args)))


def remaining_reads() -> List[Tuple[str, str, str, int]]:
    out: List[Tuple[str, str, str, int]] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        if rel in EXEMPT:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for name, nodes in _scopes(tree):
            aliases = {t.id for n in nodes if isinstance(n, ast.Assign) and _is_vocabulary(n.value, set())
                       for t in n.targets if isinstance(t, ast.Name)}
            for n in nodes:
                if isinstance(n, ast.Attribute) and n.attr == "linguistic_pack":
                    out.append((rel, name, "linguistic_pack", n.lineno))
                elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get":
                    if _is_vocabulary(n.func.value, aliases):
                        out.append((rel, name, "vocabulary.get", n.lineno))
                    elif n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value in PACK_KEYS:
                        out.append((rel, name, "pack key", n.lineno))
                elif isinstance(n, ast.Subscript):
                    if _is_vocabulary(n.value, aliases):
                        out.append((rel, name, "vocabulary[]", n.lineno))
                    elif isinstance(n.slice, ast.Constant) and n.slice.value in PACK_KEYS:
                        out.append((rel, name, "pack key", n.lineno))
    return sorted(set(out))


def test_no_list_is_read_around_the_list_field_table():
    rows = remaining_reads()
    rows = [r for r in rows if r[:3] not in NOT_A_BUNDLE_READ]
    found = {(f, fn, what) for f, fn, what, _ in rows}
    report = "\n".join(f"  {f}:{line} {fn} ({what})" for f, fn, what, line in rows)
    print(f"\nremaining direct list reads outside the view and the table: {len(found)} site(s)\n{report}")
    assert found <= ALLOWED, f"a list read around flow/list_fields (read it through bundle.lists):\n{report}"
    assert found == ALLOWED, (f"a listed site is gone: remove it from ALLOWED (the ratchet only shrinks): "
                              f"{sorted(ALLOWED - found)}")
