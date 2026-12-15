"""A static call graph of a Python package, built from its source with :mod:`ast`.

Nodes are ``module:qualname`` (``kgspin_core.flow.spine_bindings:admit``, ``pkg.mod:Class.method``), the spelling the
field-step map uses for its seams and handlers. An edge runs from a function to every function it calls or names
as a value (a callback, a table entry). A call is resolved, in order, through:

1. a name bound in the function's own module (a module-level function, or a method of the enclosing class for
   ``self.x`` / ``cls.x``);
2. a ``from m import name`` (or ``import m`` + ``m.name``) binding in the module;
3. failing both, every function in the package whose last name segment is the called name.

Rule 3 over-approximates, as the field-step map's own contract does ("over-approximate through name-fallback edges"),
so a path this graph finds is a path the code *may* take; a seam this graph cannot reach from any step is a seam
no step can take, which is the failure the coverage check reports. Names too generic to mean anything on their
own (``get``, ``append``, ...) take rule 3 only through a receiver they resolve on, never through the fallback.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

#: method names so common on builtins that a fallback edge through them would connect everything to everything
GENERIC = frozenset("""get set add append extend update pop items keys values copy format join split strip lower upper
replace startswith endswith sort sorted list dict tuple len str int float bool min max sum any all iter next open read
write close run main load loads dump dumps encode decode group match search sub compile find index count insert remove
clear setdefault __init__ __call__ __enter__ __exit__ __repr__ __str__ __eq__ __hash__ __post_init__ isinstance getattr
setattr hasattr print range enumerate zip map filter reversed type super object""".split())


@dataclass
class CodeGraph:
    nodes: Set[str] = field(default_factory=set)
    succ: Dict[str, Set[str]] = field(default_factory=dict)
    files: Dict[str, str] = field(default_factory=dict)  # module -> sha256 of its source

    def add_edge(self, a: str, b: str) -> None:
        self.succ.setdefault(a, set()).add(b)

    def closure(self, start: Iterable[str]) -> Set[str]:
        seen: Set[str] = set()
        todo = [s for s in start if s in self.nodes]
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            todo.extend(self.succ.get(n, ()))
        return seen

    def path(self, start: Iterable[str], goal: str) -> Optional[List[str]]:
        """A shortest path from any start node to ``goal`` (breadth first), or None."""
        starts = [s for s in start if s in self.nodes]
        prev: Dict[str, Optional[str]] = {s: None for s in starts}
        queue = list(starts)
        while queue:
            n = queue.pop(0)
            if n == goal:
                out = [n]
                while prev[out[-1]] is not None:
                    out.append(prev[out[-1]])  # type: ignore[arg-type]
                return out[::-1]
            for m in sorted(self.succ.get(n, ())):
                if m not in prev:
                    prev[m] = n
                    queue.append(m)
        return None

    @property
    def edge_count(self) -> int:
        return sum(len(v) for v in self.succ.values())

    def digest(self) -> str:
        h = hashlib.sha256()
        for mod in sorted(self.files):
            h.update(f"{mod} {self.files[mod]}\n".encode())
        return h.hexdigest()


def _module_name(pkg_root: Path, path: Path) -> str:
    rel = path.relative_to(pkg_root.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


class _Defs(ast.NodeVisitor):
    """Every function and method of one module, by qualname."""

    def __init__(self) -> None:
        self.stack: List[str] = []
        self.defs: Dict[str, ast.AST] = {}
        self.classes: Dict[str, Set[str]] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.stack.append(node.name)
        self.classes[".".join(self.stack)] = {n.name for n in node.body
                                              if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.generic_visit(node)
        self.stack.pop()

    def _fn(self, node) -> None:
        self.stack.append(node.name)
        self.defs[".".join(self.stack)] = node
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = _fn
    visit_AsyncFunctionDef = _fn


def _imports(tree: ast.Module, module: str, is_pkg: bool = False) -> Dict[str, str]:
    """local name -> ``module`` or ``module:name`` it binds."""
    out: Dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                # `module` is a dotted module name; a package's own name stands for its __init__
                parts = module.split(".") if not is_pkg else module.split(".") + ["__init__"]
                anchor = parts[: len(parts) - node.level]
                base = ".".join(anchor + ([base] if base else []))
            for a in node.names:
                out[a.asname or a.name] = f"{base}:{a.name}"
        elif isinstance(node, ast.Import):
            for a in node.names:
                out[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
    return out


def build_code_graph(pkg_root: Path | str) -> CodeGraph:
    """The call graph of the package whose top directory is ``pkg_root`` (e.g. ``src/kgspin_core``)."""
    pkg_root = Path(pkg_root).resolve()
    g = CodeGraph()
    parsed: List[Tuple[str, ast.Module, _Defs, bool]] = []
    for path in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        src = path.read_bytes()
        module = _module_name(pkg_root, path)
        g.files[module] = hashlib.sha256(src).hexdigest()
        try:
            tree = ast.parse(src, filename=str(path))
        except SyntaxError:
            continue
        d = _Defs()
        d.visit(tree)
        parsed.append((module, tree, d, path.name == "__init__.py"))
        for q in d.defs:
            g.nodes.add(f"{module}:{q}")
    by_last: Dict[str, List[str]] = {}
    for n in g.nodes:
        by_last.setdefault(n.rsplit(":", 1)[1].rsplit(".", 1)[-1], []).append(n)

    for module, tree, d, is_pkg in parsed:
        imports = _imports(tree, module, is_pkg)
        top = {q for q in d.defs if "." not in q}

        def resolve(name: str, owner_cls: Optional[str], via: Optional[str]) -> List[str]:
            if via in ("self", "cls") and owner_cls and name in d.classes.get(owner_cls, ()):
                return [f"{module}:{owner_cls}.{name}"]
            if via is None:
                if name in top:
                    return [f"{module}:{name}"]
                if name in d.classes:  # a class called: its constructor
                    n = f"{module}:{name}.__init__"
                    return [n] if n in g.nodes else []
                tgt = imports.get(name)
                if tgt and ":" in tgt:
                    mod, nm = tgt.split(":", 1)
                    for cand in (f"{mod}:{nm}", f"{mod}:{nm}.__init__"):
                        if cand in g.nodes:
                            return [cand]
                    sub = f"{mod}.{nm}"  # `from pkg import submodule`
                    if sub in g.files:
                        return []
            else:
                tgt = imports.get(via)
                if tgt:
                    mod = tgt.replace(":", ".")
                    cand = f"{mod}:{name}"
                    if cand in g.nodes:
                        return [cand]
            if name in GENERIC:
                return []
            return by_last.get(name, [])

        for q, fn in d.defs.items():
            src_node = f"{module}:{q}"
            owner_cls = q.rsplit(".", 1)[0] if "." in q and q.rsplit(".", 1)[0] in d.classes else None
            for node in ast.walk(fn):
                targets: List[str] = []
                if isinstance(node, ast.Call):
                    f = node.func
                    if isinstance(f, ast.Name):
                        targets = resolve(f.id, owner_cls, None)
                    elif isinstance(f, ast.Attribute):
                        via = f.value.id if isinstance(f.value, ast.Name) else ""
                        targets = resolve(f.attr, owner_cls, via)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    if node.id in top or (node.id in imports and ":" in imports[node.id]):
                        targets = resolve(node.id, owner_cls, None)
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) \
                        and isinstance(node.value, ast.Name) and node.value.id in ("self", "cls"):
                    if owner_cls and node.attr in d.classes.get(owner_cls, ()):
                        targets = [f"{module}:{owner_cls}.{node.attr}"]
                for t in targets:
                    if t != src_node:
                        g.add_edge(src_node, t)
    return g
