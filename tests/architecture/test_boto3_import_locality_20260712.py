"""FLEET-ADR-079 build-fail gate — boto3 is an OPTIONAL extra, and stays one.

ADR-079's hard constraint: ``s3://`` support ships behind the ``[s3]`` extra,
and **a file-only install must never import boto3**. Two things have to hold
for that to be true, and this gate holds both:

1. **Import locality.** Exactly ONE module in core may import boto3/botocore:
   ``kgspin_core.storage._s3``. If any other module grows an ``import boto3``,
   a file-only install starts crashing on a missing optional dependency — and
   it will crash at *import* time, i.e. everywhere at once.

2. **Lazy routing.** ``_s3`` itself must never be imported at module scope by
   anything, including its own package's ``__init__``. Every import of it sits
   inside a function body, behind a scheme check. An eager import would drag
   boto3 in for a caller who only ever touches ``file://``.

Note what makes this gate credible: the dev venv genuinely has no boto3 in it,
so the whole suite — including every ``s3://`` test, which runs against an
in-memory fake — is itself a live demonstration of the constraint. This gate
exists to keep that true after the sprint that could quietly break it.

AST-based: a docstring mentioning boto3
(this one, and ``_s3``'s) is a Constant, never an import, so prose cannot
false-positive it. It ratchets.
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src" / "kgspin_core"

_S3_DEPENDENCIES = frozenset({"boto3", "botocore"})

#: The ONLY module permitted to import them.
_S3_BACKEND = _SRC_ROOT / "storage" / "_s3.py"

#: The module that may import the backend — and only from inside a function.
_S3_BACKEND_MODULE = "kgspin_core.storage._s3"


def _import_roots(node: ast.AST) -> list[str]:
    """The top-level package names an import statement pulls in."""
    if isinstance(node, ast.Import):
        return [alias.name.split(".")[0] for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        return [module.split(".")[0]] if module else []
    return []


def _function_line_ranges(tree: ast.AST) -> list[tuple[int, int]]:
    """Line spans of every function/method body — the only place a lazy import
    is allowed to live."""
    spans: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spans.append((node.lineno, node.end_lineno or node.lineno))
    return spans


def _inside_a_function(lineno: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= lineno <= end for start, end in spans)


def test_only_the_s3_backend_imports_boto3() -> None:
    """No module in core except ``storage/_s3.py`` imports boto3 or botocore."""
    offenders: list[str] = []

    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        if py_file == _S3_BACKEND:
            continue
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for node in ast.walk(tree):
            for root in _import_roots(node):
                if root in _S3_DEPENDENCIES:
                    offenders.append(
                        f"{py_file.relative_to(_REPO_ROOT)}:{node.lineno}: imports {root}"
                    )

    assert not offenders, (
        "boto3/botocore is the OPTIONAL [s3] extra (FLEET-ADR-079): only "
        "kgspin_core/storage/_s3.py may import it, and only lazily. Any other "
        "importer breaks every file-only install at import time. Offenders:\n  "
        + "\n  ".join(offenders)
    )


def test_the_s3_backend_is_never_imported_eagerly() -> None:
    """Every import of ``storage._s3`` sits INSIDE a function body.

    A module-scope ``from . import _s3`` anywhere — most temptingly in
    ``storage/__init__.py`` — would transitively import boto3 the moment anyone
    touched the storage package, ``file://`` callers included.
    """
    offenders: list[str] = []

    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        if py_file == _S3_BACKEND:
            continue
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        spans = _function_line_ranges(tree)

        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            names = _imported_module_names(node, py_file)
            if _S3_BACKEND_MODULE not in names:
                continue
            if not _inside_a_function(node.lineno, spans):
                offenders.append(
                    f"{py_file.relative_to(_REPO_ROOT)}:{node.lineno}: "
                    "module-scope import of storage._s3"
                )

    assert not offenders, (
        "storage._s3 must only be imported lazily, inside a function, behind a "
        "scheme check (FLEET-ADR-079). A module-scope import pulls boto3 into "
        "every file-only install. Offenders:\n  " + "\n  ".join(offenders)
    )


def _imported_module_names(node: ast.Import | ast.ImportFrom, py_file: Path) -> set[str]:
    """Fully-qualified module names an import statement names.

    Resolves relative imports (``from . import _s3`` inside the storage package
    is ``kgspin_core.storage._s3``) — the form the object store actually uses,
    and therefore the one this gate would be useless without.
    """
    package = _package_of(py_file)
    names: set[str] = set()

    if isinstance(node, ast.Import):
        for alias in node.names:
            names.add(alias.name)
        return names

    if node.level:  # relative: strip `level - 1` trailing components
        parts = package.split(".")
        base_parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
        base = ".".join(base_parts)
    else:
        base = ""

    module = node.module or ""
    prefix = f"{base}.{module}" if base and module else (base or module)
    names.add(prefix)
    for alias in node.names:
        names.add(f"{prefix}.{alias.name}" if prefix else alias.name)
    return names


def _package_of(py_file: Path) -> str:
    """The dotted package a module lives in (``kgspin_core.storage``)."""
    rel = py_file.relative_to(_SRC_ROOT.parent)
    return ".".join(rel.parts[:-1])


def test_the_gate_resolves_relative_imports() -> None:
    """Self-test: the resolver must see ``from . import _s3`` inside the storage
    package as ``kgspin_core.storage._s3``. If it silently didn't, the eager-import
    gate above would pass on anything and protect nothing."""
    tree = ast.parse("from . import _s3")
    node = tree.body[0]
    assert isinstance(node, ast.ImportFrom)

    names = _imported_module_names(node, _SRC_ROOT / "storage" / "object_store.py")

    assert _S3_BACKEND_MODULE in names


def test_the_s3_extra_is_declared() -> None:
    """``[s3]`` exists in pyproject and is NOT folded into ``all`` — installing
    everything must not silently make boto3 mandatory."""
    pyproject = (_REPO_ROOT / "pyproject.toml").read_text()

    assert "\ns3 = [" in pyproject, "the [s3] optional-dependency extra is missing"

    all_extra = pyproject.split("\nall = [", 1)[1].split("]", 1)[0]
    assert "boto3" not in all_extra, "boto3 must stay opt-in; keep it out of `all`"
