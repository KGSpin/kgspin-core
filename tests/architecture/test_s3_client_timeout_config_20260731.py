"""BUG-286 build-fail gate — no object-store client is ever built without a
botocore ``Config``.

The bug was one line: ``boto3.client("s3")``, cached process-wide, with no
timeouts and botocore's ``legacy`` retry policy behind it. Every
``object_store`` consumer in the fleet reaches that client, so the exposure was
never local to the caller that happened to hang (BUG-284).

The unit tests in ``tests/storage/test_s3_client_timeouts_20260731.py`` pin the
*values* the Config carries. They cannot pin the thing that actually caused the
bug, which is a client construction with no config at all — a future sibling
(``boto3.client("s3control")``, a ``boto3.resource``, a second cached client for
a different endpoint) would be invisible to them, ship unbounded, and pass the
whole suite. This gate is AST-based and structural, so it sees any such sibling
the moment it is written.

It is deliberately narrow: it enforces "a ``config=`` is passed", not which one.
The sprint brief's audit found exactly one construction site in core today; this
keeps that count honest and keeps the next one bounded.
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src" / "kgspin_core"

#: The only module permitted to import boto3 at all (ADR-079), and therefore the
#: only place a client can be constructed. The import-locality gate
#: (``test_boto3_import_locality_20260712.py``) is what makes that true; this
#: gate depends on it and the two are meant to be read together.
_S3_BACKEND = _SRC_ROOT / "storage" / "_s3.py"

#: boto3 entry points that build a network client.
_CONSTRUCTORS = frozenset({"client", "resource"})


def _boto3_constructions(tree: ast.AST) -> list[ast.Call]:
    """Every ``boto3.client(...)`` / ``boto3.resource(...)`` call in a module.

    Matches on the attribute access, not on a resolved import, because that is
    the only form the import-locality gate permits (``import boto3``, then
    ``boto3.client``) — and a ``from boto3 import client`` would fail that gate
    first, so it cannot slip past this one.
    """
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr in _CONSTRUCTORS
            and isinstance(func.value, ast.Name)
            and func.value.id == "boto3"
        ):
            calls.append(node)
    return calls


def test_every_boto3_client_is_constructed_with_a_config() -> None:
    """No client or resource is built without ``config=`` (BUG-286)."""
    tree = ast.parse(_S3_BACKEND.read_text(), filename=str(_S3_BACKEND))
    constructions = _boto3_constructions(tree)

    assert constructions, (
        "expected at least one boto3 client construction in "
        f"{_S3_BACKEND.relative_to(_REPO_ROOT)} — if the backend was restructured, "
        "this gate needs to follow it rather than silently pass on zero sites"
    )

    offenders = [
        f"{_S3_BACKEND.relative_to(_REPO_ROOT)}:{call.lineno}: "
        f"boto3.{call.func.attr}(...) with no config="  # type: ignore[union-attr]
        for call in constructions
        if not any(kw.arg == "config" for kw in call.keywords)
    ]

    assert not offenders, (
        "every boto3 client in the object-store path must carry an explicit "
        "botocore Config with connect/read timeouts and a bounded retry policy "
        "(BUG-286 — an unbounded client wedged a demo-app worker for 70+ "
        "minutes as BUG-284). Offenders:\n  " + "\n  ".join(offenders)
    )


def test_the_gate_would_catch_the_original_bug() -> None:
    """Self-test: the detector must flag the exact line BUG-286 was filed on.

    A structural gate that silently matches nothing is worse than no gate — it
    reports green forever. This pins that the matcher fires on the regression it
    exists for, and stays quiet on the fixed form.
    """
    buggy = ast.parse('import boto3\ndef client():\n    return boto3.client("s3")\n')
    fixed = ast.parse(
        "import boto3\n"
        "def client():\n"
        '    return boto3.client("s3", config=client_config())\n'
    )

    (buggy_call,) = _boto3_constructions(buggy)
    (fixed_call,) = _boto3_constructions(fixed)

    assert not any(kw.arg == "config" for kw in buggy_call.keywords)
    assert any(kw.arg == "config" for kw in fixed_call.keywords)


def test_no_other_core_module_constructs_a_boto3_client() -> None:
    """The audit the sprint brief asked for ("apply to EVERY cached client
    construction — audit for siblings"), kept true by a gate rather than by a
    one-time reading of the tree.

    Redundant with the import-locality gate today, and deliberately so: that one
    is framed as "a file-only install must not import boto3", and a future
    relaxation of it for some unrelated reason must not quietly re-open the
    unbounded-client hole.
    """
    offenders: list[str] = []

    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        if py_file == _S3_BACKEND:
            continue
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for call in _boto3_constructions(tree):
            offenders.append(
                f"{py_file.relative_to(_REPO_ROOT)}:{call.lineno}: "
                f"boto3.{call.func.attr}(...)"  # type: ignore[union-attr]
            )

    assert not offenders, (
        "storage/_s3.py is the single client-construction site in core "
        "(ADR-079 + BUG-286). A client built elsewhere gets neither the shared "
        "timeout Config nor the error-translation layer. Offenders:\n  "
        + "\n  ".join(offenders)
    )
