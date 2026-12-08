"""Phase C Task 3 — AST-walk build-fail gate forbidding compile-path
writes to the two retired PIPELINE-classified bundle fields.

Per the matrix-corrected reshape plan (§2 / Phase A + Phase C), these
two bundle fields are classified as **PIPELINE-canonical** with their
home now on ``_ZeroLLMExtractorBase`` / ``kgspin_core.constants``:

- ``linguistic_schema`` — seam-canonical via
  ``_ZeroLLMExtractorBase.linguistic_schema = "v7.1"``. Phase C (this
  sprint) retired the bundle writer at ``compile/post_process.py``.
- ``rrf_k`` — Phase A retired the bundle writer; canonical home is
  ``kgspin_core.constants.RRF_K``.

The dataclass mirror at ``_bundle_types.py`` keeps both fields through
Phase D / Wave 1C for round-trip fidelity with on-disk SCHEMA_V3
fixtures. In the interim, this gate ratchets: any new ``X.<field> = ...``
or ``X.<field> += ...`` statement in ``src/kgspin_core/compile/`` (or
defensively ``src/kgspin_core/cli/``) is forbidden.

This is the writer-side sibling of Phase B's reader-side gates
(``test_no_orchestrator_bundle_bucket_d_reads.py`` and
``test_no_orchestrator_bundle_linguistic_schema_read.py``).

Allowlist
---------
Empty. The compile path must not write either field. If a future sprint
re-introduces a writer (e.g. for INSTALLATION-Phase-2 work that needs a
distinct seam authoring surface), update the allowlist together with a
sprint-plan note explaining the migration timeline.

Known gap (out of scope for AST detection)
------------------------------------------
``setattr(bundle, "linguistic_schema", value)`` and
``setattr(bundle, "rrf_k", value)`` are NOT detected — the visitor
narrows to direct attribute assignment, which is the canonical lint
surface. Phase D / Wave 1C deletes the underlying dataclass fields,
breaking both attribute and setattr paths simultaneously.

Complementary ratchets
----------------------
- Phase B's ``KGSPIN_DEPRECATION_STRICT=1`` runtime gate catches
  deprecated *reads* at bundle-load validate time.
- This Task 3 gate catches *writes* at module-import time via AST.
- The two ratchets are complementary; both must stay green.
"""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_COMPILE_DIR = _REPO_ROOT / "src" / "kgspin_core" / "compile"
_CLI_DIR = _REPO_ROOT / "src" / "kgspin_core" / "cli"

_RETIRED_PIPELINE_FIELDS: frozenset[str] = frozenset(
    {
        "linguistic_schema",
        "rrf_k",
    }
)

# Empty allowlist by design — the compile path must not write either
# field. See module docstring for the migration-timeline contract.
_ALLOWLIST_FILENAMES: frozenset[str] = frozenset()


class _RetiredPipelineWriteVisitor(ast.NodeVisitor):
    """Detects ``<X>.<retired_field> = ...`` / ``<X>.<retired_field> += ...``
    direct attribute assignments. The right-hand side does not matter —
    any write is forbidden."""

    def __init__(self) -> None:
        self.offenders: list[tuple[int, str, str]] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._check_target(target, node.lineno)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._check_target(node.target, node.lineno)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._check_target(node.target, node.lineno)
        self.generic_visit(node)

    def _check_target(self, target: ast.AST, lineno: int) -> None:
        if isinstance(target, ast.Attribute) and target.attr in _RETIRED_PIPELINE_FIELDS:
            head = self._head_name(target.value)
            if head is not None:
                self.offenders.append((lineno, target.attr, ast.unparse(target)))

    @staticmethod
    def _head_name(value: ast.AST) -> str | None:
        if isinstance(value, ast.Name):
            return value.id
        if isinstance(value, ast.Attribute):
            return value.attr
        return None


def _walk(directory: Path) -> list[str]:
    offenders: list[str] = []
    for py_file in sorted(directory.rglob("*.py")):
        if py_file.name in _ALLOWLIST_FILENAMES:
            continue
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        visitor = _RetiredPipelineWriteVisitor()
        visitor.visit(tree)
        for lineno, field, expr in visitor.offenders:
            offenders.append(
                f"{py_file.relative_to(_REPO_ROOT)}:{lineno}: {expr}  "
                f"(retired field: {field!r})"
            )
    return offenders


def test_compile_path_has_no_writes_to_retired_pipeline_fields() -> None:
    """Walk every ``.py`` file under ``src/kgspin_core/compile/`` and
    ``src/kgspin_core/cli/`` and fail if any non-allowlisted file
    contains a write to ``X.linguistic_schema`` or ``X.rrf_k``.

    Both fields are PIPELINE-canonical with their home on the seam /
    a constant. The bundle dataclass mirror is back-compat only and is
    queued for Phase D / Wave 1C deletion. NEW writers in the compile
    path block that scope and must be redirected to the seam or
    deleted."""
    offenders: list[str] = []
    offenders.extend(_walk(_COMPILE_DIR))
    offenders.extend(_walk(_CLI_DIR))

    assert not offenders, (
        "Phase C architectural gate failed — the following sites write "
        "a retired PIPELINE field directly on the bundle. Per the matrix "
        "reshape these fields are seam-canonical or constant-canonical; "
        "writes from the compile path are forbidden. Either migrate the "
        "write to the seam (`_ZeroLLMExtractorBase`) / constant "
        "(`kgspin_core.constants`) or remove it. Phase D / Wave 1C "
        "deletes the dataclass mirror entirely:\n"
        + "\n".join(offenders)
    )


def test_gate_detects_synthetic_linguistic_schema_write() -> None:
    """Self-test — a synthetic ``bundle.linguistic_schema = "x"`` is
    flagged. The right-hand value is irrelevant; any write counts."""
    src = textwrap.dedent(
        """
        bundle.linguistic_schema = "v7.1"
        """
    )
    tree = ast.parse(src)
    visitor = _RetiredPipelineWriteVisitor()
    visitor.visit(tree)
    assert len(visitor.offenders) == 1, (
        f"visitor must flag bundle.linguistic_schema = ...; got: "
        f"{visitor.offenders}"
    )
    assert visitor.offenders[0][1] == "linguistic_schema"


def test_gate_detects_synthetic_rrf_k_write() -> None:
    """Self-test — a synthetic ``bundle.rrf_k = 60`` is flagged."""
    src = "bundle.rrf_k = 60\n"
    tree = ast.parse(src)
    visitor = _RetiredPipelineWriteVisitor()
    visitor.visit(tree)
    assert len(visitor.offenders) == 1, (
        f"visitor must flag bundle.rrf_k = ...; got: {visitor.offenders}"
    )
    assert visitor.offenders[0][1] == "rrf_k"


def test_gate_does_not_flag_unrelated_writes() -> None:
    """Negative self-test — writes to fields outside the retired set
    (e.g. ``confidence_threshold``, ``q_head_threshold``) must NOT be
    flagged. The gate is narrow by design — Phase 2 INSTALLATION work
    will likely add an INSTALLATION-side gate; this gate stays focused
    on the two retired PIPELINE fields."""
    src = textwrap.dedent(
        """
        bundle.confidence_threshold = 0.5
        bundle.q_head_threshold = 0.7
        bundle.linguistic_schema_helper = "x"
        self.bundle.entity_fingerprints = {}
        """
    )
    tree = ast.parse(src)
    visitor = _RetiredPipelineWriteVisitor()
    visitor.visit(tree)
    assert visitor.offenders == [], (
        f"visitor narrowed to retired PIPELINE fields should not flag "
        f"non-retired writes; got: {visitor.offenders}"
    )


def test_gate_does_not_flag_reads() -> None:
    """Negative self-test — *reads* of the retired fields are not
    flagged. The Phase B reader-side gates and the Phase B
    ``DeprecationWarning`` already cover the reader contract; this
    gate is writer-only."""
    src = textwrap.dedent(
        """
        x = bundle.linguistic_schema
        y = self.bundle.rrf_k
        if bundle.linguistic_schema:
            pass
        """
    )
    tree = ast.parse(src)
    visitor = _RetiredPipelineWriteVisitor()
    visitor.visit(tree)
    assert visitor.offenders == [], (
        f"visitor must not flag READS of retired PIPELINE fields; "
        f"got: {visitor.offenders}"
    )
