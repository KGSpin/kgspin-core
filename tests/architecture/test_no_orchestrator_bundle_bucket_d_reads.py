"""Phase B Task 2 — AST-walk build-fail gate forbidding orchestrator reads
of the remaining Bucket-D dead-wood candidate.

Phase D deleted ``inference_rules``, ``predicate_constraints``, and
``passive_harvest`` outright; the only Bucket-D field still standing
is ``sieve_registry`` (its registry-init seam migration is queued as
a follow-on sprint). This gate continues to forbid NEW orchestrator
reads via direct ``<X>.bundle.sieve_registry`` access.

This is the verbatim sibling of
``test_no_orchestrator_bundle_linguistic_schema_read.py``.

Allowlist
---------
- ``_bundle_types.py`` — dataclass field declarations + serialization
  round-trip writers.
- ``_post_dispatch.py`` — pre-existing ``bundle.sieve_registry``
  readers are allowlisted as a follow-on seam-migration target.
  Documented in the Phase B dev-report.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_EXEC_DIR = _REPO_ROOT / "src" / "kgspin_core" / "execution"

_BUCKET_D_FIELDS: frozenset[str] = frozenset(
    {
        "sieve_registry",
    }
)

# Files allowlisted to read Bucket-D bundle fields. Adding to this set
# requires a sprint-plan note explaining the migration timeline (Phase
# D / Wave 1C is the canonical home for physical deletion).
_ALLOWLIST_FILENAMES: frozenset[str] = frozenset(
    {
        "_bundle_types.py",     # dataclass declarations + round-trip
        "_post_dispatch.py",    # pre-existing sieve_registry init —
                                # Phase D / Wave 1C follow-up to migrate
                                # to a seam-side factory.
    }
)


class _BundleBucketDReadVisitor(ast.NodeVisitor):
    """Detects ``<X>.bundle.<bucket_d_field>`` direct attribute reads."""

    def __init__(self) -> None:
        self.offenders: list[tuple[int, str]] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _BUCKET_D_FIELDS:
            tail = self._tail_name(node.value)
            if tail == "bundle":
                self.offenders.append((node.lineno, ast.unparse(node)))
        self.generic_visit(node)

    @staticmethod
    def _tail_name(value: ast.AST) -> str | None:
        if isinstance(value, ast.Name):
            return value.id
        if isinstance(value, ast.Attribute):
            return value.attr
        return None


def test_no_orchestrator_bundle_bucket_d_reads() -> None:
    """Walk every ``.py`` file under ``src/kgspin_core/execution/`` and
    fail if any non-allowlisted file reads ``X.bundle.<bucket_d_field>``.

    The four Bucket-D fields are slated for deletion in Phase D /
    Wave 1C. New readers in the orchestrator block that scope and
    must be redirected to the seam or refactored away."""
    offenders: list[str] = []
    for py_file in sorted(_EXEC_DIR.rglob("*.py")):
        if py_file.name in _ALLOWLIST_FILENAMES:
            continue
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        visitor = _BundleBucketDReadVisitor()
        visitor.visit(tree)
        for lineno, expr in visitor.offenders:
            offenders.append(
                f"{py_file.relative_to(_REPO_ROOT)}:{lineno}: {expr}"
            )

    assert not offenders, (
        "Phase B Bucket-D architectural gate failed — the following sites "
        "read a Bucket-D field directly from the bundle. Per the matrix "
        "gap analysis these fields are dead-wood candidates queued for "
        "Phase D / Wave 1C deletion. NEW reads are forbidden; migrate to "
        "the seam or refactor the dependency away:\n"
        + "\n".join(offenders)
    )


@pytest.mark.parametrize(
    "field_name",
    sorted(_BUCKET_D_FIELDS),
)
def test_gate_detects_synthetic_violation(field_name: str) -> None:
    """Self-test the AST visitor — a synthetic
    ``self.bundle.<bucket_d_field>`` expression is flagged for each
    forbidden attr."""
    src = f"x = self.bundle.{field_name}\n"
    tree = ast.parse(src)
    visitor = _BundleBucketDReadVisitor()
    visitor.visit(tree)
    assert len(visitor.offenders) == 1, (
        f"visitor must flag self.bundle.{field_name}; got: "
        f"{visitor.offenders}"
    )


def test_gate_does_not_flag_unrelated_bundle_reads() -> None:
    """Negative self-test — confirm the visitor does NOT flag bundle
    reads outside the Bucket-D set (e.g. ``confidence_threshold``,
    ``q_head_threshold``, ``linguistic_schema``)."""
    src = (
        "a = self.bundle.confidence_threshold\n"
        "b = self.bundle.q_head_threshold\n"
        "c = self.bundle.linguistic_schema\n"
        "d = self.bundle.entity_fingerprints\n"
    )
    tree = ast.parse(src)
    visitor = _BundleBucketDReadVisitor()
    visitor.visit(tree)
    assert visitor.offenders == [], (
        f"visitor narrowed to Bucket D should not flag non-Bucket-D "
        f"reads; got: {visitor.offenders}"
    )


def test_gate_handles_plain_bundle_variable() -> None:
    """Self-test — the gate flags ``bundle.<bucket_d>`` even when
    accessed via a local variable (not just ``self.bundle.<bucket_d>``).
    This mirrors how ``_post_dispatch.py`` reads ``bundle.sieve_registry``
    after a ``bundle = kge.bundle`` rebinding."""
    src = "bundle = obj.bundle\nx = bundle.sieve_registry\n"
    tree = ast.parse(src)
    visitor = _BundleBucketDReadVisitor()
    visitor.visit(tree)
    assert len(visitor.offenders) == 1, (
        f"visitor must flag plain bundle.sieve_registry; got: "
        f"{visitor.offenders}"
    )
