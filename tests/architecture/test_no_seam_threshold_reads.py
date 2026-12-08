"""Phase A — AST-walk build-fail gate forbidding seam reads of
``self.config.confidence_threshold`` and ``self.config.q_head_threshold``.

Per the matrix Wave 1A annotation (Bucket 2): the orchestrator already
reads these thresholds from the bundle copy
(``self.bundle.confidence_threshold`` / ``self.bundle.q_head_threshold``),
which is canonical. The seam-class duplicates on
``_ZeroLLMExtractorBase`` are scheduled for deletion in the
kgspin-interface companion sprint — but only safely once kgspin-core
asserts no reader survives.

This gate ratchets — once cleaned, regressions fail CI.
"""

from __future__ import annotations

import ast
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src" / "kgspin_core"


_FORBIDDEN_ATTRS = {"confidence_threshold", "q_head_threshold"}


class _ConfigThresholdReadVisitor(ast.NodeVisitor):
    """Detects ``self.config.<forbidden_attr>`` reads."""

    def __init__(self) -> None:
        self.offenders: list[tuple[int, str]] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _FORBIDDEN_ATTRS:
            inner = node.value
            if (
                isinstance(inner, ast.Attribute)
                and inner.attr == "config"
                and isinstance(inner.value, ast.Name)
                and inner.value.id == "self"
            ):
                self.offenders.append(
                    (node.lineno, ast.unparse(node))
                )
        self.generic_visit(node)


def test_no_self_config_threshold_reads() -> None:
    """No ``self.config.confidence_threshold`` or
    ``self.config.q_head_threshold`` reads remain in ``src/kgspin_core/``."""
    offenders: list[str] = []
    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        visitor = _ConfigThresholdReadVisitor()
        visitor.visit(tree)
        for lineno, expr in visitor.offenders:
            offenders.append(
                f"{py_file.relative_to(_REPO_ROOT)}:{lineno}: {expr}"
            )

    assert not offenders, (
        "Phase A Bucket-2 cleanup gate failed — the following sites read "
        "thresholds from the seam (``self.config.X``). Per matrix Wave 1A: "
        "the bundle copy (``self.bundle.confidence_threshold`` / "
        "``self.bundle.q_head_threshold``) is canonical; the seam-class "
        "duplicates are scheduled for deletion. Migrate to the bundle "
        "before kgspin-interface drops the seam attributes:\n"
        + "\n".join(offenders)
    )


def test_gate_detects_synthetic_violation() -> None:
    """Self-test the AST visitor — synthetic ``self.config.confidence_threshold``
    is flagged."""
    src = "x = self.config.confidence_threshold\n"
    tree = ast.parse(src)
    visitor = _ConfigThresholdReadVisitor()
    visitor.visit(tree)
    assert len(visitor.offenders) == 1


def test_gate_ignores_self_bundle_reads() -> None:
    """Self-test the AST visitor — ``self.bundle.confidence_threshold``
    is NOT flagged (the bundle copy is canonical)."""
    src = "x = self.bundle.confidence_threshold\n"
    tree = ast.parse(src)
    visitor = _ConfigThresholdReadVisitor()
    visitor.visit(tree)
    assert visitor.offenders == []
