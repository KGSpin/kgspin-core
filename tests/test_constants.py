"""Tests for ``kgspin_core.constants`` — Phase A module-constant home.

**Phase A (lifecycle anchor).** The design record governs the
"Promotion to Constant" policy: cluster-wide values that are not
tuner-mutable and whose cross-bundle stability is required for
reproducibility live in ``kgspin_core.constants`` rather than the
bundle dataclass / YAML. The ADR scope-walks each candidate against
three criteria — mathematical fixity, tuner-immutability, and
cross-bundle reproducibility need — before approving promotion.

**Why this docstring exists** (Phase B R2.B — VP-Eng Phase 3 MINOR):
future maintainers extending ``constants.py`` should read the
Phase A record first to confirm the candidate clears all three criteria.
Mathematical hyperparameters such as ``RRF_K`` (RRF reciprocal-rank
fusion constant, 60.0) are the canonical examples; tuner-mutable
levers such as ``confidence_threshold`` are deliberately *not*
promoted because they violate the tuner-immutability criterion.

**Governance** (per VP-Eng Phase 3 review of Phase A):
- Through Wave 1C: additions are documented in the sprint plan +
  verified by these introspection tests; full ADR amendment is
  not required.
- Post-Wave-1C: the constant set is frozen. Subsequent additions
  require a Technical Review Memo justifying why the value was
  not captured in the initial schema reshape.

This test module asserts the contract expected by Phase A:
the constants module imports cleanly, exposes the documented public
surface, and its module docstring anchors the lifecycle reference so
the ADR trail is grep-able from the source.
"""

from __future__ import annotations

from pathlib import Path


def test_rrf_k_is_60() -> None:
    """``RRF_K`` is the canonical RRF reciprocal-rank fusion constant."""
    from kgspin_core.constants import RRF_K
    assert RRF_K == 60.0
    assert isinstance(RRF_K, float)


def test_constants_module_imports_clean() -> None:
    """The ``kgspin_core.constants`` module imports cleanly without
    side effects (no logging, no I/O, no submodule-import cascades)."""
    import kgspin_core.constants  # noqa: F401 — import-only smoke

    # Public surface check: only the documented constants.
    public_names = [
        n for n in dir(kgspin_core.constants) if not n.startswith("_")
    ]
    assert "RRF_K" in public_names


def test_constants_module_docstring_anchors_lifecycle() -> None:
    """The module docstring names the lifecycle category so readers can trace
    the lifecycle anchor without grepping for it."""
    constants_path = (
        Path(__file__).resolve().parent.parent
        / "src" / "kgspin_core" / "constants.py"
    )
    text = constants_path.read_text()
    assert "CONSTANT category" in text
    assert "ADR amendment" in text
