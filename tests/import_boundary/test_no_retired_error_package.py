"""The engine neither imports nor declares the retired ``kgspin_errors`` package."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPELLINGS = ("kgspin_errors", "kgspin-errors")


def test_no_source_file_names_it() -> None:
    # A text scan, so ``importlib.import_module`` and ``__import__`` are caught too.
    offenders = [
        str(path.relative_to(REPO))
        for path in sorted((REPO / "src").rglob("*.py"))
        if any(s in path.read_text(encoding="utf-8").lower() for s in SPELLINGS)
    ]
    assert offenders == []


def test_no_pyproject_names_it() -> None:
    for rel in ("pyproject.toml", "packaging/kgspin/pyproject.toml"):
        text = (REPO / rel).read_text(encoding="utf-8").lower()
        assert not any(s in text for s in SPELLINGS), rel
