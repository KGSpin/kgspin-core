"""`kgspin_core.__version__` is the version pyproject.toml declares (the release workflow checks both against the
tag; this keeps them equal between releases)."""
from __future__ import annotations

import tomllib
from pathlib import Path

import kgspin_core

ROOT = Path(__file__).resolve().parents[2]


def test_the_package_version_is_the_pyproject_version():
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert kgspin_core.__version__ == declared
