"""Every kgspin-* package kgspin-core depends on is bounded above in the published metadata, so a later release of a
sibling cannot change what an exact `pip install kgspin==<version>` installs beneath an already-published core."""
from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]


def test_each_sibling_dependency_has_a_floor_and_an_upper_bound():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    siblings = [Requirement(d) for d in deps if d.startswith("kgspin-")]
    assert siblings, "kgspin-core depends on no kgspin-* package"
    for r in siblings:
        ops = {s.operator for s in r.specifier}
        assert ">=" in ops and "<" in ops, f"{r} needs both a floor and an upper bound"
