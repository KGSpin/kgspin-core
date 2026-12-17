"""kgspin-core's package classifiers claim only what holds: the Python versions are the ones CI runs, the licence is
the one the package declares, and no Windows support is claimed."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _classifiers() -> list[str]:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["classifiers"]


def test_the_python_versions_claimed_are_the_ones_ci_runs():
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    tested = set(re.findall(r'python-version:\s*"(3\.\d+)"', ci))
    claimed = {c.rsplit(" :: ", 1)[1] for c in _classifiers()
               if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)}
    assert claimed and claimed == tested


def test_the_licence_claimed_is_the_one_declared():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == {"text": "Apache-2.0"}
    head = " ".join((REPO / "LICENSE").read_text(encoding="utf-8").split()[:4])
    assert head == "Apache License Version 2.0,"
    assert [c for c in _classifiers() if c.startswith("License ::")] == [
        "License :: OSI Approved :: Apache Software License"]


def test_no_windows_support_is_claimed():
    systems = [c for c in _classifiers() if c.startswith("Operating System ::")]
    assert systems == ["Operating System :: MacOS", "Operating System :: POSIX :: Linux"]
