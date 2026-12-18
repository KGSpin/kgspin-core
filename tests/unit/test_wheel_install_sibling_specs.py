"""How the wheel-install test (tests/install, network only) names the loader's dependencies.

A sibling pinned in ``[tool.uv.sources]`` to a release tag installs by its version spec from PyPI; one pinned to a
git commit (``rev``) installs from that git url at that full sha, read from pyproject, never hard-coded.
"""

from __future__ import annotations

import importlib.util
import re
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _module():
    path = REPO / "tests" / "install" / "test_wheel_install_loads_spacy_model.py"
    spec = importlib.util.spec_from_file_location("wheel_install_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pyproject(source):
    return {"project": {"dependencies": ["kgspin-interface>=0.60.0", "kgspin-errors>=0.1.0", "pydantic>=2",
                                         "torch>=2.11"]},
            "tool": {"uv": {"sources": {
                "kgspin-interface": source,
                "kgspin-errors": {"git": "https://github.com/kgspin/kgspin-errors", "tag": "v0.1.1"}}}}}


def test_a_tag_pin_installs_by_version():
    specs = _module()._light_specs(_pyproject({"git": "https://github.com/kgspin/kgspin-interface",
                                               "tag": "v0.60.0"}))
    assert specs == ["kgspin-interface>=0.60.0", "kgspin-errors>=0.1.0", "pydantic>=2"]


def test_a_commit_pin_installs_from_git_at_that_sha():
    sha = "0123456789abcdef0123456789abcdef01234567"
    specs = _module()._light_specs(_pyproject({"git": "https://github.com/kgspin/kgspin-interface", "rev": sha}))
    assert specs == [f"kgspin-interface @ git+https://github.com/kgspin/kgspin-interface@{sha}",
                     "kgspin-errors>=0.1.0", "pydantic>=2"]


def test_this_checkout_specs_follow_its_own_pins():
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    specs = _module()._light_specs()
    for name, source in pyproject["tool"]["uv"]["sources"].items():
        named = [s for s in specs if s.startswith(name)]
        if source.get("rev"):
            assert named == [f"{name} @ git+{source['git']}@{source['rev']}"]
            assert re.fullmatch(r"[0-9a-f]{40}", source["rev"])
        else:
            assert named and "@" not in named[0]
