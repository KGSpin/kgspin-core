"""PyPI-readiness of kgspin-core's packaging metadata.

PyPI refuses a distribution whose metadata carries a direct URL or git reference; the runner the `kgspin` meta
package calls must ship in the wheel; and an sdist built from a working copy must not carry files that git hides
only through .git/info/exclude (local tool state, private notes).
"""
from __future__ import annotations

import re

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _direct(req: str) -> bool:
    return "@" in req.split(";")[0] and ("://" in req or "git+" in req)


def test_no_direct_references_in_published_metadata():
    proj = PYPROJECT["project"]
    reqs = list(proj["dependencies"]) + [r for extra in proj.get("optional-dependencies", {}).values() for r in extra]
    assert [r for r in reqs if _direct(r)] == []
    assert "allow-direct-references" not in PYPROJECT.get("tool", {}).get("hatch", {}).get("metadata", {})


def test_uv_sync_still_installs_the_pinned_spacy_model():
    group = PYPROJECT["dependency-groups"]["spacy-model"]
    assert any(r.startswith("en-core-web-sm @ https://") and "en_core_web_sm-3.8.0" in r for r in group)
    assert "spacy-model" in PYPROJECT["tool"]["uv"]["default-groups"]


def test_the_wheel_ships_the_extraction_runner():
    fi = PYPROJECT["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert fi == {"scripts/spec/run_extract.py": "kgspin_core/_scripts/run_extract.py",
                  "config.template.yaml": "kgspin_core/config.template.yaml"}
    for src in fi:
        assert (ROOT / src).is_file(), src


def test_the_sdist_is_an_allowlist_without_local_only_files():
    only = PYPROJECT["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]
    assert not [p for p in only if p.startswith(".")], "no dot-folders (local tool state) in the sdist"
    assert "docs" not in only, "docs/ as a whole would include folders git hides only locally"
    docs = [p for p in only if p.startswith("docs/")]
    assert docs == ["docs/architecture", "docs/contracts"], docs
    for p in only:
        assert (ROOT / p).exists(), f"sdist allowlist names a missing path: {p}"
    for needed in ("src", "pyproject.toml", "README.md", "LICENSE", "NOTICE", "scripts"):
        assert needed in only


def test_sibling_sources_are_public_git_tags_not_local_paths():
    """A clone with no sibling checkouts beside it (or a project that installs core from git) must still lock."""
    sources = PYPROJECT["tool"]["uv"]["sources"]
    assert set(sources) == {"kgspin-interface", "kgspin-errors"}
    for name, src in sources.items():
        assert "path" not in src, f"{name}: a path source needs a sibling checkout to lock"
        assert src["git"] == f"https://github.com/kgspin/{name}", name
        # a release tag, or (on the experimental branch) a full commit sha: never a branch or a short ref
        pinned = src.get("tag", "").startswith("v") or re.fullmatch(r"[0-9a-f]{40}", src.get("rev", ""))
        assert pinned, f"{name}: pin a release tag or a full commit sha"
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert "editable = \"../" not in lock and "path = \"../" not in lock


def test_the_kgspin_package_installs_blueprint_and_offers_loom_with_exact_pins():
    """`pip install kgspin` brings the engine and kgspin-blueprint; `kgspin[loom]` adds kgspin-loom. Every pin exact."""
    meta = tomllib.loads((ROOT / "packaging/kgspin/pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = PYPROJECT["project"]["version"]
    assert meta["version"] == version
    assert meta["dependencies"] == [f"kgspin-core=={version}", "kgspin-blueprint==0.2.2"]
    extras = meta["optional-dependencies"]
    assert extras["loom"] == ["kgspin-loom==0.1.1"]
    reqs = meta["dependencies"] + [r for rs in extras.values() for r in rs]
    assert [r for r in reqs if "==" not in r or _direct(r)] == []
    assert [r for r in reqs if r.startswith("kgspin-core") and not r.split("]")[-1].endswith(f"=={version}")] == []
