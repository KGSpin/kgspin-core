"""The built wheel, installed (not editable) by uv and by pip, loads the pinned spaCy pipeline through the engine's
one loader.

An installed wheel has no uv.lock beside it, so the loader must prove the model is the pinned archive some other
way: pip records the hash it checked (direct_url.json), uv records none and the engine checks the installed files
against a kept, hash-checked copy of the archive. This test runs both, end to end, in fresh virtual environments.

It needs the network (PyPI for the engine's light dependencies, GitHub for the 13 MB pipeline archive) and uv on
PATH, so it runs only with ``KGSPIN_WHEEL_INSTALL_TEST=1``; CI's architecture-guards job sets it. Only the
dependencies the loader imports are installed (no torch, no other model).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Optional

import pytest

REPO = Path(__file__).resolve().parents[2]
MODEL = "en-core-web-sm"
#: what the loader imports, by distribution name; the version specs are read from the engine's own pyproject
LIGHT_DEPS = ("kgspin-interface", "kgspin-errors", "pydantic", "pydantic-settings", "pyyaml", "numpy", "requests")

pytestmark = pytest.mark.skipif(
    os.environ.get("KGSPIN_WHEEL_INSTALL_TEST") != "1" or shutil.which("uv") is None,
    reason="installs the built wheel into fresh venvs over the network: set KGSPIN_WHEEL_INSTALL_TEST=1 "
           "(needs uv on PATH, PyPI and GitHub)")

LOAD = r'''
import json, sys
from kgspin_core.execution import ner_models as nm
p = json.loads(sys.argv[1])
entry = nm.NerModelEntry(name=p["name"], version=p["version"], artifact_sha256=p["sha256"],
                         artifact_url=p["url"], language="en", roles=("syntax", "ner"), load_overrides={},
                         overrides_sha256=nm.canonical_overrides_sha256({}), license="MIT",
                         attribution_notice="", label_set=(), label_map={})
out = {"engine": nm.__file__}
try:
    if sys.argv[2] == "fetch":
        nm.fetch_archive(entry)
    nlp = nm._REGISTRY.load(entry)
    out["loaded"] = [t.text for t in nlp("Acme Corp hired Jane Doe.")]
except nm.NerModelRefusal as exc:
    out["refused"] = exc.reason_code
    out["message"] = str(exc)
print(json.dumps(out))
'''


def _lock_pins() -> dict:
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    pkgs = {p["name"]: p for p in lock["package"]}
    model = pkgs[MODEL]
    return {"name": MODEL.replace("-", "_"), "version": model["version"], "url": model["source"]["url"],
            "sha256": model["wheels"][0]["hash"].split(":", 1)[1], "spacy": pkgs["spacy"]["version"]}


def _light_specs(pyproject: Optional[dict] = None) -> list:
    """The install specs of the loader's dependencies, from the engine's pyproject. A sibling that
    ``[tool.uv.sources]`` pins to a git commit (``rev``, not a release ``tag``) is not on PyPI at the version the
    requirement names, so it installs from that git url at that full sha (a direct reference); every other
    dependency installs by its version spec, as it does with a tag pin."""
    if pyproject is None:
        pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    want = []
    for d in deps:
        name = d.split(";")[0].strip()
        base = name.split("[")[0]
        for op in ("==", ">=", "<=", "~=", "<", ">", "!="):
            base = base.split(op)[0]
        base = base.strip()
        if base.lower() not in LIGHT_DEPS:
            continue
        source = sources.get(base, {})
        if source.get("rev") and not source.get("tag"):
            want.append(f"{base} @ git+{source['git']}@{source['rev']}")
        else:
            want.append(name)
    return want


def _run(cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    assert r.returncode == 0, f"{cmd}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    return r


@pytest.fixture(scope="module")
def wheel(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("dist")
    _run(["uv", "build", "--wheel", "--out-dir", out, REPO])
    (whl,) = out.glob("kgspin_core-*.whl")
    return whl


def _load(python: Path, tmp: Path, mode: str) -> dict:
    root = tmp / "data-root"
    root.mkdir(mode=0o700, exist_ok=True)
    script = tmp / "load_model.py"
    script.write_text(LOAD, encoding="utf-8")
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp), "KGSPIN_DATA_ROOT": str(root)}
    r = _run([python, "-I", script, json.dumps(_lock_pins()), mode], env=env, cwd=tmp)
    return json.loads(r.stdout.strip().splitlines()[-1])


def _assert_installed_from_the_wheel(res: dict, venv: Path) -> None:
    assert Path(res["engine"]).resolve().is_relative_to(venv.resolve()), res["engine"]


def test_uv_install_is_refused_with_a_working_fix_then_loads_from_the_kept_archive(wheel, tmp_path):
    pins = _lock_pins()
    venv = tmp_path / "uv-venv"
    _run(["uv", "venv", "--python", sys.executable, venv])
    py = venv / "bin" / "python"
    _run(["uv", "pip", "install", "--python", py, "--no-deps", wheel])
    _run(["uv", "pip", "install", "--python", py, f"spacy=={pins['spacy']}", *_light_specs()])
    _run(["uv", "pip", "install", "--python", py, "--no-deps", f"{pins['url']}#sha256={pins['sha256']}"])
    direct = json.loads(next((venv / "lib").glob("python3.*/site-packages/en_core_web_sm-*.dist-info"))
                        .joinpath("direct_url.json").read_text(encoding="utf-8"))
    assert direct.get("archive_info") == {}, "uv now records the hash; this test's premise changed"

    first = _load(py, tmp_path, "load")
    _assert_installed_from_the_wheel(first, venv)
    assert first.get("refused") == "artifact_hash_mismatch", first
    assert "--allow-model-download" in first["message"] and "curl -fL" in first["message"]

    second = _load(py, tmp_path, "fetch")
    assert second.get("loaded") == ["Acme", "Corp", "hired", "Jane", "Doe", "."], second

    third = _load(py, tmp_path, "load")  # the kept archive is reused, nothing fetched
    assert third.get("loaded"), third


def test_pip_install_loads_from_the_installer_recorded_hash(wheel, tmp_path):
    pins = _lock_pins()
    venv = tmp_path / "pip-venv"
    _run([sys.executable, "-m", "venv", venv])
    py = venv / "bin" / "python"
    _run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"])
    _run([py, "-m", "pip", "install", "-q", "--no-deps", wheel])
    _run([py, "-m", "pip", "install", "-q", f"spacy=={pins['spacy']}", *_light_specs()])
    _run([py, "-m", "pip", "install", "-q", "--no-deps", f"{pins['url']}#sha256={pins['sha256']}"])
    res = _load(py, tmp_path, "load")
    _assert_installed_from_the_wheel(res, venv)
    assert res.get("loaded") == ["Acme", "Corp", "hired", "Jane", "Doe", "."], res
    assert not (tmp_path / "data-root" / "shared" / "models" / "archives").exists()
