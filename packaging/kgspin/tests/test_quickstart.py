"""The kgspin meta package: its bundled data, its runner command, and its spaCy-model gate. No model, no network."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kgspin import quickstart as qs

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT.parents[1]


def _manifest() -> dict:
    return json.loads((qs.DATA / "MANIFEST.json").read_text(encoding="utf-8"))


def test_every_bundled_file_hashes_to_its_manifest_entry():
    m = _manifest()
    assert m["format"] == "kgspin-quickstart-data/1"
    listed = set()
    for f in m["files"]:
        p = qs.DATA / f["path"]
        assert p.is_file(), f["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == f["sha256"], f["path"]
        listed.add(f["path"])
    on_disk = {str(p.relative_to(qs.DATA)) for p in qs.DATA.rglob("*") if p.is_file()} - {"MANIFEST.json"}
    assert on_disk == listed, "a data file is not in MANIFEST.json, or the reverse"


def test_the_quickstart_inputs_are_in_the_manifest():
    paths = {f["path"] for f in _manifest()["files"]}
    for p in (qs.BUNDLE, qs.GENRE, qs.FLOW_DIR / f"{qs.FLOW}.FLOW.yaml", qs.PASSAGES / "NOTICE"):
        assert str(p.relative_to(qs.DATA)) in paths
    assert sorted(p.stem for p in qs.PASSAGES.glob("*.txt")) == [
        "gary-sinyor", "philip-pendleton-barbour", "sextus-barbour", "stiff-upper-lips"]


def test_bundled_data_equals_the_tagged_sources_when_the_siblings_are_checked_out():
    public_root = CORE.parent
    if not all((public_root / r / ".git").exists() for r in ("kgspin-blueprint", "kgspin-examples")):
        pytest.skip("kgspin-blueprint and kgspin-examples are not checked out beside kgspin-core")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "sync_data.py"), "--check",
                        "--public-root", str(public_root)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_the_spacy_pin_matches_the_packaged_flow():
    yaml = pytest.importorskip("yaml")
    named = yaml.safe_load((qs.FLOW_DIR / f"{qs.FLOW}.FLOW.yaml").read_text(encoding="utf-8"))["dependencies"]
    assert named["syntax_model"] == f"{qs.SPACY_MODEL.replace('-', '_')}@{qs.SPACY_MODEL_VERSION}"
    archive = named["model_archives"][named["syntax_model"]]
    assert (archive["url"], archive["sha256"]) == (qs.SPACY_MODEL_URL, qs.SPACY_MODEL_SHA256)


def test_the_spacy_pin_matches_core_uv_lock_when_run_from_the_repository():
    lock = CORE / "uv.lock"
    if not lock.is_file():
        pytest.skip("not in a kgspin-core checkout")
    import tomllib

    pkgs = [p for p in tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
            if (p.get("source") or {}).get("url") == qs.SPACY_MODEL_URL]
    assert pkgs, "core's uv.lock does not lock the pinned en_core_web_sm URL"
    hashes = {w["hash"] for p in pkgs for w in p.get("wheels") or ()}
    assert f"sha256:{qs.SPACY_MODEL_SHA256}" in hashes


def test_the_runner_command_names_the_bundled_inputs(tmp_path):
    cmd = qs.runner_command(tmp_path / "out", qs.PASSAGES, allow_model_download=False, python="PY")
    assert cmd[0] == "PY" and cmd[1].endswith("kgspin_core/_scripts/run_extract.py")
    assert cmd[cmd.index("--native") + 1] == str(qs.BUNDLE)
    assert cmd[cmd.index("--genre") + 1] == str(qs.GENRE)
    assert cmd[cmd.index("--flow") + 1] == "discovery_deep"
    assert cmd[cmd.index("--flow-dir") + 1] == str(qs.FLOW_DIR)
    assert cmd[cmd.index("--scenario-dir") + 1] == str(qs.PASSAGES)
    assert "--no-protagonist" in cmd
    assert "--allow-model-download" not in cmd
    assert "--allow-model-download" in qs.runner_command(tmp_path, qs.PASSAGES, True)


def test_the_spacy_install_command_checks_the_hash():
    cmd = qs.spacy_install_command("PY")
    assert cmd[:4] == ["PY", "-m", "pip", "install"]
    assert cmd[-1] == f"{qs.SPACY_MODEL_URL}#sha256={qs.SPACY_MODEL_SHA256}"


def test_a_missing_spacy_model_without_download_permission_is_refused(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(qs, "spacy_model_installed", lambda: None)
    monkeypatch.setattr(qs, "runner_path", lambda: Path(__file__))   # any existing file
    ran = []
    monkeypatch.setattr(qs.subprocess, "run", lambda *a, **_k: ran.append(a))
    assert qs.main(["--out", str(tmp_path)]) == qs.EXIT_SETUP
    assert not ran
    assert "--allow-model-download" in capsys.readouterr().err


def test_a_wrong_spacy_model_version_is_refused(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(qs, "spacy_model_installed", lambda: "3.7.1")
    monkeypatch.setattr(qs, "runner_path", lambda: Path(__file__))
    monkeypatch.setattr(qs.subprocess, "run", lambda *_a, **_k: pytest.fail("must not run"))
    assert qs.main(["--out", str(tmp_path), "--allow-model-download"]) == qs.EXIT_SETUP
    assert "3.7.1" in capsys.readouterr().err


def test_summarise_reads_runner_outputs(tmp_path):
    passages = tmp_path / "p"
    passages.mkdir()
    (passages / "a.txt").write_text("x")
    (passages / "b.txt").write_text("y")
    out = tmp_path / "o"
    out.mkdir()
    (out / "a-output.json").write_text(json.dumps({
        "admitted_entities": [{"object_id": "d:ada", "surface": "Ada"}, {"object_id": "d:london", "surface": "London"}],
        "relationships": [{"subject": "d:ada", "predicate": "born_in", "object": "d:london"}]}))
    lines = qs.summarise(out, passages)
    assert any("a " in ln and "2 entities" in ln and "1 relationships" in ln for ln in lines)
    assert "      Ada -[born_in]-> London" in lines
    assert any("b " in ln and "no output" in ln for ln in lines)
    assert lines[-1].startswith("  total: 2 entities, 1 relationships")


def test_without_pip_the_spacy_install_uses_uv(monkeypatch):
    monkeypatch.setattr(qs.importlib.util, "find_spec", lambda name: None if name == "pip" else object())
    monkeypatch.setattr(qs.shutil, "which", lambda name: "/bin/uv" if name == "uv" else None)
    cmd = qs.spacy_install_command()
    assert cmd[:3] == ["uv", "pip", "install"] and cmd[cmd.index("--python") + 1] == sys.executable
    assert cmd[-1].endswith(f"#sha256={qs.SPACY_MODEL_SHA256}")


def test_an_earlier_runs_graph_is_not_this_runs_result(monkeypatch, tmp_path, capsys):
    passages, out = tmp_path / "p", tmp_path / "o"
    passages.mkdir()
    out.mkdir()
    graph = json.dumps({"admitted_entities": [{"object_id": "d:ada", "surface": "Ada"}], "relationships": []})
    for name in ("a", "b"):
        (passages / f"{name}.txt").write_text("x")
        (out / f"{name}-output.json").write_text(graph)
    monkeypatch.setattr(qs, "spacy_model_installed", lambda: qs.SPACY_MODEL_VERSION)
    monkeypatch.setattr(qs, "runner_path", lambda: Path(__file__))

    real = subprocess.run

    def run(cmd, **k):                     # the runner writes one graph again, then fails
        if cmd[1] != str(Path(__file__)):
            return real(cmd, **k)
        written = out / "a-output.json"
        written.write_text(graph)
        os.utime(written, ns=(0, written.stat().st_mtime_ns + 1))
        return subprocess.CompletedProcess([], 5)
    monkeypatch.setattr(qs.subprocess, "run", run)
    assert qs.main(["--out", str(out), "--passages", str(passages)]) == 5
    got = capsys.readouterr()
    assert "total: 1 entities" in got.out and "no output" in got.out
    assert "failed (exit code 5)" in got.err
