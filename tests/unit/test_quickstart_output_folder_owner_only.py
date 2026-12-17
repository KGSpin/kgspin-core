"""The quickstart's output folder (the extraction output of your documents), when the quickstart creates it, is
readable by you alone whatever the umask, like the data folder; a folder that already exists keeps its mode."""
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from kgspin_core import data_root

# The quickstart is the kgspin package (packaging/kgspin), installed beside the engine by
# `uv pip install -e packaging/kgspin --no-deps` (README, "Develop"). CI installs it and checks that it imports.
qs = pytest.importorskip("kgspin.quickstart", reason="the kgspin package is not installed: run "
                         "`uv pip install -e packaging/kgspin --no-deps` (README, \"Develop\")")

_REAL_RUN = subprocess.run


def _run_to_the_runner(monkeypatch, tmp_path, out):
    monkeypatch.setenv("KGSPIN_DATA_ROOT", str(tmp_path / "data-root"))
    data_root.reset_cache()
    monkeypatch.setattr(qs, "spacy_model_installed", lambda: qs.SPACY_MODEL_VERSION)
    monkeypatch.setattr(qs, "runner_path", lambda: Path(__file__))
    runner = str(Path(__file__))

    def _run(cmd, *a, **k):
        if runner in [str(c) for c in cmd]:
            return SimpleNamespace(returncode=0)
        return _REAL_RUN(cmd, *a, **k)

    monkeypatch.setattr(qs.subprocess, "run", _run)
    old = os.umask(0o002)
    try:
        assert qs.main(["--out", str(out)]) == 0
    finally:
        os.umask(old)
        data_root.reset_cache()


def test_the_output_folder_it_creates_is_owner_only_under_a_shared_group_umask(monkeypatch, tmp_path):
    out = tmp_path / "quickstart-out"
    _run_to_the_runner(monkeypatch, tmp_path, out)
    assert out.stat().st_mode & 0o777 == 0o700


def test_an_existing_output_folder_keeps_its_mode(monkeypatch, tmp_path):
    out = tmp_path / "quickstart-out"
    out.mkdir()
    out.chmod(0o755)
    _run_to_the_runner(monkeypatch, tmp_path, out)
    assert out.stat().st_mode & 0o777 == 0o755


def test_a_refused_chmod_is_reported_and_the_run_continues(monkeypatch, tmp_path, capsys):
    out = tmp_path / "quickstart-out"
    real_chmod = os.chmod

    def _refuse(path, mode, *a, **k):
        if Path(path) == out:
            raise PermissionError(1, "Operation not permitted")
        return real_chmod(path, mode, *a, **k)

    monkeypatch.setattr(qs.os, "chmod", _refuse)
    _run_to_the_runner(monkeypatch, tmp_path, out)
    assert out.is_dir()
    err = capsys.readouterr().err
    assert f"kgspin-quickstart: could not make {out} readable by you alone" in err
