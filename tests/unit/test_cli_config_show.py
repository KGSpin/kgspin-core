"""``kgspin config show``: what it prints, that it writes nothing, and the resolution line on every command."""
from __future__ import annotations

import json
import os

import pytest

from kgspin_core import data_root as dr
from kgspin_core.cli.main import main


@pytest.fixture()
def world(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    for v in ("HF_HOME", "SENTENCE_TRANSFORMERS_HOME", "TORCH_HOME", "FASTEMBED_CACHE_PATH"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.chdir(work)
    dr.reset_cache()
    return {"home": home, "work": work, "tmp": tmp_path}


def test_config_show_json_has_every_field_in_order(world, capsys):
    assert main(["config", "show", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert list(out)[:5] == ["data_root", "data_root_source", "namespace", "namespace_source", "local_file"]
    assert out["data_root"] == str(world["home"] / "kgspin-data") and out["data_root_source"] == "default"
    for key in ("plugin_cache", "named_caches", "onnx_exports", "candidate_trace", "fanout_diagnostic_trace",
                "runner_outputs", "old_cache_read"):
        assert key in out["paths"]
    assert out["paths"]["runner_outputs"]["path"] == "./kgspin-out"
    assert out["exceptions"]["extract_slot_pool"]["path"] == str(world["home"] / ".cache/kgspin-extract-slots")
    assert out["exceptions"]["quickstart_outputs"]["path"] == "./kgspin-quickstart-out"
    assert set(out["library_caches"]) >= {"HF_HOME", "SENTENCE_TRANSFORMERS_HOME", "TORCH_HOME",
                                          "FASTEMBED_CACHE_PATH", "spacy"}
    assert out["library_caches"]["HF_HOME"]["set_by"] == "library default"


def test_config_show_writes_nothing(world, capsys):
    assert main(["config", "show"]) == 0
    assert list(world["work"].iterdir()) == [] and list(world["home"].iterdir()) == []
    text = capsys.readouterr().out
    for word in ("data_root:", "data_root_source:", "namespace:", "namespace_source:", "plugin_cache:",
                 "extract_slot_pool:", "library_caches:"):
        assert word in text


def test_config_show_needs_no_settings_file_and_creates_none(world, capsys):
    """There is no settings file: with none anywhere the command answers, names none and writes nothing."""
    assert not (world["work"] / "config.yaml").exists() and not (world["home"] / ".config").exists()
    assert main(["config", "show", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "config_file" not in out["exceptions"]
    assert list(world["work"].iterdir()) == [] and list(world["home"].iterdir()) == []


def test_flags_beat_the_environment_and_overrides_are_named(world, monkeypatch, capsys):
    monkeypatch.setenv(dr.ENV_ROOT, str(world["tmp"] / "env-root"))
    monkeypatch.setenv("KGSPIN_ONNX_CACHE", str(world["tmp"] / "onnx"))
    assert main(["--data-root", str(world["tmp"] / "flag-root"), "--namespace", "feat-x",
                 "config", "show", "--json"]) == 0
    cap = capsys.readouterr()
    out = json.loads(cap.out)
    assert out["data_root"] == str(world["tmp"] / "flag-root") and out["data_root_source"] == "flag"
    assert out["namespace"] == "feat-x"
    assert out["paths"]["onnx_exports"] == {"path": str(world["tmp"] / "onnx"), "set_by": "KGSPIN_ONNX_CACHE"}
    assert out["overrides_in_effect"]["KGSPIN_ONNX_CACHE"] == str(world["tmp"] / "onnx")
    assert out["paths"]["runner_outputs"]["path"] == str(world["tmp"] / "flag-root/kgspin-core/feat-x/outputs")
    assert out["library_caches"]["HF_HOME"] == {"value": str(world["tmp"] / "flag-root/shared/models/hf"),
                                                "set_by": "kgspin"}
    assert f"kgspin data-root: {world['tmp'] / 'flag-root'} (flag) namespace: feat-x (flag)" in cap.err
    # the command exported what it resolved, for its children
    assert os.environ[dr.ENV_ROOT] == str(world["tmp"] / "flag-root")
    assert os.environ[dr.ENV_SOURCE] == "explicit"


def test_an_unusable_root_is_refused_with_its_source(world, capsys):
    assert main(["--data-root", "relative", "config", "show"]) == 4
    assert "absolute" in capsys.readouterr().err


def test_every_command_prints_the_resolution_line(world, monkeypatch, capsys):
    from kgspin_core.cli import commands
    monkeypatch.setattr(commands, "cmd_backends", lambda args: 0)
    assert main(["backends"]) == 0
    assert f"kgspin data-root: {world['home'] / 'kgspin-data'} (default) namespace: main (default)" \
        in capsys.readouterr().err
