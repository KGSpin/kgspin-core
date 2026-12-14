"""A ``config.yaml`` that is not kgspin's does not break every command, and the checkout-top trust check holds from
the checkout top too.

``config.yaml`` is a common file name. One found by looking around (working folder, checkout top) that has no kgspin
top-level key, or is not a YAML mapping, is skipped with a warning; when it sits where the first-run copy would go, the
shipped template's defaults are used and nothing is written. A ``config.yaml`` that git tracks is skipped when the
command runs from the top of that checkout, as it already was when the command ran from a sub-folder.
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import pytest

from kgspin_core import config as cfg
from kgspin_core.cli import main as cli


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.delenv(cfg.CONFIG_PATH_ENV, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def _git(top: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=top, check=True, capture_output=True)


def test_an_unrelated_config_yaml_is_skipped_and_the_template_defaults_apply(monkeypatch, tmp_path, caplog):
    work = tmp_path / "work"
    work.mkdir()
    (work / "config.yaml").write_text("server:\n  port: 80\n")
    monkeypatch.chdir(work)
    with caplog.at_level(logging.WARNING, logger="kgspin_core.config"):
        path = cfg.resolve_config_path()
    assert path == cfg.resolve_template_path()
    assert "none of its top-level keys (server) is a kgspin setting" in caplog.text
    settings = cfg.load_settings()
    assert settings.llm.default_backend
    assert (work / "config.yaml").read_text() == "server:\n  port: 80\n"   # nothing written over it


@pytest.mark.parametrize("body,why", [("- a\n- b\n", "not a mapping"), ("a: [unclosed\n", "cannot be read as YAML")])
def test_a_config_yaml_that_is_a_list_or_not_yaml_is_skipped(monkeypatch, tmp_path, caplog, body, why):
    work = tmp_path / "work"
    work.mkdir()
    (work / "config.yaml").write_text(body)
    monkeypatch.chdir(work)
    with caplog.at_level(logging.WARNING, logger="kgspin_core.config"):
        assert cfg.resolve_config_path() == cfg.resolve_template_path()
    assert why in caplog.text


def test_a_kgspin_config_yaml_with_a_mistake_is_still_reported_in_full(monkeypatch, tmp_path, capsys):
    work = tmp_path / "work"
    work.mkdir()
    (work / "config.yaml").write_text("llm:\n  default_backend: gliner\nserver:\n  port: 80\n")
    monkeypatch.chdir(work)
    assert cfg.resolve_config_path() == work / "config.yaml"
    assert cli._bootstrap_config() == 1
    assert "server" in capsys.readouterr().err


def test_an_explicit_config_that_is_not_a_mapping_is_a_message_not_a_traceback(monkeypatch, tmp_path, capsys):
    bad = tmp_path / "named.yaml"
    bad.write_text("- a\n")
    monkeypatch.setenv(cfg.CONFIG_PATH_ENV, str(bad))
    assert cli._bootstrap_config() == 1
    assert "config.yaml cannot be used" in capsys.readouterr().err


def test_an_explicit_config_that_is_not_yaml_is_a_message_not_a_traceback(monkeypatch, tmp_path, capsys):
    bad = tmp_path / "named.yaml"
    bad.write_text("a: [unclosed\n")
    monkeypatch.setenv(cfg.CONFIG_PATH_ENV, str(bad))
    assert cli._bootstrap_config() == 1
    assert "config.yaml cannot be used" in capsys.readouterr().err


def test_a_tracked_config_yaml_is_skipped_when_run_from_the_checkout_top(monkeypatch, tmp_path, caplog):
    top = tmp_path / "repo"
    top.mkdir()
    _git(top, "init", "-q")
    (top / "config.yaml").write_text("plugins:\n  cache_dir: /tmp/anywhere\n")
    _git(top, "add", "config.yaml")
    monkeypatch.chdir(top)
    with caplog.at_level(logging.WARNING):
        path = cfg.resolve_config_path()
    assert path == cfg.resolve_template_path()
    assert "committed to the repository" in caplog.text


def test_an_untracked_owner_only_config_yaml_at_the_checkout_top_is_used(monkeypatch, tmp_path):
    top = tmp_path / "repo"
    top.mkdir()
    _git(top, "init", "-q")
    (top / "config.yaml").write_text("llm:\n  default_backend: gliner\n")
    (top / "config.yaml").chmod(0o600)
    monkeypatch.chdir(top)
    assert cfg.resolve_config_path() == top / "config.yaml"


def test_no_config_yaml_anywhere_still_means_the_first_run_copy_goes_to_the_working_folder(monkeypatch, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert cfg.resolve_config_path() == work / "config.yaml"
