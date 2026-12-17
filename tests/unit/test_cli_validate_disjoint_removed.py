"""The example-disjointness check is removed: the `kgspin validate-disjoint` command and its library function.

It read only an earlier bundle layout (`types.<T>.subtypes`, `relationship_patterns`, `entity_stoplist`, ...), so on
a current bundle it scanned no field and reported success. Neither the command nor the module is offered.
"""
from __future__ import annotations

import importlib.util
import shutil

import pytest

from kgspin_core.cli import commands
from kgspin_core.cli.main import _build_parser, main


@pytest.fixture(autouse=True)
def _config(tmp_path, monkeypatch):
    from kgspin_core.config import CONFIG_PATH_ENV, resolve_template_path

    config = tmp_path / "config.yaml"
    shutil.copy(resolve_template_path(), config)
    monkeypatch.setenv(CONFIG_PATH_ENV, str(config))
    monkeypatch.setenv("KGSPIN_DATA_ROOT", str(tmp_path / "data-root"))


def test_the_command_is_refused_as_unknown(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["validate-disjoint", "bundle.yaml", "eval.json", "--compiled-artifact", "bundle.json"])
    assert exc.value.code == 2
    assert "invalid choice: 'validate-disjoint'" in capsys.readouterr().err


def test_no_command_names_it():
    assert not hasattr(commands, "cmd_validate_disjoint")
    assert "validate-disjoint" not in _build_parser().format_help()


@pytest.mark.parametrize("module", ["kgspin_core.execution.disjointness_gate",
                                    "kgspin_core.execution.entity_alias_matching"])
def test_the_library_check_is_gone(module):
    assert importlib.util.find_spec(module) is None


def test_the_normalizer_stays():
    from kgspin_core.execution import eval_disjointness_normalize as normalizer

    assert normalizer.normalize("Lorem  Ipsum, Inc.") == "lorem ipsum inc"
