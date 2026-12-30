"""The extraction runner reads its flow from --flow-dir only.

Before, a run with no --flow-dir (or with a --flow-dir lacking the flow) fell back to the older copies in
tests/fixtures/flows/ without saying so. Now no --flow-dir stops the run (exit 2) naming the option, before any
model loads, and a --flow-dir without the flow stops naming the folders searched.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from tests._starting_values import with_starting_values
from tests.fixtures.unread_levers.synthetic import build_artifact

REPO = Path(__file__).resolve().parents[2]


class _Compiled(Exception):
    pass


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("KGSPIN_DATA_ROOT", str(tmp_path / "data-root"))
    spec = importlib.util.spec_from_file_location("_t_run_extract_flow_dir", REPO / "scripts/spec/run_extract.py")
    rx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rx)
    compiled = []

    def compile_flow_file(path):
        compiled.append(Path(path))
        raise _Compiled(str(path))
    monkeypatch.setattr(rx, "compile_flow_file", compile_flow_file)
    (tmp_path / "b.json").write_text(json.dumps(with_starting_values(build_artifact())))
    (tmp_path / "doc.txt").write_text("Lorem sells ipsum.")

    def _run(*extra):
        return rx.main(["--native", str(tmp_path / "b.json"), "--path", str(tmp_path / "doc.txt"), "--no-protagonist",
                        "--out", str(tmp_path / "out"), "--flow", "fan_out_rapid", *extra])
    _run.compiled = compiled
    return _run


def test_no_flow_dir_stops_the_run_naming_the_option(run, capsys):
    assert run() == 2
    assert "no --flow-dir" in capsys.readouterr().err
    assert run.compiled == []


def test_a_flow_dir_without_the_flow_stops_naming_the_folder(run, tmp_path):
    empty = tmp_path / "flows"
    empty.mkdir()
    with pytest.raises(SystemExit, match="no fan_out_rapid.FLOW.yaml in --flow-dir .*flows"):
        run("--flow-dir", str(empty))
    assert run.compiled == []


def test_the_flow_is_read_from_the_flow_dir(run, tmp_path):
    flows = tmp_path / "flows"
    flows.mkdir()
    (flows / "fan_out_rapid.FLOW.yaml").write_text("{}")
    with pytest.raises(_Compiled):
        run("--flow-dir", str(flows))
    assert run.compiled == [flows / "fan_out_rapid.FLOW.yaml"]
