"""The trace files named in the environment may be written with ``~``: it is the home folder, not a folder named
"~" in the working directory."""
from kgspin_core.execution import _candidate_trace as ct
from kgspin_core.execution import _diagnostic_logger as dl


def test_trace_paths_expand_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for module, var, name in ((ct, "KGSPIN_CANDIDATE_TRACE_PATH", "cand.jsonl"),
                              (dl, "KGSPIN_FANOUT_DIAGNOSTIC_PATH", "fan.jsonl")):
        monkeypatch.setattr(module, "_handle", None)
        monkeypatch.setenv(var, f"~/{name}")
        handle = module._open_handle()
        try:
            assert (tmp_path / name).exists()
            assert not (tmp_path / "~").exists()
        finally:
            handle.close()
            monkeypatch.setattr(module, "_handle", None)


def test_targets_path_expands_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "targets.json").write_text('[{"subject": "Lorem", "object": "Ipsum", "predicate": "supplies"}]')
    monkeypatch.setenv("KGSPIN_CANDIDATE_TRACE_TARGETS", "~/targets.json")
    monkeypatch.setattr(ct, "_targets_loaded", False)
    monkeypatch.setattr(ct, "_targets_cache", None)
    assert ct._targets() == [{"subject": "lorem", "object": "ipsum", "predicate": "supplies"}]
