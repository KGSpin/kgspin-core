"""``get_gliner_tool`` hands each caller the tool for the model it asked for. A later request for another model,
revision or device gets its own tool, not whichever tool was built first; callers asking at once for one model get one
tool; and a model that failed to load does not block a load of another revision. No model is loaded: a tool loads
lazily, and the loads below use fakes."""
from __future__ import annotations

import sys
import threading
import time
import types

import pytest

import kgspin_core.tools.gliner_tool as gt
from kgspin_core.tools import model_loading as ml


@pytest.fixture(autouse=True)
def _no_tools_yet(monkeypatch):
    """Each test starts with no tool built, on the default backend, and the process's tools are restored afterwards."""
    monkeypatch.setattr(gt, "_GLINER_TOOLS", {}, raising=False)
    monkeypatch.delenv(gt.BACKEND_ENV, raising=False)
    ml.reset_load_state()
    yield
    ml.reset_load_state()


def test_a_second_model_gets_its_own_tool():
    first = gt.get_gliner_tool(model_name="acme/first", revision="r1")
    second = gt.get_gliner_tool(model_name="acme/second", revision="r1")
    assert first.model_name == "acme/first"
    assert second.model_name == "acme/second"
    assert gt.get_gliner_tool(model_name="acme/first", revision="r1") is first


def test_a_second_revision_gets_its_own_tool():
    r1 = gt.get_gliner_tool(model_name="acme/first", revision="r1")
    r2 = gt.get_gliner_tool(model_name="acme/first", revision="r2")
    assert (r1.revision, r2.revision) == ("r1", "r2")
    assert gt.get_gliner_tool(model_name="acme/first", revision="r1") is r1


def test_a_second_device_gets_its_own_tool():
    cpu = gt.get_gliner_tool(model_name="acme/first", revision="r1", device="cpu")
    other = gt.get_gliner_tool(model_name="acme/first", revision="r1", device="mps")
    assert (cpu.device, other.device) == ("cpu", "mps")


def test_no_device_on_the_cpu_backend_is_the_cpu_tool():
    """On ``torch-cpu`` a tool given no device runs on the CPU, so None and "cpu" are one tool."""
    unset = gt.get_gliner_tool(model_name="acme/first", revision="r1")
    assert gt.get_gliner_tool(model_name="acme/first", revision="r1", device="cpu") is unset
    assert unset.device == "cpu"


def test_no_device_on_the_mps_backend_stays_its_own_tool(monkeypatch):
    """On ``torch-mps``, no device means "MPS when available"; that is not the same request as "cpu" or "mps"."""
    monkeypatch.setenv(gt.BACKEND_ENV, "torch-mps")
    unset = gt.get_gliner_tool(model_name="acme/first", revision="r1")
    assert unset.device is None
    assert gt.get_gliner_tool(model_name="acme/first", revision="r1", device="cpu") is not unset
    assert gt.get_gliner_tool(model_name="acme/first", revision="r1", device="mps") is not unset


def test_a_model_and_a_revision_must_be_named():
    with pytest.raises(TypeError):
        gt.get_gliner_tool()
    with pytest.raises(TypeError):
        gt.get_gliner_tool("acme/first")


def test_the_placement_check_reads_the_tool_of_the_model_the_step_names():
    """Another model's tool, placed or not, says nothing about the named one."""
    from kgspin_core.execution.detector_placement import detector_backend
    from kgspin_core.provenance.models_ran import stepping
    other = gt.get_gliner_tool("acme/other", "r1")
    other.effective_backend = "torch-cpu"
    step = types.SimpleNamespace(label="detect_entities", knobs={"models": {"gliner": ["acme/first@r1"]}})
    with stepping(step):
        backend, why = detector_backend("gliner")
        assert backend is None and "no tool was constructed for acme/first@r1" in why
        named = gt.get_gliner_tool("acme/first", "r1")
        assert detector_backend("gliner")[0] is None, "built, and not placed yet"
        named.effective_backend = "torch-cpu"
        assert detector_backend("gliner") == ("torch-cpu", "")
    assert gt.resident_tool("acme/first", "r1") is named and gt.resident_tool("acme/first", "r2") is None


def test_callers_asking_at_once_for_one_model_get_one_tool(monkeypatch):
    built = []

    class SlowTool:
        def __init__(self, *named, **kw):
            built.append((named, kw))
            time.sleep(0.05)    # widens the window between "not there yet" and "stored"

    monkeypatch.setattr(gt, "GLiNERTool", SlowTool)
    callers = 8
    start = threading.Barrier(callers)
    got = [None] * callers

    def ask(i):
        start.wait()
        got[i] = gt.get_gliner_tool(model_name="acme/first", revision="r1")

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(callers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1
    assert all(tool is got[0] for tool in got) and got[0] is not None


def test_a_failed_load_does_not_block_another_revision(monkeypatch):
    loads = []

    class FakeGLiNER:
        @classmethod
        def from_pretrained(cls, name, **kw):
            loads.append(kw.get("revision"))
            if kw.get("revision") == "broken":
                raise OSError("the weights at this revision are corrupt")
            return types.SimpleNamespace(to=lambda device: "loaded")

    monkeypatch.setitem(sys.modules, "gliner", types.SimpleNamespace(GLiNER=FakeGLiNER))
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name, revision=None: "/cache/acme")
    monkeypatch.setattr(ml, "assert_no_remote_code", lambda *a, **k: None)
    monkeypatch.setattr(gt.GLiNERTool, "_check_gliner_available", lambda self: True)

    broken = gt.get_gliner_tool(model_name="acme/first", revision="broken")
    with pytest.raises(ml.ModelUnavailable):
        broken._load_model()
    good = gt.get_gliner_tool(model_name="acme/first", revision="good")
    assert good._load_model() == "loaded"
    # the same model and revision is not tried again: the remembered failure is raised
    with pytest.raises(ml.ModelUnavailable):
        broken._load_model()
    assert loads == ["broken", "good"]


def test_the_failed_load_memory_is_kept_per_model_and_revision(monkeypatch):
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name, revision=None: "/cache/acme")
    calls = []

    def failing():
        calls.append("failing")
        raise OSError("refused")

    def loading():
        calls.append("loading")
        return "model"

    with pytest.raises(ml.ModelUnavailable) as first:
        ml.load_offline_first("acme/m", failing, kind="gliner", revision="r1")
    assert ml.load_offline_first("acme/m", loading, kind="gliner", revision="r2") == "model"
    assert ml.load_offline_first("acme/m", loading, kind="gliner") == "model"
    with pytest.raises(ml.ModelUnavailable) as again:
        ml.load_offline_first("acme/m", loading, kind="gliner", revision="r1")
    assert again.value is first.value
    assert calls == ["failing", "loading", "loading"]
