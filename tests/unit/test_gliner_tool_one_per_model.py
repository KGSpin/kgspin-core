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
from kgspin_core.tools.model_loading import GLINER_DEFAULT_MODEL, GLINER_DEFAULT_REVISION


@pytest.fixture(autouse=True)
def _no_tools_yet(monkeypatch):
    """Each test starts with no tool built, on the default backend, and the process's tools are restored afterwards."""
    monkeypatch.setattr(gt, "_GLINER_TOOLS", {}, raising=False)
    monkeypatch.setattr(gt, "_gliner_tool", None)
    monkeypatch.delenv(gt.BACKEND_ENV, raising=False)
    ml.reset_load_state()
    yield
    ml.reset_load_state()


def test_a_second_model_gets_its_own_tool():
    first = gt.get_gliner_tool(model_name="acme/first")
    second = gt.get_gliner_tool(model_name="acme/second")
    assert first.model_name == "acme/first"
    assert second.model_name == "acme/second"
    assert gt.get_gliner_tool(model_name="acme/first") is first


def test_a_second_revision_gets_its_own_tool():
    r1 = gt.get_gliner_tool(model_name="acme/first", revision="r1")
    r2 = gt.get_gliner_tool(model_name="acme/first", revision="r2")
    assert (r1.revision, r2.revision) == ("r1", "r2")
    assert gt.get_gliner_tool(model_name="acme/first", revision="r1") is r1


def test_a_second_device_gets_its_own_tool():
    cpu = gt.get_gliner_tool(model_name="acme/first", device="cpu")
    other = gt.get_gliner_tool(model_name="acme/first", device="mps")
    assert (cpu.device, other.device) == ("cpu", "mps")


def test_no_device_on_the_cpu_backend_is_the_cpu_tool():
    """On ``torch-cpu`` a tool given no device runs on the CPU, so None and "cpu" are one tool."""
    unset = gt.get_gliner_tool(model_name="acme/first")
    assert gt.get_gliner_tool(model_name="acme/first", device="cpu") is unset
    assert unset.device == "cpu"


def test_no_device_on_the_mps_backend_stays_its_own_tool(monkeypatch):
    """On ``torch-mps``, no device means "MPS when available"; that is not the same request as "cpu" or "mps"."""
    monkeypatch.setenv(gt.BACKEND_ENV, "torch-mps")
    unset = gt.get_gliner_tool(model_name="acme/first")
    assert unset.device is None
    assert gt.get_gliner_tool(model_name="acme/first", device="cpu") is not unset
    assert gt.get_gliner_tool(model_name="acme/first", device="mps") is not unset


def test_the_default_request_is_the_default_model_at_its_pinned_revision():
    tool = gt.get_gliner_tool()
    assert (tool.model_name, tool.revision, tool.device) == (GLINER_DEFAULT_MODEL, GLINER_DEFAULT_REVISION, "cpu")
    assert gt.get_gliner_tool(model_name=GLINER_DEFAULT_MODEL, revision=GLINER_DEFAULT_REVISION) is tool
    assert gt.get_gliner_tool(revision="") is tool


def test_a_model_asked_for_first_does_not_become_the_default_tool():
    """The order the suite once depended on: a backend built with another model id ran first, and every later
    default request (extraction, the placement check) got that model."""
    gt.get_gliner_tool(model_name="ignored")
    default = gt.get_gliner_tool()
    assert default.model_name == GLINER_DEFAULT_MODEL
    assert gt._gliner_tool is default


def test_the_placement_check_reads_the_default_tool_only():
    gt.get_gliner_tool(model_name="acme/first")
    assert gt._gliner_tool is None
    default = gt.get_gliner_tool()
    gt.get_gliner_tool(model_name="acme/second")
    assert gt._gliner_tool is default


def test_callers_asking_at_once_for_one_model_get_one_tool(monkeypatch):
    built = []

    class SlowTool:
        def __init__(self, **kw):
            built.append(kw)
            time.sleep(0.05)    # widens the window between "not there yet" and "stored"

    monkeypatch.setattr(gt, "GLiNERTool", SlowTool)
    callers = 8
    start = threading.Barrier(callers)
    got = [None] * callers

    def ask(i):
        start.wait()
        got[i] = gt.get_gliner_tool(model_name="acme/first")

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
