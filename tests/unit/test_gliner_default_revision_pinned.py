"""GLiNER's default model loads at a pinned hub revision, as the relation model's default does.

Before, the default GLiNER checkpoint was loaded by name with no revision, so a run read whatever the hub's latest was
when the weights were first downloaded. Model-free: the hub cache and GLiNER are replaced.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from kgspin_core.tools import model_loading as ml

PINNED = "40ec419335d09393f298636f471328b722c6da9e"


@pytest.fixture(autouse=True)
def _fresh():
    ml.reset_load_state()
    yield
    ml.reset_load_state()


def _fake_gliner(monkeypatch, calls):
    class FakeGLiNER:
        @classmethod
        def from_pretrained(cls, name, **kw):
            calls.append((name, kw))
            return types.SimpleNamespace(to=lambda device: None)
    monkeypatch.setitem(sys.modules, "gliner", types.SimpleNamespace(GLiNER=FakeGLiNER))


def test_the_default_model_is_loaded_at_the_pinned_revision(monkeypatch):
    asked = []
    monkeypatch.setattr(ml, "snapshot_if_cached",
                        lambda name, revision=None: asked.append(revision) or ("/cache/g" if revision == PINNED else None))
    monkeypatch.setattr(ml, "assert_no_remote_code", lambda *a, **k: None)
    calls = []
    _fake_gliner(monkeypatch, calls)
    from kgspin_core.tools.gliner_tool import GLiNERTool
    tool = GLiNERTool()
    tool._check_gliner_available = lambda: True
    tool._load_model()
    assert calls == [("urchade/gliner_medium-v2.1", {"revision": PINNED, "local_files_only": True})]
    assert PINNED in asked


def test_another_model_keeps_the_revision_its_caller_gives(monkeypatch):
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name, revision=None: "/cache/g")
    monkeypatch.setattr(ml, "assert_no_remote_code", lambda *a, **k: None)
    calls = []
    _fake_gliner(monkeypatch, calls)
    from kgspin_core.tools.gliner_tool import GLiNERTool
    tool = GLiNERTool(model_name="acme/other", revision="0123abcd")
    tool._check_gliner_available = lambda: True
    tool._load_model()
    assert calls == [("acme/other", {"revision": "0123abcd", "local_files_only": True})]


def test_another_model_given_no_revision_loads_the_hubs_latest(monkeypatch):
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name, revision=None: "/cache/g")
    monkeypatch.setattr(ml, "assert_no_remote_code", lambda *a, **k: None)
    calls = []
    _fake_gliner(monkeypatch, calls)
    from kgspin_core.tools.gliner_tool import GLiNERTool
    tool = GLiNERTool(model_name="acme/other")
    tool._check_gliner_available = lambda: True
    tool._load_model()
    assert calls == [("acme/other", {"local_files_only": True})]


def test_the_onnx_export_folder_is_named_by_model_and_revision(tmp_path, monkeypatch):
    from kgspin_core.tools import gliner_tool as gt
    monkeypatch.setenv(gt.ONNX_CACHE_ENV, str(tmp_path))
    assert gt.onnx_export_dir("acme/other") == tmp_path / "acme--other"
    assert gt.onnx_export_dir("acme/other", "r1") == tmp_path / "acme--other@r1"
    assert gt.onnx_export_dir("acme/other", "refs/pr/1") == tmp_path / "acme--other@refs%2Fpr%2F1"
    assert gt.onnx_export_dir("acme/other", "r1") != gt.onnx_export_dir("acme/other", "r2")
    sha = "40ec419335d09393f298636f471328b722c6da9e"
    assert gt.onnx_export_dir("acme/other", sha) == tmp_path / f"acme--other@{sha}"


@pytest.mark.parametrize("one, other", [("refs/pr/1", "refs--pr--1"), ("a/b", "a%2Fb"), ("a b", "a%20b"),
                                        ("a%b", "a%25b")])
def test_two_revision_names_never_share_an_export_folder(tmp_path, monkeypatch, one, other):
    from kgspin_core.tools import gliner_tool as gt
    monkeypatch.setenv(gt.ONNX_CACHE_ENV, str(tmp_path))
    first, second = gt.onnx_export_dir("acme/other", one), gt.onnx_export_dir("acme/other", other)
    assert first != second
    assert first.parent == second.parent == tmp_path    # one folder level, whatever the name holds


def test_an_onnx_export_without_the_revision_is_not_reused(tmp_path, monkeypatch):
    """An export made before the revision was pinned sits under the model name alone; the default model at its pinned
    revision is exported again into its own folder, and the old one is left as it was."""
    from kgspin_core.tools import gliner_tool as gt
    monkeypatch.setenv(gt.ONNX_CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name, revision=None: "/cache/g")
    monkeypatch.setattr(ml, "assert_no_remote_code", lambda *a, **k: None)
    old = tmp_path / "urchade--gliner_medium-v2.1"
    old.mkdir()
    (old / "model_quantized.onnx").write_bytes(b"old")
    calls = []

    class FakeGLiNER:
        @classmethod
        def from_pretrained(cls, name, **kw):
            calls.append((name, kw))

            def export_to_onnx(folder, quantize):
                (Path(folder) / "model_quantized.onnx").write_bytes(b"new")
            return types.SimpleNamespace(export_to_onnx=export_to_onnx)
    monkeypatch.setitem(sys.modules, "gliner", types.SimpleNamespace(GLiNER=FakeGLiNER))
    tool = gt.GLiNERTool()
    tool.backend = "onnx-int8"
    tool._check_gliner_available = lambda: True
    tool._load_model()
    new = tmp_path / f"urchade--gliner_medium-v2.1@{PINNED}"
    assert calls[0] == ("urchade/gliner_medium-v2.1", {"revision": PINNED, "local_files_only": True})
    assert calls[1][0] == str(new)
    assert (new / "model_quantized.onnx").read_bytes() == b"new"
    assert (old / "model_quantized.onnx").read_bytes() == b"old"


def test_the_run_gate_asks_for_the_pinned_revision(monkeypatch):
    monkeypatch.setattr(ml, "backbone_repos", lambda name, revision=None: [])
    step = SimpleNamespace(capability=SimpleNamespace(name="detect_entities"), knobs={"components": ["gliner"]})
    rows = ml.models_for_run(SimpleNamespace(steps=[step]))
    assert rows == [{"name": ml.GLINER_DEFAULT_MODEL, "kind": "gliner", "revision": PINNED}]


def test_the_pinned_revision_is_the_constant_and_the_limitation_is_stated():
    assert ml.GLINER_DEFAULT_REVISION == PINNED
    limitations = (Path(__file__).resolve().parents[2] / "KNOWN_LIMITATIONS.md").read_text(encoding="utf-8")
    assert "- **GLiNER's model and revision are defaults in code.**" in limitations


def test_an_empty_revision_is_read_as_none_given():
    from kgspin_core.tools.gliner_tool import GLiNERTool, onnx_export_dir
    assert GLiNERTool(revision="").revision == PINNED
    assert GLiNERTool(model_name="acme/other", revision="").revision is None
    assert onnx_export_dir("acme/other", "") == onnx_export_dir("acme/other")


@pytest.mark.parametrize("revision", ["main@1", "refs\\pr\\1", "r" * 129])
def test_a_revision_that_cannot_name_an_export_folder_is_refused_before_any_load(monkeypatch, revision):
    from kgspin_core.tools import gliner_tool as gt
    loads = []
    monkeypatch.setattr(ml, "load_offline_first", lambda *a, **k: loads.append(a))
    monkeypatch.setitem(sys.modules, "gliner", types.SimpleNamespace(GLiNER=None))
    with pytest.raises(ValueError, match=r"GLiNER revision .* is refused: a revision may not contain '@' or a "
                                         r"backslash, or be longer than 128 characters"):
        gt.GLiNERTool(model_name="acme/other", revision=revision)
    with pytest.raises(ValueError, match="is refused"):
        gt.onnx_export_dir("acme/other", revision)
    assert loads == []


def test_a_revision_of_128_characters_is_accepted(tmp_path, monkeypatch):
    from kgspin_core.tools import gliner_tool as gt
    monkeypatch.setenv(gt.ONNX_CACHE_ENV, str(tmp_path))
    revision = "r" * 128
    assert gt.GLiNERTool(model_name="acme/other", revision=revision).revision == revision
    assert gt.onnx_export_dir("acme/other", revision) == tmp_path / f"acme--other@{revision}"
