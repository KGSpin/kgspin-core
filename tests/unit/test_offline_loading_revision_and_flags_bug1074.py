"""A cached model loads from the cache only.

Before: ``load_offline_first`` set ``HF_HUB_OFFLINE`` at load time, after huggingface_hub had read it at import, so
the flag changed nothing; and the cache test ignored the revision, so the pinned relation model read as uncached and
loaded with the network allowed on every run. Now the cache test asks for the revision, the loaders pass
``local_files_only`` while a cached load runs, and the libraries' own frozen flags are set for the load and restored.
Model-free: the hub cache and GLiNER are replaced.
"""
from __future__ import annotations

import json
import sys
import types

import pytest

from kgspin_core.tools import model_loading as ml


@pytest.fixture(autouse=True)
def _fresh():
    ml.reset_load_state()
    yield
    ml.reset_load_state()


def test_the_cache_test_passes_the_revision_to_the_hub(monkeypatch):
    seen = {}
    hub = types.ModuleType("huggingface_hub")

    def snapshot_download(name, revision=None, local_files_only=False):
        seen.update(name=name, revision=revision, local_files_only=local_files_only)
        return "/cache/x"
    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert ml.snapshot_if_cached("acme/rel", "abc123") == "/cache/x"
    assert seen == {"name": "acme/rel", "revision": "abc123", "local_files_only": True}


def test_a_model_cached_at_its_revision_loads_offline(monkeypatch):
    monkeypatch.setattr(ml, "snapshot_if_cached",
                        lambda name, revision=None: "/cache/x" if revision == "abc123" else None)
    inside = {}

    def loader():
        inside["offline"] = ml.offline_now()
        return "MODEL"
    assert ml.load_offline_first("acme/rel", loader, kind="relex", revision="abc123") == "MODEL"
    assert inside["offline"] is True and ml.offline_now() is False
    assert ml.load_attempts()[-1]["network"] is False


def test_the_frozen_library_flags_are_set_for_the_load_and_restored(monkeypatch):
    constants = types.ModuleType("huggingface_hub.constants")
    constants.HF_HUB_OFFLINE = False
    thub = types.ModuleType("transformers.utils.hub")
    thub._is_offline_mode = False
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", constants)
    monkeypatch.setitem(sys.modules, "transformers.utils.hub", thub)
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name, revision=None: "/cache/x")
    seen = {}
    ml.load_offline_first("acme/g", lambda: seen.update(hub=constants.HF_HUB_OFFLINE, tf=thub._is_offline_mode),
                          kind="gliner")
    assert seen == {"hub": True, "tf": True}
    assert constants.HF_HUB_OFFLINE is False and thub._is_offline_mode is False


def test_the_relation_model_loader_asks_for_the_cache_only(monkeypatch, tmp_path):
    snap = tmp_path / "relex"
    snap.mkdir()
    (snap / "gliner_config.json").write_text(json.dumps({"encoder_config": {"model_type": "deberta-v2"},
                                                         "model_name": "acme/backbone"}))
    (snap / "tokenizer_config.json").write_text("{}")
    monkeypatch.setattr(ml, "snapshot_if_cached",
                        lambda name, revision=None: str(snap) if revision == "abc123" else None)
    calls = []

    class FakeGLiNER:
        @classmethod
        def from_pretrained(cls, name, **kw):
            calls.append((name, kw))
            return types.SimpleNamespace(eval=lambda: None)
    monkeypatch.setitem(sys.modules, "gliner", types.SimpleNamespace(GLiNER=FakeGLiNER))
    from kgspin_core.tools.relex_tool import RelexTool
    RelexTool("acme/rel", "abc123", entity_threshold=0.3)._load_model()
    assert calls == [("acme/rel", {"revision": "abc123", "local_files_only": True})]


def test_a_missing_pinned_model_names_the_revision_to_download(monkeypatch):
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name, revision=None: None)
    monkeypatch.setenv(ml.ATTEMPTS_ENV, "1")

    def fail():
        raise OSError("offline")
    with pytest.raises(ml.ModelUnavailable, match="huggingface-cli download acme/rel --revision abc123"):
        ml.load_offline_first("acme/rel", fail, kind="relex", revision="abc123")
