"""A model whose config asks for code from its repository is refused unless the caller opts in.

gliner 0.2.30 builds any backbone it has no built-in class for with ``trust_remote_code=True``, so a config naming
repository code (``auto_map``), embedded in the checkpoint or in the backbone it fetches, would run that code. The
GLiNER-family loaders now refuse it, by name, before gliner is called. Model-free: the cache is folders and GLiNER
is replaced.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from kgspin_core.tools import model_loading as ml

AUTO_MAP = {"AutoModel": "modeling_custom.CustomModel"}


def _snap(root: Path, name: str, cfg: dict, file: str = "gliner_config.json") -> Path:
    d = root / name.replace("/", "--")
    d.mkdir(parents=True)
    (d / file).write_text(json.dumps(cfg))
    return d


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    entries: dict = {}
    monkeypatch.setattr(ml, "snapshot_if_cached",
                        lambda name, revision=None: str(entries[name]) if name in entries else None)
    monkeypatch.delenv(ml.ALLOW_REMOTE_CODE_ENV, raising=False)
    ml.reset_load_state()
    yield entries
    ml.reset_load_state()


def test_code_named_in_the_embedded_encoder_config_is_refused(cache, tmp_path):
    cache["acme/rel"] = _snap(tmp_path, "acme/rel", {"encoder_config": {"model_type": "x", "auto_map": AUTO_MAP},
                                                      "model_name": "acme/bb"})
    with pytest.raises(ml.ModelRemoteCodeRefused, match="acme/rel.*auto_map") as info:
        ml.assert_no_remote_code("acme/rel")
    assert ml.ALLOW_REMOTE_CODE_ENV in str(info.value)


def test_code_named_by_the_backbone_gliner_fetches_is_refused(cache, tmp_path):
    cache["acme/g"] = _snap(tmp_path, "acme/g", {"model_name": "acme/custom-backbone"})
    cache["acme/custom-backbone"] = _snap(tmp_path, "acme/custom-backbone",
                                          {"model_type": "custom", "auto_map": AUTO_MAP}, file="config.json")
    with pytest.raises(ml.ModelRemoteCodeRefused, match="acme/custom-backbone/config.json"):
        ml.assert_no_remote_code("acme/g")


def test_the_opt_in_lets_it_load(cache, tmp_path, monkeypatch):
    cache["acme/rel"] = _snap(tmp_path, "acme/rel", {"encoder_config": {"auto_map": AUTO_MAP}})
    ml.assert_no_remote_code("acme/rel", allow=True)
    monkeypatch.setenv(ml.ALLOW_REMOTE_CODE_ENV, "1")
    ml.assert_no_remote_code("acme/rel")


def test_a_default_style_model_is_unaffected(cache, tmp_path):
    cache["acme/g"] = _snap(tmp_path, "acme/g", {"model_name": "acme/deberta"})
    cache["acme/deberta"] = _snap(tmp_path, "acme/deberta", {"model_type": "deberta-v2"}, file="config.json")
    assert ml.remote_code_requests("acme/g") == []
    ml.assert_no_remote_code("acme/g")


def test_the_gliner_loader_refuses_before_gliner_builds_anything(cache, tmp_path, monkeypatch):
    cache["acme/g"] = _snap(tmp_path, "acme/g", {"encoder_config": {"auto_map": AUTO_MAP}})
    built = []

    class FakeGLiNER:
        @classmethod
        def from_pretrained(cls, name, **kw):
            built.append(name)
    monkeypatch.setitem(sys.modules, "gliner", types.SimpleNamespace(GLiNER=FakeGLiNER))
    from kgspin_core.tools.gliner_tool import GLiNERTool
    tool = GLiNERTool(model_name="acme/g", revision="r1")
    monkeypatch.setattr(tool, "_check_gliner_available", lambda: True)
    with pytest.raises(ml.ModelRemoteCodeRefused, match="acme/g"):
        tool._load_model()
    assert built == []
