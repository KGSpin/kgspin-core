"""The download gate covers the models a run really loads: the ones the flow's steps name, each at its revision, and
the backbone repository a GLiNER checkpoint fetches its config and tokenizer from. Model-free: the hub cache is
replaced by folders.
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from kgspin_core.tools import model_loading as ml

from tests._ner_models_double import models
from tests._step import compiled_step

DETECTOR, RELATIONS = "acme/detector", "acme/relations"


def _flow(relations=f"{RELATIONS}@abc123"):
    from kgspin_core.capabilities.registry import CAPABILITIES
    named = {**models("spacy"), "gliner": [f"{DETECTOR}@r1"]}
    return types.SimpleNamespace(steps=[
        compiled_step(0, CAPABILITIES["detect_entities"], (), {"models": named}),
        compiled_step(1, CAPABILITIES["extract_relationships_hmodule"], (), {"model": relations})])


def _checkpoint(root: Path, name: str, cfg: dict, tokenizer: bool = False) -> Path:
    d = root / name.replace("/", "--")
    d.mkdir(parents=True)
    (d / "gliner_config.json").write_text(json.dumps(cfg))
    if tokenizer:
        (d / "tokenizer_config.json").write_text("{}")
    return d


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    """A fake hub cache: ``{(name, revision): folder}``; anything else is a miss."""
    entries: dict = {}

    def snapshot_if_cached(name, revision=None):
        return str(entries[(name, revision)]) if (name, revision) in entries else None
    monkeypatch.setattr(ml, "snapshot_if_cached", snapshot_if_cached)
    return entries


@pytest.mark.usefixtures("cache")
def test_the_gate_lists_the_models_the_steps_name_and_no_package():
    rows = [(m["name"], m["kind"], m["revision"]) for m in ml.models_for_run(_flow())]
    assert rows == [(DETECTOR, "gliner", "r1"), (RELATIONS, "relex", "abc123")]
    rows = [(m["name"], m["revision"]) for m in ml.models_for_run(_flow("acme/other@9")) if m["kind"] == "relex"]
    assert rows == [("acme/other", "9")], "another name in the flow is another row, never a default"


def test_the_backbone_a_checkpoint_fetches_by_name_is_listed(cache, tmp_path):
    # no embedded encoder config and no tokenizer: gliner reads the backbone repository for both
    cache[(DETECTOR, "r1")] = _checkpoint(tmp_path, "g", {"model_name": "acme/backbone-base"})
    # an embedded encoder config and a shipped tokenizer: no backbone fetch
    cache[(RELATIONS, "abc123")] = _checkpoint(
        tmp_path, "r", {"model_name": "acme/backbone-large", "encoder_config": {"model_type": "deberta-v2"}},
        tokenizer=True)
    backbones = [m for m in ml.models_for_run(_flow()) if m["kind"].endswith("-backbone")]
    assert backbones == [{"name": "acme/backbone-base", "kind": "gliner-backbone", "revision": None,
                          "for": DETECTOR}]


def test_a_local_folder_the_flow_names_counts_as_cached(tmp_path):
    folder = tmp_path / "my-relation-model"
    folder.mkdir()
    rows = ml.preflight_models([m for m in ml.models_for_run(_flow(f"{folder}@local")) if m["kind"] == "relex"])
    assert rows[0]["cached"] and rows[0]["path"] == str(folder)


def test_the_cache_test_asks_for_the_entry_revision(cache):
    cache[("acme/relations", "abc123")] = "/cache/acme"
    rows = ml.preflight_models([{"name": "acme/relations", "kind": "relex", "revision": "abc123"},
                                {"name": "acme/relations", "kind": "relex", "revision": "other"}])
    assert [r["cached"] for r in rows] == [True, False]


def test_the_download_hint_names_the_revision():
    assert ml.download_hint("acme/relations", "abc123") == "huggingface-cli download acme/relations --revision abc123"
    assert ml.download_hint("acme/g") == "huggingface-cli download acme/g"
