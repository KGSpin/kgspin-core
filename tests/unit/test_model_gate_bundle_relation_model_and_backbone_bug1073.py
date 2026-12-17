"""The download gate covers the models a run really loads.

Before: the runner's gate listed only engine defaults. A bundle that named another relation model (or a revision, or
a local folder), and the backbone repository GLiNER fetches its config and tokenizer from, were never checked, so
they downloaded without ``--allow-model-download``. Now ``models_for_run`` lists the relation model as the bundle
resolves it and each GLiNER-family backbone, and the runner's gate is that list. Model-free: the hub cache is
replaced by folders.
"""
from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import pytest

from kgspin_core.tools import model_loading as ml
from kgspin_core.tools.relation_model import RELATION_MODEL_DEFAULTS, resolve

REPO = Path(__file__).resolve().parents[2]
#: the shared conftest replaces the relation model builder; these tests read the engine's real default (relex)
pytestmark = pytest.mark.real_relation_model_default


def _flow(*steps):
    return types.SimpleNamespace(steps=[types.SimpleNamespace(capability=types.SimpleNamespace(name=n), knobs=k)
                                        for n, k in steps])


FLOW = _flow(("detect_entities", {"components": ["gliner", "spacy"]}), ("extract_relationships_hmodule", {}))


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


def test_the_relation_model_is_the_one_the_bundle_names_with_its_revision(cache, tmp_path):
    bundle = types.SimpleNamespace(relation_model=resolve({"model": "acme/relations", "revision": "abc123"}))
    names = {(m["name"], m["kind"], m["revision"]) for m in ml.models_for_run(FLOW, bundle)}
    assert ("acme/relations", "relex", "abc123") in names
    assert (ml.GLINER_DEFAULT_MODEL, "gliner", ml.GLINER_DEFAULT_REVISION) in names


def test_no_bundle_block_means_the_engine_default_and_its_pinned_revision(cache):
    bundle = types.SimpleNamespace(relation_model=resolve(None))
    rel = [m for m in ml.models_for_run(FLOW, bundle) if m["kind"] == "relex"]
    assert rel == [{"name": RELATION_MODEL_DEFAULTS["relex"]["model"], "kind": "relex",
                    "revision": RELATION_MODEL_DEFAULTS["relex"]["revision"]}]


def test_the_backbone_a_checkpoint_fetches_by_name_is_listed(cache, tmp_path):
    # no embedded encoder config and no tokenizer: gliner reads the backbone repository for both
    cache[(ml.GLINER_DEFAULT_MODEL, ml.GLINER_DEFAULT_REVISION)] = _checkpoint(tmp_path, "g",
                                                                            {"model_name": "acme/backbone-base"})
    # an embedded encoder config and a shipped tokenizer: no backbone fetch
    cache[("acme/relations", "abc123")] = _checkpoint(
        tmp_path, "r", {"model_name": "acme/backbone-large", "encoder_config": {"model_type": "deberta-v2"}},
        tokenizer=True)
    bundle = types.SimpleNamespace(relation_model=resolve({"model": "acme/relations", "revision": "abc123"}))
    needed = ml.models_for_run(FLOW, bundle)
    backbones = [m for m in needed if m["kind"].endswith("-backbone")]
    assert backbones == [{"name": "acme/backbone-base", "kind": "gliner-backbone", "revision": None,
                          "for": ml.GLINER_DEFAULT_MODEL}]


def test_a_local_folder_named_by_the_bundle_counts_as_cached(tmp_path):
    folder = tmp_path / "my-relation-model"
    folder.mkdir()
    # another model than the default names its revision; a local folder has none (null)
    bundle = types.SimpleNamespace(relation_model=resolve({"model": str(folder), "revision": None}))
    rows = ml.preflight_models([m for m in ml.models_for_run(FLOW, bundle) if m["kind"] == "relex"])
    assert rows[0]["cached"] and rows[0]["path"] == str(folder)


def test_the_cache_test_asks_for_the_entry_revision(cache):
    cache[("acme/relations", "abc123")] = "/cache/acme"
    rows = ml.preflight_models([{"name": "acme/relations", "kind": "relex", "revision": "abc123"},
                                {"name": "acme/relations", "kind": "relex", "revision": "other"}])
    assert [r["cached"] for r in rows] == [True, False]


def test_the_runner_gate_is_the_library_list_and_its_hint_names_the_revision():
    spec = importlib.util.spec_from_file_location("_runner_for_test", REPO / "scripts" / "spec" / "run_extract.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    bundle = types.SimpleNamespace(relation_model=resolve({"model": "acme/relations", "revision": "abc123"}))
    assert runner._models_for_flow(FLOW, bundle) == ml.models_for_run(FLOW, bundle)
    assert ml.download_hint("acme/relations", "abc123") == "huggingface-cli download acme/relations --revision abc123"
    assert ml.download_hint("acme/g") == "huggingface-cli download acme/g"
