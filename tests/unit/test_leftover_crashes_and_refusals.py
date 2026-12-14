"""Leftovers of removed code, and crashes in error paths, each fixed and pinned here.

- ``relation_model.backend: glirel`` is refused at load, by name, with the fix (the GLiREL module was removed; the
  name used to load and then fail at run time with a hint to install an extra that does not exist).
- The relation proposer's "model unavailable" message names the relation model, not GLiREL.
- The co-member test's "parser unavailable" handler formatted an unbound name and raised NameError.
- Typing the protagonist by the earliest resolved mention compared two objects (TypeError) when two mentions had
  the same span key.
- ``__all__`` named functions that do not exist (``from ... import *`` raised).
- A file that is not a compiled bundle (a JSON list, an unrelated JSON object, the source YAML) got a raw Python
  error instead of the engine's refusal.
- ``assert_declared_detectors_placed`` crashed with TypeError whenever it had something to report.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kgspin_core.tools import relation_model as rm


# --- relation model ---------------------------------------------------------------------------------------------

def test_the_removed_glirel_backend_is_refused_at_load_with_the_fix():
    with pytest.raises(rm.RelationModelRefused, match="'glirel' was removed; use 'relex'"):
        rm.resolve({"backend": "glirel"})


def test_relex_is_the_only_backend_and_still_the_default():
    assert set(rm.RELATION_MODEL_DEFAULTS) == set(rm.BACKEND_KEYS) == {"relex"}
    assert rm.resolve(None)["backend"] == "relex"


def test_an_unknown_backend_is_still_refused_by_name():
    with pytest.raises(rm.RelationModelRefused, match="not one of"):
        rm.resolve({"backend": "something-else"})


def test_the_unavailable_message_names_the_relation_model_not_glirel():
    from kgspin_core.flow import spine_bindings as sb
    src = inspect.getsource(sb._relation_model_propose) if hasattr(sb, "_relation_model_propose") else ""
    assert "the relation model is unavailable" in (src or Path(sb.__file__).read_text(encoding="utf-8"))
    assert "GLiREL is unavailable" not in Path(sb.__file__).read_text(encoding="utf-8")


# --- the co-member parser handler -------------------------------------------------------------------------------

def test_the_co_member_test_degrades_once_when_the_parser_raises_oserror(monkeypatch):
    from kgspin_core.algebra.objects import TypedObject
    from kgspin_core.capabilities.registry import CAPABILITIES
    from kgspin_core.flow import spine_bindings as sb
    from kgspin_core.flow.compiler import CompiledStep
    from kgspin_core.flow.state import FlowState
    from kgspin_core.utils import nlp

    def broken():
        raise OSError("[E050] Can't find model 'en_core_web_sm'")

    monkeypatch.setattr(nlp, "get_nlp_full", broken)
    events = []
    monkeypatch.setattr(sb, "_mark", lambda *a, **k: events.append((a, k)))
    text = "Acme and Beta make widgets."
    sent = {"index": 0, "start": 0, "end": len(text), "text": text}
    head = TypedObject("h", attributes={"all_spans": [(0, 4)], "surface": "Acme"})
    tail = TypedObject("t", attributes={"all_spans": [(9, 13)], "surface": "Beta"})
    step = CompiledStep(1, CAPABILITIES["bind_relationships"], (), {})
    state = FlowState()
    for _ in range(2):
        assert sb._co_member_gap(sent, head, tail, None, "makes", {}, state, step, "test") is None
    said = [a for a, _k in events if a[2] == "rel_endpoint_binding"]
    assert len(said) == 1 and "OSError" in said[0][4] and "spaCy model is unavailable" in said[0][4]


# --- protagonist typing by the earliest resolved mention --------------------------------------------------------

def test_the_earliest_mention_sort_never_compares_the_objects():
    """Two mentions with the same span key (two spanless ones are common) must not reach the objects, which have
    no order: the sort is by the span key alone."""
    from kgspin_core.flow import agentic_bindings as ab
    tree = ast.parse(Path(ab.__file__).read_text(encoding="utf-8"))
    sorts = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "sorted"
             and "1 << 62" in ast.unparse(n)]
    assert sorts, "the earliest-mention sort moved; re-point this test"
    for call in sorts:
        assert any(k.arg == "key" for k in call.keywords), ast.unparse(call)[:200]


# --- __all__ names exist ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("module", ["kgspin_core.execution.signature_blocks", "kgspin_core.execution._deictic_match",
                                    "kgspin_core.execution._embedded_master"])
def test_every_name_in_all_exists(module):
    mod = importlib.import_module(module)
    missing = [n for n in mod.__all__ if not hasattr(mod, n)]
    assert not missing


# --- not a compiled bundle --------------------------------------------------------------------------------------

@pytest.mark.parametrize("data,said", [
    ([1, 2], "top level is a JSON list"),
    ({"bundle_schema_version": "6.3.48", "ontology": {"effective_lists": [1]}}, "not a compiled bundle"),
])
def test_a_json_that_is_not_a_bundle_gets_the_refusal(data, said):
    from kgspin_core.flow.native_bundle import MalformedArtifact, NativeBundle
    with pytest.raises(MalformedArtifact, match=said) as info:
        NativeBundle(data, source="some.json")
    assert "MALFORMED COMPILED ARTIFACT" in str(info.value) and "some.json" in str(info.value)


def test_the_bundle_source_yaml_passed_as_the_bundle_gets_the_refusal(tmp_path):
    from kgspin_core.flow.native_bundle import MalformedArtifact, load_native_bundle
    src = tmp_path / "financial.v6.3.48.yaml"
    src.write_text("ontology:\n  ORG: {}\n", encoding="utf-8")
    with pytest.raises(MalformedArtifact, match="cannot be read as JSON") as info:
        load_native_bundle(src)
    assert ".compiled.json" in str(info.value)


def test_an_unrelated_json_object_gets_a_refusal_not_a_traceback(tmp_path):
    from kgspin_core.flow.native_bundle import MalformedArtifact, load_native_bundle
    other = tmp_path / "package.json"
    other.write_text(json.dumps({"name": "x", "version": "1.0.0"}), encoding="utf-8")
    with pytest.raises(MalformedArtifact):
        load_native_bundle(other)


# --- detector placement -----------------------------------------------------------------------------------------

def test_detector_placement_records_a_missing_detector_without_crashing(monkeypatch):
    from kgspin_core.execution import detector_placement as dp
    record = {"component": "gliner", "placement": "not_placed", "reason": "never placed"}
    monkeypatch.setattr(dp, "placement_events_for", lambda *_a, **_k: [record])
    entries = dp.assert_declared_detectors_placed(["gliner"], bundle=SimpleNamespace())
    assert len(entries) == 1


def test_the_not_placed_reason_carries_no_commit_id():
    import re
    from kgspin_core.execution import detector_placement as dp
    reason = dp.not_placed_event("gliner", "load failed")["reason"]
    assert not re.search(r"\b[0-9a-f]{7,40}\b", reason) and "sweep" not in reason
