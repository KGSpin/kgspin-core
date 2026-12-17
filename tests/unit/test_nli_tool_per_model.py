"""The entailment tool is one per (model, revision), loads offline first, and the gate's events name the model."""
from __future__ import annotations

import sys
import types

import pytest

import kgspin_core.tools.nli_tool as nt
from kgspin_core.tools import model_loading as ml


@pytest.fixture
def stub(monkeypatch):
    """A CrossEncoder that records how it was built and scores high only for model A; a loader that records calls."""
    built, loads = [], []

    class FakeCE:
        def __init__(self, name, revision=None, local_files_only=False, **_kw):
            built.append((name, revision))
            self.name = name

        def predict(self, pairs, *_a, **_k):
            import numpy as np
            hi = 5.0 if self.name == "model-A/nli" else -5.0
            return np.array([[0.0, hi, 0.0] for _ in pairs])

    st = types.ModuleType("sentence_transformers")
    st.CrossEncoder = FakeCE
    monkeypatch.setitem(sys.modules, "sentence_transformers", st)

    def fake_load(name, loader, *, kind, revision=None):
        loads.append((name, kind, revision))
        return loader()

    monkeypatch.setattr(ml, "load_offline_first", fake_load)
    monkeypatch.setattr(ml, "assert_no_remote_code", lambda *_a, **_k: None)
    nt.reset_nli_tools()
    yield built, loads
    nt.reset_nli_tools()


def test_two_models_in_one_process_each_score_with_their_own(stub):
    built, loads = stub
    a = nt.get_nli_tool("model-A/nli")
    b = nt.get_nli_tool("model-B/nli")
    assert a is not b
    pair = [("Acme acquired Beta.", "Acme acquired Beta")]
    assert a.batch_check_entailment(pair)[0]["entailment"] > 0.9
    assert b.batch_check_entailment(pair)[0]["entailment"] < 0.1
    assert built == [("model-A/nli", None), ("model-B/nli", None)]
    assert loads == [("model-A/nli", "nli", None), ("model-B/nli", "nli", None)]
    assert nt.get_nli_tool("model-A/nli") is a


def test_the_default_model_loads_at_its_pinned_revision_and_another_revision_is_its_own_tool(stub):
    built, loads = stub
    default = nt.get_nli_tool()
    assert (default.model_name, default.revision) == (nt.DEFAULT_MODEL, nt.DEFAULT_REVISION)
    default.batch_check_entailment([("p", "h")])
    assert loads == [(nt.DEFAULT_MODEL, "nli", nt.DEFAULT_REVISION)]
    assert built == [(nt.DEFAULT_MODEL, nt.DEFAULT_REVISION)]
    assert nt.get_nli_tool(nt.DEFAULT_MODEL) is default
    latest = nt.get_nli_tool(nt.DEFAULT_MODEL, revision=None)
    assert latest is not default and latest.revision is None
    # the pinned revision belongs to the default model only
    assert nt.get_nli_tool("model-B/nli").revision is None
    assert nt.get_nli_tool("model-B/nli", revision="abc").revision == "abc"


def test_the_gate_names_the_model_and_revision_on_every_event(stub, monkeypatch):
    import kgspin_core.flow.spine_bindings as sb
    marks = []
    monkeypatch.setattr(sb, "_mark", lambda _s, _st, mech, outcome, _r, **kw: marks.append((mech, outcome, kw)))
    nt.get_nli_tool("model-B/nli")       # a library caller in the same process first: the engine keeps its own
    items = [{"premise": "Acme acquired Beta.", "hypothesis": "Acme acquired Beta",
              "rel": {"predicate": "acquired", "subject": "Acme", "object": "Beta"}}]
    sb._nli_gate(None, None, items, 0.5, "verify")
    assert [(m, o) for m, o, _k in marks] == [("nli_entailment", "refused")]   # the stub scores the default low
    assert marks[0][2]["model"] == nt.DEFAULT_MODEL and marks[0][2]["revision"] == nt.DEFAULT_REVISION
