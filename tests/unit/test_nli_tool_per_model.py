"""The entailment tool is one per (model, revision), loads offline first, and the gate's events name the model."""
from __future__ import annotations

import sys
import types

import pytest

import kgspin_core.tools.nli_tool as nt
from kgspin_core.tools import model_loading as ml


NAMES = ("contradiction", "entailment", "neutral")
#: the order each fake checkpoint's own config names its outputs in, where it is another
ORDER = {"model-C/nli": ("Neutral", "entailment", "contradiction"), "model-A/nli": ("entailment", "neutral", "contradiction"),
         "model-D/nli": ("LABEL_0", "LABEL_1", "LABEL_2")}


@pytest.fixture
def stub(monkeypatch):
    """A CrossEncoder that records how it was built and scores high only for model A; a loader that records calls."""
    built, loads = [], []

    class FakeCE:
        def __init__(self, name, revision=None, local_files_only=False, **_kw):
            built.append((name, revision))
            self.name = name

            self.config = types.SimpleNamespace(id2label=dict(enumerate(ORDER.get(name, NAMES))))

        def predict(self, pairs, *_a, **_k):
            import numpy as np
            hi = 5.0 if self.name == "model-A/nli" else -5.0
            order = ORDER.get(self.name, NAMES)
            return np.array([[hi if label == "entailment" else 0.0 for label in order] for _ in pairs])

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
    a = nt.get_nli_tool("model-A/nli", "r1")
    b = nt.get_nli_tool("model-B/nli", "r1")
    assert a is not b
    pair = [("Acme acquired Beta.", "Acme acquired Beta")]
    assert a.batch_check_entailment(pair)[0]["entailment"] > 0.9
    assert b.batch_check_entailment(pair)[0]["entailment"] < 0.1
    assert built == [("model-A/nli", "r1"), ("model-B/nli", "r1")]
    assert loads == [("model-A/nli", "nli", "r1"), ("model-B/nli", "nli", "r1")]
    assert nt.get_nli_tool("model-A/nli", "r1") is a


def test_a_model_and_a_revision_must_be_named_and_another_revision_is_its_own_tool(stub):
    built, _loads = stub
    with pytest.raises(TypeError):
        nt.get_nli_tool()
    for name, revision in (("", "r1"), ("model-B/nli", "")):
        with pytest.raises(ValueError, match="no entailment model"):
            nt.get_nli_tool(name, revision)
    one, two = nt.get_nli_tool("model-B/nli", "r1"), nt.get_nli_tool("model-B/nli", "r2")
    assert one is not two and nt.get_nli_tool("model-B/nli", "r1") is one
    two.batch_check_entailment([("p", "h")])
    assert built == [("model-B/nli", "r2")]


@pytest.mark.usefixtures("stub")
def test_the_order_of_the_outputs_is_read_from_the_models_own_config():
    """Checkpoints order the three outputs differently; one that does not name them is refused, never read in
    another model's order."""
    named = nt.get_nli_tool("model-C/nli", "r1").check_entailment("p", "h")
    assert set(named) == set(nt.LABELS) and named["entailment"] == min(named.values())
    with pytest.raises(ValueError, match="model-D/nli.*names its outputs"):
        nt.get_nli_tool("model-D/nli", "r1").check_entailment("p", "h")


def test_the_gate_names_the_model_and_revision_on_every_event(stub, monkeypatch):
    import kgspin_core.flow.spine_bindings as sb
    marks = []
    monkeypatch.setattr(sb, "_mark", lambda _s, _st, mech, outcome, _r, **kw: marks.append((mech, outcome, kw)))
    from kgspin_core.capabilities.model_ref import ModelRef
    nt.get_nli_tool("model-A/nli", "r1")       # a library caller in the same process first: the step keeps its own
    items = [{"premise": "Acme acquired Beta.", "hypothesis": "Acme acquired Beta",
              "rel": {"predicate": "acquired", "subject": "Acme", "object": "Beta"}}]
    sb._nli_gate(None, None, items, 0.5, "verify", ModelRef("model-B/nli", "r1"))
    assert [(m, o) for m, o, _k in marks] == [("nli_entailment", "refused")]   # the stub scores model B low
    assert marks[0][2]["model"] == "model-B/nli" and marks[0][2]["revision"] == "r1"
