"""BUG-424 — an anchor-bound assertion on a pair another producer already
proposed forms its OWN anchor-sourced edge (VP Eng ruling adopted at accept,
2026-09-17 12:00; JPM-001).

Measured: the H-module proposed ``<bank> is_subsidiary_of <registrant>`` at
0.434 (below ``model_proposal`` 0.5); the C5 bind asserted the same pair in the
anchor's clause and was merged into that proposal as support, inheriting its
`evidence_source` — so the anchor's assertion was never judged on its own floor.

MODEL-FREE, lorem names only.
"""

from __future__ import annotations

from types import SimpleNamespace

from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.relationship_sources import (
    SOURCE_ANCHOR, SOURCE_MODEL_PROPOSAL,
)
from kgspin_core.flow import spine_bindings
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.spine_bindings import ANCHOR_EDGE_OVER_PROPOSAL, _emit_bound_edge
from kgspin_core.flow.state import FlowState

_PRED = "is_subsidiary_of"


def _obj(oid, surface):
    return TypedObject(object_id=oid, markers=MarkerArray(), attributes={"surface": surface})


def _emit(monkeypatch, held):
    monkeypatch.setattr(spine_bindings, "_role_vote", lambda *a, **k: False)
    monkeypatch.setattr(spine_bindings, "_seat_trace", lambda *a, **k: {})
    # BUG-488 (2026-10-02): a held bind now casts the seat prior; this unit bed
    # passes no bundle, so the cast is stubbed like the role vote above.
    monkeypatch.setattr(spine_bindings, "_cast_seat_priors", lambda *a, **k: {})
    st = FlowState()
    child = _obj("default:vorta bank n.a", "Vorta Bank, N.A.")
    parent = _obj("default:halcyon dynamics inc", "Halcyon Dynamics Inc.")
    triple = (child.object_id, _PRED, parent.object_id)
    by_triple = {triple: held} if held is not None else {}
    rels = []
    made, _ = _emit_bound_edge(
        st, CompiledStep(0, CAPABILITIES["extract_relationships_trigger"], (), {}), None,
        hit=SimpleNamespace(predicate=_PRED, confidence=0.9, declared_token="principal bank subsidiary is",
                            anchor_span="", matched_surface=""),
        seats={"subject_types": ["COMPANY"], "object_types": ["COMPANY"]},
        subject=child,
        bound=SimpleNamespace(obj=parent, sentence={"index": 3, "text": "…"},
                              kind="before_anchor", separator=None),
        spec=SimpleNamespace(subject=()), canonical={}, by_triple=by_triple,
        rels=rels, markers=[])
    return st, made, rels, by_triple[triple]


def test_the_anchor_forms_its_own_edge_over_a_below_floor_proposal(monkeypatch):
    proposal = {"subject": "default:vorta bank n.a", "predicate": _PRED,
                "object": "default:halcyon dynamics inc", "confidence": 0.434,
                "support": 1, "source": "hmodule", "evidence_source": SOURCE_MODEL_PROPOSAL}
    st, made, rels, now = _emit(monkeypatch, proposal)
    assert made and len(rels) == 1 and rels[0]["evidence_source"] == SOURCE_ANCHOR
    assert now is rels[0], "the anchor's edge now holds the pair"
    assert proposal["superseded_by"] == SOURCE_ANCHOR and proposal["support"] == 1
    assert any((e.inputs or {}).get("reason_code") == ANCHOR_EDGE_OVER_PROPOSAL
               for e in st.signals.events)


def test_control_a_second_anchor_assertion_still_merges_as_support(monkeypatch):
    held = {"subject": "default:vorta bank n.a", "predicate": _PRED,
            "object": "default:halcyon dynamics inc", "support": 1,
            "source": "trigger", "evidence_source": SOURCE_ANCHOR}
    _st, made, rels, now = _emit(monkeypatch, held)
    assert not made and rels == [] and now is held and held["support"] == 2
    assert "superseded_by" not in held
