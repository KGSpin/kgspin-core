"""(integration i7): the dropped-label vote costs nothing when nothing declares a row.

Piece 3 cast the vote from `observe_type` through `spine_bindings._bundle(ctx)`, which refuses a
run with no bundle service, so every algebra-only flow (no artifact) failed at observation. A run with no bundle
service declares no `model_label_drop` row: `observe_type` must cast nothing and never ask for the bundle service.
A bundle that declares no row casts nothing either, before reading the document."""
from __future__ import annotations

from pathlib import Path

import pytest

from kgspin_core.flow import spine_bindings as sb

REPO = Path(__file__).resolve().parents[2]


def test_a_run_with_no_bundle_service_observes_without_asking_for_the_bundle(monkeypatch):
    from kgspin_core.flow.compiler import compile_flow_file
    from kgspin_core.flow.executor import Executor
    from tests.flow._reference_bindings import CORPUS, ontology, reference_bindings, services

    def _no_bundle(ctx):
        raise AssertionError("observe_type asked for the bundle service on a run that has none")

    cast = []
    real = sb._cast_label_votes
    monkeypatch.setattr(sb, "_bundle", _no_bundle)
    monkeypatch.setattr(sb, "_cast_label_votes", lambda *a, **k: cast.append(a) or real(*a, **k))
    assert "bundle" not in services()
    flow = compile_flow_file(REPO / "tests" / "fixtures" / "flows" / "v63" / "discovery_rapid.FLOW-v6.3.yaml")
    state = Executor(reference_bindings()).run(flow, CORPUS, ontology=ontology(), services=services())
    assert state is not None
    assert cast == [], "no bundle service: no vote is cast"


class _Spec:
    evidence_weights = {"anchor": {"value": 1.0}}


class _NoRows:
    ontology = {"COMPANY": _Spec()}


class _State:
    model_label_spans = [{"target": "drop", "span": [0, 4], "text": "Acme"}]

    def one(self, kind):
        raise AssertionError(f"read {kind!r} although no row is declared")


def test_a_bundle_that_declares_no_row_casts_nothing_and_reads_no_document():
    assert sb._label_vote_types(_NoRows()) == {}
    assert sb._cast_label_votes(_State(), None, _NoRows(), objects=[]) == []


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
