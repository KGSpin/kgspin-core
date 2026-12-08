"""BUG-972 (78): a predicate whose weighted seat choice is NOT ARMED is said so, once per run.

A bundle may legitimately declare no `seat_choice` (the 2Wiki g3x bundle never has), and that is honoured: every
seat site keeps its rule, outputs unchanged. Before, it was SILENT, so a bundle that LOST its blocks in a compile
(the 6.3.48 finance c55: 4 -> 28 offers edges at the raw cue ratio) looked like one that never had them.
"""
from __future__ import annotations

from types import SimpleNamespace as N

import kgspin_core.flow.spine_bindings as SB


class _State:
    def __init__(self):
        self.seen = set()


def _bundle(armed):
    rels = {"acquired": N(seat_choice={"defaults": {"weights": {"role": 1.0}}} if "acquired" in armed else {}),
            "offers": N(seat_choice={"defaults": {"weights": {"role": 1.0}}} if "offers" in armed else {})}
    return N(relationships=rels)


def _run(monkeypatch, bundle, state=None):
    marks = []
    monkeypatch.setattr(SB, "_mark", lambda _st, _sp, mech, outcome, _why="", **kw: marks.append((mech, outcome, kw)))
    monkeypatch.setattr(SB, "_seat_spec_of",
                        lambda b, p: object() if b.relationships[p].seat_choice else None)
    seen = set()
    monkeypatch.setattr(SB, "_once", lambda _st, key, emit: None if key in seen else (seen.add(key), emit()))
    SB._record_seat_choice_not_armed(state or _State(), None, bundle)
    return marks, seen


def test_each_unarmed_predicate_is_recorded_with_its_reason_code(monkeypatch):
    marks, _ = _run(monkeypatch, _bundle(armed={"offers"}))
    assert marks == [("seat_choice", "no_op", {"predicate": "acquired", "reason_code": SB.SEAT_CHOICE_NOT_ARMED})]


def test_a_bundle_with_seat_choice_everywhere_records_nothing(monkeypatch):
    marks, _ = _run(monkeypatch, _bundle(armed={"offers", "acquired"}))
    assert marks == []


def test_a_bundle_with_none_records_every_predicate_once_per_run(monkeypatch):
    marks, seen = _run(monkeypatch, _bundle(armed=set()))
    assert sorted(kw["predicate"] for _, _, kw in marks) == ["acquired", "offers"]
    assert seen == {f"{SB.SEAT_CHOICE_NOT_ARMED}:acquired", f"{SB.SEAT_CHOICE_NOT_ARMED}:offers"}


def test_no_bundle_records_nothing(monkeypatch):
    marks, _ = _run(monkeypatch, None)
    assert marks == []


def test_the_steps_that_host_seat_sites_call_it():
    import inspect
    for fn in (SB.discover_relationship_candidates, SB.extract_relationships_trigger, SB.bind_relationships):
        assert "_record_seat_choice_not_armed(" in inspect.getsource(fn), fn.__name__
