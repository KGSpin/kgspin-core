"""The master growth lorem cases, run through the binder program (``python -m kgspin_core.master_binding``).

One folder per mechanism under ``tests/fixtures/binder_program/growth/`` (modes, steps, admission and hold
tests, veto and makers, known problems, ranking, refusals). Every name is invented; the settings values are
invented for the case and are not any bundle's values. Each case is checked two ways:

- against its IDEAL (``case.json``: per entity the step, state, reason, op, master, and whether a held row or a
  maker observation is returned), written from a careful reading of the rules, not from engine output;
- against its recorded bytes (``expected.json``), so any change to the program's output shows in review.

Re-record after a meant change (and say why in ``tests/wiring_check/README.md``):
``pytest tests/unit/test_master_growth_lorem.py --record-binder-baselines``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kgspin_interface.master_binding import ProvisionalKey, provisional_id, raw_name_of

from tests.unit._growth_lorem import (
    GROWTH,
    case_names,
    grown_id,
    load_case,
    program_argv,
    recorded_form,
    run_program,
    wire_files,
)

CASES = case_names()


def _record(request) -> bool:
    return bool(request.config.getoption("--record-binder-baselines", default=False))


def _materialise(name: str, record: bool) -> Path:
    folder = GROWTH / name
    files = wire_files(name)
    for file_name, text in files.items():
        path = folder / file_name
        if record:
            path.write_text(text)
        else:
            assert path.is_file() and path.read_text() == text, (
                f"{name}/{file_name} is not what case.json builds; re-record with --record-binder-baselines")
    return folder


def _ladder_id(spec, doc_id, bindings, eid):
    typ, name = next((t, n) for e, t, n in spec["entities"] if e == eid)
    record = bindings[eid]
    if record.get("growth_decision") is not None and record["binding"]["state"] == "bound":
        # decided by growth in this call: its ladder-time id is the provisional id the ladder gave it
        key = ProvisionalKey(raw_name=raw_name_of(name), discriminator=f"doc:{doc_id}",
                             discriminator_rule="source_document")
        return provisional_id(typ, key)
    if record["binding"]["state"] == "bound":
        return record["binding"]["master_id"]
    return provisional_id(typ, ProvisionalKey(**record["binding"]["provisional"]))


def _check_ideal(name, spec, data):
    doc_id = data["doc_id"]
    bindings = data["bindings"]
    growth = data["growth"]
    seq_of = {}
    for eid, want in sorted(spec["ideal"].items()):
        record = bindings[eid]
        decision = record.get("growth_decision")
        assert decision is not None, f"{name}/{eid}: no growth decision"
        got = {k: decision[k] for k in ("step", "state", "reason", "op")}
        assert got == {k: want[k] for k in got}, f"{name}/{eid}: {got} is not the ideal {want}"
        assert record["binding"]["state"] == want["state"]
        if want["bound_to"] is not None:
            target = want["bound_to"]
            target = grown_id(target[len("grown:"):]) if target.startswith("grown:") else target
            assert decision["resulting_id"] == target, f"{name}/{eid}: bound to {decision['resulting_id']}"
            assert record["binding"]["master_id"] == target
        seq_of[decision["seq"]] = eid
    for eid in spec["no_decision"]:
        assert "growth_decision" not in bindings[eid], f"{name}/{eid}: decided, but is not due"
    held = sorted(h["entity_id"] for h in growth["held"])
    assert held == sorted(e for e, w in spec["ideal"].items() if w["held"]), f"{name}: held rows {held}"
    observed = sorted(seq_of[o["seq"]] for o in growth["observations"])
    assert observed == sorted(e for e, w in spec["ideal"].items() if w["observed"]), \
        f"{name}: observations {observed}"
    ops = sorted((seq_of[w["seq"]], w["op"]) for w in growth["writes"])
    assert ops == sorted((e, w["op"]) for e, w in spec["ideal"].items() if w["op"]), f"{name}: writes {ops}"
    for eid, makers in (spec.get("makers") or {}).items():
        want = sorted(_ladder_id(spec, doc_id, bindings, m[len("ladder:"):]) if m.startswith("ladder:") else m
                      for m in makers)
        assert bindings[eid]["growth_decision"]["makers"] == want, f"{name}/{eid}: makers"
    for eid, used in (spec.get("ranking_used") or {}).items():
        assert bindings[eid]["growth_decision"]["ranking_used"] == used


@pytest.mark.parametrize("name", CASES)
def test_growth_lorem_case(name, request):
    spec = load_case(name)
    folder = _materialise(name, _record(request))
    code, out, err = run_program(program_argv(folder))
    recorded = recorded_form(code, out, err)
    expected_path = folder / "expected.json"
    if _record(request):
        expected_path.write_text(json.dumps(recorded, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    if spec["refusal"] is not None:
        assert recorded == {"exit": 1, "error": spec["refusal"]}, f"{name}: {err.decode()[-400:]}"
        assert out == b""
    else:
        assert code == 0, f"{name}: {err.decode()[-600:]}"
        _check_ideal(name, spec, json.loads(out))
        fingerprint = json.loads(out)["binder_fingerprint"]
        assert fingerprint.startswith("kgspin-core-binder/4;") and ";growth=on;settings=" in fingerprint
    assert json.loads(expected_path.read_text()) == recorded, f"{name}: output moved from expected.json"


def test_every_case_folder_has_its_files():
    assert len(CASES) >= 40
    for name in CASES:
        spec = load_case(name)
        assert spec["why"].strip(), name
        assert (spec["refusal"] is None) == bool(spec["ideal"] or spec["no_decision"]), name


def test_permutation_gives_the_same_bytes(tmp_path):
    """Entities, relationships, candidate sets and candidates in reversed input order: the same output."""
    name = "v4-maker-is-grown"
    folder = GROWTH / name
    code, out, _ = run_program(program_argv(folder))
    assert code == 0
    extract = json.loads((folder / "extract.json").read_text())
    extract["entities"].reverse()
    extract["relationships"].reverse()
    gi = json.loads((folder / "growth-input.json").read_text())
    gi["entities"] = dict(reversed(list(gi["entities"].items())))
    for s in gi["entities"].values():
        s["candidates"].reverse()
    (tmp_path / "extract.json").write_text(json.dumps(extract))
    (tmp_path / "growth-input.json").write_text(json.dumps(gi))
    (tmp_path / "growth-settings.json").write_text((folder / "growth-settings.json").read_text())
    code2, out2, _ = run_program(program_argv(tmp_path))
    assert code2 == 0 and out2 == out


def test_twice_run_gives_the_same_bytes():
    folder = GROWTH / "a5-all-three"
    first = run_program(program_argv(folder))
    assert first[0] == 0 and run_program(program_argv(folder)) == first


def test_settings_needed_with_growth_is_a_usage_error():
    folder = GROWTH / "s1-exact-case"
    argv = [a for a in program_argv(folder) if a != "--genre-of-record" and a not in (
        "arxiv_paper", "news_article", "sec_filing")]
    assert run_program(argv)[0] == 2


def test_every_decision_validates_and_agrees_with_its_binding():
    from kgspin_interface.ingest import BindingRecord

    for name in CASES:
        if load_case(name)["refusal"] is not None:
            continue
        data = json.loads((GROWTH / name / "expected.json").read_text())
        for record in data["bindings"].values():
            BindingRecord.model_validate(record)  # runs growth_decision_binding_conflict
