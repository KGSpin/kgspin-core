"""Unit tests of kgspin_core.wiring_check: scoring, graph comparison, the call graph, the coverage rules, the report.

No model and no blueprint checkout: every input is built here. The wiring-check commands themselves run in CI as
`python -m kgspin_core.wiring_check coverage` and `... lorem` against the pinned blueprint.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from kgspin_core.wiring_check import (REPORT_SCHEMA_VERSION, PassageRow, WiringReport, canonical_graph, check_coverage,
                                      diff_graphs, score_graph)
from kgspin_core.wiring_check.codegraph import build_code_graph
from kgspin_core.wiring_check.score import norm_name


# ── scoring ────────────────────────────────────────────────────────────────────────────────────────────────────────

X1 = ["X1"]
IDEAL = {
    "format": "kgspin-lorem-ideal/2", "passage": "X1",
    "entities": [{"name": "Talbrin Corporation", "type": "COMPANY", "passages": X1},
                 {"name": "Ruvo", "type": "COMMERCIAL_OFFERING", "passages": X1},
                 {"name": "Velmora", "type": "COMPANY", "also": ["Velmora group"], "passages": X1}],
    "relationships": [{"subject": "Talbrin Corporation", "predicate": "offers", "object": "Ruvo", "passages": X1}],
    "absent_entities": [{"name": "clinics", "passages": X1}],
    "absent_relationships": [{"subject": "Talbrin Corporation", "predicate": "acquired", "object": "Velmora",
                              "passages": X1}],
    "no_other_relationships": {"passages": X1},
}


def _g(ents, rels):
    return {"entities": [{"name": n, "type": t, "confidence": None} for n, t in ents],
            "relationships": [{"subject": s, "predicate": p, "object": o, "confidence": None, "sources": []}
                              for s, p, o in rels]}


def test_norm_name_ignores_case_marks_spacing_and_a_leading_the():
    assert norm_name("The  Lumio™ ") == norm_name("lumio") == "lumio"
    assert norm_name("Brivane®") == "brivane"


def test_a_perfect_graph_satisfies_every_fact():
    g = _g([("Talbrin Corporation", "COMPANY"), ("Ruvo", "COMMERCIAL_OFFERING"), ("Velmora group", "COMPANY")],
           [("Talbrin Corporation", "offers", "Ruvo")])
    s = score_graph(g, IDEAL)
    assert (s.satisfied, s.total) == (7, 7) and not s.misses


def test_each_kind_of_fact_can_miss():
    g = _g([("Talbrin Corporation", "COMPANY"), ("Ruvo", "PERSON"), ("clinics", "COMPANY")],
           [("Talbrin Corporation", "acquired", "Velmora group")])
    s = score_graph(g, IDEAL)
    assert s.total == 7 and s.satisfied == 1  # only Talbrin's entity row holds
    text = "\n".join(s.misses)
    for needle in ("Ruvo (COMMERCIAL_OFFERING): found as ['PERSON']", "Velmora (COMPANY): not found",
                   "relationship Talbrin Corporation -offers-> Ruvo", "absent entity clinics",
                   "absent relationship Talbrin Corporation -acquired-> Velmora", "no other relationship"):
        assert needle in text


def test_an_entitys_other_spellings_are_facts_only_where_a_row_states_them():
    ideal = {**IDEAL, "relationships": [], "absent_entities": [], "absent_relationships": [],
             "entities": [{"name": "Talbrin Corporation", "type": "COMPANY", "aliases": ["The Talbrin", "TC"], "passages": ["T1"]}]}
    ideal.pop("no_other_relationships", None)
    ideal["passage"] = IDEAL["passage"]
    ideal["entities"][0]["passages"] = IDEAL["entities"][0]["passages"]
    g = _g([("Talbrin Corporation", "COMPANY")], [])
    assert score_graph(g, ideal).misses == ("alias 'The Talbrin' of Talbrin Corporation: not carried",
                                            "alias 'TC' of Talbrin Corporation: not carried")
    g["entities"][0]["aliases"] = ["Talbrin", "the talbrin", "TC"]
    s = score_graph(g, ideal)
    assert (s.satisfied, s.total) == (3, 4) and s.misses == ("no other alias of Talbrin Corporation: talbrin",)
    ideal["entities"][0].pop("aliases")
    assert score_graph(g, ideal).total == 1


# ── canonical graph and diff ───────────────────────────────────────────────────────────────────────────────────────

OUTPUT = {
    "elapsed_s": 3.2, "bundle_path": "/somewhere/else",
    "admitted_entities": [{"surface": "Ruvo", "object_id": "o2", "verdict": "typed:COMMERCIAL_OFFERING", "span": [30, 34]},
                          {"surface": "Talbrin Corporation", "object_id": "o1", "verdict": "typed:COMPANY", "span": [0, 19]}],
    "relationships": [{"subject": "o1", "predicate": "offers", "object": "o2", "confidence": 0.81234567, "support": 2,
                       "evidence_source": "anchor", "producers": {"anchor": 0.3, "cue_claim": 0.5}}],
}


def test_canonical_graph_drops_run_metadata_resolves_ids_and_rounds():
    g = canonical_graph(OUTPUT)
    assert set(g) == {"format", "entities", "relationships"}
    assert [e["name"] for e in g["entities"]] == ["Ruvo", "Talbrin Corporation"]
    assert g["entities"][0] == {"name": "Ruvo", "type": "COMMERCIAL_OFFERING", "confidence": None, "span": [30, 34]}
    assert g["relationships"] == [{"subject": "Talbrin Corporation", "predicate": "offers", "object": "Ruvo",
                                   "confidence": 0.8123, "sources": ["anchor", "cue_claim"], "support": 2}]


def test_canonical_graph_keeps_an_entitys_other_spellings():
    out = json.loads(json.dumps(OUTPUT))
    out["admitted_entities"][0]["aliases"] = ["The Ruvo"]
    g = canonical_graph(out)
    assert g["entities"][0]["aliases"] == ["The Ruvo"] and "aliases" not in g["entities"][1]


def test_rounding_hides_last_bit_noise_but_not_a_real_move():
    a = canonical_graph(OUTPUT)
    noisy = json.loads(json.dumps(OUTPUT))
    noisy["relationships"][0]["confidence"] = 0.81234569
    assert diff_graphs(a, canonical_graph(noisy)).empty
    moved = json.loads(json.dumps(OUTPUT))
    moved["relationships"][0]["confidence"] = 0.79
    moved["admitted_entities"].append({"surface": "Kesh", "object_id": "o3", "verdict": "typed:COMPANY"})
    d = diff_graphs(a, canonical_graph(moved))
    assert d.count() == 2
    assert any(line.startswith("+ entity Kesh") for line in d.lines())
    assert any(line.startswith("~ relationship Talbrin Corporation -offers-> Ruvo") for line in d.lines())


# ── call graph ─────────────────────────────────────────────────────────────────────────────────────────────────────

def _pkg(tmp: Path) -> Path:
    root = tmp / "src" / "toy"
    (root / "flow").mkdir(parents=True)
    (root / "__init__.py").write_text("")
    (root / "flow" / "__init__.py").write_text("")
    (root / "flow" / "steps.py").write_text(
        "from toy.flow.reads import read_floor\n"
        "from .reads import read_cue\n"
        "def admit(state):\n    return read_floor(state)\n"
        "def scan(state):\n    return [read_cue(x) for x in state]\n"
        "def unused(state):\n    return read_orphan(state)\n")
    (root / "flow" / "reads.py").write_text(
        "def read_floor(b):\n    return b.get('floor')\n"
        "def read_cue(b):\n    return b\n"
        "def read_orphan(b):\n    return b\n"
        "def never_called(b):\n    return b\n")
    return root


def test_call_graph_resolves_absolute_and_relative_imports(tmp_path):
    g = build_code_graph(_pkg(tmp_path))
    assert g.path(["toy.flow.steps:admit"], "toy.flow.reads:read_floor") == ["toy.flow.steps:admit", "toy.flow.reads:read_floor"]
    assert g.path(["toy.flow.steps:scan"], "toy.flow.reads:read_cue")
    assert g.path(["toy.flow.steps:admit", "toy.flow.steps:scan"], "toy.flow.reads:never_called") is None


# ── coverage rules ─────────────────────────────────────────────────────────────────────────────────────────────────

#: the toy schema's own text per slot (what the `not_a_lever` bases read)
TOY_SCHEMA_YAML = """\
rel:
  read_site: core
  floor: {surface: TUNABLE, value: float}
  cue: {surface: TUNABLE, value: list}
  orphan: {surface: BOOTSTRAP_ONLY, value: enum a | b, read_site: other}
  unread: {surface: BOOTSTRAP_ONLY, value: enum a | b, read_site: 'core:pending main reads it through a helper'}
  only: {surface: STRUCTURAL, value: enum one, read_site: 'schema_default:x'}
grp:
  blocky: {surface: TUNABLE, value: float}
prompt: {read_site: agentic}
"""


def _coverage_inputs(tmp: Path, *, tag_floor: bool = True, bundle: bool = True):
    core = tmp / "core"
    root = _pkg(tmp)
    (core / "src").mkdir(parents=True)
    root.rename(core / "src" / "kgspin_core")
    # the moved package keeps its `toy` imports, so its nodes are named after the new folder: rewrite the imports
    for f in (core / "src" / "kgspin_core").rglob("*.py"):
        f.write_text(f.read_text().replace("toy.", "kgspin_core."))
    fsm = {"capability_handlers": {"admit": ["kgspin_core.flow.steps:admit"], "scan": ["kgspin_core.flow.steps:scan"]},
           "fields": {
               "floor": {"schema_paths": ["rel.floor"], "sites": [{"seam": "kgspin_core.flow.reads:read_floor", "steps": ["admit"]}]},
               "cue": {"schema_paths": ["rel.cue"], "sites": [{"seam": "kgspin_core.flow.reads:read_cue", "steps": ["scan"]}]},
               "orphan": {"schema_paths": ["rel.orphan"], "sites": [{"seam": "kgspin_core.flow.reads:read_orphan", "steps": ["other"]}]},
               # a key that reads the whole `grp` block: a read site of the block, not of `grp/blocky`
               "grp": {"schema_paths": ["grp"], "sites": [{"seam": "kgspin_core.flow.reads:read_cue", "steps": ["scan"]}]},
           },
           "flows": {"discovery_deep": {"fields": {}}}}
    (core / "docs/architecture/contracts").mkdir(parents=True)
    (core / "docs/architecture/contracts/field-step-map.json").write_text(json.dumps(fsm))
    bp = tmp / "bp"
    (bp / "references/schemas").mkdir(parents=True)
    (bp / "references/schemas/v9.9.9.surface.json").write_text(json.dumps({"schema_version": "9.9.9", "surfaces": {
        "TUNABLE": {"slots": ["rel", "rel/floor", "rel/cue", "rel/orphan", "rel/unread", "rel/only", "grp",
                              "grp/blocky"]},
        "AGENTIC": {"slots": ["prompt"]}}}))
    (bp / "references/schemas/v9.9.9.yaml").write_text(TOY_SCHEMA_YAML)
    bed = bp / "references/beds/lorem"
    (bed / "flow").mkdir(parents=True)
    (bed / "flow/lorem_deep.FLOW.yaml").write_text("flow:\n  - step: admit\n  - step: scan\n")
    if bundle:
        (bed / "bundle").mkdir()
        (bed / "bundle/lorem.yaml").write_text("rel:\n  floor: 0.5\n  orphan: 1\n  cue: [x]\n  only: one\n"
                                                      "grp:\n  blocky: 0.2\n")
        (bed / "bundle/lorem.compiled.json").write_text("{}")
    fields = {"rel.R.cue": {"slot": "rel/cue", "status": "TAGGED", "passages": ["P2"]},
              "grp.blocky": {"slot": "grp/blocky", "status": "TAGGED", "passages": ["P3"]}}
    if tag_floor:
        fields["rel.R.floor"] = {"slot": "rel/floor", "status": "TAGGED", "passages": ["P1"]}
    (bed / "manifest.json").write_text(json.dumps({"bundle": {"bundle_schema_version": "9.9.9"}, "fields": fields}))
    return bp, core


#: what a measurement of the toy found, and what it left owed
TOY_RESPONSES = {"fields": {"rel/floor": {"passage": "P1", "moved": "facts"},
                            "rel/cue": {"passage": "P2", "moved": "numbers"}}}
TOY_DEBT = {"max": 1, "fields": ["grp/blocky"]}


def _toy_coverage(*, stale=None, **kw):
    """The check on the toy, whose bed has no passage files: ``stale`` is the answer to whether a record still stands."""
    from unittest.mock import patch
    kw = {"responses": TOY_RESPONSES, "debt": TOY_DEBT, **kw}
    with patch("kgspin_core.wiring_check.bed.load_bed"), \
            patch("kgspin_core.wiring_check.responses.stale", lambda *_a: stale):
        return check_coverage(**kw)


#: the toy's accepted list for the fields with no passage, read site or path
TOY_GAPS = {"rel/orphan": "accepted", "rel/unread": {"class": "bundle_unset", "reason": "accepted"},
            "rel/only": {"class": "not_a_lever", "basis": "single_legal_value", "reason": "one legal value"}}


def test_coverage_refuses_a_bed_with_no_flow_file_under_the_current_name(tmp_path):
    from kgspin_core.wiring_check.bed import BedError
    bp, core = _coverage_inputs(tmp_path)
    flow = bp / "references/beds/lorem/flow"
    (flow / "lorem_deep.FLOW.yaml").rename(flow / "lorem_deep.FLOW-v1.yaml")
    with pytest.raises(BedError, match=r"no \*\.FLOW\.yaml"):
        _toy_coverage(blueprint_root=bp, core_root=core)


def test_coverage_classifies_each_failure(tmp_path):
    bp, core = _coverage_inputs(tmp_path)
    rep = _toy_coverage(blueprint_root=bp, core_root=core)
    st = {f.field: f for f in rep.fields}
    assert st["prompt"].status == "NOT_ENGINE"
    assert st["rel/floor"].status == "MOVES_A_GRAPH"
    assert st["rel/floor"].path[-1] == "kgspin_core.flow.reads:read_floor" and st["rel/floor"].read_level == "field"
    assert st["rel/cue"].status == "MOVES_A_GRAPH"
    assert st["rel"].status == "CONTAINER"                                      # its children are the fields
    assert st["rel/orphan"].failures == ["NO_PASSAGE", "NO_PATH"]             # read only on a step the flow lacks
    assert st["rel/unread"].failures == ["NO_PASSAGE", "NO_READ_SITE"]
    # tagged, read with the block around it, and no passage is known to move: owed, and counted apart
    assert st["grp/blocky"].status == "KNOWN_DEBT" and st["grp/blocky"].read_level == "block"
    assert not rep.ok and {f.field for f in rep.failing} == {"rel/orphan", "rel/unread", "rel/only"}
    c = rep.counts()
    assert c["mechanisms_covered"] == 2   # read_floor (rel/floor) and read_cue (rel/cue), not through grp/blocky
    # containers and fields outside the engine are in neither the numerator nor the denominator
    assert (c["schema_fields"], c["not_engine"], c["containers"], c["behavioural_fields"],
            c["moves_a_graph"], c["moves_only_a_number"], c["known_debt"]) == (9, 1, 2, 6, 2, 1, 1)
    assert "6 behavioural fields" in rep.summary() and "2 move a passage's graph when changed (1 of them only a confidence)" in rep.summary()
    assert "1 known debt" in rep.summary()


def test_a_field_is_credited_only_by_a_passage_that_moves(tmp_path):
    bp, core = _coverage_inputs(tmp_path)
    run = lambda **kw: _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=TOY_GAPS, **kw)
    assert run().ok
    nothing = run(responses={"fields": {}})                                     # tagged and read, and no graph moved
    assert {f.field: f.failures for f in nothing.failing} == {"rel/floor": ["NOTHING_MOVES"], "rel/cue": ["NOTHING_MOVES"]}
    old = run(stale="the text of P1 changed")
    assert "field responses: rel/floor: the text of P1 changed; measure it again" in old.problems
    other = run(responses={"fields": {**TOY_RESPONSES["fields"], "rel/floor": {"passage": "P9", "moved": "facts"}}})
    assert [f.field for f in other.failing] == ["rel/floor"]                    # P9 is not tagged with the field


def test_the_debt_list_can_only_shrink(tmp_path):
    bp, core = _coverage_inputs(tmp_path)
    problems = lambda **debt: _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=TOY_GAPS, debt=debt).problems
    assert problems(max=1, fields=["grp/blocky"]) == []
    assert any("a new field is proven by a passage, not owed" in p for p in problems(max=0, fields=["grp/blocky"]))
    assert any("lower `max` to 1" in p for p in problems(max=2, fields=["grp/blocky"]))
    assert any("rel/floor moves P1: remove it" in p for p in problems(max=2, fields=["grp/blocky", "rel/floor"]))
    assert any("rel/orphan is ACCEPTED" in p for p in problems(max=2, fields=["grp/blocky", "rel/orphan"]))
    assert any("nope is not a field" in p for p in problems(max=2, fields=["grp/blocky", "nope"]))


def test_the_committed_debt_is_no_larger_than_when_it_was_first_counted():
    root = Path(__file__).resolve().parents[2] / "tests/wiring_check"
    debt = json.loads((root / "field-debt.json").read_text(encoding="utf-8"))
    proven = json.loads((root / "field-responses.json").read_text(encoding="utf-8"))
    assert len(debt["fields"]) == debt["max"] <= 17
    assert not set(debt["fields"]) & set(proven["fields"]) and proven["undeclared_reads"] == []


def test_a_read_of_a_key_the_schema_does_not_declare_fails_the_check(tmp_path):
    from kgspin_core.wiring_check.reads import Reads
    bp, core = _coverage_inputs(tmp_path)
    run = lambda **kw: _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=TOY_GAPS, **kw)
    seen = run(reads=Reads(undeclared={("rel", "*", "ghost")}))
    kept = run(responses={**TOY_RESPONSES, "undeclared_reads": ["rel/*/ghost"]})
    for rep in (seen, kept):
        assert rep.problems == ["the engine asks a bundle for rel/*/ghost, which the schema does not declare"]


def test_the_engine_asks_a_bundle_only_for_keys_the_schema_declares(monkeypatch):
    from kgspin_core.flow import native_bundle
    from kgspin_core.wiring_check.reads import asked_at_load
    compiled = CORE / "tests/fixtures/round/twowiki/bundle.json"
    assert asked_at_load(compiled).undeclared == set()
    monkeypatch.setattr(native_bundle.TypeView, "ghost", property(lambda self: self._spec().get("ghost")), raising=False)
    assert asked_at_load(compiled).undeclared == {("ontology", "*", "*", "ghost")}


def test_a_missing_lorem_bundle_fails_the_check(tmp_path):
    bp, core = _coverage_inputs(tmp_path, bundle=False)
    rep = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=TOY_GAPS)
    assert not rep.ok and any("lorem bundle instance is missing" in p for p in rep.problems)
    assert any("compiled lorem bundle is missing" in p for p in rep.problems)


def test_the_list_table_import_error_is_not_swallowed(tmp_path, monkeypatch):
    bp, core = _coverage_inputs(tmp_path)
    monkeypatch.setitem(sys.modules, "kgspin_core.flow.list_fields", None)
    with pytest.raises(ImportError):
        _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=TOY_GAPS)


def test_an_empty_list_reader_table_fails_the_check(tmp_path):
    bp, core = _coverage_inputs(tmp_path)
    assert _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=TOY_GAPS).ok
    rep = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=TOY_GAPS, list_table={})
    assert not rep.ok and any("list-reader table is empty" in p for p in rep.problems)


def test_not_a_lever_needs_a_basis_the_schema_bears_out(tmp_path):
    bp, core = _coverage_inputs(tmp_path)
    assert _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=TOY_GAPS).ok
    probs = lambda gaps: "\n".join(_toy_coverage(blueprint_root=bp, core_root=core, known_gaps=gaps).problems)
    assert "basis '' is not one of" in probs({**TOY_GAPS, "rel/only": {"class": "not_a_lever", "reason": "x"}})
    # `rel/unread` is BOOTSTRAP_ONLY, has two legal values and a read_site that says core reads it: no basis holds
    for basis in ("single_legal_value", "no_extraction_read", "deployment_pin", "prose", "identity", "retired",
                  "governance", "compile_only"):
        p = probs({**TOY_GAPS, "rel/unread": {"class": "not_a_lever", "basis": basis, "reason": "x"}})
        assert f"accepted rel/unread (not_a_lever): basis {basis}" in p and "does not hold" in p, basis


def test_relabelling_every_gap_not_a_lever_is_refused(tmp_path):
    """Relabelling every field that fails as `not_a_lever`, with and without a basis, is refused field by field."""
    bp, core = _coverage_inputs(tmp_path, tag_floor=False)
    failing_fields = ["rel/floor", "rel/orphan", "rel/unread"]   # TUNABLE, BOOTSTRAP_ONLY read off the flow, unset
    for basis in (None, "single_legal_value", "no_extraction_read", "deployment_pin", "identity"):
        gaps = {**TOY_GAPS, **{f: {"class": "not_a_lever", "reason": "laundered", **({"basis": basis} if basis else {})}
                               for f in failing_fields}}
        rep = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=gaps)
        assert not rep.ok, basis
        refused = {f for f in failing_fields if any(p.startswith(f"accepted {f} (not_a_lever)") for p in rep.problems)}
        assert refused == set(failing_fields), (basis, rep.problems)
    rep = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps={
        **TOY_GAPS, "rel/floor": {"class": "not_a_lever", "basis": "single_legal_value", "reason": "x"}})
    assert any("TUNABLE surface, a declared lever" in p for p in rep.problems)


def test_the_known_gaps_list_accepts_a_gap_and_refuses_a_stale_or_unknown_entry(tmp_path):
    bp, core = _coverage_inputs(tmp_path)
    gaps = dict(TOY_GAPS)
    assert _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=gaps).ok
    stale = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps={**gaps, "rel/floor": "x", "nope": "y"})
    assert not stale.ok
    assert any("rel/floor now has a passage, a read site and a path" in p for p in stale.problems)
    assert any("nope is not a field" in p for p in stale.problems)


def test_accepted_entries_carry_a_class_and_are_checked_against_what_the_check_can_see(tmp_path):
    bp, core = _coverage_inputs(tmp_path)
    ok = {"rel/orphan": {"class": "not_on_flow", "reason": "read only by other", "step": "other"},
          "rel/unread": {"class": "bundle_unset", "reason": "the bundle does not set it"},
          "rel/only": TOY_GAPS["rel/only"]}
    rep = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=ok)
    assert rep.ok, rep.problems
    assert rep.counts()["accepted_by_class"]["not_on_flow"] == 1 and rep.counts()["accepted"] == 3
    # a field read on the flow may be accepted only to say its tag grades nothing; the entry then moves it out
    demoted = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps={
        **ok, "rel/floor": {"class": "exercised_not_asserted", "reason": "no fact depends on it", "overrides": ["P1"]}})
    assert demoted.ok and demoted.counts()["known_debt"] == 1, demoted.problems
    unnamed = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps={
        **ok, "rel/floor": {"class": "exercised_not_asserted", "reason": "no fact depends on it"}})
    assert any("rel/floor now has a passage, a read site and a path" in p for p in unnamed.problems)   # a demotion must name the tags it overrides
    partial = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps={
        **ok, "rel/cue": {"class": "no_passage", "reason": "x", "overrides": ["P9"]}})
    assert any("the bed manifest tags ['P2'], the entry overrides ['P9']" in p for p in partial.problems)
    bad = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps={
        "rel/orphan": {"class": "bundle_unset", "reason": "x"},                 # but the bundle sets it
        "rel/unread": {"class": "invented", "reason": ""},                       # unknown class, no reason
        "rel": {"class": "no_passage", "reason": "x"},                           # a container
        "rel/cue": {"class": "not_a_lever", "reason": "x"}})                     # tagged, so not this class
    probs = "\n".join(bad.problems)
    assert "rel/orphan (bundle_unset): the lorem bundle sets it" in probs
    assert "class 'invented'" in probs and "rel/unread: no reason" in probs
    assert "accepted rel is a container" in probs and "accepted rel/cue now has a passage, a read site and a path" in probs
    wrong_step = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps={
        **ok, "rel/orphan": {"class": "not_on_flow", "reason": "x", "step": "admit"}})
    assert any("admit is a step of the lorem flow" in p for p in wrong_step.problems)


def test_a_field_loses_its_passage_and_fails(tmp_path):
    bp, core = _coverage_inputs(tmp_path, tag_floor=False)
    rep = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=TOY_GAPS)
    assert [f.field for f in rep.failing] == ["rel/floor"]


def test_a_stale_field_step_map_is_refused(tmp_path):
    bp, core = _coverage_inputs(tmp_path)
    fsm_path = core / "docs/architecture/contracts/field-step-map.json"
    fsm = json.loads(fsm_path.read_text())
    fsm["fields"]["floor"]["sites"][0]["seam"] = "kgspin_core.flow.reads:renamed_away"
    fsm_path.write_text(json.dumps(fsm))
    rep = _toy_coverage(blueprint_root=bp, core_root=core, known_gaps=TOY_GAPS)
    assert any("renamed_away, which is not in the code" in p for p in rep.problems)


# ── report ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_report_fails_only_on_what_it_cannot_judge_and_carries_extensions():
    rows = [PassageRow("A", "ok", score={"satisfied": 2, "total": 2, "misses": []}),
            PassageRow("B", "changed", baseline_diff=["- entity X (COMPANY, 0.9)"],
                       score={"satisfied": 1, "total": 2, "misses": ["m"]},
                       score_before={"satisfied": 2, "total": 2, "misses": []},
                       ext={"example": {"value": 0.3, "effect": 0.12}})]
    rep = WiringReport(header={"engine": {"commit": "abc"}}, rows=rows,
                       extensions=[{"name": "example", "version": "0.1", "columns": {"value": "v", "effect": "e"}}])
    assert not rep.failing
    d = rep.as_dict()
    assert d["schema_version"] == REPORT_SCHEMA_VERSION and d["totals"]["score"] == {"satisfied": 3, "total": 4}
    assert d["rows"][1]["ext"]["example"]["effect"] == 0.12
    rep.rows.append(PassageRow("C", "crashed", error="boom"))
    rep.rows.append(PassageRow("D", "unrecorded"))
    assert [r.passage for r in rep.failing] == ["C", "D"]
    assert "| B | changed | 1 | 2/2 | 1/2 |" in rep.markdown()


# ── runner, with a stand-in extractor ──────────────────────────────────────────────────────────────────────────────

FAKE_EXTRACTOR = '''
import argparse, json, pathlib, sys
ap = argparse.ArgumentParser()
ap.add_argument("--scenario-dir"); ap.add_argument("--out"); ap.add_argument("--main-entity")
ap.add_argument("--no-protagonist", action="store_true")
a, _ = ap.parse_known_args()
for f in sorted(pathlib.Path(a.scenario_dir).glob("*.txt")):
    if "CRASH" in f.read_text():
        sys.exit(3)
    if "REFUSE" in f.read_text():
        (pathlib.Path(a.out) / f"{f.stem}-output.json").write_text(json.dumps({"run_refused": "no lexicon"}))
        continue
    name = f.read_text().split()[0]
    out = {"admitted_entities": [{"surface": name, "object_id": "o1", "verdict": {"type": "COMPANY", "confidence": 0.9}},
                                 {"surface": a.main_entity or "Nobody", "object_id": "o2", "verdict": "COMPANY"}],
           "relationships": [{"subject": "o1", "predicate": "acquired", "object": "o2", "confidence": 0.5}]}
    (pathlib.Path(a.out) / f"{f.stem}-output.json").write_text(json.dumps(out))
'''


def _bed(tmp: Path, passages: dict):
    from kgspin_core.wiring_check.bed import load_bed
    bp = tmp / "bp"
    root = bp / "references/beds/lorem"
    for sub in ("bundle", "flow", "genre"):
        (root / sub).mkdir(parents=True)
    (root / "bundle/lorem.yaml").write_text("identity: {}\n")
    (root / "bundle/lorem.compiled.json").write_text("{}")
    (root / "flow/lorem_deep.FLOW.yaml").write_text("flow: []\n")
    (root / "genre/lorem.GENRE.yaml").write_text("identity: {}\n")
    (root / "master-data.json").write_text("{}")
    (root / "manifest.json").write_text("{}")
    for pid, (text, main) in passages.items():
        d = root / "passages" / pid
        d.mkdir(parents=True)
        (d / "passage.txt").write_text(text)
        (d / "passage.json").write_text(json.dumps({"passage": pid, "fields": ["f"], **({"main_entity": main} if main else {})}))
        (d / "ideal.json").write_text(json.dumps({"format": "kgspin-lorem-ideal/2", "passage": pid,
                                                  "entities": [{"name": text.split()[0], "type": "COMPANY",
                                                                "passages": [pid]}],
                                                  "relationships": []}))
    return load_bed(bp)


def test_the_bed_reads_unversioned_file_names_and_names_the_flow(tmp_path):
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", "SpinCo")})
    assert (bed.instance.name, bed.compiled.name) == ("lorem.yaml", "lorem.compiled.json")
    assert (bed.flow.name, bed.genre.name, bed.flow_name) == ("lorem_deep.FLOW.yaml", "lorem.GENRE.yaml", "lorem_deep")


def test_a_passages_other_names_of_its_main_entity_reach_the_extractor(tmp_path):
    from kgspin_core.wiring_check.bed import BedError, load_bed, load_passage
    from kgspin_core.wiring_check.runner import _batches, _extract
    _bed(tmp_path, {"P1": ("Vennick left.", "Orla Vennick"), "P2": ("Vennick left.", "Orla Vennick")})
    folder = tmp_path / "bp/references/beds/lorem/passages/P1"
    meta = json.loads((folder / "passage.json").read_text())
    (folder / "passage.json").write_text(json.dumps({**meta, "main_entity_aliases": ["Vennick"]}))
    bed = load_bed(tmp_path / "bp")
    assert list(_batches(bed.passages)) == [("Orla Vennick", "", "", "", "", "Vennick"), ("Orla Vennick", "", "", "", "")]
    script = tmp_path / "core/scripts/spec/run_extract.py"
    script.parent.mkdir(parents=True)
    script.write_text("import json, pathlib, sys\na = sys.argv\nout = pathlib.Path(a[a.index('--out') + 1])\n"
                      "for f in pathlib.Path(a[a.index('--scenario-dir') + 1]).glob('*.txt'):\n"
                      "    (out / f'{f.stem}-output.json').write_text(json.dumps({'argv': a}))\n")
    got = _extract(bed, tmp_path / "core", bed.passages, tmp_path / "work", python=sys.executable, allow_download=False,
                   timeout_s=60)
    argv = got["P1"]["argv"]
    assert argv[argv.index("--main-entity-alias") + 1] == "Vennick" and "--main-entity-alias" not in got["P2"]["argv"]
    for bad in ("Vennick", [""], [1]):
        (folder / "passage.json").write_text(json.dumps({**meta, "main_entity_aliases": bad}))
        with pytest.raises(BedError, match="main_entity_aliases"):
            load_passage(folder)
    del meta["main_entity"]
    (folder / "passage.json").write_text(json.dumps({**meta, "main_entity_aliases": ["Vennick"]}))
    with pytest.raises(BedError, match="beside a `main_entity`"):
        load_passage(folder)


@pytest.mark.parametrize("sub, new, old", [
    ("bundle", "lorem.yaml", "lorem.v1.yaml"),
    ("bundle", "lorem.compiled.json", "lorem.v1.compiled.json"),
    ("flow", "lorem_deep.FLOW.yaml", "lorem_deep.FLOW-v1.yaml"),
    ("genre", "lorem.GENRE.yaml", "lorem.GENRE-v1.yaml"),
])
def test_a_bed_file_with_a_version_in_its_name_is_not_read(tmp_path, sub, new, old):
    from kgspin_core.wiring_check.bed import BedError, load_bed
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", "SpinCo")})
    folder = bed.root / sub
    (folder / new).rename(folder / old)
    with pytest.raises(BedError, match="expected exactly one"):
        load_bed(bed.blueprint_root)


def _rewrite_ideal(bed, pid, edit):
    path = bed.root / "passages" / pid / "ideal.json"
    ideal = json.loads(path.read_text())
    edit(ideal)
    path.write_text(json.dumps(ideal))


@pytest.mark.parametrize("edit, message", [
    (lambda i: i["entities"][0].pop("passages"), r"entities\[0\] names no passage"),
    (lambda i: i["entities"][0].update(passages=[]), r"entities\[0\] names no passage"),
    (lambda i: i.update(absent_entities=["clinics"]), r"absent_entities\[0\] names no passage"),
    (lambda i: i.update(no_other_relationships=True), r"no_other_relationships names no passage"),
    (lambda i: i["relationships"].append({"subject": "A", "predicate": "acquired", "object": "B"}),
     r"relationships\[0\] names no passage"),
    (lambda i: i["entities"][0].update(passages=["P1", "P1"]), "names a passage twice"),
    (lambda i: i["entities"][0].update(passages=["P2"]), r"outside its graded unit \['P1'\]"),
    (lambda i: i.update(format="kgspin-lorem-ideal/1"), "expected 'kgspin-lorem-ideal/2'"),
])
def test_an_ideal_item_not_tied_to_its_passage_is_refused(tmp_path, edit, message):
    from kgspin_core.wiring_check.bed import BedError, load_bed
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", "SpinCo")})
    _rewrite_ideal(bed, "P1", edit)
    with pytest.raises(BedError, match=message):
        load_bed(bed.blueprint_root)


@pytest.mark.parametrize("edit, message", [
    (lambda i: i.update(format="kgspin-lorem-ideal/1"), "expected 'kgspin-lorem-ideal/2'"),
    (lambda i: i.pop("format"), "expected 'kgspin-lorem-ideal/2'"),
    (lambda i: i["entities"][0].pop("passages"), r"entities\[0\] names no passage"),
    (lambda i: i["absent_entities"][0].pop("passages"), r"absent_entities\[0\] names no passage"),
    (lambda i: i["absent_entities"][0].pop("name"), r"absent_entities\[0\] has no `name`"),
    (lambda i: i.update(no_other_relationships=True), "no_other_relationships names no passage"),
    (lambda i: i["relationships"][0].update(passages=["X2"]), r"outside its graded unit \['X1'\]"),
    (lambda i: i.pop("passage"), "names no `passage`"),
])
def test_the_scorer_refuses_an_ideal_not_tied_to_its_passages(edit, message):
    from kgspin_core.wiring_check.bed import BedError
    ideal = json.loads(json.dumps(IDEAL))
    edit(ideal)
    g = _g([("Talbrin Corporation", "COMPANY")], [])
    with pytest.raises(BedError, match=message):
        score_graph(g, ideal)


def test_the_loader_refuses_an_absent_entity_with_no_name(tmp_path):
    from kgspin_core.wiring_check.bed import BedError, load_bed
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", "SpinCo")})
    _rewrite_ideal(bed, "P1", lambda i: i.update(absent_entities=[{"passages": ["P1"]}]))
    with pytest.raises(BedError, match=r"absent_entities\[0\] has no `name`"):
        load_bed(bed.blueprint_root)


def test_run_lorem_end_to_end_with_a_stand_in_extractor(tmp_path):
    from kgspin_core.wiring_check import run_lorem
    core = tmp_path / "core"
    (core / "scripts/spec").mkdir(parents=True)
    (core / "scripts/spec/run_extract.py").write_text(FAKE_EXTRACTOR)
    base = tmp_path / "baseline"
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", "SpinCo"), "P2": ("Orvik appears once.", None)})
    rec = run_lorem(bed, core_root=core, baseline_dir=base, work_dir=tmp_path / "w1", record=True)
    assert {r.passage: r.status for r in rec.report.rows} == {"P1": "unrecorded", "P2": "unrecorded"}
    assert sorted(p.name for p in base.iterdir()) == ["P1.json", "P2.json", "meta.json"]
    again = run_lorem(bed, core_root=core, baseline_dir=base, work_dir=tmp_path / "w2")
    assert again.ok and {r.status for r in again.report.rows} == {"ok"}
    assert again.report.totals()["score"] == {"satisfied": 2, "total": 2}
    # a baseline moves, a passage crashes, a baseline loses its passage
    g = json.loads((base / "P1.json").read_text())
    g["relationships"][0]["confidence"] = 0.7
    (base / "P1.json").write_text(json.dumps(g))
    (base / "P9.json").write_text(json.dumps({"entities": [], "relationships": []}))
    (bed.passage("P2").dir / "passage.txt").write_text("CRASH now")
    bed = __import__("kgspin_core.wiring_check.bed", fromlist=["load_bed"]).load_bed(bed.blueprint_root)
    res = run_lorem(bed, core_root=core, baseline_dir=base, work_dir=tmp_path / "w3")
    st = {r.passage: r for r in res.report.rows}
    assert st["P1"].status == "changed" and st["P1"].baseline_diff[0].startswith("~ relationship Talbrin -acquired-> SpinCo")
    assert st["P2"].status == "crashed" and "extractor exit 3" in st["P2"].error
    assert st["P9"].status == "missing"
    assert not res.ok and {r.passage for r in res.report.failing} == {"P2", "P9"}
    # a record run with a crashed passage writes nothing: no graph, no meta, no deletion
    before = {p.name: p.read_bytes() for p in base.iterdir()}
    rec = run_lorem(bed, core_root=core, baseline_dir=base, work_dir=tmp_path / "w4", record=True)
    assert not rec.recorded and "P2" not in rec.graphs
    assert {p.name: p.read_bytes() for p in base.iterdir()} == before


def _meta(bed, pid, **more):
    """Write more keys into a passage's ``passage.json`` and load the bed again."""
    from kgspin_core.wiring_check.bed import load_bed
    path = bed.passage(pid).dir / "passage.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **more}))
    return load_bed(bed.blueprint_root)


READING = {"flow": "lorem_deep", "subject": "Talbrin", "predicate": "acquired", "object": "SpinCo", "reason": "trigger"}


def test_a_reading_a_passage_is_there_for_must_be_made(tmp_path, capsys):
    from kgspin_core.wiring_check import run_lorem
    from kgspin_core.wiring_check.__main__ import main
    core = tmp_path / "core"
    (core / "scripts/spec").mkdir(parents=True)
    formed = [{"formation_reason": {"element": "anchor_token", "reason": "trigger"}}]
    (core / "scripts/spec/run_extract.py").write_text(
        FAKE_EXTRACTOR + f"""
for f in pathlib.Path(a.out).glob("P1-output.json"):
    doc = json.loads(f.read_text())
    for r in doc["relationships"]:
        r["formations"] = {formed!r}
    f.write_text(json.dumps(doc))
""")
    bed = _meta(_bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", "SpinCo")}), "P1", readings=[READING])
    base = tmp_path / "baseline"
    assert run_lorem(bed, core_root=core, baseline_dir=base, work_dir=tmp_path / "w1", record=True).recorded
    assert run_lorem(bed, core_root=core, baseline_dir=base, work_dir=tmp_path / "w2").ok
    bed = _meta(bed, "P1", readings=[{**READING, "reason": "list_unit"}])
    res = run_lorem(bed, core_root=core, baseline_dir=base, work_dir=tmp_path / "w3")
    (row,) = res.report.rows
    assert not res.ok and row.status == "unread" and not row.baseline_diff
    assert row.error == "Talbrin -acquired-> SpinCo by list_unit: formed by ['trigger']"
    # a record run writes no baseline over a reading that was not made, and says so
    before = {p.name: p.read_bytes() for p in base.iterdir()}
    assert main(["--core-root", str(core), "--blueprint", str(bed.blueprint_root), "lorem", "--record",
                 "--baseline", str(base), "--work", str(tmp_path / "w5")]) == 1
    assert "1 did not make a reading" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in base.iterdir()} == before
    assert not run_lorem(bed, core_root=core, baseline_dir=tmp_path / "new", work_dir=tmp_path / "w6",
                         record=True).recorded and not (tmp_path / "new").exists()
    # a reading named for another flow is not asked of this one
    bed = _meta(bed, "P1", readings=[{**READING, "reason": "list_unit", "flow": "other"}])
    assert run_lorem(bed, core_root=core, baseline_dir=base, work_dir=tmp_path / "w4").ok


def test_a_reading_is_found_by_the_names_of_its_ends():
    from kgspin_core.wiring_check.graph import missing_readings
    out = {"admitted_entities": [{"object_id": "a", "surface": "The Talbrin®"}, {"object_id": "b", "surface": "SpinCo"}],
           "relationships": [{"subject": "a", "predicate": "acquired", "object": "b", "formations": [
               {"formation_reason": {"reason": "model_probability"}}, {"formation_reason": {"reason": "trigger"}}]}]}
    assert missing_readings(out, [READING], "lorem_deep") == []
    assert missing_readings(out, [{**READING, "object": "Orvik"}], "lorem_deep") == [
        "Talbrin -acquired-> Orvik by trigger: no such relationship"]
    assert missing_readings(out, [{**READING, "subject": "SpinCo", "object": "Talbrin"}], "lorem_deep")


@pytest.mark.parametrize("readings", [{"flow": "x"}, [{**READING, "reason": ""}], [{**READING, "more": "x"}],
                                      [{k: v for k, v in READING.items() if k != "flow"}]])
def test_a_malformed_reading_is_refused(tmp_path, readings):
    from kgspin_core.wiring_check.bed import BedError
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", None)})
    with pytest.raises(BedError, match="passage P1: passage.json `readings`"):
        _meta(bed, "P1", readings=readings)


def test_a_manifest_naming_a_passage_that_is_not_there_is_refused(tmp_path):
    from kgspin_core.wiring_check.bed import BedError, load_bed
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", None)})
    manifest = bed.root / "manifest.json"
    manifest.write_text(json.dumps({"fields": {"f": {"status": "TAGGED", "passages": ["P1"]}}}))
    load_bed(bed.blueprint_root)
    manifest.write_text(json.dumps({"fields": {"f": {"status": "TAGGED", "passages": ["P1", "P2"]}}}))
    with pytest.raises(BedError, match=r"passages the bed does not have: \['P2'\]"):
        load_bed(bed.blueprint_root)


def test_a_record_run_with_a_refused_passage_writes_nothing_and_exits_non_zero(tmp_path):
    from kgspin_core.wiring_check import run_lorem
    from kgspin_core.wiring_check.__main__ import main
    core = tmp_path / "core"
    (core / "scripts/spec").mkdir(parents=True)
    (core / "scripts/spec/run_extract.py").write_text(FAKE_EXTRACTOR)
    base = tmp_path / "baseline"
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", "SpinCo"), "P2": ("Orvik appears once.", None)})
    assert run_lorem(bed, core_root=core, baseline_dir=base, work_dir=tmp_path / "w1", record=True).recorded
    before = {p.name: p.read_bytes() for p in base.iterdir()}
    (bed.passage("P2").dir / "passage.txt").write_text("REFUSE this run")
    rc = main(["--core-root", str(core), "--blueprint", str(bed.blueprint_root), "lorem", "--record",
               "--baseline", str(base), "--work", str(tmp_path / "w2")])
    assert rc == 1
    assert {p.name: p.read_bytes() for p in base.iterdir()} == before   # the refused passage's empty graph is not written


# ── the ordinary-word lexicon ──────────────────────────────────────────────────────────────────────────────────────

def test_the_lorem_check_reads_the_blueprint_lexicon_unless_one_is_given(tmp_path):
    from kgspin_core.wiring_check.__main__ import BLUEPRINT_LEXICON, _ordinary_lexicon
    assert _ordinary_lexicon(None, tmp_path) is None
    shipped = tmp_path / BLUEPRINT_LEXICON
    shipped.mkdir(parents=True)
    (shipped / "manifest.json").write_text("{}")
    assert _ordinary_lexicon(None, tmp_path) == shipped
    assert _ordinary_lexicon(tmp_path / "other", tmp_path) == tmp_path / "other"


# ── the shipped inputs at the paths and formats the commands read ───────────────────────────────────────────────────
# Each is looked up by path or by format id; a rename that misses one must fail here, not read as empty.

CORE = Path(__file__).resolve().parents[2]


def test_the_shipped_accepted_list_is_at_the_path_and_format_the_commands_read():
    from kgspin_core.wiring_check.__main__ import KNOWN_GAPS, load_known_gaps
    assert len(load_known_gaps(CORE / KNOWN_GAPS)) > 0


def test_a_missing_or_renamed_accepted_list_is_refused(tmp_path):
    from kgspin_core.wiring_check.__main__ import load_known_gaps
    from kgspin_core.wiring_check.bed import BedError
    with pytest.raises(BedError, match="no accepted list"):
        load_known_gaps(tmp_path / "field-coverage-known-gaps.json")
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"format": "kgspin-contract-known-gaps/2", "fields": {"a": "r"}}))
    with pytest.raises(BedError, match="is format 'kgspin-contract-known-gaps/2'"):
        load_known_gaps(old)


@pytest.mark.parametrize("old_format", [False, True])
def test_lorem_coverage_refuses_a_missing_or_old_accepted_list_before_any_extraction(tmp_path, monkeypatch, capsys,
                                                                                     old_format):
    from kgspin_core.wiring_check import __main__ as cli
    _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", "SpinCo")})
    core = tmp_path / "core"
    if old_format:
        gaps = core / cli.KNOWN_GAPS
        gaps.parent.mkdir(parents=True)
        gaps.write_text(json.dumps({"format": "kgspin-contract-known-gaps/2", "fields": {}}))

    def no_extraction(*_a, **_k):
        raise AssertionError("run_lorem called before the accepted list was read")
    monkeypatch.setattr(cli, "run_lorem", no_extraction)
    assert cli.main(["--core-root", str(core), "--blueprint", str(tmp_path / "bp"), "lorem", "--coverage"]) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("FAIL the accepted list: ") and len(err.splitlines()) == 1
    assert ("is format 'kgspin-contract-known-gaps/2'" if old_format else "no accepted list") in err


def test_coverage_names_the_accepted_list_when_it_is_missing(tmp_path, capsys):
    from kgspin_core.wiring_check.__main__ import main
    assert main(["--core-root", str(tmp_path), "--blueprint", str(tmp_path / "bp"), "coverage"]) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("FAIL the accepted list: no accepted list at ")


@pytest.mark.parametrize("flow", ["", "-lorem_fan_out"])
def test_the_shipped_baselines_are_at_the_path_and_format_the_runner_reads(flow):
    from kgspin_core.wiring_check.__main__ import BASELINE as BASE
    from kgspin_core.wiring_check.graph import GRAPH_FORMAT
    from kgspin_core.wiring_check.runner import BASELINE_META, load_baselines
    BASELINE = f"{BASE}{flow}"
    baselines = load_baselines(CORE / BASELINE)
    assert len(baselines) > 0
    assert {g.get("format") for g in baselines.values()} == {GRAPH_FORMAT}
    assert json.loads((CORE / BASELINE / BASELINE_META).read_text())["format"] == GRAPH_FORMAT


def test_the_blueprint_pin_is_at_the_path_ci_reads():
    pin = [ln.strip() for ln in (CORE / "tests/wiring_check/blueprint.pin").read_text().splitlines()
           if ln.strip() and not ln.startswith("#")]
    assert len(pin) == 1 and len(pin[0]) == 40


def _with_flow_variant(bed, pid, name, *, ship=True):
    if ship:
        (bed.root / "flow/variants").mkdir(parents=True, exist_ok=True)
        (bed.root / f"flow/variants/{name}.FLOW.yaml").write_text("flow: []\n")
    path = bed.root / "passages" / pid / "passage.json"
    meta = json.loads(path.read_text())
    meta["flow_variant"] = name
    path.write_text(json.dumps(meta))


def test_a_passage_naming_a_flow_variant_runs_on_it_in_its_own_batch(tmp_path, monkeypatch):
    from kgspin_core.wiring_check import runner
    from kgspin_core.wiring_check.bed import load_bed
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", None), "P2": ("Talbrin sold SpinCo.", None)})
    _with_flow_variant(bed, "P2", "lorem_fan_out")
    bed = load_bed(bed.blueprint_root)
    assert (bed.passage("P1").flow_variant, bed.passage("P2").flow_variant) == (None, "lorem_fan_out")
    assert sorted(runner._batches(bed.passages)) == [("", "", "", "", ""), ("", "", "", "lorem_fan_out", "")]
    assert "flow/variants/lorem_fan_out.FLOW.yaml" in bed.digests()
    seen = []

    def _run(argv, **kw):
        seen.append((argv[argv.index("--flow") + 1], argv[argv.index("--flow-dir") + 1]))
        return type("P", (), {"returncode": 0})()
    monkeypatch.setattr(runner.subprocess, "run", _run)
    runner._extract(bed, tmp_path, bed.passages, tmp_path / "work", python="python", allow_download=False,
                    timeout_s=1)
    assert sorted(seen) == [("lorem_deep", str(bed.root / "flow")),
                            ("lorem_fan_out", str(bed.root / "flow/variants"))]


@pytest.mark.parametrize("args, flow, folder", [
    ([], None, "baseline"),
    (["--flow", "lorem_fan_out"], "lorem_fan_out", "baseline-lorem_fan_out"),
    (["--flow", "lorem_fan_out", "--baseline", "elsewhere"], "lorem_fan_out", None),
])
def test_the_lorem_check_runs_a_named_flow_against_that_flows_baselines(tmp_path, monkeypatch, args, flow, folder):
    from kgspin_core.wiring_check import __main__ as cli
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", None)})
    _with_flow_variant(bed, "P1", "lorem_fan_out")
    seen = {}

    class Stop(Exception):
        pass

    def _run(_bed, **kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(cli, "run_lorem", _run)
    core = tmp_path / "core"
    with pytest.raises(Stop):
        cli.main(["--core-root", str(core), "--blueprint", str(tmp_path / "bp"), "lorem", *args])
    assert seen["flow"] == (flow and bed.root / "flow/variants" / f"{flow}.FLOW.yaml")
    assert seen["baseline_dir"] == (core / "tests/wiring_check" / folder if folder else core / "elsewhere")


def test_the_lorem_check_refuses_a_flow_the_bed_does_not_ship(tmp_path, capsys):
    from kgspin_core.wiring_check.__main__ import main
    _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", None)})
    assert main(["--core-root", str(tmp_path), "--blueprint", str(tmp_path / "bp"), "lorem", "--flow", "none"]) == 1
    assert "no lorem flow variant 'none'" in capsys.readouterr().err


def test_a_passage_naming_a_flow_variant_the_bed_does_not_ship_is_refused(tmp_path):
    from kgspin_core.wiring_check.bed import BedError, load_bed
    bed = _bed(tmp_path, {"P1": ("Talbrin acquired SpinCo.", None)})
    _with_flow_variant(bed, "P1", "lorem_missing", ship=False)
    with pytest.raises(BedError, match="no lorem flow variant 'lorem_missing'"):
        load_bed(bed.blueprint_root)
