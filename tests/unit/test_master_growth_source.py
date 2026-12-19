"""``bind_with_source`` and the in-memory reference source (``kgspin_core.master_sources``).

- the reference store passes the interface's candidate source conformance kit at level 2, and a lookup-only
  view of it passes at level 1;
- the three ranking modes give the outcomes a reader expects from the scripted source scores;
- refusals: grow against a lookup-only source (``source_lookup_only``), no genre (``genre_missing``), a
  capability that does not match the methods;
- a lookup-only source binds exact and close names under snap_only and never writes;
- one document through ``bind_with_source`` equals the binder program on the same growth input, apart from
  the ``source`` name the program does not know;
- the folder program twice over the example folder gives the same bytes.
- the binder program asks a source named with ``--source <module>:<factory>``, and refuses one it cannot
  load.
"""

from __future__ import annotations

import json

import pytest
from kgspin_interface.candidate_source import CandidateSourceInfo
from kgspin_interface.ingest import ExtractDocument
from kgspin_interface.master_growth import GrowthRefused, ScoreScale
from kgspin_interface.testing import candidate_source_conformance

from kgspin_core.binder_program import growth_block, kg_dict, load_snapshot_service
from kgspin_core.master_binding import bind_with_source
from kgspin_core.master_sources import InMemoryCandidateStore, ReferenceMaster
from tests.unit._growth_lorem import (
    ARTIFACT,
    GENRES_OF_RECORD,
    REPO,
    SNAPSHOT,
    SNAPSHOT_ID,
    extract_of,
    run_program,
)

COMPILED = json.loads(ARTIFACT.read_text())
SERVICE, _SID = load_snapshot_service(SNAPSHOT, COMPILED)
MASTERS = [
    ReferenceMaster(master_id="pp:0001", canonical_name="Vexor Hub Pro", entity_type="GADGET",
                    type_family="PRODUCT", makers=["aa:0007"]),
    ReferenceMaster(master_id="pp:0002", canonical_name="Kestrel Tablet", entity_type="GADGET",
                    type_family="PRODUCT"),
    ReferenceMaster(master_id="pp:0010", canonical_name="Orbix Tablet Device", entity_type="GADGET",
                    type_family="PRODUCT"),
]


def _settings(mode, **match):
    record = {"mode": mode, "match": {"threshold": 0.85, "maker_must_agree": False, **match}}
    if mode == "grow":
        record["admission"] = {"min_documents": 1, "min_genres": 1, "min_same_maker_documents": 0}
    return {"format": "kgspin-growth-settings/1", "types": {"GADGET": {"master_growth": record}}}


def _document(*names, doc_id="lorem-source-01"):
    spec = {"entities": [[f"g{i}", "GADGET", n] for i, n in enumerate(names, start=1)],
            "relationships": []}
    return kg_dict(ExtractDocument.model_validate(extract_of(spec, doc_id)))


class LookupOnly:
    """A level 1 view of a store: describe and lookup only."""

    def __init__(self, store):
        self._store = store

    def describe(self):
        info = self._store.describe()
        return CandidateSourceInfo(name=info.name, capability="lookup", version=info.version,
                                   score_scale=info.score_scale)

    def lookup(self, *args, **kwargs):
        return self._store.lookup(*args, **kwargs)


def _store(**kwargs):
    return InMemoryCandidateStore(MASTERS, snapshot_id=SNAPSHOT_ID, **kwargs)


@pytest.mark.parametrize("level", [2, 1])
def test_reference_source_passes_the_conformance_kit(level):
    def make(seed):
        store = InMemoryCandidateStore(seed.masters, snapshot_id=seed.snapshot_id)
        return store if level == 2 else LookupOnly(store)

    checks = candidate_source_conformance(make)
    assert checks
    for check in checks:
        check()


def test_lookup_only_source_refuses_grow_by_name():
    with pytest.raises(GrowthRefused) as exc:
        bind_with_source(_document("Kestrel Pad"), SERVICE, COMPILED, _settings("grow"), "news_article",
                         LookupOnly(_store()), genres_of_record=GENRES_OF_RECORD)
    assert exc.value.reason == "source_lookup_only"


@pytest.mark.parametrize("genre", [None, ""])
def test_no_genre_is_genre_missing(genre):
    with pytest.raises(GrowthRefused) as exc:
        bind_with_source(_document("Kestrel Pad"), SERVICE, COMPILED, _settings("snap_only"), genre,
                         _store(), genres_of_record=GENRES_OF_RECORD)
    assert exc.value.reason == "genre_missing"


def test_capability_must_match_the_methods():
    class Liar(LookupOnly):
        def describe(self):
            return self._store.describe()  # says lookup_and_store, has no state/held/apply

    with pytest.raises(GrowthRefused) as exc:
        bind_with_source(_document("Kestrel Pad"), SERVICE, COMPILED, _settings("snap_only"),
                         "news_article", Liar(_store()), genres_of_record=GENRES_OF_RECORD)
    assert exc.value.reason == "growth_refused"


def test_lookup_only_snap_binds_exact_and_close_and_writes_nothing():
    bound = bind_with_source(_document("kestrel tablet", "Vexor Hub-Pro", "Zentra Loop"), SERVICE,
                             COMPILED, _settings("snap_only"), "news_article", LookupOnly(_store()),
                             genres_of_record=GENRES_OF_RECORD)
    decisions = {d.entity_id: d for d in bound.result.growth.decisions.values()}
    assert (decisions["g1"].step, decisions["g1"].resulting_id) == ("exact_alias", "pp:0002")
    assert (decisions["g2"].step, decisions["g2"].resulting_id) == ("fuzzy_alias", "pp:0001")
    assert (decisions["g3"].step, decisions["g3"].reason) == ("none", "snap_only")
    assert bound.result.growth.output.writes == () and not bound.applied


def _ranked(ranking, **match):
    store = _store(score_scale=ScoreScale(low=0, high=1),
                   source_scores={"Orbix Tab": {"pp:0010": 0.95},
                                  "Vexor Hub-Pro": {"pp:0001": 0.1, "pp:0002": 0.1}})
    settings = _settings("grow", ranking=ranking, **match)
    bound = bind_with_source(_document("Orbix Tab", "Vexor Hub-Pro"), SERVICE, COMPILED, settings,
                             "news_article", store, genres_of_record=GENRES_OF_RECORD)
    return {d.entity_id: (d.step, d.resulting_id, d.ranking_used)
            for d in bound.result.growth.decisions.values()}


def test_ranking_core_ignores_the_source():
    got = _ranked("core")
    # core: 'Orbix Tab' shares 2 of 3 tokens with 'Orbix Tablet Device' and is far in spelling: created;
    # the hyphen variant is one edit from 'Vexor Hub Pro': bound
    assert got["g1"][0] == "admitted" and got["g2"][:2] == ("fuzzy_alias", "pp:0001")


def test_ranking_source_follows_the_source():
    got = _ranked("source")
    # the source puts 'Orbix Tablet Device' at 0.95 and the only master it scored for the variant at 0.10;
    # a candidate the source did not score makes the entity fall back to core, so the variant still binds
    assert got["g1"][:2] == ("fuzzy_alias", "pp:0010")


def test_ranking_blend_needs_both():
    got = _ranked("blend", blend_weight=0.5)
    # 'Orbix Tab': core ~0.5 and source 0.95 blend under 0.85: created, not bound
    assert got["g1"][0] == "admitted"


def test_one_document_equals_the_program(tmp_path):
    store = _store()
    settings = _settings("grow")
    document = _document("Kestrel Pad", "Vexor Hub-Pro")
    bound = bind_with_source(document, SERVICE, COMPILED, settings, "news_article", store,
                             genres_of_record=GENRES_OF_RECORD, settings_source="file:" + "a" * 64)
    extract = extract_of({"entities": [["g1", "GADGET", "Kestrel Pad"], ["g2", "GADGET", "Vexor Hub-Pro"]],
                          "relationships": []}, "lorem-source-01")
    growth_input = {"format": "kgspin-core-growth-input/1", "doc_id": "lorem-source-01",
                    "genre": "news_article",
                    "entities": {k: v.model_dump(mode="json")
                                 for k, v in bound.growth_input.entities.items()}}
    for name, value in (("extract.json", extract), ("growth-input.json", growth_input),
                        ("growth-settings.json", settings)):
        (tmp_path / name).write_text(json.dumps(value))
    argv = ["--extract-json", str(tmp_path / "extract.json"), "--snapshot", str(SNAPSHOT),
            "--artifact", str(ARTIFACT), "--growth", str(tmp_path / "growth-input.json"),
            "--growth-settings", str(tmp_path / "growth-settings.json")]
    for genre in GENRES_OF_RECORD:
        argv += ["--genre-of-record", genre]
    code, out, err = run_program(argv)
    assert code == 0, err
    program = json.loads(out)
    ours = growth_block(bound.result.growth.output)
    assert ours.pop("source") == store.describe().name
    ours.pop("settings_source")
    theirs = dict(program["growth"])
    theirs.pop("settings_source")
    assert ours == json.loads(json.dumps(theirs))
    decided = {d.entity_id: d.model_dump(mode="json") for d in bound.result.growth.decisions.values()}
    for record in program["bindings"].values():
        if "growth_decision" in record:
            assert record["growth_decision"] == decided[record["growth_decision"]["entity_id"]]


EXAMPLE = REPO / "tests" / "fixtures" / "growth_folder"


def test_folder_program_twice_gives_the_same_bytes(tmp_path):
    from kgspin_core.growth_folder import main

    outs = []
    for run in ("a", "b"):
        out = tmp_path / run
        argv = ["--manifest", str(EXAMPLE / "manifest.json"), "--snapshot", str(SNAPSHOT),
                "--artifact", str(ARTIFACT), "--growth-settings", str(EXAMPLE / "growth-settings.json"),
                "--out", str(out)]
        for genre in GENRES_OF_RECORD:
            argv += ["--genre-of-record", genre]
        assert main(argv) == 0
        outs.append({p.name: p.read_bytes() for p in sorted(out.iterdir())})
    assert outs[0] == outs[1]
    assert sorted(outs[0]) == ["bindings.json", "decisions.json", "growth.json", "log.json",
                               "masters.json", "summary.json"]
    summary = json.loads(outs[0]["summary.json"])
    # the example's three documents: the pad is held by the first and admitted by the second; the third
    # binds it exactly
    assert summary["growth_by_step"] == {"admitted": 1, "exact_alias": 1, "none": 1}
    log = json.loads(outs[0]["log.json"])
    assert [row["op"] for row in log] == ["held", "master.create"]


def test_store_refuses_an_alias_of_another_family():
    from kgspin_interface.master_growth import GrowthOutput, GrowthWrite

    store = _store()
    before = store.state()
    write = GrowthWrite(op="alias.grow", seq=1, master_id="pp:0002",
                        authority="pp", type_family="ORG", entity_type="ORG", name="Kestrel Slab",
                        decision_id="0" * 64)
    with pytest.raises(GrowthRefused):
        store.apply(GrowthOutput(settings_source="file:" + "a" * 64,
                                 source=None, writes=(write,), held=(), observations=()))
    assert store.state() == before


FOLDER_CASES = sorted(p.name for p in (EXAMPLE / "cases").iterdir() if (p / "case.json").is_file())


@pytest.mark.parametrize("name", FOLDER_CASES)
def test_growth_folder_case(name, tmp_path):
    """Several documents through the folder program: each decision against its hand-written ideal."""
    from kgspin_core.growth_folder import main
    from tests.unit._growth_lorem import grown_id

    spec = json.loads((EXAMPLE / "cases" / name / "case.json").read_text())
    manifest = []
    for i, document in enumerate(spec["documents"], start=1):
        file = f"extract-{i:02d}.json"
        (tmp_path / file).write_text(json.dumps(extract_of(document, document["doc_id"])))
        manifest.append({"file": file, "genre": document["genre"]})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "growth-settings.json").write_text(json.dumps(spec["settings"]))
    argv = ["--manifest", str(tmp_path / "manifest.json"), "--snapshot", str(SNAPSHOT),
            "--artifact", str(ARTIFACT), "--growth-settings", str(tmp_path / "growth-settings.json"),
            "--out", str(tmp_path / "out")]
    for genre in GENRES_OF_RECORD:
        argv += ["--genre-of-record", genre]
    if spec["order_as_given"]:
        argv.append("--order-as-given")
    assert main(argv) == 0
    decisions = json.loads((tmp_path / "out" / "decisions.json").read_text())
    got = {(row["doc_id"], row["entity_id"]): row for row in decisions}
    order = [row["doc_id"] for row in decisions]
    given = [document["doc_id"] for document in spec["documents"]]
    want_order = given if spec["order_as_given"] else sorted(given)
    assert list(dict.fromkeys(order)) == want_order, f"{name}: load order {order}"
    for doc_id, entities in spec["ideal"].items():
        for eid, want in entities.items():
            row = got[(doc_id, eid)]
            assert (row["step"], row["reason"]) == (want["step"], want["reason"]), f"{name}/{doc_id}/{eid}"
            if want["bound_to"] is not None:
                assert row["resulting_id"] == grown_id(want["bound_to"][len("grown:"):])
    assert len(got) == sum(len(v) for v in spec["ideal"].values())


def test_store_apply_is_compare_and_set():
    from kgspin_interface.master_growth import GrowthOutput

    store = _store()
    stale = store.state()
    bound = bind_with_source(_document("Kestrel Pad"), SERVICE, COMPILED, _settings("grow"), "news_article",
                             store, genres_of_record=GENRES_OF_RECORD)
    assert bound.applied and store.state() != stale
    before = store.state()
    empty = GrowthOutput(settings_source="file:" + "a" * 64)
    with pytest.raises(GrowthRefused):
        store.apply(empty, expected_state=stale)
    assert store.state() == before
    store.apply(empty, expected_state=before)


def test_bind_with_source_refuses_a_state_that_moved():
    store = _store()

    class Moving(InMemoryCandidateStore):
        calls = 0

        def state(self):
            Moving.calls += 1
            real = super().state()
            return real if Moving.calls == 1 else real.model_copy(update={"growth_log_position": 9,
                                                                         "growth_log_head": "c" * 64})

    moving = Moving(MASTERS, snapshot_id=SNAPSHOT_ID)
    with pytest.raises(GrowthRefused, match="moved"):
        bind_with_source(_document("Kestrel Pad"), SERVICE, COMPILED, _settings("grow"), "news_article", moving,
                         genres_of_record=GENRES_OF_RECORD)
    assert moving.log_lines() == [] and store.log_lines() == []


def test_bind_with_source_passes_the_state_it_read_to_a_compare_and_set_store():
    seen = []

    class Spy(InMemoryCandidateStore):
        def apply(self, output, *, expected_state=None):
            seen.append(expected_state)
            return super().apply(output, expected_state=expected_state)

    spy = Spy(MASTERS, snapshot_id=SNAPSHOT_ID)
    before = spy.state()
    bound = bind_with_source(_document("Kestrel Pad"), SERVICE, COMPILED, _settings("grow"), "news_article", spy,
                             genres_of_record=GENRES_OF_RECORD)
    assert bound.applied and seen == [before]


def test_bind_with_source_calls_a_plain_apply_without_the_state():
    calls = []

    class Plain(InMemoryCandidateStore):
        def apply(self, output):  # the protocol's signature: no compare and set of its own
            calls.append(output)
            return super().apply(output)

    plain = Plain(MASTERS, snapshot_id=SNAPSHOT_ID)
    assert bind_with_source(_document("Kestrel Pad"), SERVICE, COMPILED, _settings("grow"), "news_article", plain,
                            genres_of_record=GENRES_OF_RECORD).applied
    assert len(calls) == 1


# --- the binder program's --source <module>:<factory> -------------------------------------------


def program_source_factory():
    """The factory the program tests below name with ``--source``."""
    return LookupOnly(_store())


def _source_argv(tmp_path, *extra):
    extract = extract_of({"entities": [["g1", "GADGET", "kestrel tablet"], ["g2", "GADGET", "Vexor Hub-Pro"]],
                          "relationships": []}, "lorem-source-01")
    (tmp_path / "extract.json").write_text(json.dumps(extract))
    (tmp_path / "growth-settings.json").write_text(json.dumps(_settings("snap_only")))
    argv = ["--extract-json", str(tmp_path / "extract.json"), "--snapshot", str(SNAPSHOT),
            "--artifact", str(ARTIFACT), "--growth-settings", str(tmp_path / "growth-settings.json"), *extra]
    for genre in GENRES_OF_RECORD:
        argv += ["--genre-of-record", genre]
    return argv


def test_the_program_asks_the_source_its_command_line_names(tmp_path):
    bound = bind_with_source(_document("kestrel tablet", "Vexor Hub-Pro"), SERVICE, COMPILED,
                             _settings("snap_only"), "news_article", program_source_factory(),
                             genres_of_record=GENRES_OF_RECORD)
    code, out, err = run_program(_source_argv(
        tmp_path, "--source", f"{__name__}:program_source_factory", "--genre", "news_article"))
    assert code == 0, err
    program = json.loads(out)
    assert program["growth"]["source"] == "in-memory-reference" and program["growth"]["writes"] == []
    decided = {d.entity_id: d.model_dump(mode="json") for d in bound.result.growth.decisions.values()}
    assert {r["growth_decision"]["entity_id"]: r["growth_decision"]
            for r in program["bindings"].values() if "growth_decision" in r} == decided
    assert decided["g1"]["resulting_id"] == "pp:0002"


@pytest.mark.parametrize("spec", ["no_factory_named", "no_such_module_here:make",
                                  f"{__name__}:no_such_factory"])
def test_a_source_that_cannot_be_loaded_is_refused_by_name(spec, tmp_path):
    code, out, err = run_program(_source_argv(tmp_path, "--source", spec, "--genre", "news_article"))
    assert (code, out) == (1, b"")
    assert json.loads(err.decode().strip().splitlines()[-1])["error"] == "source_refused"


@pytest.mark.parametrize("extra", [["--source", "m:f"], ["--genre", "news_article"],
                                   ["--source", "m:f", "--genre", "news_article", "--growth", "g.json"]])
def test_source_genre_and_growth_must_come_in_their_pairs(extra, tmp_path):
    assert run_program(_source_argv(tmp_path, *extra))[0] == 2


def test_bind_with_source_applies_for_a_store_whose_state_is_none_with_nothing_offered():
    calls = []

    class NoState(InMemoryCandidateStore):
        def state(self):
            return None

        def apply(self, output, *, expected_state=None):
            calls.append((output.source, expected_state))

    bound = bind_with_source(_document(), SERVICE, COMPILED, _settings("grow"), "news_article",
                             NoState(MASTERS, snapshot_id=SNAPSHOT_ID), genres_of_record=GENRES_OF_RECORD)
    assert bound.applied and calls == [("in-memory-reference", None)]


# --- a source whose own code fails: one JSON refusal line, never a traceback ------------------


def raising_factory():
    raise RuntimeError("factory broke")


not_callable_factory = 42


def not_a_source_factory():
    return object()


class _LookupRaises(LookupOnly):
    def lookup(self, *args, **kwargs):  # noqa: ARG002 - fails before reading them
        raise KeyError("lookup broke")


def lookup_raises_factory():
    return _LookupRaises(_store())


def _assert_source_refused(tmp_path, spec):
    code, out, err = run_program(_source_argv(tmp_path, "--source", spec, "--genre", "news_article"))
    assert (code, out) == (1, b"")
    last = json.loads(err.decode().strip().splitlines()[-1])
    assert last["error"] == "source_refused" and last["file"] == spec and spec in last["message"]
    return last


@pytest.mark.parametrize("factory", ["raising_factory", "not_callable_factory", "not_a_source_factory",
                                     "lookup_raises_factory"])
def test_a_source_whose_code_fails_is_refused_by_name(factory, tmp_path):
    _assert_source_refused(tmp_path, f"{__name__}:{factory}")


def test_a_source_module_that_raises_while_loading_is_refused_by_name(tmp_path, monkeypatch):
    folder = tmp_path / "mods"
    folder.mkdir()
    (folder / "growth_source_raises_on_import.py").write_text('raise ValueError("module broke")\n')
    monkeypatch.syspath_prepend(str(folder))
    _assert_source_refused(tmp_path, "growth_source_raises_on_import:make")
