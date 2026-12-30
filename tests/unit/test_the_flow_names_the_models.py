"""The flow names every local model a run uses, and the run writes down the ones that answered.

A step that uses a model it does not name is refused when the flow is compiled, naming the step and what is missing;
the named model is the one built; what ran is recorded at first use with the revision that was loaded; and a
difference from the bundle's tuning record is reported and decides nothing. No GLiNER, relation or entailment model is
loaded: their tools are fakes.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import yaml

from kgspin_core.algebra import Calibrator
from kgspin_core.capabilities.model_ref import ModelRef, ModelRefRefused, parse_model_ref
from kgspin_core.capabilities.registry import CAPABILITIES
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.compiler import FlowCompileError, compile_flow
from kgspin_core.flow.executor import Executor
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS
from kgspin_core.provenance import models_ran as mr
from kgspin_core.replay.entity_memo import ENTITY_MODEL_MEMO, EntityModelMemo

from tests._ner_models_double import EN_CORE_WEB_SM_SHA256, GLINER, RELEX, SPACY
from tests._step import with_starting_knobs
from tests.flow.test_fan_out_restore_20260927 import _ELIG, FIXTURES, _Bundle

DOC = ("Acme Holdings Inc. sells the Zq Widget and cloud services worldwide. "
       "Acme Holdings Inc. acquired Beta Corp last year.")


def _raw(name):
    return yaml.safe_load((FIXTURES / f"{name}.FLOW.yaml").read_text(encoding="utf-8"))


def _step(raw, name):
    return next(s for s in raw["flow"] if s["step"] == name)


# --- refused at load, naming the step and what is missing -----------------------------------------------------------

SEATS = ("claim_spans", "discover_relationship_candidates", "extract_relationships_trigger")


@pytest.mark.parametrize("flow, step, knob", [
    ("discovery_deep", "detect_entities", "models"),
    ("fan_out_deep", "evidence_model_ner", "models"),
    ("fan_out_deep", "claim_spans", "models"),
    ("discovery_deep", "discover_relationship_candidates", "models"),
    ("discovery_deep", "extract_relationships_trigger", "models"),
    ("discovery_deep", "extract_relationships_hmodule", "model"),
    ("fan_out_deep", "enrich_relation_model", "model"),
])
def test_a_step_that_uses_a_model_and_names_none_is_refused_at_load(flow, step, knob):
    raw = _raw(flow)
    compile_flow(copy.deepcopy(raw))
    del _step(raw, step)[knob]
    with pytest.raises(FlowCompileError, match=f"required knob '{knob}'") as exc:
        compile_flow(raw)
    assert step in str(exc.value)


@pytest.mark.parametrize("flow, steps", [("discovery_rapid", SEATS[1:]), ("fan_out_rapid", SEATS[:2])])
def test_a_seat_step_may_be_told_to_ask_no_model_and_the_run_then_needs_none(flow, steps):
    from kgspin_core.tools.model_loading import models_for_run
    raw = _raw(flow)
    for step in steps:
        _step(raw, step)["models"] = {}
    assert models_for_run(compile_flow(copy.deepcopy(raw))) == [], "no hub model is looked for at load"
    # an empty map is a choice written down; a step that says nothing is still refused
    del _step(raw, steps[0])["models"]
    with pytest.raises(FlowCompileError, match="required knob 'models'"):
        compile_flow(raw)


def test_every_step_that_can_reach_a_model_requires_it_to_be_named():
    needs = {name: knob for name, c in CAPABILITIES.items() for knob in ("models", "model")
             if knob in c.knobs and c.knobs[knob].required}
    assert needs == {**dict.fromkeys((*SEATS, "detect_entities", "evidence_model_ner"), "models"),
                     "extract_relationships_hmodule": "model", "enrich_relation_model": "model"}
    for name, knob in needs.items():
        assert CAPABILITIES[name].knobs[knob].bootstrap is None, "the engine offers no model to start from"


def test_a_flow_with_no_parser_is_refused_naming_the_first_step_that_reads_the_parse():
    raw = _raw("discovery_rapid")
    del raw["dependencies"]["syntax_model"]
    with pytest.raises(FlowCompileError, match="names no dependencies.syntax_model"):
        compile_flow(raw)


def test_a_packaged_model_with_no_archive_is_refused():
    raw = _raw("discovery_rapid")
    del raw["dependencies"]["model_archives"]
    with pytest.raises(FlowCompileError, match=f"{SPACY} and dependencies.model_archives has no entry"):
        compile_flow(raw)
    raw = _raw("discovery_rapid")
    raw["dependencies"]["model_archives"]["another_model@1.0.0"] = {"url": "https://example.invalid/a.whl",
                                                                    "sha256": "a" * 64}
    with pytest.raises(FlowCompileError, match="which nothing in the flow names"):
        compile_flow(raw)


@pytest.mark.parametrize("step, body, needle", [
    ("detect_entities", {"models": {}}, "no model"),
    ("detect_entities", {"models": {"spacy": []}}, "no model"),
    ("detect_entities", {"models": {"gliner": ["acme/detector"]}}, "no revision"),
    ("detect_entities", {"models": {"gliner": ["acme/a@1", "acme/b@1"]}}, "this detector runs one per step"),
    ("detect_entities", {"models": {"gazetteer": ["acme/names@1"]}}, "gazetteer"),
    ("extract_relationships_hmodule", {"model": "acme/relations"}, "no revision"),
    ("extract_relationships_hmodule", {"model": ""}, "no model"),
    ("extract_relationships_hmodule", {"nli_model": "acme/nli"}, "no revision"),
    ("extract_relationships_hmodule", {"nli_verify": True}, "nli_verify"),
    ("detect_entities", {"components": ["spacy"]}, "components"),
])
def test_what_is_not_name_at_revision_is_refused_naming_the_step(step, body, needle):
    raw = _raw("discovery_deep")
    _step(raw, step).update(body)
    with pytest.raises(FlowCompileError, match=needle) as exc:
        compile_flow(raw)
    assert step in str(exc.value)


def test_a_reference_is_split_at_the_last_at_sign():
    assert parse_model_ref("org/name@refs/pr/1") == ModelRef("org/name", "refs/pr/1")
    for bad, needle in ((None, "no model"), ("org/name", "no revision"), ("@r", "no name"), ("org/name@", "no revision")):
        with pytest.raises(ModelRefRefused, match=needle):
            parse_model_ref(bad)


def test_a_genre_may_not_change_a_model():
    from kgspin_core.flow.native_genre import MalformedGenre, NativeGenre
    with pytest.raises(MalformedGenre, match="a genre may not change a model"):
        NativeGenre({"identity": {"name": "lorem"}, "ner_models_override": {"merge": "vote"}})


def test_a_compiled_bundle_is_read_as_the_compiler_wrote_it():
    """The compiler leaves its origin records beside `dependency_roles`; the pre-flight check reads past them."""
    from pathlib import Path

    from kgspin_core.execution.ner_models import model_sets
    from kgspin_core.flow.native_bundle import NativeBundle
    data = json.loads((Path(__file__).resolve().parents[2] / "packaging/kgspin/src/kgspin/data/bundle"
                       / "twowiki.compiled.json").read_text(encoding="utf-8"))
    data["ner_models"].setdefault("dependency_roles__origins", {})
    sets = model_sets(compile_flow(_raw("discovery_deep")), NativeBundle(data))
    assert [m.ref.ref for s in sets for m in s.models] == [SPACY, SPACY]


# --- the named model is the one that runs, and is written down ------------------------------------------------------

@pytest.fixture
def built(monkeypatch):
    """A fake GLiNER tool for whatever is asked; the hub cache holds every revision as commit ``c-<revision>``."""
    asked = []

    class Model:
        def batch_predict_entities(self, texts, labels, **_):
            return [[{"text": "Zq Widget", "label": labels[0], "score": 0.9, "start": t.find("Zq Widget"),
                      "end": t.find("Zq Widget") + 9}] if "Zq Widget" in t else [] for t in texts]

        def predict_entities(self, text, labels, **_):
            return self.batch_predict_entities([text], labels)[0]

    def tool(name, revision, device=None):  # noqa: ARG001 - the factory's signature
        asked.append((name, revision))
        return SimpleNamespace(model_name=name, revision=revision, device="cpu", effective_backend="torch-cpu",
                               _load_model=Model)
    monkeypatch.setattr("kgspin_core.tools.gliner_tool.get_gliner_tool", tool)
    monkeypatch.setattr("kgspin_core.tools.gliner_tool.resident_tool", tool)
    monkeypatch.setattr("kgspin_core.tools.model_loading.snapshot_if_cached",
                        lambda name, revision=None: f"/cache/{name}/snapshots/c-{revision}")
    monkeypatch.setattr("kgspin_core.tools.model_loading.backbone_repos", lambda *_a: ["acme/encoder"])
    return asked


def _flow(detector="acme/detector@r7", families=("spacy", "gliner")):
    raw = with_starting_knobs(_raw("fan_out_balanced"))
    raw["identity"]["name"] = "names_the_models"
    for step in raw["flow"]:
        if "models" in step:
            step["models"] = {f: ([detector] if f == "gliner" else [SPACY]) for f in
                              (families if step["step"] == "evidence_model_ner" else ("gliner",))}
    return compile_flow(raw)


class _Labelled(_Bundle):
    ner_models = {"label_map": {"ORG": "ORG", "PERSON": "PERSON", "PRODUCT": "PRODUCT"}, "merge": "vote"}
    gliner_model_labels = {"COMPANY": "company", "COMMERCIAL_OFFERING": "offering"}


def _run(flow, **services):
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor", "master_data")}
               for t in ("COMPANY", "PERSON", "COMMERCIAL_OFFERING")}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, DOC, ontology=_ELIG, services={"bundle": _Labelled(), "calibrator": Calibrator(weights),
                                             "main_entity": _Bundle.MAIN_ENTITY, "doc_id": "d", **services})


def test_the_run_uses_the_named_models_and_records_what_answered(built):
    state = _run(_flow())
    assert built and set(built) == {("acme/detector", "r7")}, "the named model, and no other"
    rows = {(r["role"], r["model"]): r for r in state.models_ran.records}
    gliner = rows[("detector", "acme/detector")]
    assert (gliner["named_revision"], gliner["revision"], gliner["reads"]) == ("r7", "c-r7", ["acme/encoder@c-None"])
    assert gliner["device"] == "torch-cpu" and gliner["library"].startswith("gliner ") and not gliner["from_saved_record"]
    spacy = rows[("detector", "en_core_web_sm")]
    assert (spacy["revision"], spacy["artifact_sha256"]) == ("3.8.0", EN_CORE_WEB_SM_SHA256)
    assert spacy["step"] == gliner["step"] == "evidence_model_ner"
    assert ("parser", "en_core_web_sm") in rows
    json.dumps(state.models_ran.records)


def test_a_model_that_is_named_and_never_asked_is_not_on_the_record(built):
    state = _run(_flow(families=("spacy",)))
    asked_at = {r["step"] for r in state.models_ran.records if r["model"] == "acme/detector"}
    assert "evidence_model_ner" not in asked_at and len(asked_at) <= len({b for b in built}) * len(SEATS)


def test_a_step_that_asks_no_model_reaches_none(built):
    raw = with_starting_knobs(_raw("fan_out_rapid"))
    for step in raw["flow"]:
        if step["step"] in SEATS:
            step["models"] = {}
    state = _run(compile_flow(raw))
    assert not built, "the detector's tool is never asked for"
    assert {r["model"] for r in state.models_ran.records} == {"en_core_web_sm"}


def test_a_recorded_answer_is_kept_per_model_and_marked_when_served(built):
    memo = EntityModelMemo()
    _run(_flow(), **{ENTITY_MODEL_MEMO: memo})
    served = EntityModelMemo.from_json(json.loads(json.dumps(memo.to_json())))
    state = _run(_flow(), **{ENTITY_MODEL_MEMO: served})
    assert served.hits and not served.misses
    assert {r["from_saved_record"] for r in state.models_ran.records if r["step"] == "evidence_model_ner"
            and r["role"] == "detector"} == {True}
    other = EntityModelMemo.from_json(json.loads(json.dumps(memo.to_json())))
    built.clear()
    _run(_flow("acme/detector@r8"), **{ENTITY_MODEL_MEMO: other})
    assert other.misses and ("acme/detector", "r8") in built, "another revision's answers are never served"


def test_a_label_the_bundle_does_not_map_is_dropped_and_counted():
    with mr.bind() as run, mr.stepping(SimpleNamespace(name="detect_entities")):
        model = ModelRef("lorem_model", "1.0.0")
        mr.note(mr.DETECTOR, model, library="spacy", facts={"revision": "1.0.0"})
        for label in ("GADGET", "GADGET", "PLACE"):
            mr.note_unmapped_label(model, label)
    assert run.records[0]["unmapped_labels"] == {"GADGET": 2, "PLACE": 1}


def test_an_llms_record_keeps_what_was_asked_apart_from_what_answered():
    with mr.bind() as run, mr.stepping(SimpleNamespace(name="agentic_extract")):
        mr.note_llm(provider="lorem", model="lorem-large", upstream=None, answers=[
            {"provider": "host-a", "model": "lorem-large-07"}, {"provider": "host-a", "model": "lorem-large-07"},
            {"provider": None, "model": None}])
    [row] = run.records
    assert (row["provider"], row["model"]) == ("lorem", "lorem-large")
    assert row["answered_by"] == [{"provider": "host-a", "model": "lorem-large-07", "calls": 2},
                                  {"provider": None, "model": None, "calls": 1}]


# --- the comparison with the bundle's tuning record -----------------------------------------------------------------

RAN = [{"role": "detector", "step": "detect_entities", "model": "acme/detector", "named_revision": "main",
        "revision": "c7"}]


def _tuned(model="acme/detector", revision="c7", role="detector", flows=("f",), reads=()):
    return {"written_by": "t 1", "engine": "e", "digest": "d",
            "models": [{"role": role, "model": model, "revision": revision, "reads": list(reads),
                        "flows": list(flows)}]}


@pytest.mark.parametrize("stamp, result, line", [
    (None, mr.NO_STAMP, "models: no tuned record in the bundle"),
    (_tuned(), mr.SAME, "models: the same as the bundle's tuning record"),
    (_tuned(revision="c6"), mr.DIFFERENT,
     "models: detector differs (tuned with acme/detector@c6, ran acme/detector@c7)"),
    (_tuned(model="acme/other"), mr.DIFFERENT,
     "models: detector differs (tuned with acme/other@c7, ran acme/detector@c7)"),
    (_tuned(role="parser"), mr.NOT_IN_STAMP, "models: detector did not run in tuning on this flow (ran acme/detector@c7)"),
    (_tuned(flows=("another",)), mr.NOT_IN_STAMP,
     "models: detector did not run in tuning on this flow (ran acme/detector@c7)"),
])
def test_a_difference_from_the_tuning_record_is_said_in_one_line(stamp, result, line):
    rows = mr.differences(RAN, stamp, "f")
    assert [r["result"] for r in rows] == [result] and mr.difference_line(rows) == line


@pytest.mark.parametrize("tuned, result, line", [
    ("acme/encoder@e1", mr.SAME, "models: the same as the bundle's tuning record"),
    ("acme/encoder@e0", mr.DIFFERENT,
     "models: detector differs (tuned with acme/detector@c7 (reads acme/encoder@e0), "
     "ran acme/detector@c7 (reads acme/encoder@e1))")])
def test_the_text_encoder_a_detector_reads_is_part_of_the_comparison(tuned, result, line):
    """The detector's own revision does not fix it: the encoder is another repository, read at its newest revision."""
    rows = mr.differences([{**RAN[0], "reads": ["acme/encoder@e1"]}], _tuned(reads=[tuned]), "f")
    assert [r["result"] for r in rows] == [result] and mr.difference_line(rows) == line


# --- the shipped flows ----------------------------------------------------------------------------------------------

def test_no_shipped_flow_names_a_moving_revision_and_all_name_the_same_ones():
    named = set()
    for path in sorted(FIXTURES.glob("*.FLOW.yaml")):
        flow = compile_flow(yaml.safe_load(path.read_text(encoding="utf-8")))
        for step in flow.steps:
            named.update(m for models in (step.knobs.get("models") or {}).values() for m in models)
            named.update(step.knobs[k] for k in ("model", "nli_model") if k in step.knobs)
        named.update([flow.dependencies["syntax_model"]] if "syntax_model" in flow.dependencies else [])
    assert named == {SPACY, GLINER, RELEX}


def test_the_engine_names_no_checkpoint():
    """No hub id, commit or packaged-pipeline name is a value in the engine's code (prose may name one)."""
    import ast
    import re
    from pathlib import Path

    import kgspin_core
    hub_or_commit = re.compile(r"\b(?:urchade|knowledgator|cross-encoder|sentence-transformers|microsoft|BAAI|openai|google|"
                               r"deepseek|mistralai|meta-llama|anthropic)/[\w.-]+|\b[0-9a-f]{40}\b|"
                               r"\b(?:gemini|claude|gpt|llama|mistral|qwen|gemma)-?\d[\w.-]*|\ben_core_web_\w+")
    found = []
    root = Path(kgspin_core.__file__).parent
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        prose = {id(n.body[0].value) for n in ast.walk(tree)
                 if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.body and isinstance(n.body[0], ast.Expr)}
        found += [f"{path.relative_to(root)}:{n.lineno} {m.group()}" for n in ast.walk(tree)
                  if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in prose
                  for m in hub_or_commit.finditer(n.value)]
    assert not found, "\n".join(found)
