"""A number the engine applies is the bundle's: change the field and the behaviour moves; where nothing says it, the
bundle is refused at load, by the setting's name. Every name is invented; no model is loaded."""
from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import kgspin_core
import kgspin_core.tools.relation_model as rm
from kgspin_core.algebra.calibration import CalibrationError, Calibrator
from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe, type_evidence
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.flow import _reading_worth as RW
from kgspin_core.flow import consensus
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.native_bundle import NativeBundle
from kgspin_core.flow.state import FlowState
from kgspin_core.replay.relation_memo import _MemoTool
from kgspin_core.tools.relex_tool import RelexTool, get_relex_tool
from tests._step import compiled_step
from tests.fixtures.unread_levers.synthetic import build_artifact
from tests.unit import test_bug1068_agentic_type_floor_20261204 as claims
from tests.unit import test_bug1070_agentic_subject_seat_20261204 as declared

FIRST, SECOND = "Orvane Corp", "Tellmark Inc"
TEXT = f"{FIRST} now owns all of {SECOND}."
SOURCES = ("anchor", "construction", "cue_claim", "model_proposal", "agentic_proposal")


def _step(name, **knobs):
    return compiled_step(0, CAPABILITIES[name], (), knobs)


def _artifact(floors=0.5, **relation_model):
    art = build_artifact()
    for name, spec in art["relationships"].items():
        at = floors.get(name, 0.5) if isinstance(floors, dict) else floors
        spec["confidence_floor"] = dict.fromkeys(SOURCES, at)
    art["relation_model"].update(relation_model)
    return art


def _summed(art, name="acquired"):
    from kgspin_core.flow._rel_producers import PRODUCERS
    art["relationships"][name].update(confidence_floor={"mass": 0.2},
                                      evidence_weights={p: {"value": 1.0} for p in PRODUCERS})
    return art


# ------------------------------------------------------------------ the relation model's cut-off


def _asked(monkeypatch, art, step="enrich_relation_model", **knobs):
    """What the step asks the relation model for: its keyword arguments."""
    calls = []

    class Tool:
        def predict_relations_batch(self, windows, _labels, **options):
            calls.append(options)
            return [[] for _ in windows]
    monkeypatch.setattr(rm, "get_relation_tool", lambda *_a, **_k: Tool())
    state = FlowState()
    state.put("layout_document", [{"text": TEXT, "sentences": [
        {"index": 0, "start": 0, "end": len(TEXT), "text": TEXT, "section_id": "default"}]}])
    objs = []
    for name in (FIRST, SECOND):
        at = TEXT.index(name)
        markers = MarkerArray()
        markers.append(EvidenceMarker(source_id="gliner", family="gliner", type_name="COMPANY", raw_score=0.9))
        obj = TypedObject(object_id=f"default:{name.lower()}", markers=markers, attributes={
            "surface": name, "span": (at, at + len(name)), "all_spans": [(at, at + len(name))]})
        obj.verdict = observe(markers, ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1),
                              Calibrator({"COMPANY": {"gliner": 1.0}}))
        objs.append(obj)
    state.put("entity_candidate", objs)
    getattr(sb, step)(state, _step(step, **knobs), NS(services={"bundle": NativeBundle(art)}, flow=None))
    (only,) = calls
    return only


@pytest.mark.parametrize("lowest", [0.1, 0.45])
def test_the_fan_out_step_keeps_what_the_lowest_model_floor_could_admit(monkeypatch, lowest):
    assert _asked(monkeypatch, _artifact({"offers": lowest}))["threshold"] == lowest


def test_a_declared_relation_threshold_is_the_cut_off(monkeypatch):
    assert _asked(monkeypatch, _artifact(relation_threshold=0.22))["threshold"] == 0.22
    assert _asked(monkeypatch, _summed(_artifact(relation_threshold=0.22)))["threshold"] == 0.22


def test_with_no_declared_threshold_and_a_relationship_with_no_model_floor_it_is_the_steps_own(monkeypatch):
    art = _summed(_artifact(0.1))                                  # one relationship keeps a floor: not calculated from it
    assert NativeBundle(art).relation_score_cutoff is None
    for own in (0.37, 0.12):
        assert _asked(monkeypatch, art, pair_threshold=own)["threshold"] == own


def test_the_order_is_declared_then_calculated():
    def cutoff(art):
        value, basis = NativeBundle(art).relation_score_cutoff
        return value, basis.split(",")[0]
    assert cutoff(_summed(_artifact(0.1, relation_threshold=0.22))) == (0.22, "relation_model.relation_threshold")
    assert cutoff(_artifact(0.1, relation_threshold=0.22)) == (0.22, "relation_model.relation_threshold")
    assert cutoff(_artifact({"offers": 0.1}, relation_threshold=None)) == (
        0.1, "relationships.offers.confidence_floor.model_proposal")


CUT_OFF_NAME = re.compile(r"relation_(score_)?(threshold|cut_?off)$", re.IGNORECASE)
#: every function between the bundle and the relation model that carries the cut-off
CUT_OFF_CODE = {"relation_score_cutoff", "relation_model", "enrich_relation_model", "resolve", "get_relation_tool",
                "configured", "get_relex_tool", "predict_relations_batch"}


def _numbers_given_to_the_cut_off(tree):
    """``(line, number)`` for a number written against a name of the relation cut-off, or a fraction written in the code
    that carries it."""
    def fraction(node):
        return isinstance(node, ast.Constant) and isinstance(node.value, float) and 0.0 < node.value < 1.0

    def number(node):
        return any(isinstance(n, ast.Constant) and type(n.value) in (int, float) for n in ast.walk(node))
    for node in ast.walk(tree):
        pairs = []
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            pairs = [(getattr(t, "id", getattr(t, "attr", "")), node.value) for t in targets]
        elif isinstance(node, ast.Call):
            pairs = [(k.arg or "", k.value) for k in node.keywords]
        elif isinstance(node, ast.Dict):
            pairs = [(k.value, v) for k, v in zip(node.keys, node.values)
                     if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            named = [*a.posonlyargs, *a.args]
            pairs = [(p.arg, d) for p, d in zip(named[len(named) - len(a.defaults):], a.defaults)]
            pairs += [(p.arg, d) for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
            if node.name in CUT_OFF_CODE:
                yield from ((n.lineno, n.value) for n in ast.walk(node) if fraction(n))
        yield from ((v.lineno, ast.unparse(v)) for name, v in pairs if CUT_OFF_NAME.search(name) and number(v))


@pytest.mark.parametrize("code", ["cfg = {'relation_threshold': 0.3}", "relation_threshold = 0.3",
                                  "f(relation_threshold=0.3)", "def f(*, relation_threshold=0.3): pass",
                                  "def f(relation_threshold: float = 0.3): pass", "x.relation_score_cutoff = y or 0.3",
                                  "def relation_score_cutoff(self): return 0.3, 'default'"])
def test_the_search_for_a_default_finds_one(code):
    assert list(_numbers_given_to_the_cut_off(ast.parse(code)))


def test_the_engine_writes_no_default_for_the_cut_off():
    root = Path(kgspin_core.__file__).parent
    names, found = set(), {}
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names |= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        if hits := list(_numbers_given_to_the_cut_off(tree)):
            found[path.relative_to(root).as_posix()] = [number for _line, number in hits]
    assert found == {}
    assert CUT_OFF_CODE <= names, "a function the search names is gone: name the one that carries the cut-off now"


def test_the_shipped_2wiki_bundle_runs_on_a_fan_out_flow_at_the_steps_threshold(monkeypatch):
    """The whole flow on the shipped bundle as it is: its relation threshold is null, and every
    relationship is on a summed floor. The detector and the relation model are stand-ins."""
    from kgspin_core.algebra import Calibrator as Weights
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.compiler import compile_flow_file
    from kgspin_core.flow.executor import Executor
    from tests._round import round_bundle

    person, place = "Ada Example", "Testville"
    text = f"{person} was a writer.\n{person} was born in {place}.\n"
    asked = []

    def detect(passage, _labels=None, **_k):
        return [{"text": name, "start": at, "end": at + len(name), "spacy_type": kind}
                for name, kind in ((person, "INDIVIDUAL_PERSON"), (place, "GPE")) if (at := passage.find(name)) >= 0]

    class Tool:
        def predict_relations_batch(self, windows, _labels, **options):
            asked.append(options["threshold"])
            return [[] for _ in windows]
    monkeypatch.setattr("kgspin_core.execution.ner.spacy._spacy_extract_entities", detect)
    monkeypatch.setattr("kgspin_core.execution.ner.spacy._spacy_extract_batch",
                        lambda texts, _labels, **_k: [detect(t) for t in texts])
    monkeypatch.setattr("kgspin_core.execution._gliner_labels.gliner_hits_batch", lambda texts, _p: [[] for _ in texts])
    monkeypatch.setattr(sb, "_assert_attempted_detectors_placed", lambda *_a, **_k: None)
    monkeypatch.setattr(rm, "get_relation_tool", lambda *_a, **_k: Tool())

    raw = round_bundle("twowiki")
    assert raw["relation_model"]["relation_threshold"] is None
    bundle = NativeBundle(raw)
    weights = {n: s.evidence_weights for n, s in bundle.ontology.items() if s.evidence_weights is not None}
    flow = Path(__file__).resolve().parents[1] / "fixtures" / "flows" / "fan_out_deep.FLOW.yaml"
    compiled = compile_flow_file(flow)
    (own,) = [s.knobs["pair_threshold"] for s in compiled.steps if s.name == "enrich_relation_model"]
    state = Executor(ALGEBRA_BINDINGS.extend(sb.SPINE_BINDINGS)).run(
        compiled, text, ontology=bundle.ontology.eligibility,
        services={"bundle": bundle, "calibrator": Weights(weights), "main_entity": person, "doc_id": "two-wiki"})
    assert asked and set(asked) == {own}
    (said,) = [e for e in state.signal_ledger()["mechanism_events"]
               if e["mechanism"] == "relation_model_enrichment" and "relation_threshold" in e["inputs"]]
    assert said["inputs"]["relation_threshold"] == own
    assert said["inputs"]["basis"] == "the step's pair_threshold"
    assert {o.attributes["surface"] for o in state.get("entity_candidate")} >= {person, place}


@pytest.mark.parametrize("knob", [0.2, 0.6])
def test_the_typed_pair_step_keeps_its_own_threshold(monkeypatch, knob):
    asked = _asked(monkeypatch, _artifact(), step="extract_relationships_hmodule", pair_threshold=knob)
    assert asked == {"threshold": knob, "top_k": 1}


@pytest.mark.parametrize("written, asked", [(2, 2), (5, 5), ({"typed_pair": 4, "anchor": 1}, 4)])
def test_the_labels_kept_per_pair_are_the_bundles(monkeypatch, written, asked):
    assert _asked(monkeypatch, _artifact(labels_per_pair=written))["top_k"] == asked
    assert rm.resolve({"entity_threshold": 0.1, "relation_threshold": None, "labels_per_pair": written})[
        "labels_per_pair"]["typed_pair"] == asked


@pytest.mark.parametrize("wrong", [0, True, None, "2", {"typed_pair": 1}, {"typed_pair": 1, "anchor": 0}])
def test_a_label_count_that_is_none_is_refused(wrong):
    with pytest.raises(rm.RelationModelRefused, match="labels_per_pair"):
        rm.resolve({"entity_threshold": 0.1, "relation_threshold": None, "labels_per_pair": wrong})


def test_no_reader_of_the_relation_model_holds_a_number_of_its_own():
    for fn, names in ((sb._relation_model_propose, ("pair_threshold", "entailment_min", "anchor_threshold")),
                      (RelexTool.__init__, ("entity_threshold",)), (get_relex_tool, ("entity_threshold",)),
                      (RelexTool.predict_relations_batch, ("threshold", "top_k")),
                      (_MemoTool.predict_relations_batch, ("threshold", "top_k"))):
        params = inspect.signature(fn).parameters
        assert all(params[n].default in (inspect.Parameter.empty, None) for n in names), fn
    for left_out in rm.WRITTEN_KEYS:
        written = {"entity_threshold": 0.12, "relation_threshold": None, "labels_per_pair": 1}
        assert rm.resolve(written)["entity_threshold"] == 0.12
        del written[left_out]
        with pytest.raises(rm.RelationModelRefused, match=f"relation_model.{left_out} is not written"):
            rm.resolve(written)


# ------------------------------------------------------------------ a declared strength, on either floor


@pytest.mark.parametrize("strength", [0.3, 0.7])
@pytest.mark.parametrize("summed", [False, True])
def test_a_reading_is_judged_at_its_relationships_strength_on_either_floor(strength, summed):
    art = _summed(_artifact(0.0)) if summed else _artifact(0.0)
    art["relationships"]["acquired"]["signal_strength"] = strength
    bundle = NativeBundle(art)
    rel = {"subject": "a", "predicate": "acquired", "object": "b", "evidence": TEXT, "evidence_source": "anchor",
           "confidence": sb._declared_strength(bundle, "acquired")["confidence"]}
    (judged,) = RW.Judge(FlowState(), bundle, {"acquired"}).judge(rel)
    assert (judged.confidence, judged.worth) == (strength, strength)


@pytest.mark.parametrize("name, compound", [("acquired", False), ("offers", False), ("offers", True)],
                         ids=["anchors", "possessive", "compound"])
def test_a_relationship_reads_at_the_strength_the_bundle_writes(name, compound):
    art = build_artifact()
    if compound:
        art["relationships"]["offers"]["formation"]["possessive_is_rel_marker"] = False
        art["compound_formation"] = {"predicate": "offers", "enabled": True}
    for strength in (0.9, 0.11):
        art["relationships"][name]["signal_strength"] = strength
        bundle = NativeBundle(art)
        assert sb._declared_strength(bundle, name)["confidence"] == strength
        assert bundle.relationships[name].anchor_scan["signal_strength"] == strength


# ------------------------------------------------------------------ a type's and a relationship's own numbers


def test_a_type_keeps_the_numbers_it_writes():
    art = build_artifact()
    art["ontology"]["effective_lists"]["COMPANY"]["confidence_floor"] = 0.0
    art["evidence_weights"]["COMPANY"]["anchor"] = 0.2
    company = NativeBundle(art).ontology["COMPANY"]
    assert (company.confidence_floor, company.evidence_weights["anchor"]) == (0.0, 0.2)
    assert company.evidence_weights == art["evidence_weights"]["COMPANY"]


@pytest.mark.parametrize("floor", [0.3, dict.fromkeys(SOURCES, 0.2)], ids=["scalar", "per source"])
def test_MUST_FAIL_weights_beside_a_floor_of_another_form_are_refused(floor):
    art = _summed(_artifact())
    art["relationships"]["acquired"]["confidence_floor"] = floor
    with pytest.raises(Exception, match="declares evidence_weights beside a confidence_floor"):
        NativeBundle(art)


# ------------------------------------------------------------------ a claim weighs what its type's weight says


@pytest.mark.parametrize("weight, stands", [(0.4, False), (0.5, False), (0.6, True)])
def test_a_claim_with_no_confidence_weighs_the_types_agentic_weight(monkeypatch, weight, stands):
    monkeypatch.setattr(claims, "_weights", lambda types: {t: {"agentic": weight, "master_data": 1.0} for t in types})
    state = claims._flash(claims._FlashBackend(confidence=dict.fromkeys(
        (claims.REGISTRANT, claims.TARGET, claims.PRODUCT))))
    objs = [o for o in state.objects.values() if o.verdict.reason == "agentic_claim"]
    assert objs and {type_evidence(o.verdict.counted, o.verdict.type_name) for o in objs} == {weight}
    admitted = {o.attributes["surface"] for o in state.get("admitted_entity")}
    assert (claims.PRODUCT in admitted) is stands


@pytest.mark.parametrize("family", ["sibling", "agentic"])
def test_a_type_with_no_weight_for_a_family_that_votes_is_refused(family):
    marker = EvidenceMarker(source_id=family, family=family, type_name="COMPANY", raw_score=0.5)
    assert Calibrator({"COMPANY": {family: 0.9}}).calibrate(marker).calibrated == 0.9 * 0.5
    with pytest.raises(CalibrationError, match=f"no evidence weight for family '{family}'"):
        Calibrator({"COMPANY": {}}).calibrate(marker)


@pytest.mark.parametrize("weight, seated", [(0.4, False), (0.9, True)])
def test_the_declared_main_entity_weighs_the_types_master_data_weight(tmp_path, monkeypatch, weight, seated):
    monkeypatch.setattr(declared, "Calibrator", lambda _w: Calibrator({"COMPANY": {"master_data": weight, "agentic": 1.0}}))
    text = f"{declared.FULLER} Annual Report\n{declared.DECLARED} sells analytics.\n{declared.WE_SENTENCE}\n"
    state = declared._run(tmp_path, text, declared._Backend([declared.FULLER, declared.TARGET], declared.FULLER,
                                                            declared.WE_SENTENCE))
    (born,) = [o for o in state.get("entity_candidate")
               if o.verdict is not None and o.verdict.reason == "protagonist_declaration"]
    assert type_evidence(born.verdict.counted, "COMPANY") == weight
    assert (born.attributes["surface"] in {o.attributes["surface"] for o in state.get("admitted_entity")}) is seated


@pytest.mark.parametrize("weight, settles", [(0.5, False), (0.6, True)])
def test_a_promotion_vote_is_a_seat_prior_at_the_bundles_weight(weight, settles):
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
    cal = Calibrator({"PERSON": {"spacy": 1.0}, "LEADER": {"seat_prior": weight, "anchor": 1.0}})
    base = MarkerArray()
    base.append(EvidenceMarker(source_id="spacy", family="spacy", type_name="PERSON", raw_score=1.0))
    holder = TypedObject(object_id="d:venn", markers=base, attributes={"surface": "Orla Venn"})
    holder.verdict = observe(base, policy, cal)
    state = FlowState()
    state.put("entity_candidate", [holder])
    state.put("children_by_parent", [NS(children_by_parent={"PERSON": ["LEADER"]})])
    state.put("relationship_candidate", [{"subject": "d:venn", "predicate": "leads", "object": "d:x"}])
    seats = {"subject_types": ["LEADER"], "object_types": ["COMPANY"]}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sb, "_rel_seats", lambda *_a: seats)
        mp.setattr(sb, "_bundle", lambda _ctx: None)
        sb.promote_types_from_relationships(state, _step("promote_types_from_relationships"), NS(services={}, flow=None))
    (vote,) = [m for m in holder.markers if m.type_name == "LEADER"]
    assert (vote.family, vote.type_name, vote.raw_score) == ("seat_prior", "LEADER", sb.SEAT_PRIOR_RAW)
    alone = MarkerArray()
    alone.append(vote)
    assert observe(alone, policy, cal, type_confidence_floor={"LEADER": 0.5}).typed is settles


def test_a_step_setting_is_the_flows():
    assert sb._knob(_step("chunk_text", max_chars=900), "max_chars") == 900


_CONSENSUS = {"shot_groups": [{"n": 2, "model_slot": "primary"}], "keep_if_agreement_at_least": 2, "max_parallel": 1}
_JUDGE = {"enabled": True, "task": "grade", "model_slot": "primary", "applies_to": "disputed", "keep_verdicts": [],
          "evidence_max_sentences": 5, "evidence_sentence_max_chars": 400, "evidence_max_chars": 77}


def test_the_consensus_judge_reads_what_the_flow_writes():
    judge = consensus.parse_consensus({**_CONSENSUS, "judge": _JUDGE}).judge
    assert (judge.evidence_max_sentences, judge.evidence_sentence_max_chars, judge.evidence_max_chars) == (5, 400, 77)
    assert not consensus.parse_consensus({**_CONSENSUS, "judge": {"enabled": False}}).judge.enabled


@pytest.mark.parametrize("key", ["judge", "max_parallel", *(f"judge.{k}" for k in _JUDGE)])
def test_a_consensus_block_that_leaves_a_setting_out_is_refused_by_name(key):
    block = {**_CONSENSUS, "judge": dict(_JUDGE)}
    *into, name = key.split(".")
    del (block["judge"] if into else block)[name]
    with pytest.raises(consensus.ConsensusError, match=f"does not write {name}"):
        consensus.parse_consensus(block)
