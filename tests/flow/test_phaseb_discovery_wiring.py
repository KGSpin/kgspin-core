"""Phase B — the discovery (ent-first) relationship path, re-wired.

The family's rel path
was MIS-WIRED on three counts, not architecturally rel-less.

  1. H-module bound as an identical copy of the L-module scorer — the heavy
     path (ADR-001 System 2) must be a SECOND producer.        ARCHITECTURAL
  2. Endpoint scope: v6.3 needed both endpoints inside the sentence; legacy
     drew from the chunk-context entity index.                 RULING
  3. Scoring formula — a compiled-artifact knob, NOT an engine switch; and
     the legacy nli_rescore stage as a declared knob, default OFF.   TUNABLE

WHAT SURVIVES, after
--------------------------------------------------------
Fix 1 does, and it is the only one of the three that was ever about the heavy
path. Fixes 2 and 3 were knobs on ``extract_relationships_lmodule`` — the
CENTROID SCORER — and that mechanism was dropped on measurement, so the
step, its ``endpoint_scope`` and ``entity_pool_lookback`` knobs, and its
``nli_rescore`` rescue arm are gone. Their tests went with them rather than
being re-pointed at something else: a scope knob that decides which sentence a
fingerprint hit draws its seats from has no meaning once nothing scores a hit.

What that leaves, and what these tests now pin: the H-module is a real second
producer over typed candidates with seat types applied; ``nli_verify`` gates
its proposals and is OFF by default; the shared GLiREL proposer still behaves
differently on the fan-out path; and the Phase C span-inventory lever.

These tests drive the real executor and the real algebra with DOUBLES for the
two models (GLiREL, NLI) so every assertion is about the wiring, never about a
model's opinion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
import yaml

from kgspin_core.algebra import Calibrator, Derivation, EvidenceMarker, MarkerArray, TypedObject
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.compiler import FlowCompileError, compile_flow_file
from kgspin_core.flow.executor import Bindings, Executor
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS, _normalize

from tests._fixture_flows import served_fixture_dir

#: the vendored flows AS SERVED by this file's artifact double (no pack block): the
#: fixture-roster sweep, 2026-09-24 — see tests/_fixture_flows.py
FIXTURES = served_fixture_dir()
from _native_bundle_double import NativeBundleDouble, native_bundle

# Four sentences, one chunk. The registrant appears in s0/s1 only; s2 names
# the acquiree with "It" as subject (unresolved — it is not a self-reference
# token); s3 is a BORDERLINE phrasing the fake scorer puts just under threshold.
DOC = (
    "Acme Holdings Inc. is the registrant. "
    "Acme Holdings Inc. is based in Ohio. "
    "It acquired Gamma Systems Inc. in 2024. "
    "Beta Labs Inc. took over Delta Corp last year. "
    "Jane Smith leads Beta Labs Inc. as chief executive. "
    "Zeta Widgets appears once with no evidence at all. "
    "The remaining stake was acquired for cash in a separate transaction."
)

ENTITIES: List[Tuple[str, str]] = [
    ("Acme Holdings Inc.", "COMPANY"),
    ("Gamma Systems Inc.", "COMPANY"),
    ("Beta Labs Inc.", "COMPANY"),
    ("Delta Corp", "COMPANY"),
    ("Jane Smith", "CORPORATE_LEADER"),
    ("Zeta Widgets", ""),   # born, never evidenced: no verdict mass anywhere
]


# inherits the shared double so every
# NativeBundle accessor this test does NOT declare answers what a real artifact
# declaring nothing answers, instead of raising. Before the cutover the engine
# read config as `getattr(bundle, key, default)`, so a partial stub was enough;
# reads of served keys are direct now and an absent attribute RAISES, which is
# the point. See tests/_native_bundle_double.py.
#
# ADR-075 (schema naming parity): the sections the engine reads — `ontology`,
# `relationships`, `protagonist`, `identity` — are VIEWS keyed by the YAML
# schema's own names, so the content a double declares is written in the
# YAML's shape and SERVED by a real `NativeBundle` built from it. A subclass
# overrides the content constants; top-level YAML attributes (`sections`,
# `agentic`, `gliner_label_aliases`) are still overridden directly.
class _ArtifactDouble(NativeBundleDouble):
    #: The run's registrant. Not a bundle key (ADR-075: the engine takes the
    #: registrant from the `main_entity` SERVICE); kept here only so each test
    #: hands the service the name its content was written around.
    MAIN_ENTITY = ""
    ONTOLOGY: Dict[str, Dict[str, Any]] = {}
    TIERS: Dict[str, List[str]] = {}
    RELATIONSHIPS: Dict[str, Dict[str, Any]] = {}
    PROTAGONIST: Dict[str, Any] = {}
    SUPPRESS: Any = None
    VOCABULARY: Any = None
    IDENTITY: Any = None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        real = self.__dict__.get("_real")
        if real is None:
            real = native_bundle(ontology=self.ONTOLOGY, tiers=self.TIERS,
                                 relationships=self.RELATIONSHIPS,
                                 protagonist=self.PROTAGONIST,
                                 suppress=self.SUPPRESS, vocabulary=self.VOCABULARY,
                                 identity=self.IDENTITY)
            self.__dict__["_real"] = real
        return getattr(real, name)


class _Bundle(_ArtifactDouble):
    MAIN_ENTITY = "Acme Holdings Inc."
    entity_constraints: Dict[str, Any] = {"precision_pass": {"anchor_phrase_scan_enabled": True}}
    TIERS = {"ORG": ["COMPANY"], "PERSON": ["PERSON", "CORPORATE_LEADER"]}
    ONTOLOGY: Dict[str, Dict[str, Any]] = {
        t: {"keywords": [], "anchors": [], "stoplist": [], "negation": []}
        for t in ("COMPANY", "CORPORATE_LEADER")
    }
    RELATIONSHIPS: Dict[str, Dict[str, Any]] = {
        # "took over" is a second, multi-word anchor so the anchor scanner (used by
        # the re-test E5 test) fires on the borderline sentence too; "acquired"
        # stays first, so the NLI hypothesis phrasing is unchanged.
        "acquired": {"anchors": ["acquired", "took over"], "signal_strength": 0.3,
                     "subject_types": ["COMPANY"], "object_types": ["COMPANY"],
                     "symmetric": False, "protagonist_role": "subject"},
        "holds_position_at": {"anchors": ["serves as"], "signal_strength": 0.3,
                              "subject_types": ["CORPORATE_LEADER"],
                              "object_types": ["COMPANY"], "symmetric": False,
                              "protagonist_role": "object"},
    }

class _FakeGLiREL:
    """Proposes over a window exactly what the test script says."""

    def __init__(self, script: Dict[str, List[Dict[str, Any]]]) -> None:
        self.script = script
        self.windows: List[Dict[str, Any]] = []

    def predict_relations_batch(self, windows, _labels, **_):
        self.windows = list(windows)
        out = []
        for w in windows:
            out.append([h for key, hits in self.script.items() if key in w["text"]
                        for h in hits])
        return out


class _FakeNLI:
    def __init__(self, entails_if: str) -> None:
        self.entails_if = entails_if
        self.pairs: List[Tuple[str, str]] = []

    def batch_check_entailment(self, pairs):
        self.pairs = list(pairs)
        return [{"entailment": 0.9 if self.entails_if in hyp else 0.1,
                 "contradiction": 0.05, "neutral": 0.05}
                for _prem, hyp in pairs]


def _stub_detect(state, step, _ctx):
    """Birth the scripted candidates with TWO evidence families each.

    Two families so the ratified quorum (2) types them; a candidate scripted
    with no type is born with no markers and abstains — the 'never observed'
    case the heavy path must refuse to offer.
    """
    layout = state.one("layout_document")
    text = layout["text"] if "text" in layout else DOC
    objects, markers = [], []
    for surface, type_name in ENTITIES:
        spans, at = [], 0
        while True:
            at = text.find(surface, at)
            if at < 0:
                break
            spans.append((at, at + len(surface)))
            at += len(surface)
        if not spans:
            continue
        obj = TypedObject(object_id=f"default:{_normalize(surface)}", markers=MarkerArray(),
                          attributes={"surface": surface, "span": spans[0],
                                      "section_id": "default", "mentions": len(spans),
                                      "all_spans": spans})
        if type_name:
            for family in ("spacy", "gliner"):
                markers.append(obj.markers.append(EvidenceMarker(
                    source_id=family, family=family, type_name=type_name,
                    raw_score=0.9, derivation=Derivation("model_ner"))))
        objects.append(state.register(obj))
    sb._mark(state, step, "model_detection", "applied", "stubbed", candidates=len(objects))
    return sb._emit(entity_candidate=state.put("entity_candidate", objects),
                    evidence_markers=markers)


#: The ratified file's own relationship step. Since the 2026-09-04 flow
#: update, ``discovery_balanced`` declares ``extract_relationships_trigger``
#: here (it replaced the L-module, which WAS the fingerprint mechanism). This
#: module swaps it for whichever step the test under construction wants.
_REL_STEP = "extract_relationships_trigger"


def _flow_file(tmp_path: Path, name: str, hmodule: Dict[str, Any] | None,
               thresholds: List[str] | None = None) -> Path:
    """discovery_balanced's header and spine, with the rel steps as requested."""
    raw = yaml.safe_load((FIXTURES / "discovery_balanced.FLOW-v6.3.yaml").read_text())
    raw["identity"]["name"] = name
    flow = []
    for step in raw["flow"]:
        if step["step"] == _REL_STEP:
            if hmodule is not None:
                flow.append({"step": "extract_relationships_hmodule",
                             "tags": ["bind_relationships"], **hmodule})
            continue
        if step["step"] == "admit":
            step = {"step": "admit", "graduation": {"min_rel_support": 1}}
        flow.append(step)
    raw["flow"] = flow
    if thresholds:
        raw["thresholds"] = {"threshold_hierarchy": thresholds}
    path = tmp_path / f"{name}.FLOW-v6.3.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def _run(monkeypatch, tmp_path, *, hmodule=None, glirel=None, nli=None,
         thresholds=None):
    if glirel is not None:
        monkeypatch.setattr("kgspin_core.tools.glirel_tool.get_glirel_tool",
                            lambda *_a, **_k: glirel)
    if nli is not None:
        monkeypatch.setattr("kgspin_core.tools.nli_tool.get_nli_tool",
                            lambda *_a, **_k: nli)
    flow = compile_flow_file(_flow_file(tmp_path, "phaseb", hmodule, thresholds))
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                    "master_data")}
               for t in ("COMPANY", "PERSON", "CORPORATE_LEADER")}
    bindings = ALGEBRA_BINDINGS.extend(SPINE_BINDINGS).extend(
        Bindings().bind("detect_entities", _stub_detect))
    state = Executor(bindings).run(
        flow, DOC,
        ontology=OntologyEligibility(children_by_parent={
            "ORG": ("COMPANY",), "PERSON": ("PERSON", "CORPORATE_LEADER")}),
        services={"bundle": _Bundle(), "calibrator": Calibrator(weights),
                  "main_entity": _Bundle.MAIN_ENTITY, "doc_id": "phaseb"},
    )
    return state


def _events(state, mechanism, outcome=None):
    return [e for e in state.signal_ledger()["mechanism_events"]
            if e["mechanism"] == mechanism and (outcome is None or e["outcome"] == outcome)]


def _triples(state):
    return {(r["subject"], r["predicate"], r["object"]): r
            for r in state.get("relationship_candidate")}


ACME, GAMMA, BETA, DELTA, JANE = (
    "default:acme holdings inc", "default:gamma systems inc", "default:beta labs inc",
    "default:delta corp", "default:jane smith")


# --- fix 2 (endpoint scope) and fix 3 (nli_rescore): REMOVED WITH THEIR STEP
#
# Both were knobs on ``extract_relationships_lmodule``. ``endpoint_scope``
# decided which sentence a FINGERPRINT HIT drew its two seats from —
# sentence / chunk / chunk_anchored, the 2026-09-01 ruling and the
# board's both-context finding. ``nli_rescore`` offered a BORDERLINE hit
# (below the fingerprint threshold, above the rescue floor) to the
# cross-encoder.
#
# removed the step, so neither knob has a
# subject: there is no hit to scope and no borderline to rescue. Ten tests were
# deleted here rather than re-pointed, because re-pointing them at the trigger
# rule or the H-module would have been a different assertion wearing the same
# name. The H-module's own verify arm (``nli_verify``) is exercised below and
# is unaffected.
# ---------------------------------------------------------------------------


# --- fix 1: the H-module is the heavy path ----------------------------------


def test_the_hmodule_is_bound_and_the_lmodule_is_gone():
    """Fix 1 was "the heavy path must not be an identical copy of the L-module
    scorer". That is now true by subtraction as well as by construction: the
    copy is gone, and the H-module is the GLiREL-backed proposer it was rebound
    to on 2026-09-01."""
    assert SPINE_BINDINGS.handler("extract_relationships_hmodule") is not None
    assert SPINE_BINDINGS.handler("extract_relationships_lmodule") is None


@pytest.mark.skip(reason="needs the GLiREL relation model, which is not in the public tree")
def test_the_hmodule_proposes_over_typed_candidates_with_seat_types_applied(monkeypatch, tmp_path):
    glirel = _FakeGLiREL({
        "took over": [
            {"head_text": "Beta Labs Inc.", "tail_text": "Delta Corp", "label": "acquired", "score": 0.8},
        ],
        "leads": [
            # Jane is CORPORATE_LEADER: the COMPANY subject seat of `acquired` refuses her
            {"head_text": "Jane Smith", "tail_text": "Beta Labs Inc.", "label": "acquired", "score": 0.7},
            {"head_text": "Jane Smith", "tail_text": "Beta Labs Inc.", "label": "holds_position_at", "score": 0.75},
        ],
    })
    state = _run(monkeypatch, tmp_path, hmodule={}, glirel=glirel)
    rels = _triples(state)
    assert (BETA, "acquired", DELTA) in rels and rels[(BETA, "acquired", DELTA)]["source"] == "hmodule"
    assert (JANE, "holds_position_at", BETA) in rels
    assert (JANE, "acquired", BETA) not in rels
    refused = _events(state, "endpoint_type_binding", "refused")
    seat_refusals = [e for e in refused if e["inputs"].get("seat") == "subject"]
    assert seat_refusals and seat_refusals[0]["inputs"]["required"] == ["COMPANY"]
    # the never-evidenced candidate is NOT offered to the heavy proposer
    unobserved = [e for e in refused if "unobserved" in e["inputs"]]
    assert unobserved and unobserved[0]["inputs"]["unobserved"] == 1
    offered = {ent["text"] for w in glirel.windows for ent in w["entities"]}
    assert "Zeta Widgets" not in offered
    # every offered entity presents its verdict type, never a bare ENTITY
    assert all(ent["entity_type"] in ("COMPANY", "CORPORATE_LEADER")
               for w in glirel.windows for ent in w["entities"])
    assert rels[(BETA, "acquired", DELTA)]["bound_on"][0]["seat_type"] == "COMPANY"
    summary = _events(state, "relation_model_enrichment", "applied")[-1]["inputs"]
    assert summary["source"] == "hmodule" and summary["proposed"] == 2


# ``test_the_hmodule_corroborates_an_edge_the_lmodule_already_bound`` stood
# here. It proved the H-module adds support to an edge a SECOND producer had
# already bound rather than duplicating it — with the L-module playing that
# second producer. The corroboration path itself survives (it is
# ``_relation_model_propose``'s dedupe-on-identity arm, shared by every producer), but
# the only other discovery producer left is the trigger rule, and pointing the
# test at that would be asserting a different pairing under the old name.
# Recorded as a coverage gap in the sprint dev-report rather than silently
# dropped: the corroboration arm now has no test on the discovery family.


@pytest.mark.skip(reason="needs the GLiREL relation model, which is not in the public tree")
def test_nli_verify_gates_heavy_proposals_and_is_off_by_default(monkeypatch, tmp_path):
    glirel = _FakeGLiREL({"took over": [
        {"head_text": "Beta Labs Inc.", "tail_text": "Delta Corp", "label": "acquired", "score": 0.8}]})
    nli = _FakeNLI(entails_if="NOTHING")
    state = _run(monkeypatch, tmp_path, hmodule={}, glirel=glirel, nli=nli)
    assert (BETA, "acquired", DELTA) in _triples(state) and nli.pairs == []
    state = _run(monkeypatch, tmp_path, hmodule={"nli_verify": True}, glirel=glirel, nli=nli)
    assert (BETA, "acquired", DELTA) not in _triples(state)
    refused = _events(state, "nli_entailment", "refused")
    assert refused and refused[0]["inputs"]["role"] == "verify"


@pytest.mark.skip(reason="needs the GLiREL relation model, which is not in the public tree")
def test_enrich_glirel_on_the_fan_out_path_still_offers_every_candidate(monkeypatch):
    """The shared proposer must not change fan_out_deep: untyped candidates
    are offered as ENTITY, no seat check, source 'relation_model'."""
    from kgspin_core.flow.state import FlowState
    from kgspin_core.flow.compiler import CompiledStep
    from kgspin_core.capabilities import CAPABILITIES

    glirel = _FakeGLiREL({"took over": [
        {"head_text": "Beta Labs Inc.", "tail_text": "Delta Corp", "label": "acquired", "score": 0.8}]})
    monkeypatch.setattr("kgspin_core.tools.glirel_tool.get_glirel_tool", lambda *_a, **_k: glirel)
    state = FlowState()
    state.put("document", [DOC])
    SPINE_BINDINGS.handler("preprocess_layout")(
        state, CompiledStep(0, CAPABILITIES["preprocess_layout"], (), {}), _Ctx())
    # birth without ANY evidence: nothing typed, nothing observed
    step = CompiledStep(1, CAPABILITIES["enrich_relation_model"], (), {})
    objects = []
    for surface, _ in ENTITIES[:4]:
        at = DOC.find(surface)
        objects.append(state.register(TypedObject(
            object_id=f"default:{_normalize(surface)}", markers=MarkerArray(),
            attributes={"surface": surface, "span": (at, at + len(surface)),
                        "all_spans": [(at, at + len(surface))]})))
    state.put("entity_candidate", objects)
    out = SPINE_BINDINGS.handler("enrich_relation_model")(state, step, _Ctx())
    assert [r["source"] for r in out["relationship_candidate"]] == ["relation_model"]
    assert all(ent["entity_type"] == "ENTITY" for w in glirel.windows for ent in w["entities"])
    assert "bound_on" not in out["relationship_candidate"][0]
    assert not _events(state, "endpoint_type_binding")


class _Ctx:
    services = {"bundle": _Bundle(), "main_entity": _Bundle.MAIN_ENTITY, "doc_id": "x"}


# --- the knobs are registry-declared and compile-checked --------------------


def test_a_typoed_hmodule_mode_fails_compile(tmp_path):
    """An enum knob refuses a value the registry does not declare.

    Was ``test_a_typoed_scope_value_fails_compile``, on the L-module's
    ``endpoint_scope``. That knob left with its step;
    the H-module's ``mode`` is the
    surviving enum on this family, and the compile-time refusal is the property
    the test was ever about.
    """
    with pytest.raises(FlowCompileError, match="mode"):
        compile_flow_file(_flow_file(tmp_path, "typo", {"mode": "paragraph"}))


def test_a_step_local_threshold_must_name_its_parent_in_the_hierarchy(tmp_path):
    """The schema rule ('every *_threshold names its parent') binds a value the
    FILE chose. Defaults live on the declared knob
    and the ratified flows, which choose nothing, keep compiling.

    Carried over from ``nli_rescore_threshold`` on the removed L-module to
    ``anchor_threshold`` on the H-module: same rule, same shape, a knob that
    still exists.
    """
    with pytest.raises(FlowCompileError, match="threshold_hierarchy"):
        compile_flow_file(_flow_file(tmp_path, "nohier", {"anchor_threshold": 0.4}))
    flow = compile_flow_file(_flow_file(tmp_path, "hier", {"anchor_threshold": 0.4},
                                        thresholds=["anchor_threshold"]))
    step = next(s for s in flow.steps if s.name == "extract_relationships_hmodule")
    assert step.knobs["anchor_threshold"] == 0.4
    assert "anchor_threshold" in step.declared_knobs


def test_the_registry_declares_the_surviving_phase_b_knobs_and_mechanisms():
    from kgspin_core.capabilities import CAPABILITIES
    from kgspin_core.capabilities.mechanisms import MECHANISMS

    hm = CAPABILITIES["extract_relationships_hmodule"]
    assert CAPABILITIES["detect_entities"].knobs["span_inventory"].members == ("first_per_chunk", "all")
    assert CAPABILITIES["detect_entities"].knobs["span_inventory"].default == "first_per_chunk"
    assert hm.knobs["nli_verify"].default is False
    assert {"relation_model_enrichment", "nli_entailment", "endpoint_type_binding"} <= set(hm.mechanisms)
    assert "nli_entailment" in MECHANISMS

    # ...and the L-module's contract is GONE, not emptied. A capability that
    # still existed with no knobs would compile a flow that names it and then
    # do nothing, which is the failure-wearing-success shape this suite exists
    # to catch.
    assert "extract_relationships_lmodule" not in CAPABILITIES
    assert "endpoint_scope" not in MECHANISMS
    assert "fingerprint_similarity" not in MECHANISMS


# --- Phase C lever: the span inventory ----------------------------------------


def _detect(inventory):
    from kgspin_core.capabilities import CAPABILITIES
    from kgspin_core.flow.compiler import CompiledStep
    from kgspin_core.flow.state import FlowState

    doc = ("Microsoft Corporation reported revenue. Nuance Communications Inc. was acquired by "
           "Microsoft Corporation in 2022. Microsoft Corporation also acquired Activision Blizzard Inc.")
    state = FlowState(); state.put("document", [doc])
    SPINE_BINDINGS.handler("preprocess_layout")(state, CompiledStep(0, CAPABILITIES["preprocess_layout"], (), {}), _Ctx())
    SPINE_BINDINGS.handler("chunk_text")(state, CompiledStep(1, CAPABILITIES["chunk_text"], (), {"max_chars": 4000, "overlap": 0}), _Ctx())
    knobs = {"components": ["spacy"]} | ({"span_inventory": inventory} if inventory else {})
    try:
        SPINE_BINDINGS.handler("detect_entities")(state, CompiledStep(2, CAPABILITIES["detect_entities"], (), knobs), _Ctx())
    except Exception as exc:  # pragma: no cover - spaCy unavailable
        pytest.skip(f"spaCy unavailable: {exc}")
    ms = next((o for o in state.objects.values() if _normalize(o.attributes["surface"]) == "microsoft corporation"), None)
    if ms is None:
        pytest.skip("spaCy did not detect the surface; the lever is about spans, not the model")
    return state, ms


def _span_event(state):
    return [e for e in _events(state, "model_detection") if "spans_recorded" in e["inputs"]][-1]["inputs"]


def test_span_inventory_default_is_byte_identical_to_the_control_and_to_the_explicit_value():
    """The measured Phase A/B behaviour is the default: one span per surface per
    chunk, at the FIRST occurrence. Pinned two ways — the default equals the
    explicit value, and both equal the first-occurrence inventory computed
    independently here."""
    state_default, ms_d = _detect(None)
    state_explicit, ms_e = _detect("first_per_chunk")
    snap = lambda st: sorted((o.attributes["surface"], tuple(o.attributes["all_spans"]),  # noqa: E731
                              o.attributes["span"], o.attributes["mentions"]) for o in st.objects.values())
    assert snap(state_default) == snap(state_explicit)
    assert len(ms_d.attributes["all_spans"]) == 1 and ms_d.attributes["mentions"] >= 2
    chunks = state_default.get("chunk")
    expected = sorted({(c["start"] + c["text"].find(ms_d.attributes["surface"]),
                        c["start"] + c["text"].find(ms_d.attributes["surface"]) + len(ms_d.attributes["surface"]))
                       for c in chunks if ms_d.attributes["surface"] in c["text"]})
    assert list(map(tuple, ms_d.attributes["all_spans"])) == expected
    ev = _span_event(state_default)
    assert ev["span_inventory"] == "first_per_chunk"
    assert ev["spans_suppressed"] >= 2, "the occurrences after the first are SUPPRESSED, and the ledger says so"
    assert ev["occurrences"] == ev["spans_recorded"] + ev["spans_suppressed"] + ev["spans_duplicate"]


def test_span_inventory_all_records_every_occurrence():
    """ruling 2026-09-01: the inventory every sentence-window mechanism reads is complete."""
    state, ms = _detect("all")
    spans = ms.attributes["all_spans"]
    assert len(spans) == 3 and spans == sorted(spans) and len(set(map(tuple, spans))) == 3
    assert ms.attributes["span"] == spans[0]
    layout = state.one("layout_document")
    sentences_hit = {s["index"] for s in layout["sentences"] for sp in spans if s["start"] <= sp[0] < s["end"]}
    assert len(sentences_hit) == 3, "each occurrence lands in its own sentence"
    ev = _span_event(state)
    assert ev["span_inventory"] == "all" and ev["spans_suppressed"] == 0 and ev["spans_recorded"] >= 3


def test_span_inventory_typo_fails_compile(tmp_path):
    raw = yaml.safe_load((FIXTURES / "discovery_balanced.FLOW-v6.3.yaml").read_text())
    for st in raw["flow"]:
        if st["step"] == "detect_entities":
            st["span_inventory"] = "all_occurrences"
    raw["identity"]["name"] = "spantypo"
    path = tmp_path / "spantypo.FLOW-v6.3.yaml"; path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(FlowCompileError, match="span_inventory"):
        compile_flow_file(path)


# --- embed once, the one formula: REMOVED WITH THE FORMULA
#
# ``test_score_all_is_the_same_formula_as_score_with_one_embedding`` proved
# that ``FingerprintSet.score_all`` — the ADR-004 embed-once-compare-many path
# the L-module used — produced exactly what per-call ``score`` produced, so the
# optimisation could not change what matched. Both methods, the class, and the
# step that called them are gone, and
# nothing in the engine embeds a sentence to compare it against a centroid any
# more. ``EmbeddingEngine`` survives for semantic identity resolution and the
# linker/anchor scanners, which want ``embed`` and ``cosine_similarity``.
