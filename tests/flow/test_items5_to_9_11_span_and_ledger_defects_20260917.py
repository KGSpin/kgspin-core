"""Items 5–9, 11 of.

  5/6  a model detection read ACROSS a sentence join is cut at the join
       (`span_crosses_sentence_join`): a doubled name is one mention, a glossary
       row's tail is not glued to the next row's head;
  7    ``<A>/<B>`` with no spaces is two candidates (`slash_joined_pair_split`);
  8    `graduation_gate/applied` names its object or is not emitted;
  9    D7 accepts a title-cased presentation whose RECORDED case form is in the
       text (`recorded_case_form_in_record`), and an edge on an entity D7
       refused is refused (`endpoint_refused_at_emission`);
  11   a same-verdict re-settle carries what it counted (`reobserved`).

MODEL-FREE: the detectors are replaced by recorders; lorem names only.
"""

from __future__ import annotations

import pytest

from kgspin_core.flow.spine_bindings import (
    SPAN_SENTENCE_JOIN, SPAN_SLASH_PAIR, SPINE_BINDINGS, _close_chunk, _normalize,
    _split_at_boundaries,
)

PASSAGE = ("Orrin Labs Research and Development\n"
           "Tessel family\n"
           "Mara Quell\n"
           "Mara Quell holds a position at the Company.\n"
           "Worldwide growth from Brivo ODT/Vantrel and Kestrel was strong.\n")


def _chunk(*lines, sep="\n"):
    """A chunk over sentences separated in the DOCUMENT by ``sep``; returns
    (chunk, document text)."""
    sents, at = [], 0
    for i, line in enumerate(lines):
        sents.append({"text": line, "start": at, "end": at + len(line), "index": i})
        at += len(line) + len(sep)
    return _close_chunk(sents, 0), sep.join(lines)


# ---------------------------------------------------------------- the splitter

def test_a_doubled_name_across_a_join_is_one_mention():
    c, doc = _chunk("Mara Quell", "Mara Quell holds a position at the Company.", sep="\n\n")
    assert _split_at_boundaries(c, "Mara Quell Mara Quell", doc) == (["Mara Quell"],
                                                                     SPAN_SENTENCE_JOIN)


def test_a_glossary_row_is_not_glued_to_the_next():
    c, doc = _chunk("Orrin Labs Research and Development", "Tessel family")
    assert _split_at_boundaries(c, "Development Tessel", doc) == (["Development", "Tessel"],
                                                                  SPAN_SENTENCE_JOIN)


def test_a_join_the_splitter_made_inside_one_line_is_not_a_boundary():
    # "… between U." / "S. GAAP …" — the document has no line break there; the
    # span stays whole (cutting it birthed `S.` on JNJ — the G2 regression this
    # control pins).
    c, doc = _chunk("Tax differs between U.", "S. GAAP and tax reporting.", sep="")
    assert _split_at_boundaries(c, "U. S. GAAP", doc) == (["U. S. GAAP"], "")
    c, doc = _chunk("Tax differs between U.", "S. GAAP and tax reporting.", sep=" ")
    assert _split_at_boundaries(c, "U. S. GAAP", doc) == (["U. S. GAAP"], "")


def test_a_surface_with_any_occurrence_inside_one_sentence_is_left_whole():
    c, doc = _chunk("Mara Quell", "Mara Quell holds a position at the Company.")
    assert _split_at_boundaries(c, "Mara Quell", doc) == (["Mara Quell"], "")


def test_a_chunk_without_an_offset_map_is_left_alone():
    assert _split_at_boundaries({"text": "Mara Quell Mara Quell"},
                                "Mara Quell Mara Quell") == (["Mara Quell Mara Quell"], "")


@pytest.mark.parametrize("surface, pieces", [
    ("Brivo ODT/Vantrel", ["Brivo ODT", "Vantrel"]),
    ("Tessel 20/Orvanex", ["Tessel 20", "Orvanex"]),
    ("and/or", ["and/or"]),                 # a word, not a second name
    ("Brivo ODT / Vantrel", ["Brivo ODT / Vantrel"]),   # spaced: not this rule
])
def test_the_slash_pair_rule(surface, pieces):
    assert _split_at_boundaries({"text": surface}, surface)[0] == pieces


# ---------------------------------------------------------------- at birth

def _detect(monkeypatch, spacy_hits):
    from kgspin_core.capabilities import CAPABILITIES
    from tests._ner_models_double import models
    from tests._step import compiled_step
    from kgspin_core.flow.state import FlowState
    from tests.flow.test_phaseb_discovery_wiring import _Ctx  # type: ignore

    def fake_spacy(text, label_map):  # noqa: ARG001
        out = []
        for surface in spacy_hits:
            at = text.index(surface)
            out.append({"text": surface, "spacy_type": "PERSON", "start": at,
                        "end": at + len(surface)})
        return out

    monkeypatch.setattr("kgspin_core.execution.ner.spacy._spacy_extract_entities", fake_spacy)
    monkeypatch.setattr("kgspin_core.execution.ner.gliner._gliner_extract_entities",
                        lambda text, labels: [])  # noqa: ARG005
    ctx = _Ctx()
    st = FlowState(); st.put("document", [PASSAGE])
    SPINE_BINDINGS.handler("preprocess_layout")(st, compiled_step(0, CAPABILITIES["preprocess_layout"], (), {}), ctx)
    SPINE_BINDINGS.handler("chunk_text")(st, compiled_step(1, CAPABILITIES["chunk_text"], (), {"max_chars": 4000, "overlap": 0}), ctx)
    SPINE_BINDINGS.handler("detect_entities")(st, compiled_step(2, CAPABILITIES["detect_entities"], (), {"models": models("spacy")}), ctx)
    return st, {_normalize(o.attributes["surface"]): o for o in st.objects.values()}


def test_birth_cuts_at_the_join_and_splits_the_slash_pair(monkeypatch):
    st, by = _detect(monkeypatch, ["Mara Quell Mara Quell", "Development Tessel",
                                   "Brivo ODT/Vantrel"])
    assert "mara quell mara quell" not in by and "mara quell" in by, sorted(by)
    assert "development tessel" not in by and "tessel" in by, sorted(by)
    assert {"brivo odt", "vantrel"} <= set(by) and "brivo odt/vantrel" not in by, sorted(by)
    # the doubled name keeps its vote (every piece IS the voted text); the
    # pieces of a two-name span are born WITHOUT the span's vote
    assert len(by["mara quell"].markers) == 1
    assert len(by["tessel"].markers) == 0
    # item 6: a SLASH pair's members each
    # carry the vote cast on the pair (both sides of `Nurtec ODT/Vydura` are
    # names of the kind the model named); only a join-cut piece stays vote-less
    assert len(by["vantrel"].markers) == 1 and len(by["brivo odt"].markers) == 1
    codes = {(e.inputs or {}).get("reason_code") for e in st.signals.events
             if e.mechanism == "model_detection"}
    assert {SPAN_SENTENCE_JOIN, SPAN_SLASH_PAIR} <= codes


# ---------------------------------------------------------------- item 8

def test_an_applied_admission_without_an_object_is_refused_at_emission():
    from kgspin_core.capabilities import CAPABILITIES
    from tests._step import compiled_step
    from kgspin_core.flow.spine_bindings import _mark
    from kgspin_core.flow.state import FlowState

    st, step = FlowState(), compiled_step(0, CAPABILITIES["admit"], (), {})
    with pytest.raises(ValueError, match="object_id"):
        _mark(st, step, "graduation_gate", "applied", "summary")
    _mark(st, step, "graduation_gate", "applied", "one", object_id="default:x")
    _mark(st, step, "graduation_gate", "no_op", "SUMMARY (admits nothing itself)")


# ---------------------------------------------------------------- item 9

def _d7(entities, rels, record):
    from kgspin_core.capabilities import CAPABILITIES
    from tests._step import compiled_step
    from kgspin_core.flow.spine_bindings import _enforce_provenance_invariants
    from kgspin_core.flow.state import FlowState
    from tests.flow.test_phaseb_discovery_wiring import _Ctx  # type: ignore

    st = FlowState()
    st.put("layout_document", [{"text": record, "record": record, "sentences": []}])
    return st, _enforce_provenance_invariants(
        st, compiled_step(0, CAPABILITIES["admit"], (), {}), _Ctx(),
        entities=entities, rels=rels)


def _obj(surface, aliases=()):
    from kgspin_core.algebra.markers import MarkerArray
    from kgspin_core.algebra.objects import TypedObject

    attrs = {"surface": surface}
    if aliases:
        attrs["aliases"] = list(aliases)
    return TypedObject(object_id="default:" + _normalize(surface),
                       markers=MarkerArray(), attributes=attrs)


def test_d7_accepts_the_recorded_case_form_and_refuses_edges_on_refused_entities():
    record = "Orrin Labs sells VANTREL ARIA to clinics."
    kept_form = _obj("Vantrel Aria", aliases=["VANTREL ARIA"])
    invented = _obj("Brivo Nine")
    orrin = _obj("Orrin Labs")
    rels = [{"predicate": "offers", "subject": "default:orrin labs",
             "object": "default:vantrel aria", "evidence": record},
            {"predicate": "offers", "subject": "default:orrin labs",
             "object": "default:brivo nine", "evidence": record}]
    st, (ents, kept_rels) = _d7([kept_form, invented, orrin], rels, record)
    assert [o.attributes["surface"] for o in ents] == ["Vantrel Aria", "Orrin Labs"]
    assert [r["object"] for r in kept_rels] == ["default:vantrel aria"]
    codes = [(e.outcome, (e.inputs or {}).get("reason_code")) for e in st.signals.events]
    assert ("applied", "recorded_case_form_in_record") in codes
    assert ("refused", "endpoint_refused_at_emission") in codes


# ---------------------------------------------------------------- item 11

def test_a_same_verdict_resettle_carries_what_it_counted():
    from kgspin_core.algebra.calibration import Calibrator
    from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
    from kgspin_core.algebra.objects import TypedObject
    from kgspin_core.algebra.observation import observe
    from kgspin_core.algebra.reentry import re_observe
    from kgspin_core.capabilities.contracts import ObservationPolicy, ReEntryLeashes

    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
    leashes = ReEntryLeashes(1, "strictly_improving", "derived_markers", 2)
    cal = Calibrator({"COMPANY": {"gliner": 0.7, "seat_prior": 0.5}})
    arr = MarkerArray()
    arr.append(EvidenceMarker(source_id="gliner", family="gliner", type_name="COMPANY",
                              raw_score=0.9, derivation=Derivation("model_ner", detail={})))
    obj = TypedObject(object_id="default:lumenar", markers=arr)
    obj.verdict = observe(arr, policy, cal, object_id=obj.object_id,
                          type_confidence_floor={"COMPANY": 0.5})
    assert obj.verdict.state_label == "typed:COMPANY" and obj.verdict.reobserved is None
    arr.append(EvidenceMarker(source_id="seat_prior:offers:subject", family="seat_prior",
                              type_name="COMPANY", raw_score=1.0,
                              derivation=Derivation("seat_prior", detail={})))
    re_observe([obj], policy, leashes, cal, type_confidence_floor={"COMPANY": 0.5})
    assert obj.verdict.state_label == "typed:COMPANY"
    rec = obj.verdict.to_ledger()["reobserved"]
    assert rec["reason_code"] == "same_verdict_reobserved"
    assert len(rec["counted_markers"]) == 2, "the later vote is visibly counted"
    assert len(obj.verdict.counted) == 1, "the distribution other seams read is unchanged"


# ---------------------------------------------------------------- item 7, second producer

def test_span_completion_does_not_glue_a_slash_pair_back():
    """Lorem L36a: the detector saw `Brivo`; admit's span completion read
    `ODT/Vantrel` as one whitespace token and emitted `Brivo ODT/Vantrel`."""

    from kgspin_core.execution._span_completion import SpanCompletionPolicy, extend_surface
    from kgspin_core.surface import dispatch

    policy = SpanCompletionPolicy(enabled=True, max_extension_tokens=4)
    text = "SpinCo offers Brivo ODT/Vantrel and Kestrelline to lorem clinics."
    with dispatch.bind({}):
        assert extend_surface("Brivo", text, policy) == "Brivo"
        assert extend_surface("Brivo ODT", text, policy) == "Brivo ODT"
