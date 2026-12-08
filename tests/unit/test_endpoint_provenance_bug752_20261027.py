"""BUG-752 — every exported endpoint carries a position or a declared basis (D2, per RCA class).

One smallest failing test per failure class, on :mod:`kgspin_core.execution._endpoint_provenance` and the v1 span
completion record. Names are fictional.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from kgspin_core.execution import _endpoint_provenance as EP
from kgspin_core.execution import _rule_provenance as RP
from kgspin_core.execution._span_completion import (
    STOP_REASONS_V1, SpanCompletionPolicy, complete_surface, keep_surface,
)

SELF_RE = re.compile(r"(?<!\w)(?:the company|company|our|we)(?!\w)")
FILLER = "a" * 280


def _rel_spans(record, quote_span, forms=None, **mentions):
    """``edge_spans`` as the export runs it at base, on a quote placed at ``quote_span``
    (``None``: the quote was placed nowhere)."""
    rel = {"subject": "s", "object": "o", "predicate": "p", "evidence_source": "cue_claim"}
    if quote_span is not None:
        rel["evidence_offsets"] = {"char_start": quote_span[0], "char_end": quote_span[1]}
    return RP.edge_spans(rel, record=record, mention_spans=lambda e: mentions.get(e, []),
                         written_forms=lambda e: (forms or {}).get(e, []), cue_surfaces=lambda _p: [],
                         model_proposal="model_proposal")


def test_c7_endpoint_after_quote_truncation():
    sentence = f"Halcyon Dynamics Inc. sells {FILLER} and the Orbital Line to fleets."
    start = sentence.index("Orbital Line")
    mention = (start, start + len("Orbital Line"))
    quote = (0, 300)                       # the producer cut the quote at _EVIDENCE_CHARS
    spans = _rel_spans(sentence, quote, s=[(0, 21)], o=[mention])
    assert spans["object_span"] is None and spans["span_basis"]["object"] == RP.BASIS_UNPLACED, "the defect"
    rec = EP.endpoint_record(record=sentence, seat_span=None, windows=[(0, len(sentence))],
                             mentions=[mention], forms=["Orbital Line"])
    assert rec["basis"] == EP.ENGINE_MENTION and rec["origin"] == EP.ORIGIN_ENGINE
    assert rec["span"] == list(mention) and rec["surface"] == "Orbital Line"


def test_c8_duplicate_sentence_candidates():
    s = "These include the Orbital Line and more. "
    record = s + "Other text here. " + s
    second = len(s) + len("Other text here. ")
    wins = [(0, len(s) - 1), (second, second + len(s) - 1)]
    spans = _rel_spans(record, None, forms={"o": ["Orbital Line"]})
    assert spans["object_span"] is None and "object" not in spans["span_basis"], "the defect: no quote, no seat"
    rec = EP.endpoint_record(record=record, seat_span=None, windows=wins, mentions=[], forms=["Orbital Line"])
    assert rec["basis"] == EP.ENGINE_AMBIGUOUS and rec["span"] is None
    assert [c["surface"] for c in rec["candidates"]] == ["Orbital Line", "Orbital Line"]
    assert rec["candidates"][0]["span"] != rec["candidates"][1]["span"]


def test_c1_self_reference_token_span():
    record = "Halcyon Dynamics Inc. is the filer. " + "We sell the Orbital Line; our fleets buy it."
    w = (36, len(record))
    spans = _rel_spans(record, w, forms={"s": ["Halcyon Dynamics Inc."]}, s=[(0, 21)])
    assert spans["subject_span"] is None and spans["span_basis"]["subject"] == RP.BASIS_UNPLACED, "the defect"
    rec = EP.endpoint_record(record=record, seat_span=None, windows=[w], mentions=[(0, 21)],
                             forms=["Halcyon Dynamics Inc."], is_protagonist=True, self_re=SELF_RE)
    assert rec["basis"] == EP.ENGINE_SELF_REF_TOKEN
    assert rec["resolving_token"] == {"surface": "We", "span": [36, 38]}, "leftmost, as self_re.search"
    assert [c["surface"] for c in rec["candidates"]] == ["We", "our"]


def test_c1_a_recorded_self_reference_is_named_as_one():
    record = "Then the Company acquired Orbital Data Corp."
    rec = EP.endpoint_record(record=record, seat_span=[5, 16], windows=[(0, len(record))], mentions=[],
                             forms=[], is_protagonist=True, self_re=SELF_RE)
    assert (rec["basis"], rec["origin"]) == (EP.ENGINE_SELF_REF_TOKEN, EP.ORIGIN_EXPORT_RECORDED)
    assert rec["resolving_token"]["surface"] == "the Company"
    assert not EP.is_self_reference("Meridian Motor Company", (0, 22), SELF_RE), "a name ending in a token word"


def test_c2_document_protagonist_declaration():
    record = "Halcyon Dynamics Inc.\n/s/ Ada Byron Director"
    decl = EP.token(record, (0, 21))
    spans = _rel_spans(record, (22, len(record)), forms={"o": ["Halcyon Dynamics Inc."]}, o=[(0, 21)])
    assert spans["object_span"] is None and spans["span_basis"]["object"] == RP.BASIS_UNPLACED, "the defect"
    rec = EP.endpoint_record(record=record, seat_span=None, windows=[(22, len(record))], mentions=[(0, 21)],
                             forms=["Halcyon Dynamics Inc."], is_protagonist=True, self_re=SELF_RE,
                             declaration=decl)
    assert rec["basis"] == EP.ENGINE_DOCUMENT_PROTAGONIST and rec["span"] is None
    assert rec["declaration"] == {"surface": "Halcyon Dynamics Inc.", "span": [0, 21]}


def test_c5b_declared_brand_symbols_are_optional_in_the_written_form():
    record = "Customers deploy the Orbital Xeno processors widely."
    spans = _rel_spans(record, (0, len(record)), forms={"o": ["Orbital\u00ae Xeno\u00ae"]})
    assert spans["object_span"] is None and spans["span_basis"]["object"] == RP.BASIS_UNPLACED, "the defect"
    rec = EP.endpoint_record(record=record, seat_span=None, windows=[(0, len(record))], mentions=[],
                             forms=["Orbital® Xeno®"], brand_symbols=["®", "™"])
    assert rec["basis"] == EP.ENGINE_MENTION and rec["surface"] == "Orbital Xeno"
    assert EP.invariant_failures(record, {"subject": rec, "object": rec}) == []
    none = EP.endpoint_record(record=record, seat_span=None, windows=[(0, len(record))], mentions=[],
                              forms=["Orbital® Xeno®"])
    assert none["basis"] == EP.ENGINE_UNRECOVERABLE, "no pack symbols, no fold: nothing is invented"


def test_c4_agentic_validation_is_exported_per_seat():
    verdict = {"evidence_status": "unverified", "reason": "surface_missing", "subject_span": None,
               "object_span": {"char_start": 4, "char_end": 11}}
    v = EP.validation_block(verdict, "object", lambda s, e: (s, e))
    assert v == {"verified": False, "evidence_status": "unverified", "reason": "surface_missing",
                 "match_span": [4, 11]}
    record = "The Orbital ships."
    rec = EP.endpoint_record(record=record, seat_span=None, windows=[], mentions=[], forms=[],
                             validation=EP.validation_block(verdict, "subject", lambda s, e: (s, e)))
    assert rec["basis"] == EP.ENGINE_UNVERIFIED and rec["validation"]["verified"] is False
    located = EP.endpoint_record(record=record, seat_span=None, windows=[], mentions=[], forms=[],
                                 validation=v)
    assert located["basis"] == EP.ENGINE_AGENTIC_VALIDATED and located["surface"] == "Orbital"


def _member(span, *markers):
    return SimpleNamespace(attributes={"span": list(span), "surface": "Orbital Data Corp."},
                           markers=SimpleNamespace(all=lambda: markers))


def _marker(mechanism, **detail):
    return SimpleNamespace(family="master_data", derivation=SimpleNamespace(mechanism=mechanism, detail=detail))


def test_c6_master_data_service_match_names_the_observed_confidence_or_none():
    record = "We acquired Orbital Data Corp. in 2024."
    member = _member((12, 30), _marker("master_data_match", record="r1"))
    with_conf = EP.master_data_block([member], record=record, member_span=lambda _m: (12, 30),
                                     service_records={"orbital data corp": {"id": "r1", "confidence": 0.82}})
    assert with_conf == {"source": EP.MASTER_DATA_SERVICE, "match_surface": "Orbital Data Corp.",
                         "match_span": [12, 30], "confidence": 0.82, "record": "r1"}
    without = EP.master_data_block([member], record=record, member_span=lambda _m: (12, 30),
                                   service_records={"orbital data corp": {"id": "r1"}})
    assert without["confidence"] is None, "never the marker's 1.0 default"
    decl = EP.master_data_block([_member((0, 2), _marker("protagonist_declaration"))], record=record,
                                member_span=lambda _m: None)
    assert decl["source"] == EP.MASTER_DATA_DECLARATION and decl["match_span"] is None


POLICY = SpanCompletionPolicy(enabled=True, corporate_designators=frozenset({"inc", "corp", "llc"}),
                              max_extension_tokens=4)


def test_c3_completion_record_offsets_and_reason():
    sentence = "Revenue from Orbital Xeno Series grew."
    done = complete_surface("Orbital Xeno", sentence, POLICY)
    assert (done.surface, done.stop_reason) == ("Orbital Xeno Series", "extended")
    assert done.marked_span == (13, 25) and sentence[13:25] == "Orbital Xeno"
    assert done.extended_span == (13, 32) and sentence[13:32] == done.surface
    assert complete_surface("Orbital Xeno", sentence, SpanCompletionPolicy(enabled=False)).stop_reason == "lever_off"
    absent = complete_surface("Nowhere Corp", sentence, POLICY)
    assert absent.stop_reason == "not_in_source" and absent.marked_span is None
    both = complete_surface("Orbital", "Orbital Data Corp. and Orbital Labs Inc. met.", POLICY)
    assert (both.surface, both.stop_reason, both.marked_span) == ("Orbital", "ambiguous", None)
    alone = complete_surface("Orbital", "Orbital, the line, ships.", POLICY)
    assert (alone.stop_reason, alone.marked_span, alone.extended_span) == ("no_extension", (0, 7), None)
    assert keep_surface("Orbital", sentence, POLICY).stop_reason == "identity_fn"


def test_every_v1_return_names_a_stop_reason():
    for surface, sentence in (("Orbital", "Orbital Data Corp. and Orbital Labs Inc. met."),
                              ("Orbital", "Orbital, the line, ships."),
                              ("Meridian", "Meridian / Halcyon")):
        done = complete_surface(surface, sentence, POLICY)
        assert done.stop_reason in STOP_REASONS_V1, (surface, done)


def test_completion_block_maps_layout_offsets_to_input():
    rec = {"marked_span": [10, 17], "extended_span": [10, 24], "fn": "extend", "stop_reason": "extended",
           "completed": "Orbital Labs"}
    out = EP.completion_block(rec, lambda s, e: (s - 5, e - 5))
    assert out["marked_span"] == [5, 12] and out["extended_span"] == [5, 19]
    assert EP.completion_block(rec, lambda _s, _e: None)["extended_span"] is None, "inserted text maps to None"


def test_the_basis_enum_has_one_home():
    """No basis literal is written anywhere in the engine but its own module (plan D1 rule)."""
    src = Path(EP.__file__).resolve().parents[1]
    pat = re.compile(r"[\"'](?:engine|backfill):(?:mention|self_ref_token|document_protagonist|span_completion|"
                     r"agentic_validated|master_data|unverified|ambiguous|unrecoverable|exported_name_at_offset|"
                     r"surface_in_sentence)[\"']")
    offenders = [str(p.relative_to(src)) for p in src.rglob("*.py")
                 if p.resolve() != Path(EP.__file__).resolve() and pat.search(p.read_text(encoding="utf-8"))]
    assert offenders == []
    assert len(set(EP.BASES)) == len(EP.BASES) and set(EP.RESIDUAL_BASES) <= set(EP.BASES)


def test_the_validation_key_has_one_home():
    from kgspin_core.execution import _agentic_helpers
    assert RP.EVIDENCE_VALIDATION_KEY is _agentic_helpers.EVIDENCE_VALIDATION_KEY


# ---- MAJOR-2 (G1): the registrant is routed by its seating reason first

def test_major2_a_self_reference_seat_names_the_token_even_where_the_name_is_written():
    record = "Halcyon Dynamics Inc. said we acquired Orbital Data Corp."
    rec = EP.endpoint_record(record=record, seat_span=[0, 21], windows=[(0, len(record))],
                             mentions=[(0, 21)], forms=["Halcyon Dynamics Inc."], is_protagonist=True,
                             self_re=SELF_RE, reason={"reason": EP.SEAT_SELF_REFERENCE, "token": None})
    assert rec["basis"] == EP.ENGINE_SELF_REF_TOKEN and rec["surface"] == "we"
    assert rec["origin"] == EP.ORIGIN_ENGINE, "the span the old export recorded was the name, not the seat"


def test_major2_lever2_with_several_tokens_emits_candidates_not_a_guess():
    record = "Our board said we acquired Orbital Data Corp."
    rec = EP.endpoint_record(record=record, seat_span=None, windows=[(0, len(record))], mentions=[],
                             forms=[], is_protagonist=True, self_re=SELF_RE,
                             reason={"reason": EP.SEAT_SELF_REFERENCE, "token": None})
    assert rec["basis"] == EP.ENGINE_SELF_REF_TOKEN and rec["span"] is None
    assert [c["surface"] for c in rec["candidates"]] == ["Our", "we"]


def test_major2_the_object_lever_names_its_token_and_a_synthetic_one_has_no_span():
    record = "Ada Byron holds a position at the Company and our board."
    named = EP.endpoint_record(record=record, seat_span=None, windows=[(0, len(record))], mentions=[],
                               forms=[], is_protagonist=True, self_re=SELF_RE,
                               reason={"reason": EP.SEAT_SELF_REFERENCE, "token": "the Company"})
    assert named["surface"] == "the Company" and "candidates" not in named
    synth = EP.endpoint_record(record="/s/ Ada Byron Director", seat_span=None, windows=[(0, 22)],
                               mentions=[], forms=[], is_protagonist=True, self_re=SELF_RE,
                               declaration={"surface": "Halcyon Dynamics Inc.", "span": [0, 21]},
                               reason={"reason": EP.SEAT_SELF_REFERENCE, "token": "Company"})
    assert synth["basis"] == EP.ENGINE_DOCUMENT_PROTAGONIST
    assert synth["resolving_token"] == {"surface": "Company", "span": None}, "injected, never in the input"


def test_major2_a_document_seat_names_the_declaration_whatever_the_sentence_writes():
    record = "Halcyon Dynamics Inc. products include the Orbital Line."
    rec = EP.endpoint_record(record=record, seat_span=[0, 21], windows=[(0, len(record))], mentions=[(0, 21)],
                             forms=[], is_protagonist=True, self_re=SELF_RE,
                             declaration={"surface": "Halcyon Dynamics Inc.", "span": [0, 21]},
                             reason={"reason": EP.SEAT_DOCUMENT, "token": None})
    assert rec["basis"] == EP.ENGINE_DOCUMENT_PROTAGONIST and rec["span"] is None


def test_major2_an_unrecorded_written_name_does_not_seat_the_registrant():
    record = "Halcyon Dynamics Inc. aside, we sell the Orbital Line."
    rec = EP.endpoint_record(record=record, seat_span=[0, 21], windows=[(0, len(record))], mentions=[],
                             forms=["Halcyon Dynamics Inc."], is_protagonist=True, self_re=SELF_RE,
                             seat_span_basis="written_form")
    assert rec["basis"] == EP.ENGINE_SELF_REF_TOKEN and rec["surface"] == "we"


def test_major2_seat_reason_reads_the_chain_events():
    sub = [("endpoint_type_binding", {"seat": "subject", "reason_code": "subject_coreference"})]
    obj = [("endpoint_type_binding", {"seat": "object", "reason_code": "object_coreference",
                                      "self_reference": "Company"})]
    lst = [("sibling_vote", {"subject_basis": "registrant", "subject": "x", "object": "y"})]
    assert EP.seat_reason("subject", sub) == {"reason": EP.SEAT_SELF_REFERENCE, "token": None}
    assert EP.seat_reason("object", obj) == {"reason": EP.SEAT_SELF_REFERENCE, "token": "Company"}
    assert EP.seat_reason("subject", lst)["reason"] == EP.SEAT_DOCUMENT
    assert EP.seat_reason("object", sub) is None and EP.seat_reason("subject", []) is None


# ---- C5c (G1 MAJOR-6): the provenance search reads every written form, not only surface + aliases

def test_c5c_written_forms_and_the_marked_text_are_searched():
    record = "The Company bought all shares of Orbital\u2019s common stock."
    spans = _rel_spans(record, (0, len(record)), forms={"o": ["Orbital Data Corp."]})
    assert spans["object_span"] is None, "the defect: the presented, completed name is not written here"
    member = SimpleNamespace(attributes={"surface": "Orbital Data Corp.", "aliases": [],
                                         "written_forms": ["Orbital Labs"]})
    forms = EP.member_forms([member], {"marked": "Orbital"})
    assert forms == ["Orbital Data Corp.", "Orbital Labs", "Orbital"]
    rec = EP.endpoint_record(record=record, seat_span=None, windows=[(0, len(record))], mentions=[],
                             forms=forms, completion={"marked": "Orbital", "completed": "Orbital Data Corp."})
    assert rec["basis"] == EP.ENGINE_MENTION and rec["surface"] == "Orbital"
    assert "marked" not in rec["completion"], "the contract's completion fields only"


def test_reserved_bases_are_never_emitted_by_the_record_builder():
    assert set(EP.RESERVED_BASES) == {EP.ENGINE_SPAN_COMPLETION, EP.ENGINE_MASTER_DATA}
    src = Path(EP.__file__).read_text(encoding="utf-8")
    body = src[src.index("def endpoint_record"):src.index("def invariant_failures")]
    assert "ENGINE_SPAN_COMPLETION" not in body and "ENGINE_MASTER_DATA" not in body


# ---- G1 r2 N2: several distinct written hits in one window are candidates, never the leftmost

def test_n2_exact_case_tier_wins_over_the_common_noun():
    record = "Our services revenue grew; Services net sales include the Orbital Line."
    rec = EP.endpoint_record(record=record, seat_span=None, windows=[(0, len(record))], mentions=[],
                             forms=["Services"])
    assert rec["basis"] == EP.ENGINE_MENTION and record[slice(*rec["span"])] == "Services"


def test_n2_several_hits_in_one_window_go_to_candidates():
    record = "Services grew, and Services margins held."
    rec = EP.endpoint_record(record=record, seat_span=None, windows=[(0, len(record))], mentions=[],
                             forms=["Services"])
    assert rec["basis"] == EP.ENGINE_AMBIGUOUS and rec["span"] is None
    assert [c["span"] for c in rec["candidates"]] == [[0, 8], [19, 27]]
    lower = "Our services grew and services held."
    rec = EP.endpoint_record(record=lower, seat_span=None, windows=[(0, len(lower))], mentions=[],
                             forms=["Services"])
    assert rec["basis"] == EP.ENGINE_AMBIGUOUS, "no exact-case hit: the fold tier is listed, not guessed"


def test_n2_a_hit_inside_a_longer_hit_is_one_mention():
    record = "We sell Cortex Cloud and nothing else."
    assert EP.written_hits(record, (0, len(record)), ["Cortex", "Cortex Cloud"]) == [(8, 20)]


def test_n2_the_invariant_can_fail_a_span_that_does_not_name_the_endpoint():
    record = "Halcyon Dynamics Inc. and the Orbital Line."
    good = {"origin": EP.ORIGIN_ENGINE, "basis": EP.ENGINE_MENTION, "span": [30, 42], "surface": "Orbital Line"}
    wrong = {"origin": EP.ORIGIN_ENGINE, "basis": EP.ENGINE_MENTION, "span": [0, 7], "surface": "Halcyon"}
    tok = {"origin": EP.ORIGIN_ENGINE, "basis": EP.ENGINE_SELF_REF_TOKEN, "span": [30, 37], "surface": "Orbital",
           "resolving_token": {"surface": "Orbital", "span": [30, 37]}}
    forms = {"subject": ["Orbital Line"], "object": ["Orbital Line"]}
    assert EP.invariant_failures(record, {"subject": good, "object": good}, forms=forms, self_re=SELF_RE) == []
    assert EP.invariant_failures(record, {"subject": wrong, "object": good}, forms=forms,
                                 self_re=SELF_RE) == ["subject.span:names"]
    assert "subject.span:names" in EP.invariant_failures(record, {"subject": tok, "object": good},
                                                          forms=forms, self_re=SELF_RE)
    leading = {"origin": EP.ORIGIN_ENGINE, "basis": EP.ENGINE_MENTION, "span": [30, 37], "surface": "Orbital"}
    assert EP.invariant_failures(record, {"subject": leading, "object": good}, forms=forms, self_re=SELF_RE) == [], \
        "the leading part of a form (a span recorded before completion) names it"
    assert EP.invariant_failures(record, {"subject": wrong, "object": good}, forms=forms, self_re=SELF_RE,
                                 origins=(EP.ORIGIN_EXPORT_RECORDED,)) == [], "origins select what is checked"


# ---- G1 r2 N1: the seat reason is found per edge, synthetic sentences included

def _ev(mechanism, object_id=None, **inputs):
    return SimpleNamespace(mechanism=mechanism, outcome="applied", object_id=object_id, inputs=inputs)


REG = "default:halcyon dynamics inc"
SENTS = [{"index": 0, "text": "We acquired Orbital Data Corp. in 2024."},
         {"index": 7, "text": "Ada Byron holds a position at Company", "synthetic": True,
          "source_text": "/s/ Ada Byron\nDirector"}]


def test_n1_the_object_lever_on_a_synthetic_clause_is_found():
    events = [_ev("seat_basis", REG, predicate="holds_position_at", sentence_index=7, seat="object",
                  basis="protagonist:empty_seat"),
              _ev("endpoint_type_binding", predicate="holds_position_at", sentence_index=7, seat="object",
                  reason_code="object_coreference", self_reference="company")]
    idx = EP.SeatReasonIndex(events, SENTS)
    rel = {"subject": "default:ada byron", "predicate": "holds_position_at", "object": REG,
           "evidence": "/s/ Ada Byron\nDirector", "evidence_is_synthetic_source": True}
    assert idx.reason(rel, "object", REG) == {"reason": EP.SEAT_SELF_REFERENCE, "token": "company"}
    assert idx.reason(rel, "subject", REG) is None


def test_n1_lever2_is_found_and_keyed_by_the_seated_registrant():
    events = [_ev("seat_basis", REG, predicate="acquired", sentence_index=0, seat="subject",
                  basis="protagonist:empty_seat"),
              _ev("endpoint_type_binding", predicate="acquired", sentence_index=0, seat="subject",
                  reason_code="subject_coreference")]
    idx = EP.SeatReasonIndex(events, SENTS)
    rel = {"subject": REG, "predicate": "acquired", "object": "default:orbital data corp",
           "evidence": "We acquired Orbital Data Corp. in 2024."}
    assert idx.reason(rel, "subject", REG) == {"reason": EP.SEAT_SELF_REFERENCE, "token": None}
    assert idx.reason(rel, "subject", "default:someone else") is None, "no seat_basis for that endpoint"
    other = dict(rel, predicate="divested")
    assert idx.reason(other, "subject", REG) is None, "another predicate in the sentence does not share it"


def test_n1_document_level_reasons():
    events = [_ev("sibling_vote", None, predicate="offers", subject=REG, object="default:orbital line",
                  subject_basis="registrant"),
              _ev("seat_basis", REG, predicate="acquired", sentence_index=0, seat="subject",
                  basis="protagonist:empty_seat"),
              _ev("nominal_seating", predicate="acquired", sentence_index=0, agent_seat="subject",
                  agent_filled_by="protagonist_role")]
    idx = EP.SeatReasonIndex(events, SENTS)
    lst = {"subject": REG, "predicate": "offers", "object": "default:orbital line", "evidence": "x"}
    assert idx.reason(lst, "subject", REG)["reason"] == EP.SEAT_DOCUMENT
    nom = {"subject": REG, "predicate": "acquired", "object": "o", "evidence": "We acquired Orbital"}
    assert idx.reason(nom, "subject", REG)["reason"] == EP.SEAT_DOCUMENT


def test_completion_scope_names_the_occurrence_the_name_was_derived_at():
    """the completion record is the ENTITY's. The About Hitachi shape: the edge's own mention is
    "Hitachi" early in the document; the name was completed at a later occurrence ("Hitachi, Ltd."). The edge's
    record says ``scope: "entity"`` and carries that occurrence's span; the edge's own mention says ``"edge"``."""
    record = f"About Hitachi. {FILLER} Hitachi, Ltd. sells the Lumen Line."
    own = (record.index("Hitachi"), record.index("Hitachi") + len("Hitachi"))
    at = record.index("Hitachi, Ltd.")
    comp = {"marked": "Hitachi", "completed": "Hitachi, Ltd.", "fn": "extend", "stop_reason": "designator_end",
            "marked_span": [at, at + 7], "extended_span": [at, at + len("Hitachi, Ltd.")]}
    rec = EP.endpoint_record(record=record, seat_span=own, windows=[(0, len(record))], mentions=[own],
                             forms=["Hitachi, Ltd.", "Hitachi"], completion=comp)
    assert rec["span"] == list(own)
    assert rec["completion"]["scope"] == "entity"
    assert rec["completion"]["derivation_span"] == [at, at + len("Hitachi, Ltd.")]
    assert rec["completion"]["derivation_span"] != rec["span"]
    assert record[slice(*rec["completion"]["derivation_span"])] == "Hitachi, Ltd."
    here = EP.endpoint_record(record=record, seat_span=(at, at + 7), windows=[(0, len(record))], mentions=[],
                              forms=["Hitachi, Ltd.", "Hitachi"], completion=comp)
    assert here["completion"]["scope"] == "edge"
    prov = {"format": EP.FORMAT, "subject": rec, "object": here}
    assert EP.invariant_failures(record, prov) == [], "the span invariant still holds"


def test_completion_scope_without_a_recorded_occurrence_is_entity():
    rec = EP.endpoint_record(record="Orbital sells.", seat_span=(0, 7), windows=[(0, 14)], mentions=[],
                             forms=["Orbital"], completion={"marked": "Orbital", "completed": "Orbital"})
    assert rec["completion"]["scope"] == "entity" and rec["completion"]["derivation_span"] is None
