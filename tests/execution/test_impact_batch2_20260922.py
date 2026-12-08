"""Sprint impact batch 2 (2026-09-22) — items 1-4, model-free.

Item 1  schema v6.3.15 ``formation.list_member_birth`` (+ ``colon_header_table_rows``).
Item 2  schema v6.3.15 ``sibling.applies_when`` — any list, leave-one-out (BUG-432). The
        settled-majority type source was REPLACED by the list expected-type vote (ruling
        ADR-074 Amendment 2, schema 6.3.42); the item-2
        cases below are its EV equivalents .
Item 3  BUG-444 — a detection glued across a separator of a delimited list whose
        last delimiter is a connector word is born as its members.
Item 4  (schema v6.3.16 ``clause_subject_precedence`` /
        ``claim_precedence``) — the scenario table, one test per row, on
        hand-built dependency graphs (no parser, no model).

Every surface is invented; connector and function words come from a pack-shaped
dict, never from core.
"""

from __future__ import annotations

from types import SimpleNamespace

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.observation import observe
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.execution._clause_seating import clause_bounds, explicit_active_subject
from kgspin_core.execution._list_unit import (
    SIBLING_BELOW_MIN_MARGIN, SIBLING_NO_MEMBER_EVIDENCE, _chain, _pieces, colon_header_table_rows,
    find_list_units_without_cue, leave_one_out_shares, list_expected_type,
)
from kgspin_core.flow.spine_bindings import (
    SPAN_LIST_SEPARATOR, _born_member_extent, _clause_claimed_by_other,
    _instance_shape_refusal, _split_at_boundaries, _would_reorient,
)

CONNECTORS = ["and", "as well as", "or", "plus", "versus", "vs"]
PACK = {"function_words": ["a", "an", "and", "the", "its", "of", "to"],
        "definite_determiners": ["the", "its", "our", "this"]}


def _chunk(text):
    return {"text": text, "offsets": [(0, 0, len(text))]}


# ── item 3 · BUG-444 ────────────────────────────────────────────────────────

def test_final_connector_list_splits_a_glued_detection_at_every_separator():
    t = "Hospital: Sulperazon, Zavicefta, Octagam, Zithromax, Medrol and Panzyga"
    assert _split_at_boundaries(_chunk(t), "Medrol and Panzyga", "", frozenset(),
                                CONNECTORS) == (["Medrol", "Panzyga"], SPAN_LIST_SEPARATOR)
    assert _split_at_boundaries(_chunk(t), "Octagam, Zithromax", "", frozenset(),
                                CONNECTORS) == (["Octagam", "Zithromax"], SPAN_LIST_SEPARATOR)


def test_comma_glue_in_a_final_comma_connector_list_splits():
    t = "Our lines are Vortix-7, Kessa UltraFrame+, Artel UltraFrame+, Spanner-6, and Spanner-7 brands."
    pieces, why = _split_at_boundaries(_chunk(t), "Artel UltraFrame+, Spanner", t,
                                       frozenset(), CONNECTORS)
    assert why == SPAN_LIST_SEPARATOR and pieces == ["Artel UltraFrame+", "Spanner"]


def test_two_item_connector_list_is_wontfix_and_stays_whole():
    t = "We sell Medrol and Panzyga to hospitals."
    assert _split_at_boundaries(_chunk(t), "Medrol and Panzyga", "", frozenset(),
                                CONNECTORS) == (["Medrol and Panzyga"], "")


def test_no_connectors_declared_means_no_split():
    t = "Hospital: Sulperazon, Zavicefta, Medrol and Panzyga"
    assert _split_at_boundaries(_chunk(t), "Medrol and Panzyga", "", frozenset(), ())[1] == ""


# ── item 1 · list-member birth ──────────────────────────────────────────────

def test_instance_shape_refusals_are_the_schemas_three_classes():
    assert _instance_shape_refusal("2024", PACK) == "number"
    assert _instance_shape_refusal("services", PACK) == "common_noun"
    assert _instance_shape_refusal("the Prevra family", PACK) == "function_word"
    assert _instance_shape_refusal("Vortanix", PACK) is None
    assert _instance_shape_refusal("Nurtec ODT", PACK) is None


def test_born_member_extent_stops_at_the_prose_tail():
    text = "Quintar sells Vortanix, Quenbra and Tessarin to its clients."
    a = text.index("Tessarin")
    s, e = _born_member_extent(text, a, len(text))
    assert text[s:e] == "Tessarin"


def test_chain_births_unborn_pieces_and_walks_past_a_short_refused_piece():
    text = "Vaccines: the Prevra family, Cormix, Abrova and Nimrex"
    spans_at = {text.index("Cormix"): (text.index("Cormix"), text.index("Cormix") + 6, "cormix")}
    born = []

    def birth(lead, end, last):
        s, e = _born_member_extent(text, lead, end)
        if _instance_shape_refusal(text[s:e], PACK):
            return None
        born.append(text[s:e])
        return (s, e, text[s:e].lower())

    members = _chain(text, _pieces(text, text.index(":") + 1, len(text), CONNECTORS),
                     spans_at, birth)
    assert [m[2] for m in members] == ["cormix", "abrova", "nimrex"]
    assert born == ["Abrova", "Nimrex"]


def test_chain_without_birth_is_the_adr074_rule():
    """AMENDED by ADR-074 Amendment 2 (CEO): without
    a birth, a short unrecorded piece between two separators is STEPPED OVER (not a member, nothing born)
    — it no longer stops the chain; the last piece, unrecorded, still ends it; a long piece still breaks."""
    text = "Vaccines: the Prevra family, Cormix, Abrova"
    at = text.index("Cormix")
    skipped = []
    members = _chain(text, _pieces(text, text.index(":") + 1, len(text), CONNECTORS),
                     {at: (at, at + 6, "c")}, skipped=skipped)
    assert members == [(at, at + 6, "c")]
    assert [text[a:b] for a, b, _t in skipped] == ["the Prevra family"]
    text = "Vaccines: the Prevra family of seven older lorem vaccines, Cormix, Abrova"
    at = text.index("Cormix")
    assert _chain(text, _pieces(text, text.index(":") + 1, len(text), CONNECTORS),
                  {at: (at, at + 6, "c")}) == []          # prose (> 6 tokens) still closes the list


def test_colon_header_table_rows_skip_the_column_header_and_read_the_first_cell():
    rows = ["Quintar sells the following lines:", "Line\tSegment", "Vortanix\tlorem",
            "Quenbra\tlorem", "Tessarin\tipsum", "Prose closes the table."]
    sents = [{"index": i, "text": t} for i, t in enumerate(rows)]
    got = colon_header_table_rows(sents, 0, len("Quintar sells"), 10)
    assert [(r["text"][:c]) for r, c in got] == ["Vortanix", "Quenbra", "Tessarin"]


def test_colon_header_table_rows_need_a_colon_header():
    sents = [{"index": 0, "text": "Quintar sells lines."}, {"index": 1, "text": "A\tB"},
             {"index": 2, "text": "C\tD"}]
    assert colon_header_table_rows(sents, 0, 5, 10) == []


# ── item 2 · any list, leave-one-out — EV equivalents (CEO) ──

def test_a_tie_casts_nothing():
    """Was: three settled members of three types tie. Now: three members whose own evidence is one type
    each tie on the expected share (margin 0), and a positive margin casts nothing (ADR-074 am. 2)."""
    v = list_expected_type([{"PERSON": 1.0}, {"OFFERING": 1.0}, {"COMPANY": 1.0}],
                           minimum_members=3, min_margin=0.4)
    assert v.margin == 0.0 and v.why == SIBLING_BELOW_MIN_MARGIN and not v.casts


def test_all_unsettled_casts_nothing():
    """Was: no settled sibling. Now: no member carries own evidence (Q6)."""
    assert list_expected_type([{}, {}, {}], minimum_members=3, min_margin=0.4).why == \
        SIBLING_NO_MEMBER_EVIDENCE


def test_leave_one_out_excludes_the_members_own_verdict():
    """Was: the lone COMPANY member's siblings are 3 PERSON -> PERSON at 1.0. Now the same by own
    evidence: the list is PERSON, and each member's raw score excludes its own share."""
    shares = [{"COMPANY": 1.0}, {"PERSON": 1.0}, {"PERSON": 1.0}, {"PERSON": 1.0}]
    v = list_expected_type(shares, minimum_members=3, min_margin=0.4)
    assert v.dominant == "PERSON" and v.casts and abs(v.share - 0.75) < 1e-9
    loo = leave_one_out_shares(shares, "PERSON")
    assert loo[0] == 1.0 and abs(loo[1] - 2 / 3) < 1e-9


def test_unsettled_members_count_in_neither_numerator_nor_denominator():
    """Was: unsettled members are left out of the majority. Now: members with no own evidence enter no
    denominator — and still RECEIVE the vote, at the full mean."""
    shares = [{"PERSON": 1.0}, {}, {}, {"PERSON": 1.0}, {"PERSON": 1.0}]
    v = list_expected_type(shares, minimum_members=3, min_margin=0.4)
    assert v.evidence_members == 3 and v.share == 1.0
    assert leave_one_out_shares(shares, "PERSON")[1] == 1.0


def test_cueless_recogniser_finds_colon_and_comma_lists():
    text = "The panel named three reviewers: Ilsa Varenne, Tomas Ekdahl and Rhea Solberg."
    spans = [(text.index(n), text.index(n) + len(n), n) for n in
             ("Ilsa Varenne", "Tomas Ekdahl", "Rhea Solberg")]
    units = find_list_units_without_cue(text, spans, CONNECTORS)
    assert len(units) == 1 and [m[2] for m in units[0].members] == [
        "Ilsa Varenne", "Tomas Ekdahl", "Rhea Solberg"]
    text2 = "Ilsa Varenne, Tomas Ekdahl and Rhea Solberg attended the review."
    spans2 = [(text2.index(n), text2.index(n) + len(n), n) for n in
              ("Ilsa Varenne", "Tomas Ekdahl", "Rhea Solberg")]
    assert len(find_list_units_without_cue(text2, spans2, CONNECTORS)[0].members) == 3


def test_a_mass_only_sibling_vote_adds_mass_but_is_not_an_agreeing_family():
    weights = {"PERSON": {"spacy": 0.35, "sibling": 0.5}}
    policy = ObservationPolicy(2, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)

    def run(counts):
        arr = MarkerArray()
        arr.append(EvidenceMarker(source_id="spacy", family="spacy", type_name="PERSON",
                                  raw_score=1.0, derivation=Derivation("model_ner", detail={})))
        arr.append(EvidenceMarker(source_id="sibling:mass_only_probe:PERSON",
                                  family="sibling", type_name="PERSON", raw_score=1.0,
                                  derivation=Derivation("sibling_vote", detail={
                                      "counts_toward_quorum": counts})))
        return observe(arr, policy, Calibrator(weights), object_id="default:x",
                       type_confidence_floor={"PERSON": 0.5})

    counted, mass_only = run(True), run(False)
    q = lambda v: next(e for e in v.events if e.mechanism == "quorum_gate")
    assert q(counted).outcome == "applied"            # spacy + sibling agree: 2 families
    assert q(mass_only).outcome == "refused"          # only spacy agrees
    assert dict(mass_only.distribution)["PERSON"] == dict(counted.distribution)["PERSON"]


# ── item 4 · the scenario table ──────────────────────────────

class _Tok(SimpleNamespace):
    pass


def _doc(text, spec):
    """spec: [(word, dep, pos, head_index)] in order; offsets found in ``text``."""
    toks, at = [], 0
    for i, (word, dep, pos, _h) in enumerate(spec):
        idx = text.index(word, at)
        at = idx + len(word)
        toks.append(_Tok(i=i, idx=idx, text=word, dep_=dep, pos_=pos, children=[]))
    for tok, (_w, _d, _p, h) in zip(toks, spec):
        tok.head = toks[h]
        if h != tok.i:
            toks[h].children.append(tok)
    return toks


def test_row1_nominal_trigger_has_no_explicit_subject():
    t = "Orvik before Quintar's acquisition of the company."
    d = _doc(t, [("Orvik", "nsubj", "PROPN", 3), ("before", "prep", "ADP", 0),
                 ("Quintar", "poss", "PROPN", 3), ("acquisition", "pobj", "NOUN", 1)])
    assert not explicit_active_subject(d, t.index("acquisition"), (0, 5))


def test_row2_agentless_passive_falls_through():
    t = "Orvik was acquired in 2023."
    d = _doc(t, [("Orvik", "nsubjpass", "PROPN", 2), ("was", "auxpass", "AUX", 2),
                 ("acquired", "ROOT", "VERB", 2)])
    assert not explicit_active_subject(d, t.index("acquired"), (0, 5))


def test_row2b_agentive_passive_stays_undetermined():
    t = "Orvik was acquired by Brassvane."
    d = _doc(t, [("Orvik", "nsubjpass", "PROPN", 2), ("was", "auxpass", "AUX", 2),
                 ("acquired", "ROOT", "VERB", 2), ("by", "agent", "ADP", 2),
                 ("Brassvane", "pobj", "PROPN", 3)])
    assert not explicit_active_subject(d, t.index("acquired"), (t.index("Brassvane"), len(t)))


def test_row3_active_third_party_agent_keeps_the_subject_seat():
    t = "Alvex purchased and licensed the assets of our portfolio."
    d = _doc(t, [("Alvex", "nsubj", "PROPN", 1), ("purchased", "ROOT", "VERB", 1),
                 ("and", "cc", "CCONJ", 1), ("licensed", "conj", "VERB", 1)])
    assert explicit_active_subject(d, t.index("purchased"), (0, 5))
    assert explicit_active_subject(d, t.index("licensed"), (0, 5))   # shared by the conj


def test_row4_subsidiary_filer_copula_is_not_an_explicit_subject():
    t = "We are a wholly-owned subsidiary of Brassvane."
    d = _doc(t, [("We", "nsubj", "PRON", 1), ("are", "ROOT", "AUX", 1),
                 ("subsidiary", "attr", "NOUN", 1)])
    assert not explicit_active_subject(d, t.index("subsidiary"), (0, 2))


def _occ_factory(text, cands):
    """occurrences(sent, types, trig, after) over invented (surface, obj) pairs."""
    def occurrences(sent, types, trig, after):
        before, aft = [], []
        for surface, obj in cands:
            p = text.find(surface)
            while p >= 0:
                (before if p < trig else aft if p >= after else []).append((p, obj))
                p = text.find(surface, p + 1)
        return sorted(before, key=lambda x: x[0]), sorted(aft, key=lambda x: x[0])
    return occurrences


def _obj(oid):
    return SimpleNamespace(object_id=oid, attributes={})


SEATS = {"acquired": {"subject_types": ["COMPANY"], "object_types": ["COMPANY"],
                      "protagonist_role": "subject"},
         "divested": {"subject_types": ["COMPANY"], "object_types": ["COMPANY"],
                      "protagonist_role": "subject"}}


def _hit(pred, text, token):
    at = text.index(token)
    return SimpleNamespace(predicate=pred, anchor_start=at, anchor_end=at + len(token),
                           sentence_index=0)


def test_row5_two_clauses_each_keep_their_own_reading():
    t = "We sold Orvik to Brassvane and acquired Tessaly from Brassvane."
    d = _doc(t, [("We", "nsubj", "PRON", 1), ("sold", "ROOT", "VERB", 1),
                 ("and", "cc", "CCONJ", 1), ("acquired", "conj", "VERB", 1)])
    lo, hi = clause_bounds(d, len(t), t.index("acquired"))
    assert lo == t.index("and")            # the sale is in the OTHER clause
    reg = _obj("default:we")
    got = _clause_claimed_by_other(
        hit=_hit("acquired", t, "acquired"), seats=SEATS["acquired"], sent={"start": 0},
        sent_hits=[_hit("divested", t, "sold"), _hit("acquired", t, "acquired")],
        clause=(lo, hi), protagonist=reg, occurrences=_occ_factory(t, []),
        rel_seats=SEATS.__getitem__)
    assert got is None


def test_row5b_a_sale_anchor_in_the_same_clause_claims_it():
    t = "Divestiture of the unit: Alvex purchased the assets of our portfolio."
    reg = _obj("default:registrant")
    alvex = _obj("default:alvex")
    got = _clause_claimed_by_other(
        hit=_hit("acquired", t, "purchased"), seats=SEATS["acquired"], sent={"start": 0},
        sent_hits=[_hit("divested", t, "Divestiture of"), _hit("acquired", t, "purchased")],
        clause=(0, len(t)), protagonist=reg, occurrences=_occ_factory(t, [("Alvex", alvex)]),
        rel_seats=SEATS.__getitem__)
    assert got == "divested"


def test_row6_a_third_party_sale_in_a_relative_clause_does_not_suppress():
    t = "We acquired Orvik, which had divested its Tessaly unit."
    orvik = _obj("default:orvik")
    got = _clause_claimed_by_other(
        hit=_hit("acquired", t, "acquired"), seats=SEATS["acquired"], sent={"start": 0},
        sent_hits=[_hit("acquired", t, "acquired"), _hit("divested", t, "divested")],
        clause=(0, len(t)), protagonist=_obj("default:registrant"),
        occurrences=_occ_factory(t, [("Orvik", orvik)]), rel_seats=SEATS.__getitem__)
    assert got is None


def test_only_a_pair_holding_the_registrant_opposite_its_seat_would_reorient():
    reg, other = _obj("default:reg"), _obj("default:other")
    assert _would_reorient(SEATS["acquired"], other, reg, "default:reg")
    assert not _would_reorient(SEATS["acquired"], reg, other, "default:reg")
    assert not _would_reorient({"subject_types": ["PERSON"], "object_types": ["COMPANY"],
                                "protagonist_role": "object"}, other, reg, "default:reg")


def test_a_connector_inside_a_middle_item_is_not_a_list_separator():
    """Measured 2026-09-22: "<Name> and Company" in the MIDDLE of a delimited list
    was cut. A connector cuts only as the list's LAST delimiter; commas always."""
    t = "Rivals include Orvik Inc., Brassel Lilly and Company, Tessaly plc and Quintar AG."
    assert _split_at_boundaries(_chunk(t), "Brassel Lilly and Company", "", frozenset(),
                                CONNECTORS) == (["Brassel Lilly and Company"], "")
