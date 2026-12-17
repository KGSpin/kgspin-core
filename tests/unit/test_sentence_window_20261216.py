"""The seat choice's sentence window: the setting, its load-time refusals, the stretch and its stops, the distance
price, the clause judgement over a covered stretch, and the relation model's stretch-relative spans.

``relationship_defaults.seat_choice.sentence_window`` (per producer: ``anchor``, ``cue_claim``, ``model_proposal``)
is merged key by key with ``relationships.<REL>.seat_choice.sentence_window``; absent = 0 = today's code path. A width
above 0 needs a declared ``weights.sentence_distance`` (0 allowed); ``model_proposal`` is read from the defaults only.
The stretch never crosses a paragraph or section break. Pure functions and the vendored public 2Wiki bundle only.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from kgspin_core.execution import _seat_choice as SC
from kgspin_core.flow import _rel_producers as RP
from kgspin_core.flow import spine_bindings as SB

PRICED = {"weights": {"role": {"value": 1.0}, "sentence_distance": {"value": 0.3}}}


def _raw(defaults=None, override=None, predicate="employed_by"):
    d = {"weights": {"role": {"value": 1.0}}}
    d.update(defaults or {})
    out = {"relationship_defaults": {"seat_choice": d}, "relationships": {predicate: {}}}
    if override is not None:
        out["relationships"][predicate]["seat_choice"] = override
    return out


# -- the setting ----------------------------------------------------------------------------------------------------

def test_absent_block_is_todays_spec_and_width_zero():
    spec = SC.seat_spec(_raw(), "employed_by")
    assert spec.sentence_window == {}
    assert spec == SC.SeatSpec(weights={"role": 1.0})
    for producer in SC.WINDOW_PRODUCERS:
        assert SC.width_of(spec.sentence_window, producer) == (0, None)


def test_absent_keys_are_zero_and_each_width_names_its_key():
    w = SC.sentence_window(_raw({"sentence_window": {"anchor": 1}, **PRICED}), "employed_by")
    assert w == {"anchor": 1, "cue_claim": 0, "model_proposal": 0}
    assert SC.width_of(w, "anchor") == (1, "relationship_defaults.seat_choice.sentence_window.anchor")
    assert SC.width_of(w, "cue_claim") == (0, None)


def test_a_predicate_override_merges_key_by_key():
    raw = _raw({"sentence_window": {"anchor": 1, "cue_claim": 2, "model_proposal": 1}, **PRICED},
               {"sentence_window": {"anchor": 3}})
    w = SC.sentence_window(raw, "employed_by")
    assert w == {"anchor": 3, "cue_claim": 2, "model_proposal": 1}
    assert SC.width_of(w, "anchor") == (3, "relationships.employed_by.seat_choice.sentence_window.anchor")
    raw["relationships"]["member_of"] = {}
    assert SC.sentence_window(raw, "member_of") == {"anchor": 1, "cue_claim": 2, "model_proposal": 1}


def test_a_declared_zero_needs_no_price_and_a_zero_weight_prices_a_window():
    assert SC.sentence_window(_raw({"sentence_window": {"anchor": 0}}), "employed_by") == {
        "anchor": 0, "cue_claim": 0, "model_proposal": 0}
    raw = _raw({"sentence_window": {"anchor": 2}, "weights": {"role": {"value": 1.0},
                                                              "sentence_distance": {"value": 0}}})
    assert SC.seat_spec(raw, "employed_by").weights["sentence_distance"] == 0.0
    assert SC.sentence_window(_raw({}, {"sentence_window": {"anchor": 1},
                                        "weights": {"sentence_distance": {"value": 0.2}}}),
                              "employed_by")["anchor"] == 1


@pytest.mark.parametrize("block, msg", [
    ({"sentence_window": {"anchor": 1}}, r"no seat_choice\.weights\.sentence_distance declared"),
    ({"sentence_window": {"anchor": -1}, **PRICED}, "a width is an integer >= 0"),
    ({"sentence_window": {"anchor": 1.5}, **PRICED}, "a width is an integer >= 0"),
    ({"sentence_window": {"anchor": True}, **PRICED}, "a width is an integer >= 0"),
    ({"sentence_window": {"embedded_master": 1}, **PRICED}, "not a windowed producer"),
    ({"sentence_window": {"sentence_distance": 1}, **PRICED}, "not a width"),
    ({"sentence_window": 1, **PRICED}, "a mapping of producer to width"),
])
def test_refusals(block, msg):
    with pytest.raises(ValueError, match=msg):
        SC.sentence_window(_raw(block), "employed_by")


def test_model_proposal_is_declared_in_the_defaults_only():
    with pytest.raises(ValueError, match="declared in relationship_defaults only"):
        SC.sentence_window(_raw(PRICED, {"sentence_window": {"model_proposal": 1}}), "employed_by")


def test_the_spec_runs_the_same_checks_and_the_price_is_unsigned():
    with pytest.raises(ValueError, match="sentence_distance"):
        SC.seat_spec(_raw({"sentence_window": {"cue_claim": 1}}), "employed_by")
    with pytest.raises(ValueError, match="sentence_distance"):
        SC.seat_spec(_raw({"weights": {"sentence_distance": {"value": -0.1}}}), "employed_by")
    assert "sentence_distance" in SC.SIGNALS and "sentence_distance" in SC.PAIR_SIGNALS


# -- the bundle: the view and the load-time refusals (the vendored public 2Wiki bundle) -----------------------------

def _with(data, defaults=None, predicate=None, override=None):
    data = copy.deepcopy(data)
    sc = data.setdefault("relationship_defaults", {}).setdefault("seat_choice", {})
    sc.update(copy.deepcopy(defaults or {}))
    if predicate is not None:
        data["relationships"][predicate]["seat_choice"] = copy.deepcopy(override)
    return data


def test_bundle_view_and_load_refusals():
    from kgspin_core.flow.native_bundle import MalformedArtifact, NativeBundle
    from tests._round import round_bundle
    base = round_bundle("twowiki")
    b = NativeBundle(copy.deepcopy(base))
    assert all(b.relationships[p].sentence_window == {} for p in b.relationships)
    ok = NativeBundle(_with(base, {"sentence_window": {"anchor": 1, "model_proposal": 1},
                                   "weights": {"sentence_distance": {"value": 0.2}}},
                            "employed_by", {"sentence_window": {"anchor": 2}}))
    assert ok.relationships["employed_by"].sentence_window == {"anchor": 2, "cue_claim": 0, "model_proposal": 1}
    assert ok.relationships["member_of"].sentence_window == {"anchor": 1, "cue_claim": 0, "model_proposal": 1}
    for bad, msg in (
            (_with(base, {"sentence_window": {"anchor": 1}}), "sentence_distance"),
            (_with(base, {"sentence_window": {"anchor": -1}, "weights": {"sentence_distance": {"value": 0.1}}}),
             "integer >= 0"),
            (_with(base, {"sentence_window": {"nope": 1}, "weights": {"sentence_distance": {"value": 0.1}}}),
             "not a windowed producer"),
            (_with(base, {"weights": {"sentence_distance": {"value": 0.1}}}, "employed_by",
                   {"sentence_window": {"model_proposal": 1}}), "relationship_defaults only")):
        with pytest.raises(MalformedArtifact, match=msg):
            NativeBundle(bad)


# -- the stretch: up to W sentences on each side, never across a paragraph or section break -------------------------

def _layout(text):
    """Sentences as the layout writes them: one per line or after '. ', with document offsets."""
    import re
    out, i = [], 0
    for m in re.finditer(r"[^.\n]+\.", text):
        s = m.group(0).strip()
        a = text.index(s, m.start())
        out.append({"index": i, "start": a, "end": a + len(s), "text": s, "section_name": "", "section_shape": "prose",
                    "section_title": ""})
        i += 1
    return out


def _idx(stretch):
    return [int(s["index"]) for s in stretch]


def test_the_stretch_reaches_w_sentences_and_stops_at_the_ends():
    text = "One a. Two b. Three c. Four d. Five e."
    sents = {s["index"]: s for s in _layout(text)}
    assert _idx(SB._stretch(text, sents, 2, 0)) == [2]
    assert _idx(SB._stretch(text, sents, 2, 1)) == [1, 2, 3]
    assert _idx(SB._stretch(text, sents, 2, 2)) == [0, 1, 2, 3, 4]
    assert _idx(SB._stretch(text, sents, 0, 2)) == [0, 1, 2]


def test_a_blank_line_stops_the_stretch_and_a_single_line_break_does_not():
    text = "One a. Two b.\nThree c.\n \nFour d. Five e."
    sents = {s["index"]: s for s in _layout(text)}
    assert _idx(SB._stretch(text, sents, 1, 3)) == [0, 1, 2]      # a single newline is crossed
    assert _idx(SB._stretch(text, sents, 3, 3)) == [3, 4]         # the blank line (spaces allowed) stops it
    assert _idx(SB._stretch(text, sents, 2, 3)) == [0, 1, 2]


def test_a_section_change_and_a_heading_line_stop_the_stretch():
    text = "One a. Two b. Three c. Four d."
    sents = {s["index"]: s for s in _layout(text)}
    sents[2]["section_name"] = "risk"
    sents[3]["section_name"] = "risk"
    assert _idx(SB._stretch(text, sents, 1, 3)) == [0, 1]
    assert _idx(SB._stretch(text, sents, 2, 3)) == [2, 3]
    sents[2]["section_name"] = sents[3]["section_name"] = ""
    sents[1]["section_title"] = sents[1]["text"]                  # a heading line stands alone
    assert _idx(SB._stretch(text, sents, 0, 3)) == [0]
    assert _idx(SB._stretch(text, sents, 2, 3)) == [2, 3]
    for key, val in (("section_shape", "table"), ("layout_row", "officer_table"), ("synthetic", "signature_block")):
        sents = {s["index"]: s for s in _layout(text)}
        sents[2][key] = val
        assert _idx(SB._stretch(text, sents, 1, 3)) == [0, 1], key


def test_the_side_pick_reads_inside_the_stretch_only():
    text = "Alpha a. Beta b.\n\nGamma c."
    sents = {s["index"]: s for s in _layout(text)}
    occ = {0: [(0, 5, "A")], 1: [], 2: [(18, 23, "G")]}
    pick = lambda side, w: SB._window_side_pick(text, sents, 1, w, side,  # noqa: E731
                                                lambda s: [(a, b, o) for a, b, o in occ[s["index"]]], lambda _o: True)
    assert pick("before", 1) == [(0, (0, 5, "A"))]
    assert pick("after", 1) == []                                 # Gamma stands across the blank line
    assert pick("before", 0) == []


# -- the distance price and the closest formation -------------------------------------------------------------------

def test_collapse_adds_one_negative_contributor_per_sentence_apart():
    rel = {RP.PRODUCERS_KEY: {"anchor": 1.0}, RP.SENTENCES_APART_KEY: 2}
    mass, contributors = RP.collapse(rel, {"anchor": 1.0}, strength_declared=True, distance_weight=0.25)
    assert mass == 0.5
    assert contributors[-1] == {"signal": "sentence_distance", "weight": 0.25, "raw": -2.0, "part": -0.5,
                                "mass": -0.5}
    same, _c = RP.collapse({RP.PRODUCERS_KEY: {"anchor": 1.0}}, {"anchor": 1.0}, strength_declared=True,
                           distance_weight=0.25)
    assert same == 1.0


def test_the_closest_formation_counts_and_a_one_sentence_formation_removes_the_stamp():
    rel = {RP.SENTENCES_APART_KEY: 2, RP.SENTENCE_INDEXES_KEY: {"subject": 0, "object": 2, "anchor": 0}}
    RP.nearest(rel, 3, {"subject": 0, "object": 3, "anchor": 0})
    assert rel[RP.SENTENCES_APART_KEY] == 2
    RP.nearest(rel, 1, {"subject": 1, "object": 2, "anchor": 1})
    assert rel[RP.SENTENCES_APART_KEY] == 1 and rel[RP.SENTENCE_INDEXES_KEY]["subject"] == 1
    RP.nearest(rel, None)
    assert rel[RP.SENTENCES_APART_KEY] == 1
    RP.nearest(rel, 0)
    assert RP.SENTENCES_APART_KEY not in rel and RP.SENTENCE_INDEXES_KEY not in rel
    plain = {}
    RP.nearest(plain, 2, {"subject": 0, "object": 2, "anchor": 0})
    assert plain == {}                                            # an edge formed inside one sentence stays so


# -- the clause judgement over a covered stretch ---------------------------------------------------------------------

def _judge(text, subj, obj, cue):
    from kgspin_core.execution._licensing_clause_window import LicensingWindowPolicy, admit_relationship
    sents = _layout(text)
    window = sents
    s_at, o_at = text.index(subj), text.index(obj)
    far = SB._window_formation(window, sents[0], s_at, o_at)
    assert far is not None
    body, spans = SB._cross_sentence_judgement(text, window, far, {"subject": [s_at, s_at + len(subj)],
                                                                   "object": [o_at, o_at + len(obj)]})
    return admit_relationship(sentence=body, subject_text=subj, object_text=obj, cues=[cue],
                              policy=LicensingWindowPolicy(enabled=True), seat_spans=spans)


def test_a_sentence_end_inside_the_stretch_is_not_a_clause_cut():
    v = _judge("Brassvane Corporation countersigned the lease. Orvik Corporation held the copy.",
               "Brassvane Corporation", "Orvik Corporation", "countersigned")
    assert v.admitted, v


def test_the_lever_s_own_cut_applies_across_the_stretch():
    v = _judge("Brassvane Corporation countersigned the lease: the copy stayed. Orvik Corporation held the copy.",
               "Brassvane Corporation", "Orvik Corporation", "countersigned")
    assert not v.admitted and v.reason == "cross_clause"


def test_the_covered_stretch_runs_from_the_first_to_the_last_covered_sentence():
    text = "One a. Two b. Three c. Four d."
    sents = _layout(text)
    assert SB._covered_span(sents, {"subject": 1, "object": 3, "anchor": 1}) == (sents[1]["start"], sents[3]["end"])
    assert SB._covered_span(sents, {"subject": None, "object": None}) is None
    ev, span = SB._window_evidence(text, sents, {"subject": 2, "object": 1, "anchor": None})
    assert ev == "Two b. Three c." and span == [sents[1]["start"], sents[2]["end"]]


# -- the relation model: spans measured from the window text's first character --------------------------------------

def test_model_window_spans_are_relative_to_the_stretch_text():
    text = "Halcyon Corporation opened an office. Vantor Corporation reported results."
    sents = _layout(text)
    at = text.index("Vantor")
    obj = SimpleNamespace(attributes={"surface": "Vantor Corporation", "all_spans": [[at, at + 18]]})
    scope = {"start": sents[0]["start"], "end": sents[1]["end"]}
    window_text = text[scope["start"]:scope["end"]]
    [[a, b]] = SB._window_spans(obj, scope)
    assert window_text[a:b] == "Vantor Corporation"
    assert SB._window_spans(obj, sents[1]) == [[0, 18]]           # width 0: the sentence-relative span, as before


def test_a_model_proposal_needs_an_endpoint_in_the_centre_sentence():
    a, b, c = object(), object(), object()
    stretch = [{"index": 0}, {"index": 1}, {"index": 2}]
    in_sentence = {0: [a], 1: [b], 2: [c]}
    assert SB._model_window_formation(stretch, 1, a, c, in_sentence) is False
    assert SB._model_window_formation(stretch, 1, a, b, in_sentence) == (1, {"subject": 0, "object": 1,
                                                                            "anchor": None})
    in_sentence[1].append(a)
    assert SB._model_window_formation(stretch, 1, a, b, in_sentence) is None
