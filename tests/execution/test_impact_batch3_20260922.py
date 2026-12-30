"""

  item 1  the instance-shape test gates EVERY detector birth (`birth_refused`);
  item 2  the unbound unit's quorum floor — `minimum_settled_siblings` until schema 6.3.42,
          RETIRED there for `minimum_members`: a unit with fewer
          evidence-carrying members than the schema's minimum casts nothing
          (`sibling_vote/below_minimum_members`), counted over the whole unit;
  item 3  RR-2 — a model proposal's prior on its own endpoints is mass only
          (`seat_prior/excluded_self_cycle`);
  item 5  a list member's maker is the name inside its own span (`list_maker`);
  item 6  a genre heading line is consumed from detector input, kept for sectioning
          (`section_scoping/heading_line_skipped`);
  item 7  `adjacency_requires: name_evidence`, read from the compiled artifact
          (`anchor_assert/adjacency_requires`).

MODEL-FREE: detectors are recorders; made-up names only; the schema's rules are read from
`_schema_defaults.py` and a setting's starting value from `_starting_values.py`.
"""

from __future__ import annotations
from kgspin_core.flow.list_fields import ListFieldsView

from kgspin_core.surface.legal_forms import LegalForms

import re
from types import SimpleNamespace

import pytest

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.capabilities.mechanisms import MECHANISMS
from kgspin_core.execution._list_maker import (
    ANOTHER_MEMBERS_MAKER, MAKER_OUTSIDE_MEMBER, maker_refusal, makers_in_span, same_maker,
)
from kgspin_core.execution._list_unit import SIBLING_BELOW_MINIMUM_MEMBERS, SIBLING_COLLAPSED
from kgspin_core.capabilities import _schema_defaults as SD
from tests._starting_values import value
from tests._ner_models_double import models
from tests._native_bundle_double import native_bundle
from tests._step import compiled_step
from kgspin_core.flow.spine_bindings import (
    ADJACENCY_REQUIRES, BIRTH_REFUSED, HEADING_LINE_SKIPPED, SEAT_PRIOR_SELF_CYCLE_EXCLUDED,
    _ListVote, _detector_birth_refusal, _index_list_units, _name_evidence_test, _normalize,
    _pack_block_of, _positional_capital_only, _self_cycle_detail, _stamp_sections,
    _written_lower, _defined_common_noun_terms, DEFINED_COMMON_NOUN,
)
from kgspin_core.flow.state import FlowState

CONNECTORS = ["and", "or", "as well as"]
WORDS = frozenset(_normalize(w) for w in ("the", "a", "an", "of", "our", "its"))


# ── registry: every new mechanism is declared where it is emitted ───────────

def test_the_new_mechanisms_are_declared_on_the_capabilities_that_emit_them():
    assert BIRTH_REFUSED in MECHANISMS and "list_maker" in MECHANISMS
    assert BIRTH_REFUSED in CAPABILITIES["detect_entities"].mechanisms
    assert "list_maker" in CAPABILITIES["admit"].mechanisms


def test_the_schema_values_are_the_generated_ones():
    # read from the schema by the generator; the tests hold no number of their own
    assert isinstance(SD.SIBLING_MINIMUM_MEMBERS, int)
    assert SD.SIBLING_MINIMUM_MEMBERS >= 2
    assert SD.SEAT_PRIOR_SELF_CYCLE == "excluded_from_own_endpoints"


# ── item 1 · the birth gate ─────────────────────────────────────────────────

@pytest.mark.parametrize("surface, why", [
    ("products", "common_noun"),
    ("cost of sales", "common_noun"),
    ("revolving credit agreement", "common_noun"),
    ("the company", "common_noun"),
    ("2024", "number"),
    ("the", "function_word"),
    # name-shaped: born
    ("Vortanix", None),
    ("the Brassvane Steam Deck", None),     # a leading function word is set aside
    ("iLumen", None),                        # an internal capital is a name
    ("QRX", None),                           # an all-caps run is a name
    ("Kestrel Pharma", None),
    # model / part codes are names (out-of-sample: NVDA H100 / GB200, AAL A320)
    ("QX200", None), ("V4", None), ("F-16", None), ("L40S", None),
])
def test_detector_birth_refusal_classes(surface, why):
    assert _detector_birth_refusal(surface, WORDS) == why


PASSAGE = ("Kestrel Pharma sells products to lorem clinics.\n"
           "Its cost of sales rose while Kestrel Pharma grew.\n")


def _detect(monkeypatch, spacy_hits=(), doc=PASSAGE):
    from tests.flow.test_phaseb_discovery_wiring import _Ctx  # type: ignore
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS

    def fake_spacy(text, label_map):  # noqa: ARG001
        out = []
        for surface in spacy_hits:
            for m in re.finditer(re.escape(surface), text):
                out.append({"text": surface, "spacy_type": "ORG",
                            "start": m.start(), "end": m.end()})
        return out

    monkeypatch.setattr("kgspin_core.execution.ner.spacy._spacy_extract_entities", fake_spacy)
    ctx = _Ctx()
    st = FlowState(); st.put("document", [doc])
    SPINE_BINDINGS.handler("preprocess_layout")(st, compiled_step(0, CAPABILITIES["preprocess_layout"], (), {}), ctx)
    SPINE_BINDINGS.handler("chunk_text")(st, compiled_step(1, CAPABILITIES["chunk_text"], (), {"max_chars": 4000, "overlap": 0}), ctx)
    SPINE_BINDINGS.handler("detect_entities")(st, compiled_step(2, CAPABILITIES["detect_entities"], (), {"models": models("spacy")}), ctx)
    by = {_normalize(o.attributes["surface"]): o for o in st.objects.values()}
    return st, by


def test_a_common_noun_detection_is_not_born_and_the_refusal_is_ledgered(monkeypatch):
    st, by = _detect(monkeypatch, spacy_hits=["Kestrel Pharma", "products", "cost of sales"])
    assert "kestrel pharma" in by
    assert "products" not in by and "cost of sales" not in by, sorted(by)
    ev = [e for e in st.signals.events if e.mechanism == BIRTH_REFUSED]
    assert len(ev) == 1 and ev[0].outcome == "refused"
    assert ev[0].inputs["reason_code"] == "common_noun"
    assert ev[0].inputs["refused"] == 2
    assert set(ev[0].inputs["surfaces"]) == {"products", "cost of sales"}


def test_without_a_refusable_detection_there_is_no_birth_refused_event(monkeypatch):
    st, by = _detect(monkeypatch, spacy_hits=["Kestrel Pharma"])
    assert "kestrel pharma" in by
    assert not [e for e in st.signals.events if e.mechanism == BIRTH_REFUSED]


TABLE = ("Cost of sales rose. Revenue was flat.\nSelling expenses\n\u2022 Vortanix\n"
         "Our Tessarin line grew. Quenbra and Lumivex ship. The cost of sales of vortanix-free "
         "lines and selling fell.")
#: the chunk's sentence map: every sentence start (rel, doc, length), as `_close_chunk` writes it
CHUNK = {"text": TABLE, "offsets": [(a, a, 1) for a in
                                    [0] + [m.end() for m in re.finditer(r"\.\s+", TABLE)]]}


@pytest.mark.parametrize("surface, positional, lower", [
    ("Cost of sales", True, True),      # a table-row label: capital by position, written lower
    ("Selling", True, True),
    ("Vortanix", True, True),           # position-capitalised AND written lower -> refused
    ("Tessarin", False, False),         # mid-sentence: the capital is the name's
    ("Quenbra", True, False),           # sentence-initial, never written lower -> born
    ("Lumivex", False, False),
])
def test_a_positional_capital_is_not_name_evidence_when_the_document_writes_it_lower(
        surface, positional, lower):
    assert _positional_capital_only(CHUNK, surface, WORDS) is positional
    assert _written_lower(TABLE, surface, {}) is lower


def test_the_positional_rule_needs_a_single_titlecase_head():
    ch = {"text": "Brassvane Steam Deck ships. QRX ships.", "offsets": [(0, 0, 27), (28, 28, 10)]}
    assert not _positional_capital_only(ch, "Brassvane Steam Deck", WORDS)   # more name tokens
    assert not _positional_capital_only(ch, "QRX", WORDS)                    # all-caps is a name


# ── item 4 · a defined common-noun phrase is not an instance ───────────────

def test_a_quoted_defined_term_with_a_common_head_is_collected():
    text = ('Brassvane bought Orvik Bank (the \u201cOrvik acquisition\u201d). Its shares '
            '(the "Lumen C shares") and Tessaly Corp (the "Company") and ("Quintar") '
            'and (the "Proxy") remain.')
    got = _defined_common_noun_terms(text, ("the", "its"))
    assert got == {"orvik acquisition", "lumen c shares"}
    assert DEFINED_COMMON_NOUN == "defined_common_noun"


def test_a_defined_common_noun_phrase_is_not_born(monkeypatch):
    doc = ('Kestrel Pharma acquired Orvik Bank (the "Orvik acquisition").\n'
           'The Orvik acquisition closed while Kestrel Pharma grew.\n')
    st, by = _detect(monkeypatch, spacy_hits=["Kestrel Pharma", "Orvik acquisition", "Orvik Bank"],
                     doc=doc)
    assert "kestrel pharma" in by and "orvik bank" in by
    assert "orvik acquisition" not in by, sorted(by)
    ev = [e for e in st.signals.events if e.mechanism == BIRTH_REFUSED
          and e.inputs["reason_code"] == DEFINED_COMMON_NOUN]
    assert len(ev) == 1 and ev[0].inputs["surfaces"] == ["Orvik acquisition"]


# ── item 2 · the quorum floor (schema 6.3.42 `minimum_members`) ─────────

def _typed(surface, type_name):
    """A member whose OWN evidence is one spaCy vote for ``type_name`` (none: no own evidence)."""
    obj = TypedObject(f"default:{_normalize(surface)}", MarkerArray(),
                      attributes={"surface": surface})
    if type_name:
        obj.markers.append(EvidenceMarker(source_id="spacy", family="spacy", type_name=type_name,
                                          raw_score=1.0, derivation=Derivation("model_ner")))
    return obj


class _Ontology(dict):
    children_by_parent: dict = {}


def _bundle(attributes=None):
    return SimpleNamespace(
        # RE-PINNED: the pack view carries the parsed legal-form list
        lists=ListFieldsView.of({"list_delimiters": CONNECTORS, "corporate_legal_forms": LegalForms.none(),
                                 "abbreviations": [], "honorifics": [], "office_titles": []},   # declared empty (P3)
                                settings=attributes or {}),
        ontology=_Ontology(), list_vote_min_margin=(value("list_vote/min_margin")["value"], "bootstrap"))


def _index(sentence, members):
    """`_index_list_units` over ONE sentence whose members are (surface, own-evidence type)."""
    st = FlowState()
    objs = [_typed(s, t) for s, t in members]
    sent = {"index": 0, "text": sentence, "start": 0, "end": len(sentence)}
    st.put("layout_document", [{"text": sentence, "sentences": [sent]}])
    in_sentence = {0: [(sentence.index(o.attributes["surface"]), o) for o in objs]}
    canonical = {o.object_id: o for o in objs}
    step = compiled_step(0, CAPABILITIES["extract_relationships_trigger"], (), {})
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
    lv = _ListVote(_bundle(), policy, Calibrator({"PERSON": {"spacy": 0.7, "sibling": 0.5}}))
    votes = _index_list_units(st, step, _bundle(), sentences=[sent], in_sentence=in_sentence,
                              canonical=canonical, layout={"text": sentence},
                              bound_units=[], module="trigger", list_vote=lv)
    events = [e for e in st.signals.events if e.mechanism == "sibling_vote"]
    return votes, events, objs


def test_a_unit_below_the_floor_casts_nothing_and_says_so_once():
    floor = SD.SIBLING_MINIMUM_MEMBERS
    names = ["Ilsa Varenne", "Tomas Ekdahl", "Rhea Solberg", "Oren Maddox", "Pell Quarry"]
    members = [(n, "PERSON") for n in names[:floor - 1]] + [(names[floor - 1], None)]
    sentence = ", ".join(n for n, _t in members[:-1]) + " and " + members[-1][0] + " attended."
    votes, events, _objs = _index(sentence, members)
    assert votes == 0
    below = [e for e in events if e.inputs.get("reason_code") == SIBLING_BELOW_MINIMUM_MEMBERS]
    assert len(below) == 1 and below[0].inputs["evidence_members"] == floor - 1
    assert below[0].inputs["minimum"] == floor
    assert not [e for e in events if e.inputs.get("reason_code") == SIBLING_COLLAPSED]


def test_a_unit_at_the_floor_votes_on_every_member():
    """A unit with `minimum_members` evidence-carrying members qualifies; the member with no own
    evidence enters no denominator and still receives the vote."""
    floor = SD.SIBLING_MINIMUM_MEMBERS
    names = ["Ilsa Varenne", "Tomas Ekdahl", "Rhea Solberg", "Oren Maddox", "Pell Quarry"]
    members = [(n, "PERSON") for n in names[:floor]] + [(names[floor], None)]
    sentence = ", ".join(n for n, _t in members[:-1]) + " and " + members[-1][0] + " attended."
    votes, events, objs = _index(sentence, members)
    assert votes == len(members)
    assert not [e for e in events if e.inputs.get("reason_code") == SIBLING_BELOW_MINIMUM_MEMBERS]
    assert [e for e in events if e.inputs.get("reason_code") == SIBLING_COLLAPSED]
    last = objs[-1]
    assert any(m.family == "sibling" and m.type_name == "PERSON" for m in last.markers.live())


# ── item 3 · RR-2, the self-cycle ───────────────────────────────────────────

def test_the_self_cycle_detail_marks_the_prior_mass_only():
    d = _self_cycle_detail()
    assert d["counts_toward_quorum"] is False and d["self_cycle"] == SD.SEAT_PRIOR_SELF_CYCLE


def test_a_proposals_own_prior_adds_mass_but_never_admits_its_endpoint():
    """The heading-junk shape: spaCy's lone vote + the proposal's own seat prior.
    Counted, the two families meet the quorum; as the proposal's own vote (mass
    only), they do not — and the pooled mass is unchanged."""
    weights = {"COMPANY": {"spacy": 0.35, "seat_prior": 0.5}}
    policy = ObservationPolicy(2, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)

    def run(detail):
        arr = MarkerArray()
        arr.append(EvidenceMarker(source_id="spacy", family="spacy", type_name="COMPANY",
                                  raw_score=1.0, derivation=Derivation("model_ner", detail={})))
        arr.append(EvidenceMarker(source_id="seat_prior:acquired:subject", family="seat_prior",
                                  type_name="COMPANY", raw_score=1.0,
                                  derivation=Derivation("seat_prior", detail={
                                      "basis": "model_proposal", **detail})))
        return observe(arr, policy, Calibrator(weights), object_id="default:x",
                       type_confidence_floor={"COMPANY": 0.5})

    before, after = run({}), run(_self_cycle_detail())
    q = lambda v: next(e for e in v.events if e.mechanism == "quorum_gate")
    assert q(before).outcome == "applied"
    assert q(after).outcome == "refused"
    assert dict(after.distribution)["COMPANY"] == dict(before.distribution)["COMPANY"]
    assert SEAT_PRIOR_SELF_CYCLE_EXCLUDED == "excluded_self_cycle"


# ── item 5 · a list member's maker ──────────────────────────────────────────

CONSOLES = ("Brassvane chips power the Quintar Lumen® 5, the Orvik ® Halo Series S™ "
            "and X™ consoles, as well as the Vell Drift Deck PC.")


def _mentions(text, pairs):
    out = []
    for surface, ident in pairs:
        for m in re.finditer(re.escape(surface), text):
            out.append((m.start(), m.end(), ident))
    return out


MAKERS = [("Brassvane", "brassvane"), ("Quintar", "quintar"), ("Orvik", "orvik"),
          ("Vell", "vell")]
MEMBERS = [("Quintar Lumen® 5", "quintar lumen 5"), ("Lumen® 5", "lumen 5"),
           ("Halo Series S", "halo series s"), ("the Vell Drift Deck", "the vell drift deck")]


def _refusal(subject, obj):
    return maker_refusal(CONSOLES, subject=subject, obj=obj,
                         object_mentions=_mentions(CONSOLES, MEMBERS),
                         maker_mentions=_mentions(CONSOLES, MAKERS), connectors=CONNECTORS)


@pytest.mark.parametrize("subject, obj, code", [
    ("quintar", "lumen 5", None),                     # the maker its own span names
    ("quintar", "quintar lumen 5", None),
    ("orvik", "halo series s", None),
    ("quintar", "halo series s", MAKER_OUTSIDE_MEMBER),   # another member's maker
    ("vell", "lumen 5", MAKER_OUTSIDE_MEMBER),
    ("vell", "quintar lumen 5", MAKER_OUTSIDE_MEMBER),
    ("brassvane", "halo series s", MAKER_OUTSIDE_MEMBER),  # the clause subject, not the maker
    ("brassvane", "the vell drift deck", MAKER_OUTSIDE_MEMBER),
])
def test_a_list_members_maker_is_the_name_inside_its_own_span(subject, obj, code):
    got = _refusal(subject, obj)
    assert (got[0] if got else None) == code


def test_a_member_naming_no_maker_takes_the_nearest_maker_before_it():
    # part 1A: a member that names no maker takes the maker of the nearest member before
    # it that names one - "Drift" and "Halo" follow "Quintar Lumen", so they are Quintar's. Was (impact batch 3):
    # Drift is Brassvane's and Quintar -> Drift refused another_members_maker; the decision reverses that reading.
    text = "Brassvane ships the Quintar Lumen, Drift and Halo lines."
    members = [("Quintar Lumen", "quintar lumen"), ("Drift", "drift"), ("Halo", "halo")]
    makers = [("Brassvane", "brassvane"), ("Quintar", "quintar")]
    kw = dict(object_mentions=_mentions(text, members), maker_mentions=_mentions(text, makers),
              connectors=CONNECTORS)
    assert maker_refusal(text, subject="quintar", obj="drift", **kw) is None
    assert maker_refusal(text, subject="brassvane", obj="drift", **kw)[0] == MAKER_OUTSIDE_MEMBER
    assert maker_refusal(text, subject="quintar", obj="quintar lumen", **kw) is None
    # a member before which NO member names a maker keeps the earlier rule
    text2 = "Brassvane ships the Drift, Halo and Quintar Lumen lines."
    kw2 = dict(object_mentions=_mentions(text2, members), maker_mentions=_mentions(text2, makers),
               connectors=CONNECTORS)
    assert maker_refusal(text2, subject="quintar", obj="drift", **kw2)[0] == ANOTHER_MEMBERS_MAKER
    assert maker_refusal(text2, subject="brassvane", obj="drift", **kw2) is None


def test_outside_a_list_the_rule_does_not_apply():
    text = "Brassvane sells the Quintar Lumen console."
    assert maker_refusal(text, subject="brassvane", obj="quintar lumen",
                         object_mentions=_mentions(text, [("Quintar Lumen", "quintar lumen")]),
                         maker_mentions=_mentions(text, MAKERS), connectors=CONNECTORS) is None


def test_a_possessive_is_not_inside_the_span():
    text = "the Quintar's Lumen"
    assert makers_in_span(text, (text.index("Lumen"), len(text)),
                          _mentions(text, [("Quintar", "quintar")]), "lumen") == set()


def test_the_subject_written_another_way_is_the_same_maker():
    drop = {"inc", "co", "the", "of"}
    assert same_maker("default:brassvane", "default:brassvane", drop)
    assert same_maker("default:orvik", "default:orvik lumen co", drop)          # a name token subset
    assert same_maker("default:qlt", "default:quintar lumen tessaly inc", drop)  # the initialism
    assert not same_maker("default:vell", "default:quintar lumen tessaly inc", drop)
    assert not same_maker("default:ql", "default:quintar inc", drop)             # one core token


def test_the_registrants_own_initialism_inside_a_member_is_not_another_maker():
    text = "Quintar Lumen Tessaly sells the QLT Halo, QLT Drift and QLT Vane lines."
    members = [("QLT Halo", "qlt halo"), ("QLT Drift", "qlt drift"), ("QLT Vane", "qlt vane")]
    makers = [("Quintar Lumen Tessaly", "quintar lumen tessaly inc"), ("QLT", "qlt")]
    assert maker_refusal(text, subject="quintar lumen tessaly inc", obj="qlt drift",
                         object_mentions=_mentions(text, members),
                         maker_mentions=_mentions(text, makers), connectors=CONNECTORS,
                         drop={"inc"}) is None


def test_the_registrant_makes_the_members_that_name_no_maker():
    text = "Brassvane sells the Brassvane Halo, Drift and Vane lines."
    members = [("Brassvane Halo", "brassvane halo"), ("Drift", "drift"), ("Vane", "vane")]
    makers = [("Brassvane", "brassvane")]
    kw = dict(object_mentions=_mentions(text, members), maker_mentions=_mentions(text, makers),
              connectors=CONNECTORS)
    assert maker_refusal(text, subject="brassvane", obj="drift", registrant="brassvane", **kw) is None
    # part 1A: with no registrant, Drift takes the maker of the nearest member before it
    # ("Brassvane Halo") - Brassvane - so the edge is kept. Was: refused another_members_maker (the shape-B miss)
    assert maker_refusal(text, subject="brassvane", obj="drift", **kw) is None


# ── item 6 · heading consumption ────────────────────────────────────────────

DOC = ("Item 7. Orvik Meridian Strategy\n"
       "Brassvane expanded its Halo line. Item 7A is referenced in prose.\n"
       "Item 8. Financial Statements\n"
       "Revenue rose.\n")


def _stamp(genre):
    st = FlowState()
    sentences = []
    for m in re.finditer(r"[^\n]+", DOC):
        for part in re.finditer(r"[^.]+\.?", m.group(0)):
            if part.group(0).strip():
                a = m.start() + part.start() + (len(part.group(0)) - len(part.group(0).lstrip()))
                t = part.group(0).strip()
                sentences.append({"text": t, "start": a, "end": a + len(t),
                                  "index": len(sentences), "section_id": "default"})
    ctx = SimpleNamespace(services={"genre": genre,
                                    "bundle": SimpleNamespace(sections={}, lists=ListFieldsView.of({}))})
    step = compiled_step(0, CAPABILITIES["preprocess_layout"], (), {})
    import kgspin_core.flow.spine_bindings as sb
    sb_bundle = sb._bundle
    sb._bundle = lambda c: c.services["bundle"]
    try:
        _stamp_sections(st, step, ctx, DOC, sentences)
    finally:
        sb._bundle = sb_bundle
    return st, sentences


GENRE = {"layout_signals": {
    "form_items": {"shape": "prose", "heading_patterns": [r"(?i)^item\s+(?!8\.)\d{1,2}[a-c]?\."],
                   "heading_consumes_tokens": True},
    "financial_statements": {"shape": "table", "heading_patterns": [r"(?i)^item\s+8\."]},
}}


def test_a_consumed_heading_line_is_blanked_same_length_and_kept_for_sectioning():
    st, sents = _stamp(GENRE)
    first = [s for s in sents if s["start"] < DOC.index("\n")]
    assert first and all(not s["text"].strip() for s in first)
    assert all(len(s["text"]) == s["end"] - s["start"] for s in sents)   # offsets intact
    assert all(s["section_name"] == "form_items" for s in first)
    assert first[0]["section_title"] == "Item 7. Orvik Meridian Strategy"
    skipped = [e for e in st.signals.events if e.inputs.get("reason_code") == HEADING_LINE_SKIPPED]
    assert len(skipped) == 1 and skipped[0].inputs["section"] == "form_items"
    # a prose mention of an item is not a heading line, and the prose after is kept
    assert any("Item 7A is referenced in prose" in s["text"] for s in sents)
    # a section that does not declare consumption keeps its heading as input
    assert any(s["text"].startswith("Item 8") for s in sents)


def test_no_consumption_declared_is_byte_identical():
    genre = {"layout_signals": {k: {kk: vv for kk, vv in v.items() if kk != "heading_consumes_tokens"}
                                for k, v in GENRE["layout_signals"].items()}}
    st, sents = _stamp(genre)
    assert [s["text"] for s in sents] == [DOC[s["start"]:s["end"]] for s in sents]
    assert not [e for e in st.signals.events if e.inputs.get("reason_code") == HEADING_LINE_SKIPPED]


# ── item 7 · adjacency_requires: name_evidence ──────────────────────────────

def _cand(surface, families):
    obj = TypedObject(f"default:{_normalize(surface)}", MarkerArray(), attributes={"surface": surface})
    for family, type_name in families:
        obj.markers.append(EvidenceMarker(source_id=family, family=family, type_name=type_name,
                                          raw_score=1.0, derivation=Derivation("model_ner", detail={})))
    return obj


def test_name_evidence_is_a_name_detector_person_vote_or_a_surname_mention(monkeypatch):
    import kgspin_core.flow.spine_bindings as sb
    monkeypatch.setattr(sb, "_person_seat_vocabulary",
                        lambda _bundle: ({"PERSON": {"PERSON"}, "CORPORATE_LEADER": {"PERSON"}},
                                        frozenset(), frozenset(), frozenset()))
    full = _cand("Ilsa Varenne", [("gliner", "PERSON")])
    surname = _cand("Varenne", [("spacy", "PERSON")])
    spacy_only = _cand("Worldwide", [("spacy", "PERSON")])
    other = _cand("Kestrel Group", [("gliner", "COMPANY")])
    test = _name_evidence_test(native_bundle(), [full, surname, spacy_only, other], name_family="gliner")
    assert test(full) and test(surname)
    assert not test(spacy_only), "spaCy's PERSON vote is not name evidence where the name detector runs"
    assert not test(other), "a GLiNER vote on a non-person type is not name evidence"


def test_name_evidence_is_spacys_person_vote_where_no_name_detector_runs(monkeypatch):
    import kgspin_core.flow.spine_bindings as sb
    monkeypatch.setattr(sb, "_person_seat_vocabulary",
                        lambda _bundle: ({"PERSON": {"PERSON"}, "CORPORATE_LEADER": {"PERSON"}},
                                        frozenset(), frozenset(), frozenset()))
    full = _cand("Ilsa Varenne", [("spacy", "PERSON")])
    surname = _cand("Varenne", [])
    company = _cand("Kestrel Group", [("spacy", "COMPANY")])
    keyword = _cand("Tarn Hollow", [("keyword", "CORPORATE_LEADER")])
    test = _name_evidence_test(native_bundle(), [full, surname, company, keyword], name_family="spacy")
    assert (test(full), test(surname)) == ("model", "surname")
    assert not test(company), "a spaCy vote on a non-person type is not name evidence"
    assert not test(keyword), "only a model's reading of the name is name evidence"


def test_the_block_is_read_from_the_compiled_provenance():
    assert _pack_block_of("linguistic/vocabulary/office_titles") == "office_titles"
    assert _pack_block_of("bundle") == "" and _pack_block_of(None) == ""
    assert ADJACENCY_REQUIRES == "adjacency_requires"


def test_the_compiled_shape_carries_the_attributes_row():
    from kgspin_core.flow._compiled_shape import COMPILED_TO_YAML
    # re-asserted (F7a.5): was a row of its own,
    # `linguistic_pack.attributes` -> `identity.linguistic_pack.attributes`; a format-4 artifact carries the pack
    # attributes inside the one `linguistic_packs` block, whose row names them among its served fields
    # P3: the pack-list rows went with the pack shape; the list settings are single list fields
    # (`list_fields`, read by flow/list_fields, not restructured by this table)
    rows = {r[0]: r for r in COMPILED_TO_YAML}
    assert "linguistic_pack.attributes" not in rows
    assert "linguistic_packs" not in rows and "identity.linguistic_packs" not in rows
