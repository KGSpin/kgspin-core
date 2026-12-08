"""in the discover step's list-unit formation (before the collapse), a row segment written as
an EXISTING candidate's surface binds to that candidate though no detector mention sits in the list sentence.

Blueprint E1107 (lorem_d): the detector records each name's first occurrence per chunk ("Chairman Orrin Velt signed
first."), so in the list sentence only "Idra Fenwick" carries a recorded span. The other three members' mentions there
are ADR-108 projections made by `identity_snap` AFTER the collapse; the discover step runs before it, so the unit never
formed. The binding reads the row's own segments against the candidates' surfaces (`register_doc_aliases`' key):
no mention object is created, and the votes land on the candidate.
"""
from __future__ import annotations

from kgspin_core.flow.list_fields import ListFieldsView
from kgspin_core.surface.legal_forms import LegalForms

from types import SimpleNamespace

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.flow import _schema_defaults as SD
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.spine_bindings import (
    LIST_SEGMENT_BOUND_TO_CANDIDATE, _index_list_units, _ListVote, _normalize,
)
from kgspin_core.flow.state import FlowState

CONNECTORS = ["and", "as well as", "or", "plus", "versus", "vs"]

#: Blueprint E1107, verbatim.
E1107 = ("Chairman Orrin Velt signed first. Chairman Jessa Marrow signed next. Chairman Tobin Calloway signed last. "
         "The officers named are Orrin Velt, Jessa Marrow, Tobin Calloway, and Idra Fenwick. "
         "No other party is named in the schedule.")


class _Ontology(dict):
    children_by_parent: dict = {}


def _bundle():
    return SimpleNamespace(
        # RE-PINNED (ADR-110): the pack view carries the parsed legal-form list
        # (none declared here)
        # FLEET-ADR-114: the readers read `bundle.lists`; the fields this test does not supply are declared empty
        lists=ListFieldsView.of({"list_delimiters": CONNECTORS, "corporate_legal_forms": LegalForms.none(),
                                 "abbreviations": [], "honorifics": [], "office_titles": []}),
        ontology=_Ontology(), list_vote_min_margin=(SD.LIST_VOTE_MIN_MARGIN, "schema bootstrap (test)"))


def _sentences(text):
    out, at = [], 0
    for i, part in enumerate(p for p in text.split(". ") if p):
        piece = part if part.endswith(".") else part + "."
        a = text.index(piece, at)
        out.append({"index": i, "text": piece, "start": a, "end": a + len(piece)})
        at = a + len(piece)
    return out


def _candidate(surface, first_at, type_name="CORPORATE_LEADER"):
    """A candidate whose only RECORDED span is its first occurrence (`first_per_chunk`), with own evidence."""
    obj = TypedObject(f"default:{_normalize(surface)}", MarkerArray(),
                      attributes={"surface": surface, "span": (first_at, first_at + len(surface)),
                                  "all_spans": [(first_at, first_at + len(surface))]})
    obj.markers.append(EvidenceMarker(source_id="spacy", family="spacy", type_name=type_name, raw_score=1.0,
                                      derivation=Derivation("model_ner")))
    return obj


def _run(text, objs, *, module="discover"):
    st = FlowState()
    sents = _sentences(text)
    st.put("layout_document", [{"text": text, "sentences": sents}])
    in_sentence = {}
    for o in objs:
        for a, _b in o.attributes["all_spans"]:
            s_ = next(s for s in sents if s["start"] <= a < s["end"])
            in_sentence.setdefault(s_["index"], []).append((a, o))
    canonical = {o.object_id: o for o in objs}
    cap = "discover_relationship_candidates" if module == "discover" else "extract_relationships_trigger"
    step = CompiledStep(0, CAPABILITIES[cap], (), {})
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
    lv = _ListVote(_bundle(), policy, Calibrator({"CORPORATE_LEADER": {"spacy": 0.7, "sibling": 0.5}}))
    votes = _index_list_units(st, step, _bundle(), sentences=sents, in_sentence=in_sentence, canonical=canonical,
                              layout={"text": text}, bound_units=[], module=module, list_vote=lv)
    return st, votes


def _e1107_candidates():
    return [_candidate("Orrin Velt", E1107.index("Orrin Velt")),
            _candidate("Jessa Marrow", E1107.index("Jessa Marrow")),
            _candidate("Tobin Calloway", E1107.index("Tobin Calloway")),
            _candidate("Idra Fenwick", E1107.index("Idra Fenwick"))]


def test_e1107_the_list_sentence_forms_its_four_member_unit_and_casts_its_votes():
    objs = _e1107_candidates()
    st, votes = _run(E1107, objs)
    units = [e for e in st.signals.events if e.mechanism == "list_unit" and e.inputs.get("members")]
    assert len(units) == 1 and units[0].inputs["members"] == [o.object_id for o in objs], "one 4-member unit"
    bound = [e for e in st.signals.events if e.inputs.get("reason_code") == LIST_SEGMENT_BOUND_TO_CANDIDATE]
    assert len(bound) == 1 and [b["object_id"] for b in bound[0].inputs["bound"]] == [o.object_id for o in objs[:3]]
    assert votes == 4, "the list votes on every member"
    assert all(any(m.family == "sibling" for m in o.markers.live()) for o in objs), "the votes land on the candidates"


def test_control_without_the_binding_the_trigger_module_forms_no_unit():
    """The binding is the discover step's; the recogniser over recorded spans alone finds no row here."""
    st, votes = _run(E1107, _e1107_candidates(), module="trigger")
    assert votes == 0
    assert not [e for e in st.signals.events if e.mechanism == "list_unit" and e.inputs.get("members")]


def test_a_segment_matching_no_candidate_binds_nothing():
    text = E1107.replace("Jessa Marrow, Tobin", "Hollis Brandt, Tobin", 1)
    objs = [_candidate("Orrin Velt", text.index("Orrin Velt")), _candidate("Jessa Marrow", text.index("Jessa Marrow")),
            _candidate("Tobin Calloway", text.index("Tobin Calloway")),
            _candidate("Idra Fenwick", text.index("Idra Fenwick"))]
    st, _votes = _run(text, objs)
    bound = [b for e in st.signals.events if e.inputs.get("reason_code") == LIST_SEGMENT_BOUND_TO_CANDIDATE
             for b in e.inputs["bound"]]
    assert "Hollis Brandt" not in [b["text"] for b in bound], "no candidate is written that way: nothing binds"
    assert "default:jessa marrow" not in [b["object_id"] for b in bound]


def test_a_partial_surface_match_binds_nothing():
    """'Velt' is part of the surface 'Orrin Velt', and 'Tobin Calloway Jr' holds more than it: neither binds."""
    text = E1107.replace("are Orrin Velt, Jessa Marrow, Tobin Calloway,", "are Velt, Jessa Marrow, Tobin Calloway Jr,", 1)
    objs = [_candidate("Orrin Velt", text.index("Orrin Velt")), _candidate("Jessa Marrow", text.index("Jessa Marrow")),
            _candidate("Tobin Calloway", text.index("Tobin Calloway")),
            _candidate("Idra Fenwick", text.index("Idra Fenwick"))]
    st, _votes = _run(text, objs)
    bound = [b for e in st.signals.events if e.inputs.get("reason_code") == LIST_SEGMENT_BOUND_TO_CANDIDATE
             for b in e.inputs["bound"]]
    assert "default:orrin velt" not in [b["object_id"] for b in bound]
    assert "default:tobin calloway" not in [b["object_id"] for b in bound]


# ──: the header-tail rule's two conditions ──────────────────────────────────────────────

def _bound_ids(st):
    return [b["object_id"] for e in st.signals.events if e.inputs.get("reason_code") == LIST_SEGMENT_BOUND_TO_CANDIDATE
            for b in e.inputs["bound"]]


def test_r32_the_header_tail_binds_the_longest_surface_never_a_shorter_one():
    """'Orrin Velt' and 'Velt' both exist: the header '…named are Orrin Velt' binds 'Orrin Velt'."""
    velt = _candidate("Velt", E1107.index("Velt"))
    velt.object_id = "default:velt"
    objs = _e1107_candidates() + [velt]
    st, _votes = _run(E1107, objs)
    assert "default:orrin velt" in _bound_ids(st) and "default:velt" not in _bound_ids(st)


def test_r32_a_tail_two_candidates_share_binds_nothing():
    """Two candidates written 'Orrin Velt' (and a 'Velt' beside them): the header tail binds neither, nor 'Velt'."""
    twin = _candidate("Orrin Velt", E1107.index("Orrin Velt"))
    twin.object_id = "default:orrin velt#2"
    velt = _candidate("Velt", E1107.index("Velt"))
    velt.object_id = "default:velt"
    objs = _e1107_candidates() + [twin, velt]
    st, _votes = _run(E1107, objs)
    bound = _bound_ids(st)
    assert not {"default:orrin velt", "default:orrin velt#2", "default:velt"} & set(bound), bound


# ──: a member the row walk BORN joins the list unit of its row ──────────────────────────

from kgspin_core.execution._list_member_birth import LIST_MEMBER_BIRTH  # noqa: E402

#: Blueprint re-arm shape R31_cls_led, verbatim (lorem_d).
CL_LIST = ("Brassvane Corporation is led by Chairman Orrin Velt, Chairman Jessa Marrow, Chairman Tobin Calloway and "
           "Quellmont.")


def _born(surface, at):
    """A member list-member birth synthesised in phase 1 (`_birth_list_members`' attributes): in `canonical`, absent
    from `in_sentence` (built before phase 1), with no evidence of its own (spaCy tags Quellmont GPE, which lorem
    v29 does not declare)."""
    span = (at, at + len(surface))
    return TypedObject(f"default:{_normalize(surface)}", MarkerArray(),
                       attributes={"surface": surface, "span": span, "all_spans": [span], "mentions": 1,
                                   "birth": LIST_MEMBER_BIRTH, "endpoint_only": True,
                                   "birth_row": {"sentence_index": 0, "span": list(span), "separator": "and"}})


def _run_born(text, objs, born, monkeypatch, titles=frozenset()):
    import kgspin_core.flow.spine_bindings as SB
    monkeypatch.setattr(SB, "_list_lead_titles", lambda _b: frozenset(titles))
    st = FlowState()
    sents = _sentences(text)
    st.put("layout_document", [{"text": text, "sentences": sents}])
    in_sentence = {0: sorted((o.attributes["span"][0], o) for o in objs)}   # the detectors' spans only
    canonical = {o.object_id: o for o in objs + born}
    step = CompiledStep(0, CAPABILITIES["discover_relationship_candidates"], (), {})
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
    lv = _ListVote(_bundle(), policy, Calibrator({"CORPORATE_LEADER": {"spacy": 0.7, "sibling": 0.5}}))
    votes = _index_list_units(st, step, _bundle(), sentences=sents, in_sentence=in_sentence, canonical=canonical,
                              layout={"text": text}, bound_units=[], module="discover", list_vote=lv)
    units = [e.inputs["members"] for e in st.signals.events if e.mechanism == "list_unit" and e.inputs.get("members")]
    return st, votes, units


def _officers(text):
    return [_candidate(s, text.index(s)) for s in ("Orrin Velt", "Jessa Marrow", "Tobin Calloway")]


def test_r33_a_row_walk_born_member_joins_its_list_unit_and_takes_the_sibling_vote(monkeypatch):
    objs = _officers(CL_LIST)
    quellmont = _born("Quellmont", CL_LIST.index("Quellmont"))
    st, votes, units = _run_born(CL_LIST, objs, [quellmont], monkeypatch, titles={"chairman"})
    assert units == [[o.object_id for o in objs] + [quellmont.object_id]], units
    assert votes == 4
    assert [m.type_name for m in quellmont.markers.live() if m.family == "sibling"] == ["CORPORATE_LEADER"]
    assert _bound_ids(st) == [], "it joins at its birth span, not by a surface binding"


def test_r33_a_born_member_behind_a_title_joins_too(monkeypatch):
    """Birth cuts the declared title off ("Chairman Quellmont" -> "Quellmont"), so the segment is not the surface and
    r31's surface binding cannot reach it; the birth's recorded span does."""
    text = CL_LIST.replace("and Quellmont", "and Chairman Quellmont")
    objs = _officers(text)
    quellmont = _born("Quellmont", text.index("Quellmont"))
    _st, votes, units = _run_born(text, objs, [quellmont], monkeypatch, titles={"chairman"})
    assert units == [[o.object_id for o in objs] + [quellmont.object_id]], units
    assert votes == 4


def test_r33_control_a_member_not_born_this_way_is_not_added(monkeypatch):
    """A candidate with no `birth_row` (a detector's) adds no span: the unit is the three recorded officers."""
    text = CL_LIST.replace("and Quellmont", "and Chairman Quellmont")
    objs = _officers(text)
    other = _born("Quellmont", text.index("Quellmont"))
    del other.attributes["birth_row"]
    _st, votes, units = _run_born(text, objs, [other], monkeypatch, titles={"chairman"})
    assert units == [[o.object_id for o in objs]] and votes == 3
