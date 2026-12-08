"""the licensing window judges from the edge's own positions, never from spelling.

Before: an endpoint not found AS WRITTEN made the lever pass the edge ("Arrow Electronics Inc." recorded, "Arrow
Electronics" written), so on AVNET sentence 417 Arrow's list pairs passed and Future-WPG, Future-WT, WPG-WT and
Mouser-Digi-Key were refused because ":" and ";" closed the cue's clause. Now:

* an edge formed from a cue's LIST (``list_cue_at``) is judged in the clause holding the governing cue;
* recorded seat spans place the endpoints; an UNWRITTEN seat (None) stands in the other endpoint's clause;
* with neither placed, both stand at the edge's evidence span; with nothing at all, the edge is refused
  ``licensing_endpoint_unlocated`` — never passed by default.
"""
from kgspin_core.execution._licensing_clause_window import (
    ENDPOINT_UNLOCATED_REASON, NO_LICENSING_CUE_REASON, LicensingWindowPolicy, admit_relationship,
)

POLICY = LicensingWindowPolicy(enabled=True)
S = ("The Company's major competitors include: Arrow Electronics, Future Electronics, World Peace Group for EC; "
     "Mouser Electronics, Digi-Key Electronics for Farnell.")
CUE = S.index("competitors")


def _judge(subj, obj, **kw):
    return admit_relationship(sentence=S, subject_text=subj, object_text=obj, cues=("competitors",),
                              policy=POLICY, predicate="competes_with", **kw)


def test_a_list_pair_after_the_colon_is_refused_without_its_cue_and_admitted_with_it():
    assert _judge("Future Electronics", "World Peace Group").reason == NO_LICENSING_CUE_REASON
    assert _judge("Future Electronics", "World Peace Group", list_cue_at=CUE).admitted


def test_a_list_pair_after_the_semicolon_belongs_to_the_cues_clause():
    assert _judge("Mouser Electronics", "Digi-Key Electronics").reason == NO_LICENSING_CUE_REASON
    assert _judge("Mouser Electronics", "Digi-Key Electronics", list_cue_at=CUE).admitted


def test_an_unlocated_endpoint_no_longer_passes_by_default():
    # "Arrow Electronics Inc." is not written; it stands in the other endpoint's clause, which has no cue
    assert _judge("Arrow Electronics Inc.", "Future Electronics").reason == NO_LICENSING_CUE_REASON


def test_recorded_seat_spans_place_the_endpoints_and_an_unwritten_seat_joins_the_other():
    fut = S.index("Future Electronics")
    spans = {"subject": None, "object": (fut, fut + len("Future Electronics"))}
    assert _judge("Halvorsen Industries, Inc.", "Future Electronics", seat_spans=spans).reason \
        == NO_LICENSING_CUE_REASON
    co = S.index("The Company")
    spans = {"subject": (co, co + 11), "object": (CUE, CUE + 5)}
    assert _judge("Halvorsen Industries, Inc.", "x", seat_spans=spans).admitted


def test_nothing_placed_falls_to_the_evidence_span_then_refuses():
    assert _judge("Nowhere Inc.", "Elsewhere LLC", evidence_at=CUE).admitted
    assert _judge("Nowhere Inc.", "Elsewhere LLC").reason == ENDPOINT_UNLOCATED_REASON


def test_an_undirected_predicates_two_seats_read_each_others_seat_cast_votes():
    """r59: a list pair's member sorted first stands in the SUBJECT seat of an undirected edge; the votes the
    list cast for the object seat are its votes there too (FLEET-ADR-099: one role). Directed: unchanged."""
    from types import SimpleNamespace as NS

    from kgspin_core.flow._seat_verdict import reads_seat

    prior = NS(family="seat_prior", derivation=NS(detail={"predicate": "competes_with", "seat": "object"}))
    sibling = NS(family="sibling", derivation=NS(detail={"predicate": "competes_with"}))
    other = NS(family="seat_prior", derivation=NS(detail={"predicate": "acquired", "seat": "object"}))
    assert not reads_seat(prior, "competes_with", "subject") and not reads_seat(sibling, "competes_with", "subject")
    assert reads_seat(prior, "competes_with", "subject", True) and reads_seat(sibling, "competes_with", "subject", True)
    assert not reads_seat(other, "competes_with", "subject", True)
