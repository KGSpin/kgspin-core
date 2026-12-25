"""The licence of a trigger's reading is judged from the positions the reading recorded, never from spelling.

* a member of a LIST (``list_cue_at``) stands in the clause of its list's header;
* recorded seat spans place the endpoints; an UNWRITTEN seat stands in the other endpoint's clause.
"""
import pytest

from kgspin_core.execution._licensing_clause_window import CROSS_CLAUSE_REASON, LicensingWindowPolicy
from kgspin_core.flow import _formations as FM
from kgspin_core.flow._reading_worth import licence

POLICY = LicensingWindowPolicy(enabled=True)
S = ("The Company's major competitors include: Arrow Electronics, Future Electronics, World Peace Group for EC; "
     "Mouser Electronics, Digi-Key Electronics for Farnell.")
CUE = S.index("competitors")


def _licence(subj, obj, start=0, **kw):
    def at(name):
        return None if name is None else (S.index(name) + start, S.index(name) + len(name) + start)
    return licence(FM.record(producer="anchor", element=FM.ANCHOR_TOKEN, reason="enumeration", confidence=0.3,
                             basis=FM.MEASURED, support_span=(start, start + len(S)), sentence_index=0,
                             subject=at(subj), object=at(obj), spans=[(CUE + start, CUE + start + 11)], **kw),
                   S, start, POLICY)


@pytest.mark.parametrize("subj, obj", [("Future Electronics", "World Peace Group"),
                                       ("Mouser Electronics", "Digi-Key Electronics")])
@pytest.mark.parametrize("start", [0, 400])
def test_a_list_pair_is_licensed_by_its_header_and_by_nothing_else(subj, obj, start):
    assert _licence(subj, obj, start) is not None
    assert _licence(subj, obj, start, list_cue_at=CUE + start) is None


def test_an_unwritten_seat_stands_with_the_other_one():
    assert _licence(None, "The Company") is None
    assert _licence(None, "Future Electronics") is not None
    assert _licence(None, None) is None                          # nothing written: the trigger's own clause is all there is


def test_two_clauses_are_named_as_such():
    assert _licence("The Company", "Future Electronics") == CROSS_CLAUSE_REASON


def test_an_undirected_predicates_two_seats_read_each_others_seat_cast_votes():
    """r59: a list pair's member sorted first stands in the SUBJECT seat of an undirected edge; the votes the
    list cast for the object seat are its votes there too (one role). Directed: unchanged."""
    from types import SimpleNamespace as NS

    from kgspin_core.flow._seat_verdict import reads_seat

    prior = NS(family="seat_prior", derivation=NS(detail={"predicate": "competes_with", "seat": "object"}))
    sibling = NS(family="sibling", derivation=NS(detail={"predicate": "competes_with"}))
    other = NS(family="seat_prior", derivation=NS(detail={"predicate": "acquired", "seat": "object"}))
    assert not reads_seat(prior, "competes_with", "subject") and not reads_seat(sibling, "competes_with", "subject")
    assert reads_seat(prior, "competes_with", "subject", True) and reads_seat(sibling, "competes_with", "subject", True)
    assert not reads_seat(other, "competes_with", "subject", True)
