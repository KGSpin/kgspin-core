"""A NOUN cue's nominal reading ADDS the agent it names to the clause licence; it never takes a licence away.

"Following the divestiture of Orvik Corporation by Brassvane Corporation, its rival Pellam Corporation has not
divested.": the seat signals license Pellam (the verb's subject) and, at the noun cue, no one, so the model's true
proposal Brassvane -> Orvik was refused as unlicensed. The licence now adds the agent that the nominal reading
(``_nominal_seats``, the reading the nominal seating uses, called through one closure with the same conditions) names:
the phrase the pack's ``agent_markers`` introduce, or a possessor. A reading that names no agent ("Brassvane
Corporation completed the divestiture of Orvik Corporation") leaves the seat signals' licence as it was.
"""
from __future__ import annotations

from types import SimpleNamespace as N
from typing import List, Optional, Sequence

import pytest

from kgspin_core.algebra import TypedObject
from kgspin_core.execution._nominal_seating import nominal_seats
from kgspin_core.flow import spine_bindings as sb

NAMES = ("Brassvane Corporation", "Orvik Corporation", "Pellam Corporation")


def _occ(text: str):
    out = []
    for name in NAMES:
        at = text.find(name)
        if at >= 0:
            out.append((at, at + len(name), TypedObject(object_id=f"default:{name.lower()}",
                                                         attributes={"surface": name})))
    return out


def _agent(text: str, cue: str) -> Optional[str]:
    cs = text.index(cue)
    nom = nominal_seats(text, (cs, cs + len(cue)), _occ(text), agent_fits=lambda _o: True,
                        patient_fits=lambda _o: True, same=lambda a, b: a.object_id == b.object_id,
                        function_words=frozenset({"of", "the"}), agent_markers=frozenset({"by"}))
    return None if nom is None or nom.agent is None else nom.agent[2].object_id


@pytest.mark.parametrize("text,expected", [
    ("Following the divestiture of Orvik Corporation by Brassvane Corporation, its rival Pellam Corporation has "
     "not divested.", "default:brassvane corporation"),                       # the agent marker after the object
    ("Following Brassvane Corporation's divestiture of Orvik Corporation, its rival Pellam Corporation has not "
     "divested.", "default:brassvane corporation"),                           # a possessor
    ("Brassvane Corporation completed the divestiture of Orvik Corporation.", None),   # no agent phrase
    ("Following the divestiture of Orvik Corporation, reviewed by Brassvane Corporation, its rival Pellam "
     "Corporation has not divested.", None),                                  # near miss: not the noun's "by"
])
def test_the_nominal_reading_of_the_licence_sentences(text, expected):
    assert _agent(text, "divestiture of") == expected


def _nom(agent_id: Optional[str]):
    return N(agent=None if agent_id is None else (0, 1, TypedObject(object_id=agent_id, attributes={})))


@pytest.mark.parametrize("licensed,nominal,expected", [
    (["p"], _nom("b"), ["b", "p"]),       # the named agent is added
    (["b"], _nom("b"), ["b"]),            # or confirmed
    (["p"], _nom(None), ["p"]),           # no agent named: the seat signals' licence stands
    ([], _nom(None), []),
    (["p"], None, ["p"]),                 # not read as a nominal
])
def test_the_nominal_reading_only_adds(licensed: Sequence[str], nominal, expected: List[str]):
    assert sb._licence_with_nominal(licensed, nominal) == expected
