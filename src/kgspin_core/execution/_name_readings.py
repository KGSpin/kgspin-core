"""The readings of a compound name: "<Lead> <Remainder>" is one name, or two written side by side.

A written name of two or more words has, at each word boundary, a LEAD and a REMAINDER. The whole and the two parts are
raised together, as one linked group, where the whole is born; which of them stand is chosen once, on the evidence each
has, before any relationship votes (``spine_bindings._choose_readings``). This module is the shape of a group: where a
name may be cut, and which spans are its parts. Pure, stdlib only; no word list, type or number of its own.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, List, Sequence, Tuple

#: The candidate attribute that carries a whole's group: one ``[lead start, lead end, remainder start, remainder end]``
#: per boundary, as offsets in the written name.
NAME_READINGS = "name_readings"

#: Reason codes of the ``mention_cluster`` events that raise the readings and choose between them.
READINGS_RAISED = "name_readings_raised"
READINGS_SPLIT = "name_readings_split"
READINGS_WHOLE = "name_readings_whole"
PART_STANDS = "name_reading_part_stands"

#: Why a split does not stand.
NO_NAME = "part_is_no_name"
LEAD_BELOW_FLOOR = "lead_below_floor"
REMAINDER_BELOW_FLOOR = "remainder_below_floor"
NO_RELATIONSHIP = "no_relationship_joins_the_types"
POLICY_WHOLE = "surface_policy_whole"
LESS_EVIDENCE = "another_boundary_has_more_evidence"

Offsets = Tuple[int, int, int, int]


def boundaries(surface: str, decl: Any, only_forms: Callable[[Sequence[str]], bool]) -> List[Offsets]:
    """Where the name in ``surface`` may be cut into a lead and a remainder, the longest lead first.

    The cut falls between two words of the name core (declared titles and lower-case edge words are no part of it).
    Both parts open and close on a word written as a name's; a lead that closes on a title, a lower-case word or
    punctuation is not followed by its own remainder ("<A>, <B>", "<A> of <B>"). A remainder that is only a legal form
    (``only_forms``) names nothing."""
    from kgspin_core.execution._name_core import decompose, leading_spans
    core = decompose(surface, decl)
    out: List[Offsets] = []
    for lead, rest, off in leading_spans(core.text):
        own = decompose(lead, decl)
        if (own.start, own.end) != (0, len(lead)) or only_forms(rest.split()):
            continue
        out.append((core.start, core.start + len(lead), core.start + off, core.end))
    return out


def runs_over_several(span: Sequence[int], names: Iterable[Sequence[int]]) -> bool:
    """Do two or more of ``names`` lie inside ``span``, side by side? Then it is several things, not one name."""
    end, held = -1, 0
    for a, b in sorted((int(n[0]), int(n[1])) for n in names):
        if span[0] <= a and b <= span[1] and a >= end:
            end, held = b, held + 1
    return held > 1


def parts_written(readings: Iterable[Sequence[int]], start: int, spans: Iterable[Sequence[int]]) -> bool:
    """Are BOTH parts of one reading among ``spans``, for a whole written at ``start``? Then what lies inside the whole
    is its own lead and remainder, not several things it runs over."""
    have = {(int(s[0]), int(s[1])) for s in spans}
    return any((start + a, start + b) in have and (start + c, start + d) in have for a, b, c, d in readings)
