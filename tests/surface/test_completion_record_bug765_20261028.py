"""BUG-765: under surface v2 the completion record always holds its own name.

Birth snaps a span inward to whole SurfaceIndex tokens, and a pack abbreviation keeps its period on the token
("Corp." is one token). A name that ends before that period ("Quorvex Corp" in "Quorvex Corp. in 2021") was born as
"Quorvex", so with no extension the record read ``marked_span`` "Quorvex" beside ``completed`` "Quorvex Corp".
``marked_span`` is now the occurrence read; lane C's D3 span invariant now also checks ``completed`` against
``marked_span`` when nothing extended (it checked only ``extended_span``, so it never saw this record). Fictional
names except "SRAX, Inc." (the morning-readout shape); model-free except the cached spaCy parse.
"""
from __future__ import annotations
from kgspin_core.flow.list_fields import ListFieldsView
from tests._adr110 import declared_empty

from types import SimpleNamespace

import pytest

from kgspin_core.execution import _endpoint_provenance as EP
from kgspin_core.surface import dispatch
from kgspin_core.surface.folds import FoldSet
from tests._adr110 import legal_block

# RE-PINNED (ADR-110 R3-R6): the retired suffix blocks become one corporate_legal_forms block
PACK = {"corporate_legal_forms": legal_block("Co", "Corp", "Inc", "LLC", "Ltd"), "list_delimiters": ["and"]}
#: the matrix cell's shape: no designator declared, so nothing extends
BARE = {"list_delimiters": ["and"], "corporate_legal_forms": []}     # no designator declared: declared empty
QUORVEX = "Halcyon Dynamics acquired Quorvex Corp. in 2021 for cash."
SRAX = "The officer joined SRAX, Inc. in 2019 as a director."


def _complete(text, surface, designators=(), pack=PACK):
    pytest.importorskip("spacy")
    flow = SimpleNamespace(surface="v2", surface_identity_fold=FoldSet().kinds)
    services = {"bundle": SimpleNamespace(lists=ListFieldsView.of(declared_empty(pack)), relationships={})}
    at = text.index(surface)
    detail: dict = {}
    with dispatch.bind(flow, services):
        done, _by, _at = dispatch.complete_span_v2(dispatch.active(), surface, text, anchor=(at, at + len(surface)),
                                                   occurrences=[], designators=designators, siblings=[],
                                                   max_added_tokens=12, detail=detail)
    return done, detail


def _record(done, detail, marked):
    return {"object": {"origin": EP.ORIGIN_ENGINE, "completion": {
        "marked": marked, "completed": done, "stop_reason": detail["stop_reason"],
        "marked_span": list(detail["marked_span"]),
        "extended_span": None if detail["extended_span"] is None else list(detail["extended_span"])}}}


def _holds_its_name(text, done, detail):
    span = detail["extended_span"] or detail["marked_span"]
    return text[span[0]:span[1]] == done


@pytest.mark.parametrize("text,surface", [(QUORVEX, "Quorvex Corp"), (SRAX, "SRAX, Inc")])
def test_a_name_ending_before_its_abbreviation_period_is_the_marked_span(text, surface):
    """No designator declared (the matrix cell's shape): nothing extends, and the marked span reads the name."""
    done, detail = _complete(text, surface, pack=BARE)
    assert done == surface and detail["extended_span"] is None
    assert text[slice(*detail["marked_span"])] == surface
    assert EP.invariant_failures(text, _record(done, detail, surface)) == []


@pytest.mark.parametrize("text,surface,designators,completed", [
    (QUORVEX, "Quorvex Corp", ("Corp",), "Quorvex Corp."),
    (QUORVEX, "Quorvex", ("Corp",), "Quorvex Corp."),
    (SRAX, "SRAX, Inc", ("Inc",), "SRAX, Inc."),
    (SRAX, "SRAX", ("Inc",), "SRAX, Inc."),
    (SRAX, "SRAX, Inc.", ("Inc",), "SRAX, Inc."),
])
def test_every_completion_record_holds_its_own_name(text, surface, designators, completed):
    """With the designator declared, the exported name is unchanged by the fix (the walk re-takes the period token)
    and is read at ``extended_span``, else at ``marked_span``; the marked span is the occurrence read."""
    done, detail = _complete(text, surface, designators)
    assert done == completed
    assert _holds_its_name(text, done, detail), detail
    assert text[slice(*detail["marked_span"])] == surface
    assert EP.invariant_failures(text, _record(done, detail, surface)) == []


def test_the_invariant_flags_a_marked_span_that_does_not_read_the_unextended_name():
    """The pre-fix record: ``marked_span`` "Quorvex", ``completed`` "Quorvex Corp", no extension."""
    at = QUORVEX.index("Quorvex")
    bad = {"stop_reason": "designator_end", "marked_span": (at, at + len("Quorvex")), "extended_span": None}
    assert EP.invariant_failures(QUORVEX, _record("Quorvex Corp", bad, "Quorvex Corp")) == \
        ["object.completion.marked"]
