"""BUG-752 C3, v2 path (H10) — ``complete_span_v2`` hands out why it stopped and where, without changing what it returns.

The optional ``detail`` dict receives
``stop_reason`` (a SpanBounds cut reason, ``boundary:<cls>``, the birth refusal's, or ``not_in_source``),
``marked_span`` (the born span) and ``extended_span`` (born start .. completed end, ``None`` when nothing extended),
indexing the source text; ``complete_surface`` carries them onto ``SpanCompletion`` under a bound v2 run. Names are
fictional.
"""

from __future__ import annotations
from kgspin_core.flow.list_fields import ListFieldsView
from tests._adr110 import declared_empty

from types import SimpleNamespace

import pytest

from kgspin_core.execution._span_completion import STOP_NOT_IN_SOURCE, SpanCompletionPolicy, complete_surface
from kgspin_core.surface import bounds, dispatch
from kgspin_core.surface.folds import FoldSet
from tests._adr110 import legal_block

# RE-PINNED (ADR-110 R3-R6): the retired suffix blocks become one corporate_legal_forms block
PACK = {"corporate_legal_forms": legal_block("Company", "Corporation", "N.A."),
        "list_delimiters": ["and"]}
TEXT = "Brassvane bought Alder Corporation today."
ALDER = (TEXT.index("Alder"), TEXT.index("Alder") + len("Alder"))


def _flow():
    return SimpleNamespace(surface="v2", surface_fold=tuple(FoldSet.parse(["exact"]).kinds))


def _services():
    return {"bundle": SimpleNamespace(lists=ListFieldsView.of(declared_empty(PACK)))}


def _known(reason):
    return reason in bounds.CUT_REASONS or reason == bounds.EMPTY_AFTER_SNAP or \
        str(reason).startswith(bounds.BOUNDARY)


def _complete(run, detail=None, **kw):
    args = dict(anchor=ALDER, occurrences=[], designators=("Corporation",), siblings=[], max_added_tokens=12)
    args.update(kw)
    return dispatch.complete_span_v2(run, "Alder", TEXT, detail=detail, **args)


def test_an_extension_names_its_cut_reason_and_both_spans():
    pytest.importorskip("spacy")
    with dispatch.bind(_flow(), _services()):
        run = dispatch.active()
        detail: dict = {}
        done, _by, _at = _complete(run, detail)
    assert done == "Alder Corporation"
    assert _known(detail["stop_reason"]), detail
    assert detail["marked_span"] == ALDER and TEXT[slice(*detail["marked_span"])] == "Alder"
    assert TEXT[slice(*detail["extended_span"])] == done


def test_the_return_value_is_the_same_with_or_without_detail():
    pytest.importorskip("spacy")
    with dispatch.bind(_flow(), _services()):
        run = dispatch.active()
        assert _complete(run, {}) == _complete(run, None)
        assert _complete(run, {}, designators=()) == _complete(run, None, designators=())


def test_nothing_extends_marked_span_only():
    pytest.importorskip("spacy")
    with dispatch.bind(_flow(), _services()):
        run = dispatch.active()
        detail: dict = {}
        done, _by, _at = _complete(run, detail, designators=(), max_added_tokens=1)
    if done == "Alder":
        assert detail["extended_span"] is None and detail["marked_span"] == ALDER
        assert _known(detail["stop_reason"]), detail


def test_no_occurrence_is_not_in_source():
    with dispatch.bind(_flow(), _services()):
        run = dispatch.active()
        detail: dict = {}
        out = _complete(run, detail, anchor=None, occurrences=[])
    assert out == ("Alder", None, None)
    assert detail == {"stop_reason": STOP_NOT_IN_SOURCE, "marked_span": None, "extended_span": None}


def test_complete_surface_carries_the_v2_detail_onto_span_completion():
    pytest.importorskip("spacy")
    policy = SpanCompletionPolicy(enabled=True, corporate_designators=frozenset({"corporation"}),
                                  max_extension_tokens=4)
    with dispatch.bind(_flow(), _services()):
        done = complete_surface("Alder", TEXT, policy, char_start=ALDER[0], char_end=ALDER[1])
    assert _known(done.stop_reason) and done.marked_span == ALDER
    if done.surface != "Alder":
        assert TEXT[done.extended_span[0]:done.extended_span[1]] == done.surface


def test_both_paths_spell_not_in_source_the_same():
    """``surface`` may not import the v1 module (the lever seam), so the reason has a v2 home in
    ``bounds``; the provenance record must not tell the two paths apart by spelling."""
    assert bounds.NOT_IN_SOURCE == STOP_NOT_IN_SOURCE
