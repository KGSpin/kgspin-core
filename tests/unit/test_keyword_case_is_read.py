"""A keyword entry's declared ``case`` reaches the keyword walk.

``keywords.case`` takes the anchors' values: ``insensitive`` (the default) folds case on both sides, ``sensitive``
compares the token as written, ``positional`` counts only where the token is written capitalised mid-sentence. The
walk passes the entry's case to the same matcher the anchors use, in the candidate's surface and in its appositive.
Model-free; fictional names.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.flow.spine_bindings import BUNDLE, _keyword_markers
from kgspin_core.flow.state import FlowState
from tests._native_bundle_double import native_bundle


def _bundle(case):
    entry = {"tokens": ["Labs"]} if case is None else {"tokens": ["Labs"], "case": case}
    return native_bundle(ontology={"COMPANY": {"keywords": [entry]}}, tiers={"ORG": ["COMPANY"]})


def _fired(case, surface, text=None):
    state = FlowState()
    at = (text or surface).find(surface)
    obj = TypedObject(object_id=f"default:{surface.lower()}", markers=MarkerArray(),
                      attributes={"surface": surface, "all_spans": [(at, at + len(surface))]})
    if text is not None:
        state.put("layout_document", [{"text": text, "sentences": [{"start": 0, "end": len(text)}]}])
    ctx = SimpleNamespace(services={BUNDLE: _bundle(case)})
    markers, fired, *_ = _keyword_markers(state, ctx, objects=[obj])
    return fired


def test_the_bundle_serves_the_sensitive_tokens():
    assert _bundle("sensitive").ontology["COMPANY"].keywords_sensitive == frozenset({"Labs"})
    assert _bundle("insensitive").ontology["COMPANY"].keywords_sensitive == frozenset()
    assert _bundle(None).ontology["COMPANY"].keywords_sensitive == frozenset()


@pytest.mark.parametrize("case, surface, fires", [
    ("sensitive", "Quorvane Labs", True),           # written as declared
    ("sensitive", "Quorvane labs", False),          # another case: no capture
    ("sensitive", "QUORVANE LABS", False),
    ("insensitive", "Quorvane labs", True),         # folds on both sides
    (None, "QUORVANE LABS", True),                  # the default is insensitive
])
def test_keyword_case_in_the_surface(case, surface, fires):
    assert bool(_fired(case, surface)) is fires


@pytest.mark.parametrize("case, text, fires", [
    ("sensitive", "Quorvane, the testing Labs, ships.", True),
    ("sensitive", "Quorvane, the testing labs, ships.", False),
    ("insensitive", "Quorvane, the testing labs, ships.", True),
])
def test_keyword_case_in_the_appositive(case, text, fires):
    assert bool(_fired(case, "Quorvane", text)) is fires
