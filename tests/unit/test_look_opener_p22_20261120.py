"""The look opener, for any possessive relationship:

* the look OPENS on any independent label of a declared seat type - no floor - and never on a seat vote or a bare
  capitalised word (c22 fix 1 guard kept);
* a name of the possessor seat's types looks RIGHT, a name of the possessed seat's types looks LEFT; the left look
  reads the same two constructions ("X Y", "X's Y") with the same shape rules;
* DOMAIN-AGNOSTIC: every type and name here is invented (the evidence families are the engine registry), and the opener code holds no
  type, relationship or domain literal."""
from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace as N

import pytest

from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.execution import _possessive_fixed_point as PFP
from kgspin_core.execution._possessive_fixed_point import (
    CONSTRUCTION_ATTRIBUTIVE, CONSTRUCTION_POSSESSIVE, OPENED_FROM_POSSESSED, find_constructions,
    find_left_constructions,
)
from kgspin_core.flow import spine_bindings as SB

#: invented: a two-level ontology (a parent with a child) and a third, unrelated type
PARENT, CHILD, OTHER = "Zorvathian", "ZorvathianSprout", "Quillback"
BUNDLE = N(ontology=N(children_by_parent={PARENT: (CHILD,)}))


def _obj(oid, *labels):
    m = MarkerArray()
    for family, type_name in labels:
        m.append(EvidenceMarker(source_id=family, family=family, type_name=type_name, raw_score=1.0,
                                derivation=Derivation("test")))
    return TypedObject(object_id=oid, markers=m, attributes={"surface": oid})


def _span(text, s):
    a = text.index(s)
    return (a, a + len(s))


# -- the opener ------------------------------------------------------------------------------------------------------

def test_any_independent_label_of_a_declared_seat_type_opens_with_no_floor():
    # one detector vote is enough - the p22 change: no mass, no floor
    assert SB._opens_look_right(_obj("Vellacor", ("keyword", PARENT)), {PARENT}, BUNDLE)
    # a type the hierarchy places under the declared one opens too
    assert SB._opens_look_right(_obj("Vellacor", ("keyword", CHILD)), {PARENT}, BUNDLE)


def test_a_seat_vote_or_no_label_never_opens():
    for fam in SB.SELECTION_NOT_EVIDENCE:                               # a relationship's own seat votes
        assert not SB._opens_look_right(_obj("Vellacor", (fam, PARENT)), {PARENT}, BUNDLE)
    assert not SB._opens_look_right(_obj("Vellacor"), {PARENT}, BUNDLE)           # a bare capitalised word
    assert not SB._opens_look_right(_obj("Vellacor", ("keyword", OTHER)), {PARENT}, BUNDLE)   # other type
    assert not SB._opens_look_right(None, {PARENT}, BUNDLE)
    assert not SB._opens_look_right(_obj("Vellacor", ("keyword", PARENT)), set(), BUNDLE)    # no declared seat


# -- the constructions, both directions -------------------------------------------------------------------------------

def test_right_and_left_find_the_same_attributive_construction():
    text = "We tested Vellacor Sprindle in the lab."
    right = find_constructions(text, [_span(text, "Vellacor")], [_span(text, "Vellacor"), _span(text, "Sprindle")])
    left = find_left_constructions(text, [_span(text, "Sprindle")], [_span(text, "Vellacor"), _span(text, "Sprindle")])
    key = lambda c: (c.construction, c.possessor_start, c.possessor_end, c.possessed_start, c.possessed_end)  # noqa: E731
    assert [key(c) for c in right] == [key(c) for c in left]
    assert left[0].construction == CONSTRUCTION_ATTRIBUTIVE and left[0].opened_from == OPENED_FROM_POSSESSED
    assert left[0].possessor_occupied == _span(text, "Vellacor")


def test_left_look_reads_the_clitic():
    text = "We tested Vellacor's Sprindle in the lab."
    left = find_left_constructions(text, [_span(text, "Sprindle")], [_span(text, "Vellacor"), _span(text, "Sprindle")])
    assert [(c.construction, c.clitic, text[c.possessor_start:c.possessor_end]) for c in left] == [
        (CONSTRUCTION_POSSESSIVE, "'s", "Vellacor")]


def test_left_look_finds_an_uncovered_proper_noun_run_for_birth():
    text = "We tested the Vellacor Sprindle today."
    left = find_left_constructions(text, [_span(text, "Sprindle")], [_span(text, "Sprindle")])
    assert len(left) == 1 and left[0].possessor_occupied is None
    assert text[left[0].possessor_start:left[0].possessor_end] == "Vellacor"


def test_left_look_opens_nothing_on_a_common_word_a_wide_gap_or_inside_a_longer_name():
    t1 = "We tested the Sprindle today."                       # a lower-case word before it
    assert find_left_constructions(t1, [_span(t1, "Sprindle")], [_span(t1, "Sprindle")]) == []
    t2 = "We tested Vellacor  Sprindle today."                 # two spaces
    assert find_left_constructions(t2, [_span(t2, "Sprindle")], [_span(t2, "Vellacor"), _span(t2, "Sprindle")]) == []
    t3 = "We tested Vellacor Sprindle today."                  # the detectors read one name
    assert find_left_constructions(t3, [_span(t3, "Sprindle")],
                                   [_span(t3, "Vellacor Sprindle"), _span(t3, "Sprindle")]) == []
    t4 = "We tested Vellacor, Sprindle today."                 # punctuation, not a space
    assert find_left_constructions(t4, [_span(t4, "Sprindle")], [_span(t4, "Vellacor"), _span(t4, "Sprindle")]) == []


@pytest.mark.parametrize("possessed, found", [("sprindles", 0), ("spare Sprindles", 0), ("Sprindles", 1),
                                              ("Sprindle parts", 1), ("iSprindle", 1)])
@pytest.mark.parametrize("joint", ["'s ", " "])
def test_both_looks_ask_the_same_name_shape_of_the_possessed_word(possessed, found, joint):
    text = f"We tested Vellacor{joint}{possessed} in the lab."
    own, named = _span(text, "Vellacor"), _span(text, possessed)
    assert len(find_constructions(text, [own], [own, named])) == found
    assert len(find_left_constructions(text, [named], [own, named])) == found


# -- domain-agnostic: the opener code names no type, relationship or domain -------------------------------------------

def _literals(fn):
    tree = ast.parse(inspect.getsource(fn).lstrip())
    doc_nodes = {id(n.body[0].value) for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
                 and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc_nodes:
            out.add(n.value)
    for n in ast.walk(tree):                                   # f-string text is message prose, not a key
        if isinstance(n, ast.JoinedStr):
            for v in n.values:
                if isinstance(v, ast.Constant):
                    out.discard(v.value)
    return out


def test_the_opener_code_holds_no_type_relationship_or_domain_literal():
    import re
    # the bundles of record's type and relationship names, as the shape a leak would take: an UPPER_CASE type name or
    # a known relationship name written as a literal
    leak = re.compile(r"^[A-Z][A-Z_]{2,}$")
    rels = {"offers", "advises", "builds_on", "runs_on", "compared_against", "is_subsidiary_of", "acquired",
            "competes_with", "holds_position_at"}
    for fn in (SB._opens_look_right, SB._possessive_fixed_points, PFP.find_left_constructions,
               PFP._possessor_ending_at, PFP.find_constructions):
        for lit in _literals(fn):
            assert not leak.match(lit), (fn.__name__, lit)
            assert lit not in rels, (fn.__name__, lit)
