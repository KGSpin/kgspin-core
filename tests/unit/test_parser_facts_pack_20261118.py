"""The English parser facts move to the language pack's five blocks
(``dependency_roles``, ``clause_punctuation``, ``possessive_clitics``, ``word_order``, ``past_participle``; blueprint
b1 + b3). One reader
(``surface/parser_facts``), refusals by name, no fallback; the values read equal the literals core held at 99ba3e4f7.
"""
from __future__ import annotations

import re

import pytest

from kgspin_core.surface import parser_facts as PF
from tests._parser_facts_double import english_blocks, english_facts

#: core's literals at 99ba3e4f7 - the values the pack must reproduce (test-only)
OLD_ROLE_SEAT = {"nsubj": "subject", "agent": "subject", "obl:agent": "subject", "nsubjpass": "object",
                 "nsubj:pass": "object", "dobj": "object", "obj": "object", "pobj": "object", "attr": "object",
                 "acl": "object"}
OLD_CLITIC_TAIL = re.compile(r"[’']s?$")
OLD_CLITIC_GAP = re.compile(r"[’']s?(?![^\W_])")
OLD_MID = re.compile(r"(?<=\w)[’']s\s+(?=\S)")
OLD_ANY = re.compile(r"[’']s\b|[’']\B|[’']$")
PROBES = ["Apple's", "Apple’s", "Holdings'", "Holdings’", "it's here", "Johnson & Johnson's Kenvue", "rock'n'roll",
          "O'Neil", "s'", "'s", "abc", "Varnel’s Quill Ledger", "x'_", "x's_y", "a's b"]


def test_the_role_seat_table_equals_the_old_literal():
    assert english_facts().role_seat == OLD_ROLE_SEAT


def test_the_clitic_patterns_match_as_the_old_literals_did():
    f = english_facts()
    for s in PROBES:
        assert [m.span() for m in f.clitic_tail.finditer(s)] == [m.span() for m in OLD_CLITIC_TAIL.finditer(s)], s
        assert [m.span() for m in f.clitic_gap.finditer(s)] == [m.span() for m in OLD_CLITIC_GAP.finditer(s)], s
        assert [m.span() for m in f.clitic_mid.finditer(s)] == [m.span() for m in OLD_MID.finditer(s)], s
        assert [m.span() for m in f.clitic_any.finditer(s)] == [m.span() for m in OLD_ANY.finditer(s)], s


def test_the_past_participle_reads_as_the_old_literal_did():
    # 99ba3e4f7: "Past" in Tense and "Part" in VerbForm
    from kgspin_core.execution._dependency_seating import _past_participle
    from types import SimpleNamespace as N

    def tok(**feats):
        return N(morph=N(get=lambda k: feats.get(k, [])), children=[])
    assert english_facts().past_participle == {"Tense": frozenset({"Past"}), "VerbForm": frozenset({"Part"})}
    assert _past_participle(tok(Tense=["Past"], VerbForm=["Part"])) is True
    assert _past_participle(tok(Tense=["Past"], VerbForm=["Fin"])) is False
    assert _past_participle(tok(VerbForm=["Part"])) is False
    assert _past_participle(N(children=[])) is False                      # no morphology


def test_the_relative_pronoun_reads_as_the_old_literal_did():
    # 99ba3e4f7: _is_relativizer - PronType named: "Rel" in it; silent: the opening pronoun. _opening_relativizer - a
    # PronType that names no Rel refuses
    from kgspin_core.execution._dependency_seating import _relative_by_morphology
    assert english_facts().relative_pronoun == {"PronType": frozenset({"Rel"})}
    get = (lambda feats: (lambda k: feats.get(k, [])))
    assert _relative_by_morphology(get({"PronType": ["Rel"]})) is True
    assert _relative_by_morphology(get({"PronType": ["Prs"]})) is False
    assert _relative_by_morphology(get({"PronType": ["Int", "Rel"]})) is True
    assert _relative_by_morphology(get({})) is None


def test_punctuation_word_order_and_the_active_subject():
    f = english_facts()
    assert set(f.punct["candidate_gap"]) == set(",;:()\n") and set(f.punct["clause_licence"]) == set(";:()")
    assert f.punct["clause_cut"] == ";:" and f.punct["appositive_delimiter"] == "," and f.punct["clause_insertion"] == ","
    assert f.subject_side == "before"
    assert f.active_subject == frozenset({"nsubj"})


def test_the_registry_carries_the_four_blocks_with_a_meaning():
    from kgspin_core.surface.patterns import PACK_BLOCKS, PATTERN_BLOCKS
    for name in PF.PARSER_FACT_BLOCKS + PATTERN_BLOCKS:
        assert isinstance(PACK_BLOCKS.get(name), str) and PACK_BLOCKS[name]


@pytest.mark.parametrize("block", PF.PARSER_FACT_BLOCKS)
def test_an_absent_block_is_refused_by_name(block):
    blocks = english_blocks()
    del blocks[block]
    with pytest.raises(PF.ParserFactsRefusal, match=rf"\[p\] {block}: block absent"):
        PF.facts_from_blocks(blocks)


def test_an_absent_group_is_refused_by_name_at_its_read():
    blocks = english_blocks()
    del blocks["dependency_roles"]["governor_climb"]
    del blocks["clause_punctuation"]["clause_cut"]
    f = PF.facts_from_blocks(blocks)
    assert f.dep["conjunct"] == frozenset({"conj"})
    with pytest.raises(PF.ParserFactsRefusal, match=r"dependency_roles\.governor_climb: group absent"):
        f.dep["governor_climb"]
    with pytest.raises(PF.ParserFactsRefusal, match=r"clause_punctuation\.clause_cut: group absent"):
        f.punct["clause_cut"]


@pytest.mark.parametrize("block,bad,msg", [
    ("possessive_clitics", ["'s", "’t"], "same letters"),
    ("possessive_clitics", ["s"], "written clitics"),
    ("word_order", ["SV"], "basic order"),
    ("clause_punctuation", {"candidate_gap": [",;"]}, "single characters"),
    ("dependency_roles", {"subject_seat": ["nsubj"], "object_seat": ["nsubj"]}, "both seat groups"),
])
def test_a_block_of_the_wrong_shape_is_refused(block, bad, msg):
    blocks = english_blocks()
    blocks[block] = bad
    with pytest.raises(PF.ParserFactsRefusal, match=msg):
        PF.facts_from_blocks(blocks)


@pytest.mark.no_ambient_parser_facts
def test_nothing_bound_refuses_by_name_no_fallback():
    from kgspin_core.execution import _seat_choice as SC
    with pytest.raises(PF.ParserFactsRefusal, match=r"no language pack is bound"):
        PF.active(reader="test")
    c = SC.SeatCandidate("x@0", None, 0, 3)
    with pytest.raises(PF.ParserFactsRefusal):
        SC.position(c, 10, 12, 40)                  # the position direction is the pack's word order


def test_the_word_order_sets_the_position_direction():
    from kgspin_core.execution import _seat_choice as SC
    blocks = english_blocks()
    blocks["word_order"] = ["VSO"]                  # a verb-initial order: the subject stands AFTER its verb
    with PF.bound(PF.facts_from_blocks(blocks)):
        c = SC.SeatCandidate("x@0", None, 0, 3)
        SC.position(c, 10, 12, 40)
    assert c.raw[SC.OBJECT]["position"] > 0 and c.raw[SC.SUBJECT]["position"] < 0


def test_the_executor_binds_the_bundles_pack():
    from types import SimpleNamespace as N
    facts = english_facts()
    bundle = N(lists=N(parser_facts=lambda: facts))
    with PF.bound(None):
        with PF.binding({"bundle": bundle}):
            assert PF.active(reader="test") is facts
