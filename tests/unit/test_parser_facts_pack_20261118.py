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


@pytest.mark.parametrize("apostrophe", ("'", "\u2019"), ids=("straight", "curly"))
@pytest.mark.parametrize("name", ("Pellen Inc.", "Pellen Corp.", "Pellen Ltd.", "Pellen Co.", "Pellen S.A.",
                                  "Pellen Zq."))
def test_an_inner_possessive_may_follow_an_abbreviations_period(name, apostrophe):
    # the pattern reads the period, never the form: an abbreviation nothing declares reads the same
    mid = english_facts().clitic_mid
    clitic = f"{apostrophe}s"
    assert [m.span() for m in mid.finditer(f"{name}{clitic} Quenby Suite")] == [(len(name), len(name) + 3)]
    assert not mid.search(f"{name} {clitic} Quenby Suite") and not mid.search(f"{name}{clitic}")


@pytest.mark.parametrize("apostrophe", ("'", "\u2019"), ids=("straight", "curly"))
def test_an_inner_possessive_may_be_the_apostrophe_alone_after_the_clitics_own_letter(apostrophe):
    mid = english_facts().clitic_mid
    name = "Brisk Holdings"
    assert [m.span() for m in mid.finditer(f"{name}{apostrophe} Opal Engine")] == [(len(name), len(name) + 2)]
    for other in (f"Brisk Holding{apostrophe} Opal", f"{name}{apostrophe}", f"s{apostrophe} Opal"):
        assert not mid.search(other), other


@pytest.mark.parametrize("text, quoted", [
    ("the \u2018Opal Engine\u2019 and Mirren Suite", ["\u2018Opal Engine\u2019"]),
    ("the 'Opal Engine' and Mirren Suite", ["'Opal Engine'"]),
    ("(\u2018Opal Engine.\u2019) and \u2018Mirren,\u2019 both", ["\u2018Opal Engine.\u2019", "\u2018Mirren,\u2019"]),
    ("\u2018Marrick\u2019s Corporation\u2019 grew", ["\u2018Marrick\u2019s Corporation\u2019"]),
    ("'Marrick's Corporation' grew", ["'Marrick's Corporation'"]),
    # with no quotation open the mark is an apostrophe
    ("Brisk Holdings\u2019 Opal Engine", []), ("Brisk Holdings' Opal Engine", []), ("Marrick's Corporation's plant", []),
    ("the \u2018Opal\u2019 of Brisk Holdings\u2019 plant", ["\u2018Opal\u2019"]), ("since \u201990 it grew", []),
    ("a \u2018 mark \u2019 alone", []), ("\u201cOpal Engine\u201d", []),
])
def test_a_mark_closes_a_quotation_only_when_one_is_open(text, quoted):
    assert [text[a:b + 1] for a, b in english_facts().quotations(text)] == quoted


def test_an_apostrophe_is_read_in_one_form_at_the_same_offsets():
    text = "Orvik\u2019s Suite and Corrin's Bank \u2014 \u201cBrisk Holdings\u2019\u201d"
    with PF.bound(english_facts()):
        read = PF.one_apostrophe(text)
        assert PF.as_written(text, 0, 13, read[0:13]) == text[0:13] == "Orvik\u2019s Suite"
        assert PF.as_written(text, 0, 13, "orvik suite") == "orvik suite"     # not that stretch: as it is
        assert PF.as_written(text, None, None, "x") == "x"
    assert read == text.replace("\u2019", "'") and len(read) == len(text)
    with PF.bound(None):
        assert PF.one_apostrophe(text) == text                                 # no pack, no mark known


def test_a_clitic_is_read_in_the_first_form_the_pack_lists_with_its_letters():
    facts = english_facts()
    for written, read in (("Orvik{}s plant", "Orvik's plant"), ("ORVIK CORP.{}S PLANT", "ORVIK CORP.\u2019S PLANT"),
                          ("BRISK HOLDINGS{} PLANT", "BRISK HOLDINGS' PLANT"), ("O{}SULLIVAN", "O'SULLIVAN")):
        assert {facts.as_read(written.format(a)) for a in "'\u2019"} == {read}, written
        with PF.bound(facts):
            assert PF.as_read(written.format("\u2019")) == read
    with PF.bound(None):
        assert PF.as_read("Orvik\u2019s") == "Orvik\u2019s"                      # no pack bound: as written
    for clitic in ("'S", "\u2019S"):                                           # one listed in capitals is a clitic
        assert facts.clitic_tail.sub("", f"ORVIK{clitic}") == "ORVIK"
        assert [m.group() for m in facts.clitic_mid.finditer(f"ORVIK{clitic} PLANT")] == [f"{clitic} "]


def test_a_clitic_in_a_case_the_pack_does_not_list_is_read_as_written():
    facts = PF.facts_from_blocks({**english_blocks(), "possessive_clitics": ["'s", "\u2019s"]})
    for text in ("ORVIK'S PLANT", "ORVIK\u2019S PLANT"):
        assert facts.as_read(text) == text and not facts.clitic_any.search(text)
    assert facts.as_read("Orvik\u2019s plant") == "Orvik's plant"


def test_every_local_model_reads_one_form_and_returns_the_texts_own(monkeypatch):
    from types import SimpleNamespace as N

    from kgspin_core.execution.ner import gliner
    from kgspin_core.execution.ner_models import _PipelineView
    from kgspin_core.tools.gliner_tool import GLiNERTool
    from kgspin_core.tools.nli_tool import NLITool
    from kgspin_core.tools.relex_tool import RelexTool
    text, seen = "Orvik\u2019s Suite serves Castrel.", []

    def entity(t):
        seen.append(t)
        return [{"text": t[0:13], "label": "X", "score": 0.9, "start": 0, "end": 13}]
    model = N(predict_entities=lambda t, *_a, **_k: entity(t),
              batch_predict_entities=lambda ts, *_a, **_k: [entity(t) for t in ts],
              predict=lambda pairs: (seen.extend(x for p in pairs for x in p), [[0.0, 0.0, 0.0]] * len(pairs))[1],
              inference=lambda texts, **_k: (seen.extend(texts), ([[]], [[]]))[1])
    tools = [cls.__new__(cls) for cls in (GLiNERTool, NLITool, RelexTool)]
    for tool in tools:
        monkeypatch.setattr(type(tool), "_load_model", lambda self: model)
    tools[1]._labels = ("contradiction", "entailment", "neutral")
    monkeypatch.setattr(gliner, "_get_gliner_tool", lambda: tools[0])
    vars(tools[2]).update(entity_labels=["X"], relation_threshold=None, labels_per_pair=None, entity_threshold=0.3,
                          model_name="m", revision="r1", effective_backend=None)
    with PF.bound(english_facts()):
        assert tools[0].detect_entities(text, labels=["X"])[0]["text"] == text[:13]
        assert [h["text"] for hits in gliner._gliner_extract_entities_batch([text], ["X"]) for h in hits] == [text[:13]]
        tools[1].check_entailment(text, text)
        tools[1].batch_check_entailment([(text, text)])
        tools[2].predict_relations_batch([{"text": text, "entities": [
            {"text": text[:13], "spans": [(0, 13)]}, {"text": "Castrel", "spans": [(21, 28)]}]}], ["r"], threshold=0.3, top_k=1)
        class Pipeline:
            pipe_names = ()

            def __call__(self, t):
                seen.append(t)

            def pipe(self, ts):
                seen.extend(ts)
        view = _PipelineView(Pipeline())
        view(text)
        view.pipe([text])
    assert len(seen) == 9 and set(seen) == {text.replace("\u2019", "'")}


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
