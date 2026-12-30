"""T6 — the multi-model NER stage.

Two fake in-process models with overlapping spans, under ``merge: vote`` and
``merge: priority`` × every ``span_merge`` rule, with exact expected hits;
``batch_sentences`` is output-invariant; a one-model set produces the hits it
always did (no new keys); and ``OTHER`` sub-types receive zero NER votes (no
spaCy projection row, never a GLiNER label).
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _native_bundle_double import native_bundle  # noqa: E402
from _ner_models_double import model_set  # noqa: E402
from kgspin_core.execution import ner_models as NM  # noqa: E402
from kgspin_core.execution.ner.spacy import (  # noqa: E402
    SPAN_MERGE_RULES, _merge_model_hits, _spacy_extract_batch, _spacy_extract_entities,
)

TEXT = "Acme Bio tests Zentrol for gout."
#        0    5   9     15      23  27


def _entry(name, labels, roles=("ner",), label_map=None):
    return NM.NerModelEntry(
        name=name, version="1.0.0", artifact_sha256="f" * 64, artifact_url=f"https://example.invalid/{name}.whl",
        roles=tuple(roles), label_map=label_map if label_map is not None else {lab: lab for lab in labels})


class _FakeNlp:
    """An in-process 'model': fixed (start, end, label) entities per text."""

    def __init__(self, table):
        self.table = table
        self.pipe_names = ["ner"]
        self.calls = 0

    def __call__(self, text, disable=None):
        self.calls += 1
        return SimpleNamespace(ents=[
            SimpleNamespace(text=text[a:b], label_=lab, start_char=a, end_char=b)
            for a, b, lab in self.table.get(text, ())])

    def pipe(self, texts, batch_size=1, disable=None):
        return [self(t) for t in texts]


A = _entry("fake_a", ["ORG", "PERSON"], roles=("syntax", "ner"))
B = _entry("fake_b", ["ORGX", "CHEMICAL", "DISEASE"],
           label_map={"ORGX": "ORG", "CHEMICAL": "CHEMICAL", "DISEASE": "DISEASE"})
TABLE_A = {TEXT: [(0, 8, "ORG")]}
TABLE_B = {TEXT: [(0, 4, "ORGX"), (5, 14, "CHEMICAL"), (27, 31, "DISEASE")]}
PROJECTION = {"ORG": "COMPANY", "PERSON": "PERSON", "CHEMICAL": "DRUG", "DISEASE": "CONDITION"}


@pytest.fixture
def two_models():
    NM.reset_for_tests()

    def bind(merge, table_a=TABLE_A, table_b=TABLE_B):
        s = model_set(A, B, merge=merge)
        fa, fb = _FakeNlp(table_a), _FakeNlp(table_b)
        NM._REGISTRY._loaded[s.models[0].key] = fa
        NM._REGISTRY._loaded[s.models[1].key] = fb
        return NM.bind_model_set(s), (fa, fb)

    yield bind
    NM.reset_for_tests()


def _rows(hits):
    return [(h["start"], h["end"], h["text"], h["ner_model"], h["spacy_type"]) for h in hits]


#: GROUP ONLY: every member keeps its OWN span; a
#: group decides only whose votes count under `priority`, never where a vote is cast.
ALL4 = [(0, 8, "Acme Bio", "fake_a", "COMPANY"), (0, 4, "Acme", "fake_b", "COMPANY"), (5, 14, "Bio tests", "fake_b", "DRUG"), (27, 31, "gout", "fake_b", "CONDITION")]
EXPECTED = {
    # nothing groups: no two spans are identical
    ("exact_longest", "vote"): ALL4,
    ("exact_longest", "priority"): ALL4,
    # "Acme" sits inside "Acme Bio": one GROUP — under vote both keep their own spans
    # (the collapse then judges the sub-span vote), under priority the later model's goes
    ("exact_or_containment_longest", "vote"): ALL4,
    ("exact_or_containment_longest", "priority"): [(0, 8, "Acme Bio", "fake_a", "COMPANY"), (5, 14, "Bio tests", "fake_b", "DRUG"), (27, 31, "gout", "fake_b", "CONDITION")],
    ("exact_or_containment_first", "vote"): ALL4,
    ("exact_or_containment_first", "priority"): [(0, 8, "Acme Bio", "fake_a", "COMPANY"), (5, 14, "Bio tests", "fake_b", "DRUG"), (27, 31, "gout", "fake_b", "CONDITION")],
    # the crossing "Bio tests" joins the group too
    ("any_overlap_longest", "vote"): ALL4,
    ("any_overlap_longest", "priority"): [(0, 8, "Acme Bio", "fake_a", "COMPANY"), (27, 31, "gout", "fake_b", "CONDITION")],
    ("any_overlap_first", "vote"): ALL4,
    ("any_overlap_first", "priority"): [(0, 8, "Acme Bio", "fake_a", "COMPANY"), (27, 31, "gout", "fake_b", "CONDITION")],
}


@pytest.mark.parametrize("rule", SPAN_MERGE_RULES)
@pytest.mark.parametrize("merge", ["vote", "priority"])
def test_two_models_merge_exactly(two_models, rule, merge):
    binding, _ = two_models(merge)
    with binding:
        hits = _spacy_extract_entities(TEXT, PROJECTION, span_merge=rule)
    assert _rows(hits) == EXPECTED[(rule, merge)]


def test_first_versus_longest_name_only_the_recorded_group_span(two_models):
    binding, _ = two_models("vote", table_a={TEXT: [(5, 8, "ORG")]},
                            table_b={TEXT: [(0, 8, "ORGX")]})
    with binding:
        longest = _spacy_extract_entities(TEXT, PROJECTION, span_merge="exact_or_containment_longest")
        first = _spacy_extract_entities(TEXT, PROJECTION, span_merge="exact_or_containment_first")
    # every member keeps its own span under BOTH rules ...
    assert [(h["start"], h["end"]) for h in longest] == [(0, 8), (5, 8)]
    assert [(h["start"], h["end"]) for h in first] == [(0, 8), (5, 8)]
    # ... and the rule names only the group's recorded representative
    assert {tuple(h["group_span"]) for h in longest} == {(0, 8)}
    assert {tuple(h["group_span"]) for h in first} == {(5, 8)}
    assert all(h["span_group"] == ["fake_a", "fake_b"] for h in first)
    assert not any("model_span" in h for h in longest + first)


def test_batch_sentences_does_not_change_output(two_models):
    texts = [TEXT, "Nothing here.", TEXT[:14]]
    out = {}
    for n in (1, 2, 8):
        binding, _ = two_models("vote")
        with binding:
            out[n] = _spacy_extract_batch(texts, PROJECTION, batch_sentences=n)
    assert out[1] == out[2] == out[8]


def test_one_model_hits_carry_no_new_keys():
    """Byte-identity by construction: one `ner` model, no merge, no model keys."""
    NM.reset_for_tests()
    s = model_set(A)
    NM._REGISTRY._loaded[s.models[0].key] = _FakeNlp(TABLE_A)
    with NM.bind_model_set(s):
        hits = _spacy_extract_entities(TEXT, PROJECTION)
    NM.reset_for_tests()
    assert hits == [{"text": "Acme Bio", "start": 0, "end": 8, "spacy_type": "COMPANY",
                     "discovery_mode": "spacy"}]


def test_drop_in_the_label_map_drops_the_label(two_models):
    b_drop = replace(B, label_map={"ORGX": "drop", "CHEMICAL": "CHEMICAL", "DISEASE": "drop"})
    NM.reset_for_tests()
    s = model_set(A, b_drop, merge="vote")
    NM._REGISTRY._loaded[s.models[0].key] = _FakeNlp(TABLE_A)
    NM._REGISTRY._loaded[s.models[1].key] = _FakeNlp(TABLE_B)
    with NM.bind_model_set(s):
        hits = _spacy_extract_entities(TEXT, PROJECTION, span_merge="exact_longest")
    assert _rows(hits) == [(0, 8, "Acme Bio", "fake_a", "COMPANY"),
                           (5, 14, "Bio tests", "fake_b", "DRUG")]


def test_merge_rejects_an_unknown_rule():
    with pytest.raises(ValueError, match="span_merge"):
        _merge_model_hits([(0, {"start": 0, "end": 4, "ner_model": "a"}),
                           (1, {"start": 0, "end": 4, "ner_model": "b"})], "nearest", "vote")


# --------------------------------------------------------------- OTHER (§3)

def _other_bundle():
    prior = {"evidence_weights": {"spacy": {"subtype_prior": {"value": 1.0, "lineage": "bootstrap"}}}}
    return native_bundle(
        ontology={"COMPANY": {**prior, "model_label": "company"}, "SPONSOR_CODE": {"anchors": []},
                  "CONDITION": {**prior, "model_label": "condition"}},
        tiers={"ORG": ["COMPANY"], "OTHER": ["SPONSOR_CODE"], "DISEASE": ["CONDITION"]},
        ner_models={"label_map": {"DISEASE": "DISEASE"}})   # a parent beyond spaCy's own is legal where the map derives it


def test_other_has_no_projection_row():
    proj = _other_bundle().ontology.label_projection
    assert "OTHER" not in proj
    assert proj == {"ORG": (("COMPANY", 1.0),), "DISEASE": (("CONDITION", 1.0),)}


def test_other_subtypes_are_never_gliner_labels():
    from kgspin_core.execution._gliner_labels import label_plan
    plan = label_plan(_other_bundle())
    assert set(plan.type_of.values()) == {"COMPANY", "CONDITION"}
    seat = label_plan(_other_bundle(), types=["SPONSOR_CODE", "COMPANY"])
    assert list(seat.labels) == ["company"]


def test_other_subtypes_receive_zero_ner_votes(two_models):
    """Even a model hit on a sponsor code casts nothing for an OTHER sub-type:
    no label can map to OTHER, and OTHER has no projection row to reach it."""
    proj_with_other = dict(_other_bundle().ontology.label_projection)
    binding, _ = two_models("vote")
    with binding:
        hits = _spacy_extract_entities(TEXT, proj_with_other, span_merge="exact_longest")
    assert all(h["spacy_type"] != "SPONSOR_CODE" for h in hits)
    assert {h["spacy_type"] for h in hits} == {"COMPANY", "CONDITION"}


def test_an_other_subtype_may_not_declare_a_label():
    """An OTHER sub-type is never asked for, so a label on one is refused; a type with no label is not asked about."""
    from kgspin_core.execution._gliner_labels import label_plan
    from kgspin_core.flow.native_bundle import MalformedArtifact

    def make(sponsor_label=None):
        return native_bundle(
            ontology={"COMPANY": {"model_label": "company"}, "PERSON": {},
                      "SPONSOR_CODE": ({"model_label": sponsor_label} if sponsor_label else {})},
            tiers={"ORG": ["COMPANY"], "PERSON": ["PERSON"], "OTHER": ["SPONSOR_CODE"]})

    assert make().gliner_model_labels == {"COMPANY": "company"}
    assert list(label_plan(make()).labels) == ["company"]
    with pytest.raises(MalformedArtifact, match="OTHER sub-type"):
        make("sponsor code")


@pytest.mark.parametrize("key, value", [("gliner_label_mode", "plain_set"), ("gliner_label_aliases", {"COMPANY": ["firm"]})])
def test_a_bundle_that_still_writes_the_old_label_settings_is_refused(key, value):
    from kgspin_core.flow.native_bundle import MalformedArtifact
    with pytest.raises(MalformedArtifact, match=key):
        native_bundle(ontology={"COMPANY": {"model_label": "company"}}, tiers={"ORG": ["COMPANY"]}, **{key: value})
