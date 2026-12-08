"""the guards the rebase resolution added.

taught `evidence_model_ner` to BIRTH a candidate from a
model hit no candidate carries (`birth_components`). Main meanwhile placed hits BY
POSITION (ADR-106) and EXCLUDED a hit cast on a sub-span of the candidate mention
it overlaps (ADR-107, `span_mismatch`). Both return "no candidate" from `_attach`.
The resolution keeps both sides: only a hit that overlaps NO candidate mention may
birth; an excluded hit stays its candidate's mention. And a model-born candidate's
counted vote is in the ADR-107 attribution like any other candidate's.

MUST-FAIL: with the `_att["counted"]` gate removed, the sub-span hits below each
birth a candidate of their own ("Holdings", "Holdings Inc.", "Acme Holdings").
"""

from __future__ import annotations

import pytest

from .test_fan_out_restore_20260927 import _cands, _events, _flow, _run

DOC = (
    "Acme Holdings Inc. sells the iPhone 16 Pro worldwide. "
    "Nothing of note happened here at all. "
    "Nothing of note happened here either."
)


def _fake_spacy(text, _label_map):
    out = []
    for surface, t in (("Holdings Inc.", "COMPANY"), ("Holdings", "COMPANY"),
                       ("Acme Holdings", "COMPANY"),
                       ("iPhone 16 Pro", "COMMERCIAL_OFFERING")):
        at = text.find(surface)
        if at >= 0:
            out.append({"text": surface, "start": at, "end": at + len(surface),
                        "spacy_type": t})
    return out


@pytest.fixture
def fake_spacy(monkeypatch):
    monkeypatch.setattr("kgspin_core.execution.ner.spacy._spacy_extract_entities", _fake_spacy)


def test_a_hit_excluded_on_the_candidate_it_overlaps_never_births(tmp_path, fake_spacy):
    st = _run(_flow(tmp_path, "rb_excluded", scan={"fan_window": 0},
                    ner={"birth_components": ["spacy"]}), DOC, "rb0")
    cands = _cands(st)
    for sub in ("holdings", "holdings inc", "acme holdings"):
        assert sub not in cands, f"sub-span hit {sub!r} was born as its own candidate"
    doc_total = [e for e in _events(st, "vote_attribution")
                 if e["inputs"].get("scope") == "document"]
    assert doc_total[0]["inputs"]["totals"]["span_mismatch"] == 3
    birth = [e for e in _events(st, "model_detection", step="evidence_model_ner")
             if e["inputs"].get("reason_code") == "model_birth"][0]["inputs"]
    assert birth["born"] == 1 and birth["born_surfaces"] == ["iPhone 16 Pro"]


def test_a_model_born_candidate_is_in_the_vote_attribution(tmp_path, fake_spacy):
    st = _run(_flow(tmp_path, "rb_attr", scan={"fan_window": 0},
                    ner={"birth_components": ["spacy"]}), DOC, "rb1")
    born = _cands(st)["iphone 16 pro"]
    per_obj = [e for e in _events(st, "vote_attribution")
               if e.get("object_id") == born.object_id]
    assert len(per_obj) == 1 and per_obj[0]["inputs"]["counted"] == 1


def test_birth_components_absent_leaves_the_attribution_as_main_has_it(tmp_path, fake_spacy):
    st = _run(_flow(tmp_path, "rb_absent", scan={"fan_window": 0}), DOC, "rb2")
    assert "iphone 16 pro" not in _cands(st)
    assert not [e for e in _events(st, "model_detection")
                if e["inputs"].get("reason_code") == "model_birth"]
    doc_total = [e for e in _events(st, "vote_attribution")
                 if e["inputs"].get("scope") == "document"]
    assert doc_total[0]["inputs"]["totals"]["span_mismatch"] == 3
