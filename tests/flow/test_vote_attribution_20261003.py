"""ADR-107 (draft), part 1:
SPAN-ATTRIBUTED VOTES. Identity stays by cluster (ADR-106); a detector vote
COUNTS toward an object only when the span it was cast on is that object's
name-core span at that occurrence.

MUST-FAILs (red at d5481187f on assertion, green here):
  (a) "the NVIDIA H100 is the best product": spaCy COMPANY on the full span does
      not count toward H100 (it counts for the lead, `compound_to_lead`);
  (b) "GIGABYTE AI TOP ATOM": the product's typing excludes the full-span
      COMPANY vote;
  (S) a sub-span vote does not flow UP into the container ("Nova Phi" inside
      "Kestrel Nova Phi");
  (F) fan-out: a model hit on a sub-span of a candidate mention is that
      candidate's mention (identity, condition 1) but its vote is excluded.
GUARDS (green at base and here — no recall loss for boundary variants):
  (c) a vote on an exact variant (same name core under DECLARED decorations)
      still counts;
  (P) the compound owner is a POLICY READ with a default: a declared
      remainder-retaining policy keeps the compound's vote on the product.
MODEL-FREE: detectors are recorders; lorem / public-product names only.
"""

from __future__ import annotations

import pytest

from tests.flow.test_positional_mention_index_20261002 import (  # type: ignore
    _detect6, _families, _need_gliner)


def _va_events(st, object_id=None):
    return [e for e in st.signals.events if e.mechanism == "vote_attribution"
            and (object_id is None or e.object_id == object_id)]


def test_MUSTFAIL_a_full_span_company_vote_does_not_type_the_product(monkeypatch):
    doc = "Lorem ipsum. We think the NVIDIA H100 is the best product.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      spacy_hits=[("NVIDIA H100", "COMPANY")],
                      gliner_hits=[("NVIDIA H100", "COMMERCIAL_OFFERING", 0.85),
                                   ("NVIDIA", "COMPANY", 0.9)])
    _need_gliner(by, st)
    assert {"nvidia", "h100"} <= set(by), sorted(by)
    assert ("spacy", "COMPANY") not in _families(by["h100"]), _families(by["h100"])
    # the default surface policy: the compound's votes count for the lead
    assert ("spacy", "COMPANY") in _families(by["nvidia"])
    ev = _va_events(st, by["h100"].object_id)
    assert ev and ev[0].inputs["excluded_by_reason"].get("compound_to_lead", 0) >= 1
    assert all(v["counted_on"] == "nvidia" for v in ev[0].inputs["excluded_votes"]
               if v["reason"] == "compound_to_lead")


def test_MUSTFAIL_b_gigabyte_ai_top_atom_excludes_the_full_span_company_vote(monkeypatch):
    doc = "Lorem ipsum. The GIGABYTE AI TOP ATOM desktop ships to lorem labs.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      spacy_hits=[("GIGABYTE AI TOP ATOM", "COMPANY")],
                      gliner_hits=[("GIGABYTE AI TOP ATOM", "COMMERCIAL_OFFERING", 0.8),
                                   ("GIGABYTE", "COMPANY", 0.9)])
    _need_gliner(by, st)
    assert {"gigabyte", "ai top atom"} <= set(by), sorted(by)
    assert not [m for m in by["ai top atom"].markers if m.type_name == "COMPANY"], \
        _families(by["ai top atom"])
    assert ("gliner", "COMPANY") in _families(by["gigabyte"])


def test_MUSTFAIL_S_a_sub_span_vote_does_not_flow_up_into_the_container(monkeypatch):
    doc = "Lorem ipsum. The Kestrel Nova Phi accelerator ships in lorem servers.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      spacy_hits=[("Kestrel Nova Phi", "COMMERCIAL_OFFERING")],
                      gliner_hits=[("Nova Phi", "COMPANY", 0.8)])
    _need_gliner(by, st)
    assert "kestrel nova phi" in by and "nova phi" not in by, sorted(by)
    assert ("gliner", "COMPANY") not in _families(by["kestrel nova phi"])
    assert "Nova Phi" in by["kestrel nova phi"].attributes["aliases"], "identity unchanged"
    ev = _va_events(st, by["kestrel nova phi"].object_id)
    assert ev and ev[0].inputs["excluded_by_reason"] == {"span_mismatch": 1}


def test_MUSTFAIL_F_fan_out_sub_span_hit_is_the_mention_but_its_vote_is_excluded():
    from kgspin_core.algebra import MarkerArray, TypedObject  # type: ignore
    from kgspin_core.flow.spine_bindings import _attach_hit, _candidate_mention_index

    text = "Lorem. The Kestrel Nova line shipped."
    at = text.index("Kestrel Nova")
    x = TypedObject(object_id="default:kestrel nova", markers=MarkerArray(),
                    attributes={"surface": "Kestrel Nova", "span": (at, at + 12),
                                "all_spans": [(at, at + 12)]})
    ix = _candidate_mention_index([x])
    counts = {"position": 0, "overlap_over_surface": 0, "identity": 0, "unplaced": 0}
    sent = {"start": 0, "text": text, "index": 0}
    out: dict = {}
    hit = {"text": "Nova", "start": at + 8, "end": at + 12}
    assert _attach_hit(ix, {"kestrel nova": x}, text, sent, hit, counts, out=out) is x
    assert out["counted"] is False and out["reason"] == "span_mismatch"
    assert out["cast_span"] == (at + 8, at + 12)
    out2: dict = {}
    same = {"text": "Kestrel Nova", "start": at, "end": at + 12}
    assert _attach_hit(ix, {"kestrel nova": x}, text, sent, same, counts, out=out2) is x
    assert out2["counted"] is True


def test_c_an_exact_variant_vote_still_counts(monkeypatch):
    """GUARD: "Dr. Smith" / "Smith, CEO" / "Dr. Smith, CEO" decompose (declared
    honorific + role) to ONE core, so every family's vote counts — no recall
    loss for boundary variants — and each counted marker carries its span."""
    doc = "Lorem ipsum dolor. Yesterday Dr. Smith, CEO, spoke to the board.\n"
    st, by = _detect6(monkeypatch, doc=doc, spacy_hits=[("Dr. Smith", "PERSON")],
                      gliner_hits=[("Smith, CEO", "PERSON", 0.8), ("Dr. Smith, CEO", "PERSON", 0.7)])
    _need_gliner(by, st)
    obj = by["smith"]
    fams = _families(obj)
    assert ("spacy", "PERSON") in fams and fams.count(("gliner", "PERSON")) == 2, fams
    span_votes = [m for m in obj.markers if m.family in ("spacy", "gliner")]
    assert all(m.cast_span is not None for m in span_votes)
    assert {doc[m.cast_span[0]:m.cast_span[1]] for m in span_votes} == \
        {"Dr. Smith", "Smith, CEO", "Dr. Smith, CEO"}
    ev = _va_events(st, obj.object_id)
    assert ev and ev[0].inputs["excluded"] == 0


def test_P_compound_owner_is_a_policy_read_with_a_default(monkeypatch):
    from kgspin_core.execution import _vote_attribution as VA
    import kgspin_core.flow.spine_bindings as S
    assert VA.compound_owner("COMMERCIAL_OFFERING") == VA.DEFAULT_COMPOUND_OWNER == "lead"
    assert VA.compound_owner("T", lambda t: None) == "lead"
    assert VA.compound_owner("T", lambda t: "remainder") == "remainder"
    # a declared remainder-retaining policy keeps the compound's vote on the
    # product: the schema slot replaces the default with no engine change
    monkeypatch.setattr(S, "_compound_policy_reader", lambda dctx: (lambda t: "remainder"))
    doc = "Lorem ipsum. We think the NVIDIA H100 is the best product.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      gliner_hits=[("NVIDIA H100", "COMMERCIAL_OFFERING", 0.85),
                                   ("NVIDIA", "COMPANY", 0.9)])
    _need_gliner(by, st)
    assert ("gliner", "COMMERCIAL_OFFERING") in _families(by["h100"])


def test_cast_span_is_ledgered_only_when_set_and_not_part_of_equality():
    from kgspin_core.algebra.markers import EvidenceMarker
    a = EvidenceMarker(source_id="spacy", family="spacy", type_name="T", raw_score=0.5)
    b = EvidenceMarker(source_id="spacy", family="spacy", type_name="T", raw_score=0.5,
                       cast_span=(3, 9))
    assert a == b
    assert "cast_span" not in a.to_ledger() and b.to_ledger()["cast_span"] == [3, 9]


def test_document_summary_counts_by_type(monkeypatch):
    doc = "Lorem ipsum. We think the NVIDIA H100 is the best product.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      spacy_hits=[("NVIDIA H100", "COMPANY")],
                      gliner_hits=[("NVIDIA H100", "COMMERCIAL_OFFERING", 0.85),
                                   ("NVIDIA", "COMPANY", 0.9)])
    _need_gliner(by, st)
    summ = [e for e in _va_events(st) if e.inputs.get("scope") == "document"]
    assert len(summ) == 1
    t = summ[0].inputs["totals"]
    assert t["compound_to_lead"] == 2 and t["counted"] >= 3, t
