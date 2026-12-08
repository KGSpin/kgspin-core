"""PRD-139 T8 (gate G2) — a flag-on run's output through the mention contract.

The plan's three consumers, on the fan-out and discovery probe outputs (invented
names, the T5 harness):

* core's ``master_binding.export.binding_export`` (the §1.4 export of a run);
* kgspin-interface's record models (``ExtractedEntity`` with ``TypingVerdict
  .active_families``, ``ExtractedRelationship``; ``extra="ignore"``) and
  ``graph_store.MentionOccurrence`` (``extra="forbid"``);
* kgspin-loom's incidence gate — checked OUTSIDE core (core may not import loom;
  ``docs/architecture/lane-rules.txt``); its result is in ``contract-check.md``.

Checks: the nested mentions survive (host and master head, the head's span inside
the host's); the open family string ``embedded_master`` passes; the host -> master
link is carried (as the claim's edge) and needs no new field.
"""

from __future__ import annotations

import pytest

from kgspin_interface.extraction_record import (
    EntityMention, ExtractedEntity, ExtractedRelationship, TypingVerdict)
from kgspin_interface.graph_store import MentionOccurrence, MentionVoteProvenance, SourceSpan

from kgspin_core.master_binding.export import binding_export

from tests.flow.test_prd139_embedded_master_flow import (
    FLOWS, INSIDE_MASTER, INSIDE_TEXT, artifact, candidates, rels, run)

HOST, HEAD = "Velmora Quill 7 Pro", "Velmora"


@pytest.fixture(scope="module", params=FLOWS)
def flag_on(request):
    st = run(request.param, artifact(naked=1.0, cell=1.0), master=INSIDE_MASTER,
             text=INSIDE_TEXT)
    admitted = {o.attributes.get("surface"): o for o in st.get("admitted_entity")}
    assert HOST in admitted and HEAD in admitted, sorted(admitted)
    return request.param, st, admitted


def _inside(inner, outer):
    return outer[0] <= inner[0] and inner[1] <= outer[1] and tuple(inner) != tuple(outer)


def test_g2_binding_export_keeps_the_nested_mentions(flag_on):
    _name, st, admitted = flag_on
    export = binding_export(st)
    mentions = export["entity_mentions"]
    host_spans = [(m["char_start"], m["char_end"]) for m in mentions[admitted[HOST].object_id]]
    head_spans = [(m["char_start"], m["char_end"]) for m in mentions[admitted[HEAD].object_id]]
    assert host_spans and head_spans
    assert any(_inside(h, o) for h in head_spans for o in host_spans)


def test_g2_the_open_family_string_passes_the_record(flag_on):
    _name, _st, admitted = flag_on
    host = admitted[HOST]
    families = tuple(sorted({m.family for m in host.markers}))
    assert "embedded_master" in families
    a, b = host.attributes["span"]
    ent = ExtractedEntity(
        id=host.object_id, surface=HOST, entity_type=host.verdict.type_name,
        typing_verdict=TypingVerdict(state_label=host.verdict.state_label,
                                     active_families=families),
        mentions=(EntityMention(span=SourceSpan(char_start=a, char_end=b)),))
    assert "embedded_master" in ent.typing_verdict.active_families
    occ = MentionOccurrence(
        surface=HOST, span=SourceSpan(char_start=a, char_end=b),
        entity_type=host.verdict.type_name,
        vote_provenance=MentionVoteProvenance(
            typing_sources=("typing_source:embedded_master:COMMERCIAL_OFFERING@1.0",)))
    assert occ.vote_provenance.typing_sources


def test_g2_the_host_master_link_is_the_claims_edge(flag_on):
    _name, st, admitted = flag_on
    (edge,) = [r for r in rels(st, "offers") if r["object"] == admitted[HOST].object_id]
    assert edge["subject"] == admitted[HEAD].object_id
    # RE-PINNED 2026-11-11 (ADR-106 Amendment 4): the head is settled by its master-data
    # vote before the collapse, so on discovery the type-signature producer forms this edge first and the claim
    # raises its support — the link is the same edge, with the claim among its producers; on fan-out the claim
    # still forms it and carries its detail
    assert "embedded_master" in (edge.get("producers") or {})
    claim = edge.get("embedded_master") or {}
    if claim:
        assert claim["master_id"] == "M-VEL"
    rec = ExtractedRelationship(
        id="e1", subject_id=edge["subject"], predicate=edge["predicate"],
        object_id=edge["object"], confidence=edge["confidence"],
        metadata={"formation": edge["formation"],
                  "embedded_master_master_id": claim.get("master_id", "M-VEL")})
    # the link itself is the edge's endpoints; the claim's detail rides in the
    # open metadata map when a producer maps it, and an unmapped key is dropped
    # silently (extra="ignore") rather than refused
    assert rec.metadata["formation"] == edge["formation"]
    dropped = ExtractedRelationship(id="e2", subject_id=edge["subject"],
                                    predicate=edge["predicate"], object_id=edge["object"],
                                    embedded_master=claim or {"master_id": "M-VEL"})
    assert not hasattr(dropped, "embedded_master")
