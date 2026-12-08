"""BUG-977, extended: every sentence map PLACES a candidate by its recorded spans AND its
standalone detector hits.

The first BUG-977 change made the seat sites read ``hit_spans``, but the sentence maps that decide which candidates a
sentence holds (the GLiREL proposer, discover, the trigger, claim_spans, the binder) placed a candidate by its
recorded ``all_spans`` only. Under ``first_per_chunk`` the inventory records a name once, at its earliest hit, so a
name the detector hit again in a later sentence ("Brassvane is the registrant ... Brassvane competes with Alder
Corporation, ...") was never offered there, and GLiREL proposed nothing for it.
"""
from __future__ import annotations

import inspect

import kgspin_core.flow.spine_bindings as SB
from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.objects import TypedObject

TEXT = "Brassvane is the registrant. Brassvane competes with Alder Corporation."
SENTS = [{"index": 0, "start": 0, "end": 28, "text": TEXT[:28]},
         {"index": 1, "start": 29, "end": len(TEXT), "text": TEXT[29:]}]


def _obj(key, surface, all_spans, hit_spans=()):
    attrs = {"surface": surface, "all_spans": [list(s) for s in all_spans]}
    if hit_spans:
        attrs["hit_spans"] = [list(s) for s in hit_spans]
    return TypedObject(key, MarkerArray(), attributes=attrs)


def test_placement_spans_merge_the_inventory_and_the_hits_once_each():
    o = _obj("default:brassvane", "Brassvane", [(0, 9)], [(0, 9), (29, 38)])
    assert SB._placement_spans(o) == [(0, 9), (29, 38)]
    assert SB._placement_spans(_obj("default:x", "X", [(3, 4)])) == [(3, 4)]          # no hits: the inventory alone


def test_glirel_offers_a_name_in_the_sentence_where_the_detector_hit_it_again():
    brass = _obj("default:brassvane", "Brassvane", [(0, 9)], [(0, 9), (29, 38)])
    alder = _obj("default:alder corporation", "Alder Corporation", [(53, 70)], [(53, 70)])
    placed = SB._relation_model_in_sentence([brass, alder], SENTS)
    assert [o.object_id for o in placed[1]] == ["default:brassvane", "default:alder corporation"]
    assert [o.object_id for o in placed[0]] == ["default:brassvane"]


def test_a_candidate_is_offered_once_per_sentence():
    o = _obj("default:brassvane", "Brassvane", [(29, 38)], [(29, 38), (40, 49)])
    assert [x.object_id for x in SB._relation_model_in_sentence([o], SENTS)[1]] == ["default:brassvane"]


def test_every_sentence_map_places_through_the_same_rule():
    for fn in (SB.discover_relationship_candidates, SB.extract_relationships_trigger, SB.claim_spans,
               SB.bind_relationships):
        assert "_placement_spans(obj)" in inspect.getsource(fn), fn.__name__
    assert "_relation_model_in_sentence(" in inspect.getsource(SB._relation_model_propose)
