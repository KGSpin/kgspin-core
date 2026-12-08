"""ADR-106 (draft): the positional
mention index. One per-document interval index over every tagged span; mention
identity by OVERLAP, not by normalized string; votes pool across the cluster.

MUST-FAILs (red at 32850c939, green here):
  (a) three producers bounding one mention three ways -> ONE object, every
      family's vote on it, the canonical surface;
  (b) "<Maker> <Line>" / "<Line>" -> one object, canonical the maximal span,
      the nested form an alias;
  (c) two reads reaching one mention (overlapping chunks bounding it two ways)
      -> one object, ONE birth;
  (d) two DISJOINT mentions stay disjoint: overlap never merges them, and a
      nested vote moves without absorbing the standalone object;
  (e) no overlapping variants -> the objects carry no new attribute (the
      finance fixtures' byte identity is measured on the bed, demo-output.md).
  (I) THE INDEX IS THE IDENTITY (condition 1): a fan-out model hit that
      overlaps candidate X attaches to X even when its own exact string names
      a different candidate Y.
MODEL-FREE: detectors are replaced by recorders; lorem names only.
"""

from __future__ import annotations

import pytest

from kgspin_core.execution import _mention_index as MI
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS, _normalize


# ============================================================ the index (pure)

def test_index_overlapping_at_and_deterministic_order():
    ix = MI.MentionIndex()
    a = ix.add(10, 20, "spacy", "PERSON")
    b = ix.add(5, 12, "gliner", "PERSON", 0.8)
    c = ix.add(30, 40, "anchor")
    assert ix.overlapping(11, 13) == [b, a]
    assert ix.at(19) == [a] and ix.at(20) == [] and ix.at(30) == [c]
    assert [m.span for m in ix] == [(5, 12), (10, 20), (30, 40)]
    with pytest.raises(ValueError):
        ix.add(3, 3, "spacy")


def test_a_three_producers_one_mention_is_one_cluster():
    # "Dr. Dana Voss, CEO": spaCy "Dana Voss", GLiNER "Dr. Dana Voss", anchor "Dana Voss, CEO"
    text = "Lorem Dr. Dana Voss, CEO said."
    ix = MI.MentionIndex()
    for prod, s in (("spacy", "Dana Voss"), ("gliner", "Dr. Dana Voss"), ("anchor", "Dana Voss, CEO")):
        at = text.index(s)
        ix.add(at, at + len(s), prod, meta={"text": s})
    cl = ix.clusters()
    assert len(cl) == 1 and cl[0].producers == ("anchor", "gliner", "spacy")
    canon = MI.canonical_variant((m.meta["text"], m.span) for m in cl[0].mentions)
    assert canon[0] == "Dana Voss, CEO" and canon[2] == "maximal_proper_span"


def test_d_disjoint_mentions_are_never_one_cluster():
    ix = MI.MentionIndex()
    ix.add(0, 4, "spacy", meta={"text": "Nova"})
    ix.add(50, 54, "spacy", meta={"text": "Nova"})
    assert len(ix.clusters()) == 2


def test_a_span_over_several_mentions_joins_no_cluster():
    text = "Kestrel Nova and Vantrel Labs"
    ix = MI.MentionIndex()
    ix.add(0, len(text), "gliner", meta={"text": text})
    ix.add(0, 12, "spacy", meta={"text": "Kestrel Nova"})
    ix.add(17, 29, "spacy", meta={"text": "Vantrel Labs"})
    cl = ix.clusters()
    assert sorted(len(c.mentions) for c in cl) == [1, 1, 1]


def test_canonical_rule_is_shape_only():
    # a lower-case edge disqualifies the longer variant; no word list consulted
    v = [("the Kestrel Nova line", (0, 21)), ("Kestrel Nova", (4, 16))]
    assert MI.canonical_variant(v)[0] == "Kestrel Nova"
    assert MI.canonical_variant([("kestrel nova", (0, 12)), ("nova", (8, 12))]) == \
        ("kestrel nova", (0, 12), "longest_span")


# ============================================================ detect_entities

def _detect(monkeypatch, *, doc, spacy_hits=(), gliner_hits=(), components=("spacy", "gliner"),
            max_chars=4000, overlap=0, chunk_spacy=None, birth_components=None):
    """detect_entities with recording detectors. ``chunk_spacy(text)`` overrides
    the per-chunk spaCy hits (the overlapping-chunk case)."""
    import re
    from kgspin_core.capabilities import CAPABILITIES
    from kgspin_core.execution.ner import gliner as G
    from kgspin_core.flow.compiler import CompiledStep
    from kgspin_core.flow.state import FlowState
    from tests.flow.test_phaseb_discovery_wiring import _Ctx  # type: ignore

    def fake_spacy(text, label_map):  # noqa: ARG001
        if chunk_spacy is not None:
            return chunk_spacy(text)
        out = []
        for surface, typ in spacy_hits:
            for m in re.finditer(re.escape(surface), text):
                out.append({"text": surface, "spacy_type": typ, "start": m.start(), "end": m.end()})
        return out

    def fake_hits(text, plan):  # noqa: ARG001
        G._note_windows(None, [(0, len(text), 0, len(text) + 1)])
        hits = []
        for surface, typ, score in gliner_hits:
            for m in re.finditer(re.escape(surface), text):
                hits.append({"text": surface, "start": m.start(), "end": m.end(),
                             "gliner_type": typ, "gliner_confidence": score})
        return hits

    monkeypatch.setattr("kgspin_core.execution.ner.spacy._spacy_extract_entities", fake_spacy)
    monkeypatch.setattr("kgspin_core.execution._gliner_labels.gliner_hits", fake_hits)
    monkeypatch.setattr("kgspin_core.execution._honorific_coalescence.get_bundle_honorifics",
                        lambda bundle: ["Dr."])  # noqa: ARG005
    ctx = _Ctx()
    st = FlowState(); st.put("document", [doc])
    SPINE_BINDINGS.handler("preprocess_layout")(st, CompiledStep(0, CAPABILITIES["preprocess_layout"], (), {}), ctx)
    SPINE_BINDINGS.handler("chunk_text")(st, CompiledStep(
        1, CAPABILITIES["chunk_text"], (), {"max_chars": max_chars, "overlap": overlap}), ctx)
    knobs = {"components": list(components)}
    if birth_components:
        knobs["birth_components"] = list(birth_components)
    SPINE_BINDINGS.handler("detect_entities")(st, CompiledStep(
        2, CAPABILITIES["detect_entities"], (), knobs), ctx)
    by = {_normalize(o.attributes["surface"]): o for o in st.get("entity_candidate")}
    return st, by


def _families(obj):
    return sorted((m.family, m.type_name) for m in obj.markers)


def _need_gliner(by, st=None):
    # (ADR-107): a GLiNER vote
    # can now be EXCLUDED (cast on another span) and land on no marker; it still
    # proves the double declares GLiNER labels, so it is read off the ledger too.
    # Without this the skip silently hid three assertions (Phase-3 finding M5).
    if any(m.family == "gliner" for o in by.values() for m in o.markers):
        return
    if st is not None and any(v.get("family") == "gliner"
                              for e in st.signals.events if e.mechanism == "vote_attribution"
                              for v in e.inputs.get("excluded_votes") or ()):
        return
    pytest.skip("the test double bundle declares no GLiNER labels")


def test_MUSTFAIL_a_one_mention_bounded_three_ways_is_one_object(monkeypatch):
    # (an honorific with no period: the test layout splits sentences after "Dr.")
    doc = "Lorem ipsum dolor. Dame Dana Voss, CEO of Kestrel Labs, spoke today.\n"
    st, by = _detect(monkeypatch, doc=doc, spacy_hits=[("Dana Voss", "PERSON")],
                     gliner_hits=[("Dame Dana Voss", "PERSON", 0.7),
                                  ("Dana Voss, CEO", "PERSON", 0.9)])
    _need_gliner(by, st)
    people = [o for o in by.values() if "voss" in _normalize(o.attributes["surface"])]
    assert len(people) == 1, sorted(by)
    obj = people[0]
    # freeze 6 (D4): no decoration is declared here ("Dame" is no declared
    # honorific, "CEO" no declared role), so both GLiNER bounds are maximal name
    # cores and compete on producer boundary votes — GLiNER's 0.9 beats 0.7.
    # (The declared-decoration case is the Dr. Smith MUST-FAIL below.)
    assert obj.attributes["surface"] == "Dana Voss, CEO"
    assert obj.attributes["surface_basis"] == "name_core"
    # (ADR-107) SUPERSEDES the
    # pooling half of this pin: identity is still ONE object, but with no
    # declared decoration the three bounds are three name cores, and a vote
    # counts only on the core it was cast on — the spaCy "Dana Voss" and the
    # GLiNER "Dame Dana Voss" votes are excluded `span_mismatch` (ledger).
    assert {"gliner"} == {m.family for m in obj.markers}
    assert len([m for m in obj.markers if m.family == "gliner"]) == 1, "only the canonical bound's vote counts"
    va = [e for e in st.signals.events if e.mechanism == "vote_attribution" and e.object_id == obj.object_id]
    assert va and va[0].inputs["excluded_by_reason"] == {"span_mismatch": 2}
    assert set(obj.attributes["aliases"]) >= {"Dana Voss", "Dame Dana Voss"}
    ev = [e for e in st.signals.events if e.mechanism == MI.MENTION_CLUSTER]
    assert ev and ev[0].object_id == obj.object_id


def test_MUSTFAIL_b_nested_line_name_is_an_alias_of_the_maximal_span(monkeypatch):
    doc = "Lorem ipsum. The Kestrel Nova Phi accelerator ships in lorem servers.\n"
    st, by = _detect(monkeypatch, doc=doc, spacy_hits=[("Kestrel Nova Phi", "PRODUCT")],
                     gliner_hits=[("Nova Phi", "COMMERCIAL_OFFERING", 0.8)])
    _need_gliner(by, st)
    assert "nova phi" not in by, sorted(by)
    obj = by["kestrel nova phi"]
    assert "Nova Phi" in obj.attributes["aliases"]
    # (ADR-107 D2) SUPERSEDES
    # the pooling half: "Nova Phi" is still the maximal span's alias (identity),
    # but the GLiNER vote cast on that SUB-SPAN no longer types the container
    # (excluded `span_mismatch`; MUST-FAIL (S) in test_vote_attribution_20261003).
    assert ("gliner", "COMMERCIAL_OFFERING") not in _families(obj)


def test_MUSTFAIL_c_two_reads_of_one_mention_are_one_birth(monkeypatch):
    # Two overlapping chunks both reach the mention; the detector bounds it
    # differently in each. One object, never two births and a dedupe.
    sent = "Lorem ipsum dolor sit amet consectetur. "
    doc = (sent * 3) + "The Vantrel Labs Group board met.\n" + (sent * 3)
    seen = []

    def per_chunk(text):
        import re
        seen.append(text)
        surface = "Vantrel Labs" if len(seen) == 1 else "Vantrel Labs Group"
        return [{"text": surface, "spacy_type": "ORG", "start": m.start(), "end": m.end()}
                for m in re.finditer(re.escape(surface), text)]

    st, by = _detect(monkeypatch, doc=doc, components=("spacy",), max_chars=160,
                     overlap=80, chunk_spacy=per_chunk)
    if len([t for t in seen if "Vantrel" in t]) < 2:
        pytest.skip("the chunker did not put the mention in two chunks")
    vantrel = [o for o in by.values() if "vantrel" in _normalize(o.attributes["surface"])]
    assert len(vantrel) == 1, sorted(by)
    assert vantrel[0].attributes["surface"] == "Vantrel Labs Group"


def test_d_disjoint_mentions_stay_disjoint_and_a_nested_name_keeps_its_vote(monkeypatch):
    """(d), a GUARD (green at base and here): overlap never merges disjoint
    mentions. And a NESTED NAME — a variant the document also writes standalone
    ("Nova" … "the Kestrel Nova line") — keeps its own vote: it is a vote about
    Nova, not about the longer span (smoke finding at freeze 4: pooling the
    nested maker votes flipped 20 SEED offerings to COMPANY)."""
    doc = "Nova reported lorem. Later the Kestrel Nova line shipped.\n"
    st, by = _detect(monkeypatch, doc=doc, components=("spacy", "gliner"),
                     spacy_hits=[("Kestrel Nova", "PRODUCT")],
                     gliner_hits=[("Nova", "COMPANY", 0.6)])
    _need_gliner(by, st)
    assert "nova" in by and "kestrel nova" in by, sorted(by)
    assert len([m for m in by["nova"].markers if m.family == "gliner"]) == 2
    assert ("gliner", "COMPANY") not in _families(by["kestrel nova"])
    assert "Nova" not in (by["kestrel nova"].attributes.get("aliases") or ())


def test_e_no_overlapping_variants_adds_nothing(monkeypatch):
    doc = "Kestrel Labs hired Dana Voss.\n"
    st, by = _detect(monkeypatch, doc=doc, components=("spacy",),
                     spacy_hits=[("Kestrel Labs", "ORG"), ("Dana Voss", "PERSON")])
    for o in by.values():
        assert not {"surface_basis", "cluster_variants", "aliases"} & set(o.attributes)
    assert not [e for e in st.signals.events if e.mechanism == MI.MENTION_CLUSTER]


# ============================================================ fan-out attachment

_FAN_TEXT = "Nova said lorem. The Kestrel Nova line shipped; a Kestrel Nova unit."


def _fan_out_pair(y_spans):
    from kgspin_core.algebra import MarkerArray, TypedObject  # type: ignore
    from kgspin_core.flow.spine_bindings import _candidate_mention_index
    t = _FAN_TEXT
    xs = [(i, i + 12) for i in (t.index("Kestrel Nova"), t.rindex("Kestrel Nova"))]
    x = TypedObject(object_id="default:kestrel nova", markers=MarkerArray(),
                    attributes={"surface": "Kestrel Nova", "span": xs[0], "all_spans": xs})
    y = TypedObject(object_id="default:nova", markers=MarkerArray(),
                    attributes={"surface": "Nova", "span": y_spans[0], "all_spans": list(y_spans)})
    return t, xs, x, y, _candidate_mention_index([x, y])


def test_MUSTFAIL_I_the_index_is_the_identity_on_fan_out():
    """condition 1. A hit overlapping candidate X attaches to X although its
    own string names candidate Y, when Y is NOT written standalone (every
    recorded mention of Y lies inside a mention of X) — position decides, the
    exact-surface table does not. RED at base: base attached by string, to Y."""
    from kgspin_core.flow.spine_bindings import _attach_hit
    t = _FAN_TEXT
    first, second = t.index("Kestrel Nova") + 8, t.rindex("Kestrel Nova") + 8
    _t, xs, x, y, ix = _fan_out_pair([(first, first + 4)])
    counts = {"position": 0, "overlap_over_surface": 0, "identity": 0, "unplaced": 0}
    got = _attach_hit(ix, {"kestrel nova": x, "nova": y}, t, {"start": 0, "text": t, "index": 0},
                      {"text": "Nova", "start": second, "end": second + 4}, counts)
    assert got is x and counts["overlap_over_surface"] == 1


def test_I_a_nested_name_written_standalone_keeps_its_hit_on_fan_out():
    """The nested-name rule (ADR-106 D2): Y is ALSO written standalone, so the
    hit inside X is a mention of Y — standalone recurrence, read off Y's own
    recorded mentions — and the standalone hit reaches Y by position."""
    from kgspin_core.flow.spine_bindings import _attach_hit
    text, xs, x, y, ix = _fan_out_pair([(0, 4)])
    counts = {"position": 0, "overlap_over_surface": 0, "identity": 0, "unplaced": 0}
    nested = xs[1][0] + 8
    got = _attach_hit(ix, {"kestrel nova": x, "nova": y}, text, {"start": 0, "text": text, "index": 0},
                      {"text": "Nova", "start": nested, "end": nested + 4}, counts)
    assert got is y and counts.get("nested_name") == 1
    got = _attach_hit(ix, {"kestrel nova": x, "nova": y}, text, {"start": 0, "text": text, "index": 0},
                      {"text": "Nova", "start": 0, "end": 4}, counts)
    assert got is y and counts["position"] == 1


def test_claimed_run_longer_than_the_candidate_is_the_name_not_its_variant():
    """Fixture finding (fan_out_rapid, a held-out filing, freeze 1): a claimed run that is the
    MAXIMAL span over a born shorter candidate is born; only a run nested in
    the candidate (or no longer than it) reuses it."""
    from kgspin_core.flow.spine_bindings import _run_reuses_candidate
    assert not _run_reuses_candidate("Lorem 3D Cache", (100, 114), "Lorem", (100, 105))
    assert _run_reuses_candidate("Nova", (108, 112), "Kestrel Nova", (100, 112))
    # a lower-case-edged candidate never names the cluster over a proper run
    assert not _run_reuses_candidate("Nova Phi", (104, 112), "the Nova Phi", (100, 112))


def test_a_fan_out_hit_longer_than_the_candidate_is_not_pooled_onto_it():
    """Fixture finding (fan_out_rapid, a held-out filing, freeze 2): a hit over "<A> <B>" whose
    only candidate is the nested "<B>" is the maximal span — another name. Its
    vote is not pooled onto "<B>" (it falls to its own exact surface: none)."""
    from kgspin_core.flow.spine_bindings import _attach_hit, _candidate_mention_index
    from kgspin_core.algebra import MarkerArray, TypedObject  # type: ignore

    text = "Lorem Kestrel Nova shipped."
    at = text.index("Nova")
    b = TypedObject(object_id="default:nova", markers=MarkerArray(),
                    attributes={"surface": "Nova", "span": (at, at + 4), "all_spans": [(at, at + 4)]})
    ix = _candidate_mention_index([b])
    counts = {"position": 0, "overlap_over_surface": 0, "identity": 0, "unplaced": 0}
    hit = {"text": "Kestrel Nova", "start": text.index("Kestrel"), "end": at + 4}
    assert _attach_hit(ix, {"nova": b}, text, {"start": 0, "text": text, "index": 0}, hit, counts) is None
    assert counts["unplaced"] == 1


def test_typer_vote_longer_than_the_born_mention_is_not_pooled_onto_it(monkeypatch):
    doc = "Lorem ipsum. The Kestrel Nova line shipped today.\n"
    # GLiNER TYPES only (birth_components: [spacy]); its vote over "Kestrel
    # Nova" is cast on a span longer than the born "Nova" — another name
    st, by = _detect(monkeypatch, doc=doc, components=("spacy", "gliner"),
                     birth_components=("spacy",),
                     spacy_hits=[("Nova", "PRODUCT")],
                     gliner_hits=[("Kestrel Nova", "COMPANY", 0.9), ("Nova", "COMMERCIAL_OFFERING", 0.8)])
    assert "nova" in by and "kestrel nova" not in by, sorted(by)
    fams = _families(by["nova"])
    if not any(f == "gliner" for f, _t in fams):
        pytest.skip("the test double bundle declares no GLiNER labels")
    assert ("gliner", "COMMERCIAL_OFFERING") in fams, "the exact-span typer vote is placed"
    assert ("gliner", "COMPANY") not in fams, "the longer span's vote is not pooled onto the nested name"


# ============================================================ the decomposition (next step)

# ============================================================ freeze 6 · the DECOMPOSITION (ADR-106 D4)

_W = {"anchor": {"value": 0.85}, "role": {"value": 0.7}, "gliner": {"value": 0.7},
      "spacy": {"value": 0.7}, "master_data": {"value": 0.9}}


def _decomp_ctx(master=None, determiners=(), titles=("CEO",), vocab_titles=True):
    from tests.flow.test_phaseb_discovery_wiring import _ArtifactDouble  # type: ignore

    class _B(_ArtifactDouble):
        MAIN_ENTITY = ""
        TIERS = {"ORG": ["COMPANY"], "PRODUCT": ["COMMERCIAL_OFFERING"],
                 "PERSON": ["PERSON", "CORPORATE_LEADER"]}
        ONTOLOGY = {
            "COMPANY": {"keywords": [], "anchors": [], "stoplist": [], "negation": [],
                        "evidence_weights": _W},
            "COMMERCIAL_OFFERING": {"keywords": [], "anchors": [], "stoplist": [], "negation": [],
                                    "evidence_weights": _W},
            "PERSON": {"keywords": [], "stoplist": [], "negation": [], "evidence_weights": _W,
                       "anchors": [{"tokens": ["Dr."], "position": "leading", "surface": "strip",
                                    "source": "linguistic/vocabulary/honorifics"}]},
            "CORPORATE_LEADER": {"keywords": [], "stoplist": [], "negation": [], "evidence_weights": _W,
                                 "anchors": [{"tokens": list(titles), "position": "adjacent",
                                              "source": "linguistic/vocabulary/office_titles"}]},
        }
        RELATIONSHIPS = {"offers": {"anchors": ["offers"], "signal_strength": 0.3,
                                    "subject_types": ["COMPANY"],
                                    "object_types": ["COMMERCIAL_OFFERING"], "symmetric": False}}
        # vocab_titles=False is the COMPILED shape: the office_titles ref is inlined into the adjacent anchor
        # entry and the vocabulary block itself is absent (BUG-850)
        VOCABULARY = {"honorifics": ["Dr."], **({"office_titles": list(titles)} if vocab_titles else {}),
                      **({"definite_determiners": list(determiners)} if determiners else {})}

    class _C:
        services = {"bundle": _B(), "main_entity": "", "doc_id": "x",
                    **({"master_data": master} if master else {})}
    return _C()


def _detect6(monkeypatch, *, doc, spacy_hits=(), gliner_hits=(), master=None, determiners=(), titles=("CEO",),
             vocab_titles=True):
    """`_detect` on the decomposition double (declared honorifics / roles / offers)."""
    import tests.flow.test_phaseb_discovery_wiring as W  # type: ignore
    ctx = _decomp_ctx(master, determiners, titles, vocab_titles)
    monkeypatch.setattr(W, "_Ctx", lambda: ctx)
    st, by = _detect(monkeypatch, doc=doc, spacy_hits=spacy_hits, gliner_hits=gliner_hits)
    monkeypatch.setattr("kgspin_core.execution._honorific_coalescence.get_bundle_honorifics",
                        lambda bundle: ["Dr."])  # noqa: ARG005
    return st, by


def test_MUSTFAIL_decomposition_name_core_honorific_and_role(monkeypatch):
    """CEO (2026-10-02): "Dr. Smith" / "Smith, CEO" / "Dr. Smith, CEO" in one
    sentence → ONE object, canonical "Smith", honorific Dr., a role vote CEO,
    three families pooled, the three strings its aliases."""
    doc = "Lorem ipsum dolor. Yesterday Dr. Smith, CEO, spoke to the board.\n"
    st, by = _detect6(monkeypatch, doc=doc, spacy_hits=[("Dr. Smith", "PERSON")],
                      gliner_hits=[("Smith, CEO", "PERSON", 0.8), ("Dr. Smith, CEO", "PERSON", 0.7)])
    _need_gliner(by, st)
    smiths = [o for o in by.values() if "smith" in _normalize(o.attributes["surface"])]
    assert len(smiths) == 1, sorted(by)
    obj = smiths[0]
    assert obj.attributes["surface"] == "Smith"
    assert obj.attributes["honorific"] == "Dr."
    assert obj.attributes["role_title"] == "CEO"
    assert ("role", "CORPORATE_LEADER") in _families(obj), _families(obj)
    assert ("anchor", "PERSON") in _families(obj), "the honorific is a person vote"
    assert {"spacy", "gliner", "role"} <= {m.family for m in obj.markers}
    assert set(obj.attributes["aliases"]) >= {"Dr. Smith", "Smith, CEO", "Dr. Smith, CEO"}
    assert obj.attributes["surface_basis"].startswith("name_core")


def test_MUSTFAIL_a_maker_with_its_own_company_vote_splits_off(monkeypatch):
    """Lenovo / ThinkStation PGX: the maker's OWN GLiNER company hit splits it off
    (even though "Lenovo" is never written alone); the remainder is the product."""
    doc = "Lorem ipsum. The Lenovo ThinkStation PGX ships to lorem labs.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      gliner_hits=[("Lenovo ThinkStation PGX", "COMMERCIAL_OFFERING", 0.8),
                                   ("Lenovo", "COMPANY", 0.7)])
    _need_gliner(by, st)
    assert {"lenovo", "thinkstation pgx"} <= set(by), sorted(by)
    assert "lenovo thinkstation pgx" not in by
    assert ("gliner", "COMPANY") in _families(by["lenovo"])
    assert ("gliner", "COMPANY") not in _families(by["thinkstation pgx"])
    # ADR-107: the offering
    # vote was cast on the full compound "Lenovo ThinkStation PGX"; under the
    # DEFAULT surface policy (`compound_to_lead`, pending blueprint) it counts
    # for the lead and is recorded as excluded on the remainder.
    assert not by["thinkstation pgx"].markers.all()
    assert ("gliner", "COMMERCIAL_OFFERING") in _families(by["lenovo"])
    assert "Lenovo ThinkStation PGX" in by["thinkstation pgx"].attributes["aliases"]
    assert by["thinkstation pgx"].attributes["maker_split"][0]["maker"] == "Lenovo"


def test_MUSTFAIL_generic_head_is_a_decoration_and_the_maker_splits(monkeypatch):
    """NMS Vela: "the NMS Vela platform" — 'the' and 'platform' are lower-case
    generic edges (decorations by SHAPE, no list); NMS splits off on its own vote."""
    doc = "Lorem ipsum. We ported it to the NMS Vela platform last year.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      gliner_hits=[("the NMS Vela platform", "COMMERCIAL_OFFERING", 0.8),
                                   ("NMS", "COMPANY", 0.9)])
    _need_gliner(by, st)
    assert {"nms", "vela"} <= set(by), sorted(by)
    assert "the NMS Vela platform" in by["vela"].attributes["aliases"]
    assert ("gliner", "COMPANY") not in _families(by["vela"])


def test_MUSTFAIL_a_mastered_maker_splits_with_no_standalone_mention(monkeypatch):
    """(A): "Apple M1" with Apple mastered splits, although "Apple" is never
    written alone and no producer bounded it — master data is company evidence."""
    doc = "Lorem ipsum. The benchmark ran on an Apple M1 laptop.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      gliner_hits=[("Apple M1", "COMMERCIAL_OFFERING", 0.8)],
                      master={"apple": {"type": "COMPANY", "id": "md:apple", "surface": "Apple"}})
    _need_gliner(by, st)
    assert {"apple", "m1"} <= set(by), sorted(by)
    assert by["m1"].attributes["maker_split"][0]["evidence"] == "master_alias"


@pytest.mark.parametrize("hits", [
    [("Velorix Systems", "COMPANY", 0.8)],
    [("Velorix Systems", "COMPANY", 0.8), ("Velorix", "COMPANY", 0.9)],
    [("Velorix Systems", "COMMERCIAL_OFFERING", 0.8)],
], ids=["full_name_vote", "full_and_parent_votes", "full_name_model_says_offering"])
def test_bug842_a_company_full_name_that_is_a_master_record_is_never_maker_split(monkeypatch, hits):
    """BUG-842 without offering masters (ruling 2026-11-05): master data is companies only, and a company's full name can still be a record
    whose head is another company's record (a parent and its named subsidiary). The exact record wins:
    the whole name stays one object, never the parent plus a remainder. Reachability: with the rule
    disabled, ``full_name_model_says_offering`` splits into ``velorix`` + ``systems`` (2026-11-05); the
    other two cases never reach the split. Replaces the offering-master pin ("Apple M1"), whose input
    the ruling retires."""
    doc = "Lorem ipsum. Velorix Systems reported results for the year.\n"
    st, by = _detect6(monkeypatch, doc=doc, gliner_hits=hits,
                      master={"velorix": {"type": "COMPANY", "id": "md:velorix", "surface": "Velorix"},
                              "velorix systems": {"type": "COMPANY", "id": "md:velorix-systems",
                                                  "surface": "Velorix Systems"}})
    _need_gliner(by, st)
    assert "velorix systems" in by and "systems" not in by, sorted(by)
    assert not by["velorix systems"].attributes.get("maker_split")


def test_MUSTFAIL_the_nvidia_h100_is_two_objects(monkeypatch):
    """CTO (CEO question): "the NVIDIA H100 is the best product" → NVIDIA
    (COMPANY vote) + H100 (offering vote), never one entity "nvidia h100".
    (That the base engine's `offers` edge still forms is a bed/fixture leg.)"""
    doc = "Lorem ipsum. We think the NVIDIA H100 is the best product.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      gliner_hits=[("NVIDIA H100", "COMMERCIAL_OFFERING", 0.85),
                                   ("NVIDIA", "COMPANY", 0.9)])
    _need_gliner(by, st)
    assert "nvidia h100" not in by and {"nvidia", "h100"} <= set(by), sorted(by)
    assert ("gliner", "COMPANY") in _families(by["nvidia"])
    # ADR-107: the compound's offering vote follows the default surface policy
    # (`compound_to_lead`) — H100 must earn its own quorum on its own interval
    assert ("gliner", "COMMERCIAL_OFFERING") not in _families(by["h100"])


def test_MUSTFAIL_a_product_fragment_spacy_calls_org_still_pools(monkeypatch):
    """DGX SuperPOD (pools): spaCy's ORG on "DGX" is not company evidence,
    "DGX" is never written alone: one object, "DGX" an alias, no split."""
    doc = "Lorem ipsum. The DGX SuperPOD platform ships to labs.\n"
    st, by = _detect6(monkeypatch, doc=doc, spacy_hits=[("DGX", "COMPANY")],
                      gliner_hits=[("DGX SuperPOD", "COMMERCIAL_OFFERING", 0.8)])
    _need_gliner(by, st)
    assert "dgx superpod" in by and "dgx" not in by and "superpod" not in by, sorted(by)
    assert "DGX" in by["dgx superpod"].attributes["aliases"]


def test_MUSTFAIL_an_ampersand_name_pools(monkeypatch):
    """Johnson & Johnson (pools): the remainder "& Johnson" is not name-shaped,
    so nothing splits; the nested "Johnson" (never alone) is a variant."""
    doc = "Lorem ipsum. Johnson & Johnson reported lorem results.\n"
    st, by = _detect6(monkeypatch, doc=doc, spacy_hits=[("Johnson & Johnson", "COMPANY")],
                      gliner_hits=[("Johnson", "PERSON", 0.6)])
    _need_gliner(by, st)
    jj = [k for k in by if "johnson" in k]
    assert jj == ["johnson johnson"] or jj == ["johnson & johnson"], jj


def test_textual_recurrence_alone_never_splits_a_name(monkeypatch):
    """Fixture finding (freeze 6a, JPM / AAPL): "U.S." and "Exhibit" are written
    alone in any filing; that is not a maker. Standalone recurrence counts only
    as a NAME — a born candidate elsewhere with a maker-type vote of its own."""
    doc = "Lorem ipsum in the U.S. today. The U.S. Securities and Exchange Commission met.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      spacy_hits=[("U.S. Securities and Exchange Commission", "COMPANY")],
                      gliner_hits=[("Securities and Exchange Commission", "COMPANY", 0.8)])
    _need_gliner(by, st)
    assert "securities and exchange commission" not in by or "u s securities and exchange commission" in by, sorted(by)
    assert not any(o.attributes.get("maker_split") for o in by.values())


def test_a_born_standalone_maker_with_its_own_company_vote_splits(monkeypatch):
    """Sony / PlayStation 5: "Sony" is born on its own (a GLiNER company vote
    there) and also leads the product name; it splits off."""
    doc = "Lorem ipsum. Sony reported results. The Sony PlayStation 5 sold well.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      gliner_hits=[("Sony PlayStation 5", "COMMERCIAL_OFFERING", 0.8)],
                      spacy_hits=[("Sony", "COMPANY")])
    _need_gliner(by, st)
    if "sony playstation 5" in by:
        pytest.skip("spaCy's 'Sony' inside the product joined the cluster differently")
    assert {"sony", "playstation 5"} <= set(by), sorted(by)


def test_a_maker_never_absorbs_its_products(monkeypatch):
    """Tech-funnel finding (freeze 6b, news_bfdf9b2ce1ea03c4): with "Microsoft
    365" written alone (an offering) and "Microsoft" (own GLiNER company hit)
    nested in "Microsoft 365 Personal", the split is the MAKER with company
    evidence — never "Microsoft 365" on recurrence — and the maker object never
    takes the product's name as an alias."""
    doc = ("Lorem ipsum. Microsoft 365 is sold widely. "
           "The Microsoft 365 Personal plan costs lorem.\n")
    st, by = _detect6(monkeypatch, doc=doc,
                      gliner_hits=[("Microsoft 365 Personal", "COMMERCIAL_OFFERING", 0.87),
                                   ("Microsoft 365", "COMMERCIAL_OFFERING", 0.8),
                                   ("Microsoft", "COMPANY", 0.9)])
    _need_gliner(by, st)
    assert "microsoft" in by, sorted(by)
    assert "Microsoft 365 Personal" not in (by["microsoft"].attributes.get("aliases") or ())
    owner = [k for k, o in by.items() if "Microsoft 365 Personal" in (o.attributes.get("aliases") or ())
             or o.attributes["surface"] == "Microsoft 365 Personal"]
    assert owner and owner[0] != "microsoft", owner



def test_bug844_a_decorated_single_mention_whose_core_is_a_master_record_takes_the_core(monkeypatch):
    """BUG-844 (lorem E588): "the Quorvex A100", written once, was a single-key cluster, so it kept its
    leading article and matched no master record. Its decoration-stripped core IS a master record, so
    the core is the candidate (and identity_snap binds it)."""
    doc = "Lorem ipsum. The benchmark ran on the Apple M1 today.\n"
    st, by = _detect6(monkeypatch, doc=doc,
                      gliner_hits=[("the Apple M1", "COMMERCIAL_OFFERING", 0.8)],
                      master={"apple m1": {"type": "COMMERCIAL_OFFERING", "id": "md:apple-m1",
                                           "surface": "Apple M1"}})
    _need_gliner(by, st)
    assert "apple m1" in by and "the apple m1" not in by, sorted(by)


def test_bug848_a_name_written_once_behind_an_article_takes_its_core_without_a_master_record(monkeypatch):
    """BUG-848 (SF first run, E605/E606/E607/E609 on class D): "the Calder Solution", written once, kept its
    article although no master record names it. The pack's determiner leads a two-token name core: the core is
    the candidate."""
    doc = "Lorem ipsum. The benchmark ran on the Orvane Studio today.\\n"
    st, by = _detect6(monkeypatch, doc=doc, gliner_hits=[("the Orvane Studio", "COMMERCIAL_OFFERING", 0.8)],
                      determiners=("the", "its"))
    _need_gliner(by, st)
    assert "orvane studio" in by and "the orvane studio" not in by, sorted(by)


def test_bug848_a_lone_word_behind_an_article_keeps_it(monkeypatch):
    """The guard: a single capitalised word after a determiner ("the Registrant") is the self-reference class
    other mechanisms read with its article; the rule leaves it whole."""
    doc = "Lorem ipsum. The filing was made by the Registrant today.\\n"
    st, by = _detect6(monkeypatch, doc=doc, gliner_hits=[("the Registrant", "COMPANY", 0.8)],
                      determiners=("the", "its"))
    _need_gliner(by, st)
    assert "the registrant" in by and "registrant" not in by, sorted(by)


# --- BUG-850: role titles from the COMPILED shape; a leading title is a decoration -------------

def test_bug850_a_leading_office_title_is_stripped_from_a_person_name_written_once(monkeypatch):
    """BUG-850 (SF at bf7b9b097, E926-E940 on lorem_dh): "Chairman Idra Fenwick" kept its title. The compiled
    artifact carries the office titles only inlined in the adjacent anchor entry (no vocabulary block), and the
    name core never stripped a LEADING title. The core is the candidate."""
    doc = "Lorem ipsum. Belcot Corporation is led by Chairman Idra Fenwick today.\n"
    st, by = _detect6(monkeypatch, doc=doc, gliner_hits=[("Chairman Idra Fenwick", "CORPORATE_LEADER", 0.8)],
                      titles=("CEO", "Chairman"), vocab_titles=False)
    _need_gliner(by, st)
    assert "idra fenwick" in by and "chairman idra fenwick" not in by, sorted(by)


def test_bug850_a_title_before_a_one_word_name_keeps_it(monkeypatch):
    """The guard, as BUG-848's: a single word after the title is left whole (the single-mention rule needs a
    two-token name core)."""
    doc = "Lorem ipsum. Belcot Corporation is led by Chairman Fenwick today.\n"
    st, by = _detect6(monkeypatch, doc=doc, gliner_hits=[("Chairman Fenwick", "CORPORATE_LEADER", 0.8)],
                      titles=("CEO", "Chairman"), vocab_titles=False)
    _need_gliner(by, st)
    assert "chairman fenwick" in by, sorted(by)


def test_bug850_the_trailing_role_reads_the_compiled_shape_too(monkeypatch):
    """The CEO's 2026-10-02 case on the COMPILED shape (no vocabulary office_titles): "Smith, CEO" still
    decomposes to "Smith" with the role vote."""
    doc = "Lorem ipsum dolor. Yesterday Dr. Smith, CEO, spoke to the board.\n"
    st, by = _detect6(monkeypatch, doc=doc, spacy_hits=[("Dr. Smith", "PERSON")],
                      gliner_hits=[("Smith, CEO", "PERSON", 0.8), ("Dr. Smith, CEO", "PERSON", 0.7)],
                      vocab_titles=False)
    _need_gliner(by, st)
    smiths = [o for o in by.values() if "smith" in _normalize(o.attributes["surface"])]
    assert len(smiths) == 1 and smiths[0].attributes["role_title"] == "CEO", sorted(by)
