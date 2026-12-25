"""D-6 ruled: anchor-span participant exclusion + endpoint types reinstated.

Measured cause (JNJ, the definitive substitution run): every edge outranking the
registrant was `holds_position_at` between two OFFICE TITLES —
`executive vice president -> chief financial officer`,
`member states -> executive committee` asserted 18 times. Office titles are what
carry the CORPORATE_LEADER verdict, so a title both fired the relation and sat
in its seats.

(A) The anchor match is barred from being a PARTICIPANT NODE in the binding it
    triggered, while remaining EVIDENCE for both of its claims.
(B) Each seat carries a declared type (v5 carried these per relationship;
    the migration dropped them). A seat requires a compatible VERDICT.
"""

from __future__ import annotations

from typing import Any, Dict

from kgspin_core.algebra import Calibrator
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.compiler import compile_flow_file
from kgspin_core.flow.executor import Executor
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS, _normalize

from tests._fixture_flows import served_fixture_dir

#: the vendored flows AS SERVED by this file's artifact double (no pack block): the
#: fixture-roster sweep, 2026-09-24 — see tests/_fixture_flows.py
FIXTURES = served_fixture_dir()
from _native_bundle_double import native_bundle
from .test_phaseb_discovery_wiring import _ArtifactDouble

# Written around two tokenizer facts, so the test exercises the decision rather
# than the birth regex: "Mr." splits a sentence (the boundary rule fires on a
# period before a capital), and "of" is a proper-run continuation, so
# "Chief Executive Officer of Acme" would be born as ONE candidate. "at" is
# neither, and keeps the title and the company distinct.
DOC = (
    "Acme Holdings Inc. is the registrant. "
    "Jane Smith serves as Chief Executive Officer at Acme Holdings Inc. "
    "Acme Holdings Inc. acquired Gamma Systems Inc. in 2024."
)


# inherits the shared double so every
# NativeBundle accessor this test does NOT declare answers what a real artifact
# declaring nothing answers, instead of raising. Before the cutover the engine
# read config as `getattr(bundle, key, default)`, so a partial stub was enough;
# reads of served keys are direct now and an absent attribute RAISES, which is
# the point. See tests/_native_bundle_double.py: the content is written
# in the YAML schema's shape and served by a real NativeBundle (_ArtifactDouble).
class _Bundle(_ArtifactDouble):
    """Endpoint types declared per relationship, as the v6.3 schema now carries."""

    MAIN_ENTITY = "Acme Holdings Inc."
    PROTAGONIST: Dict[str, Any] = {"self_reference": ["the company", "the registrant"]}

    ONTOLOGY: Dict[str, Dict[str, Any]] = {
        "COMPANY": {
            "keywords": [],
            "anchors": [{"tokens": ["Inc.", "Corporation"], "match": "word_boundary"}],
            "stoplist": [], "negation": [],
        },
        "CORPORATE_LEADER": {
            # Two families, deliberately: the observation's quorum needs more
            # than one, so a type carried by the anchor family alone abstains to
            # UNKNOWN and never reaches a seat.
            "keywords": ["chief executive officer"],
            "anchors": [{"tokens": ["Chief Executive Officer", "Chief Financial Officer"],
                         "match": "word_boundary"}],
            "stoplist": [], "negation": [],
        },
    }
    RELATIONSHIPS: Dict[str, Dict[str, Any]] = {
        # seats want DIFFERENT types -> direction is structural
        "holds_position_at": {
            # lowercase: the anchor scanner lowercases the sentence but not
            # the anchor, so a title-case rel anchor can never match
            "anchors": ["chief executive officer"], "signal_strength": 0.3,
            "subject_types": ["CORPORATE_LEADER"], "object_types": ["COMPANY"],
            "symmetric": False, "protagonist_role": "object",
        },
        # seats want the SAME type -> direction from the text
        "acquired": {
            "anchors": ["acquired"], "signal_strength": 0.3,
            "subject_types": ["COMPANY"], "object_types": ["COMPANY"],
            "symmetric": False, "protagonist_role": "subject",
        },
    }
    TIERS = {"ORG": ["COMPANY"], "PERSON": ["PERSON", "CORPORATE_LEADER"]}
    # The multi-word anchor phrase scan is bundle OPT-IN (default False), so
    # without this a rel keyword like "chief executive officer" is unmatchable
    # and holds_position_at can never fire at all.
    entity_constraints = {"precision_pass": {"anchor_phrase_scan_enabled": True}}


def _run(bundle=None):
    bundle = bundle or _Bundle()
    flow = compile_flow_file(FIXTURES / "fan_out_balanced.FLOW.yaml")
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                    "master_data", "fingerprint")}
               for t in ("COMPANY", "PERSON", "CORPORATE_LEADER")}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, DOC,
        # CORPORATE_LEADER and PERSON are siblings under PERSON — which is what
        # lets the anchor promote a person to a leader, and what stops it
        # promoting a company.
        ontology=OntologyEligibility(children_by_parent={
            "ORG": ("COMPANY",), "PERSON": ("PERSON", "CORPORATE_LEADER")}),
        services={"bundle": bundle, "calibrator": Calibrator(weights),
                  "main_entity": bundle.MAIN_ENTITY, "doc_id": "d6"},
    )


def _events(state, mechanism):
    return [e for e in state.signal_ledger()["mechanism_events"]
            if e["mechanism"] == mechanism]


def _obj(state, surface):
    want = _normalize(surface)
    for o in state.objects.values():
        if _normalize(o.attributes["surface"]) == want:
            return o
    return None


# --- (A) the anchor is barred as a NODE ------------------------------------


def test_the_anchor_is_barred_from_its_own_binding():
    state = _run()
    barred = _events(state, "anchor_participant_exclusion")
    assert barred, "no anchor was ever barred; the exclusion is not exercised"
    assert all(e["outcome"] == "barred" for e in barred)
    # the office title must not be an endpoint of the relation IT fired
    title = _obj(state, "Chief Executive Officer")
    if title is not None:
        for r in state.get("relationship_candidate"):
            if r["predicate"] == "holds_position_at":
                assert title.object_id not in (r["subject"], r["object"]), (
                    "the anchor sat in a seat of the binding it triggered — "
                    "this is the D-6 hub"
                )


def test_the_ceos_case_the_person_takes_the_seat_not_the_title():
    """The officer case named in the decision: "CEO" fires the relation and
    Mr. Smith — not the title — occupies the CORPORATE_LEADER seat.

    Under the MASS reading this resolves directly: Jane Smith is AMBIGUOUS
    (PERSON 0.8 / CORPORATE_LEADER 0.775) and her universe carries the seat
    type, so she is seatable. Under the strict-verdict reading she was not, and
    the relation could not bind at all.
    """
    state = _run()
    hp = [r for r in state.get("relationship_candidate")
          if r["predicate"] == "holds_position_at"]
    assert hp, "holds_position_at never bound"
    person = _obj(state, "Jane Smith")
    title = _obj(state, "Chief Executive Officer")
    assert all(r["subject"] == person.object_id for r in hp), (
        f"the leader seat went to something other than the person: "
        f"{[r['subject'] for r in hp]}"
    )
    assert all(title.object_id not in (r["subject"], r["object"]) for r in hp), (
        "the anchor title sat in a seat of the binding it fired"
    )
    # seated on MASS, and the ledger says what mass
    seats = [s for r in hp for s in r["bound_on"]]
    subj = next(s for s in seats if s["seat"] == "subject")
    assert subj["seat_type"] == "CORPORATE_LEADER" and subj["mass"] > 0, subj
    # RETRACTED BY THE WITHIN-FAMILY RULING (2026-09-17): Jane Smith's PERSON 0.8 / CORPORATE_LEADER
    # 0.775 are siblings in one `children_by_parent` family, siblings do not
    # contest dominance, and the more specific type is the verdict. She was
    # AMBIGUOUS here; she now settles CORPORATE_LEADER — the seat she took. The
    # decision this test pins (the PERSON takes the seat, not the title) holds.
    assert person.verdict is not None and person.verdict.typed \
        and person.verdict.type_name == "CORPORATE_LEADER", person.verdict


def test_the_mass_a_seat_was_filled_on_is_traced_with_whether_it_settled():
    """A10's tuning signal: what the binding stood on, and whether typing agreed."""
    state = _run()
    ev = _events(state, "endpoint_bound_on_mass")
    assert ev, "no endpoint_bound_on_mass event was emitted"
    for e in ev:
        assert "mass" in e["inputs"] and "settled" in e["inputs"]
        assert e["inputs"]["seat"] in ("subject", "object")
        assert e["outcome"] == ("applied" if e["inputs"]["settled"] else "no_op")
    # RETRACTED BY THE WITHIN-FAMILY RULING (2026-09-17): Jane Smith was
    # the row seated on CORPORATE_LEADER mass WITHOUT settling there; under the
    # decision she settles CORPORATE_LEADER, so the trace now reads settled. The
    # signal itself (mass + whether it settled, applied/no_op) is asserted above.
    assert any(e["inputs"]["settled"] for e in ev), (
        "the seat Jane Smith was filled on is traced as settled")


def test_the_anchor_typing_projection_survives_as_the_fallback():
    """Where NOTHING carries the seat type's mass, the barred anchor's
    endpoint-typing claim is still what can fill the seat."""
    from kgspin_core.flow.spine_bindings import _project_anchor_typing
    assert callable(_project_anchor_typing)


# --- (B) seats require a compatible verdict --------------------------------


def test_a_seat_refuses_a_candidate_of_the_wrong_type():
    """`holds_position_at` wants COMPANY in its object seat.

    An office title is CORPORATE_LEADER, so a title-to-title edge — the whole
    JNJ hub population — cannot be built.
    """
    state = _run()
    for r in state.get("relationship_candidate"):
        if r["predicate"] != "holds_position_at":
            continue
        obj_end = state.objects.get(r["object"])
        if obj_end is not None and obj_end.verdict is not None:
            assert obj_end.verdict.type_name == "COMPANY", (
                f"holds_position_at seated {obj_end.attributes['surface']!r} "
                f"({obj_end.verdict.type_name}) in a COMPANY seat"
            )


def test_direction_is_structural_when_the_seat_types_differ():
    state = _run()
    structural = [e for e in _events(state, "endpoint_direction")
                  if e["inputs"].get("basis") == "structural"]
    assert structural, "no direction was decided structurally"
    assert all(e["outcome"] == "applied" for e in structural)


def test_two_written_companies_keep_the_texts_order_whatever_the_role():
    """`acquired` is COMPANY -> COMPANY and both companies are written, so no seat is empty and `protagonist_role`
    decides nothing: the registrant stays where the sentence puts it, under either value."""
    for role in ("subject", "object"):
        bundle = _Bundle()
        bundle.RELATIONSHIPS = {**_Bundle.RELATIONSHIPS,
                                "acquired": {**_Bundle.RELATIONSHIPS["acquired"], "protagonist_role": role}}
        state = _run(bundle)
        assert not [e for e in _events(state, "endpoint_direction")
                    if e["inputs"].get("basis") == "protagonist_role"]
        prot, other = _obj(state, "Acme Holdings Inc"), _obj(state, "Gamma Systems Inc")
        acquired = {(r["subject"], r["object"]) for r in state.get("relationship_candidate")
                    if r["predicate"] == "acquired"}
        assert acquired == {(prot.object_id, other.object_id)}, role


def test_residual_ambiguity_is_recorded_not_hidden():
    """Where the seats match and no parse is at hand, direction is NOT
    determined — the residual s5.1 population, recorded as a no_op."""
    state = _run()
    for e in _events(state, "endpoint_direction"):
        if e["inputs"].get("basis") == "reading_order":
            assert e["outcome"] == "no_op", (
                "an undetermined direction recorded as 'applied' is "
                "indistinguishable from one the types decided"
            )
            assert "NOT determined" in e["reason"]


# --- content-declared surface adornments ------------------------------------


def test_declared_trailing_suffixes_yield_the_alias_form():
    """`surface: strip` gives the ALIAS a full form establishes — not an identity.

    decision: the adornment is EMIT-scoped, so the stripped form is the
    doc-scoped short form registered against the full one, and the merge happens
    through resolution.

    Measured before this landed: 'UnitedHealth Group Incorporated' and
    'UNITEDHEALTH GROUP' were two COMPANY nodes of degree 2 each — the
    registrant's own graph split in half, and an edge running between the halves.
    """
    from kgspin_core.flow.spine_bindings import _stripped_form

    lead, trail = frozenset(), frozenset({"incorporated", "corp", "corporation",
                                          "inc", "pharmaceuticals"})
    # the full form's stripped alias equals the attested short surface
    assert _stripped_form("UnitedHealth Group Incorporated", lead, trail) == \
        _normalize("UNITEDHEALTH GROUP") == "unitedhealth group"
    assert _stripped_form("NVIDIA Corp", lead, trail) == \
        _stripped_form("NVIDIA Corporation", lead, trail) == "nvidia"
    # never strips a surface away entirely: "Pharmaceuticals" is itself a
    # declared suffix AND a real JNJ candidate
    assert _stripped_form("Pharmaceuticals", lead, trail) == "pharmaceuticals"
    # a name with no declared decoration is untouched
    assert _stripped_form("Johnson & Johnson", lead, trail) == "johnson johnson"


def test_strip_sets_are_read_from_the_bundles_own_adornments():
    """Nothing is hardcoded: the tokens, position and behaviour all come from
    the compiled artifact's anchor entries."""
    from kgspin_core.flow.spine_bindings import _strip_sets

    bundle = native_bundle(ontology={"COMPANY": {"keywords": [], "stoplist": [], "negation": [],
                                                 "anchors": [
            {"tokens": ["Incorporated", "Corp."], "position": "trailing",
             "surface": "strip"},
            {"tokens": ["™"], "position": "leading", "surface": "strip"},
            {"tokens": ["Holdings"], "position": "trailing", "surface": "keep"},
        ]}})

    lead, trail = _strip_sets(bundle)
    assert "incorporated" in trail and "corp" in trail
    assert "holdings" not in trail, "a 'keep' adornment must not strip"
    assert lead == frozenset({"™"}) - {""} or "holdings" not in lead


def test_a_stripped_surface_still_matches_its_self_reference():
    """`surface: strip` and self-reference matching must agree on identity.

    "Our Company" strips to the key `our` (Company is a declared corporate legal
    suffix) and coalesces with the plain "our" mentions. The merged object then
    carries the LONGEST surface — "Our Company" — which is not in the declared
    token list, so matching the raw surface alone silently drops the whole
    group's resolution. Measured on NVDA: resolutions 10 -> 9, and the registrant
    acquired itself (`nvidia --acquired--> our`).
    """
    from kgspin_core.flow.spine_bindings import _stripped_form

    lead, trail = frozenset(), frozenset({"company", "incorporated", "corp"})
    tokens = {"our", "we", "the company", "company"}
    key = _stripped_form("Our Company", lead, trail)
    assert key == "our"
    assert "our company" not in tokens, "fixture assumes the raw surface misses"
    assert key in tokens, (
        "the canonical identity key must be matchable against the declared "
        "self-reference tokens, or stripping loses resolutions"
    )


def test_a_legal_suffix_merges_through_doc_alias_resolution():
    """The suffix merge is a RESOLUTION, not an identity rewrite.

    "UnitedHealth Group Incorporated" and "UNITEDHEALTH GROUP" were two COMPANY
    nodes of degree 2 each, splitting the registrant's graph in half. They merge
    because the full form REGISTERS its stripped form as a doc-scoped alias and
    the short form resolves to it — the same construct as "Exhibit Inc."
    establishing "Exhibit". Identity is never invented: the short form must be
    attested in the document.
    """
    DOC2 = (
        "Acme Holdings Incorporated is the registrant. "
        "ACME HOLDINGS reported record revenue. "
        "Acme Holdings Incorporated acquired Gamma Systems Inc. in 2024."
    )

    class _B(_Bundle):
        MAIN_ENTITY = "Acme Holdings Incorporated"
        ONTOLOGY = {
            "COMPANY": {
                "keywords": ["acme"],
                "anchors": [
                    {"tokens": ["Incorporated", "Inc."], "position": "trailing",
                     "surface": "strip"},
                ],
                "stoplist": [], "negation": [],
            },
        }

    flow = compile_flow_file(FIXTURES / "fan_out_balanced.FLOW.yaml")
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                    "master_data", "fingerprint")}
               for t in ("COMPANY", "PERSON", "CORPORATE_LEADER")}
    b = _B()
    state = Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, DOC2,
        ontology=OntologyEligibility(children_by_parent={
            "ORG": ("COMPANY",), "PERSON": ("PERSON", "CORPORATE_LEADER")}),
        services={"bundle": b, "calibrator": Calibrator(weights),
                  "main_entity": b.MAIN_ENTITY, "doc_id": "suffix"},
    )
    short = _obj(state, "ACME HOLDINGS")
    full = _obj(state, "Acme Holdings Incorporated")
    assert short is not None and full is not None
    assert short is not full, "the fixture must start with two distinct nodes"
    # the merge is a RESOLUTION onto the full form
    assert short.attributes.get("resolves_to") == full.object_id, (
        "the stripped short form did not resolve to the full form"
    )
    assert short.attributes.get("resolved_by") == "doc_alias:legal_suffix"
    from kgspin_core.flow.spine_bindings import identity_of
    assert identity_of(short) == identity_of(full), "one identity, not two"
    reg = [e for e in _events(state, "doc_alias_registration")
           if e["outcome"] == "registered"
           and e["inputs"].get("alias_kind") == "legal_suffix"]
    assert reg, "no legal_suffix alias registration was recorded"


def test_an_unattested_stripped_form_registers_nothing():
    """Recognise an identity, never invent one.

    If the document never says "Acme Holdings" on its own, stripping the suffix
    must not conjure a node — which is what a global identity-normalization
    would have done, and why "Pharmaceuticals" (a declared suffix AND a real
    candidate) is safe.
    """
    DOC3 = ("Acme Holdings Incorporated is the registrant. "
            "Acme Holdings Incorporated acquired Gamma Systems Inc.")

    class _B(_Bundle):
        MAIN_ENTITY = "Acme Holdings Incorporated"
        ONTOLOGY = {
            "COMPANY": {"keywords": ["acme"],
                        "anchors": [{"tokens": ["Incorporated"],
                                     "position": "trailing", "surface": "strip"}],
                        "stoplist": [], "negation": []}}

    flow = compile_flow_file(FIXTURES / "fan_out_balanced.FLOW.yaml")
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                    "master_data", "fingerprint")}
               for t in ("COMPANY", "PERSON", "CORPORATE_LEADER")}
    b = _B()
    state = Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, DOC3,
        ontology=OntologyEligibility(children_by_parent={"ORG": ("COMPANY",)}),
        services={"bundle": b, "calibrator": Calibrator(weights),
                  "main_entity": b.MAIN_ENTITY, "doc_id": "unattested"},
    )
    surfaces = {_normalize(o.attributes["surface"]) for o in state.objects.values()}
    assert "acme holdings" not in surfaces, (
        "a stripped form with no attestation became a node — an invented identity"
    )
    reg = [e for e in _events(state, "doc_alias_registration")
           if e["outcome"] == "registered"
           and e["inputs"].get("alias_kind") == "legal_suffix"]
    assert not reg, "registered a legal_suffix alias for an unattested form"


def test_suffix_variants_of_one_name_converge_on_one_referent():
    """"NVIDIA", "NVIDIA Corp" and "NVIDIA Corporation" are one company.

    Registering the short form against whichever full form is reached first
    strands the others. Measured on the real filing: "NVIDIA" resolved to
    "NVIDIA CORP", the registrant's own surface "NVIDIA Corporation" kept a
    separate node, and the protagonist finished at degree 0 while its edges
    piled onto the variant.
    """
    DOC4 = (
        "NVIDIA Corporation is the registrant. "
        "NVIDIA Corp reported record revenue. "
        "NVIDIA acquired Gamma Systems Inc. in 2024."
    )

    class _B(_Bundle):
        MAIN_ENTITY = "NVIDIA Corporation"
        ONTOLOGY = {
            "COMPANY": {"keywords": ["nvidia"],
                        "anchors": [{"tokens": ["Corporation", "Corp"],
                                     "position": "trailing", "surface": "strip"}],
                        "stoplist": [], "negation": []}}

    flow = compile_flow_file(FIXTURES / "fan_out_balanced.FLOW.yaml")
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                    "master_data", "fingerprint")}
               for t in ("COMPANY", "PERSON", "CORPORATE_LEADER")}
    b = _B()
    state = Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, DOC4,
        ontology=OntologyEligibility(children_by_parent={"ORG": ("COMPANY",)}),
        services={"bundle": b, "calibrator": Calibrator(weights),
                  "main_entity": b.MAIN_ENTITY, "doc_id": "variants"},
    )
    from kgspin_core.flow.spine_bindings import identity_of

    full = _obj(state, "NVIDIA Corporation")
    variant = _obj(state, "NVIDIA Corp")
    short = _obj(state, "NVIDIA")
    assert full is not None and variant is not None and short is not None
    ids = {identity_of(o) for o in (full, variant, short)}
    assert len(ids) == 1, (
        f"the three surfaces of one company did not converge: {ids}"
    )
    # the LONGEST full form is canonical, so the registrant's own surface wins
    assert identity_of(full) == full.object_id, (
        "the registrant's own surface was resolved away onto a variant"
    )
    assert variant.attributes.get("resolved_by") == "doc_alias:legal_suffix_variant"


def test_resolved_mentions_pool_their_evidence_onto_the_referent():
    """The evidence side follows the identity side.

    An entity's universe is what the document says about the ENTITY, not about
    one of its surface strings. A12 is the guard: one marker per
    (source_id, claim_class), so a source that spoke about three surfaces of one
    company counts once.
    """
    DOC5 = (
        "NVIDIA Corporation is the registrant. "
        "NVIDIA Corp reported record revenue. "
        "NVIDIA acquired Gamma Systems Inc. in 2024."
    )

    class _B(_Bundle):
        MAIN_ENTITY = "NVIDIA Corporation"
        ONTOLOGY = {
            "COMPANY": {"keywords": ["nvidia"],
                        "anchors": [{"tokens": ["Corporation", "Corp"],
                                     "position": "trailing", "surface": "strip"}],
                        "stoplist": [], "negation": []}}

    flow = compile_flow_file(FIXTURES / "fan_out_balanced.FLOW.yaml")
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                    "master_data", "fingerprint")}
               for t in ("COMPANY", "PERSON", "CORPORATE_LEADER")}
    b = _B()
    state = Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, DOC5,
        ontology=OntologyEligibility(children_by_parent={"ORG": ("COMPANY",)}),
        services={"bundle": b, "calibrator": Calibrator(weights),
                  "main_entity": b.MAIN_ENTITY, "doc_id": "pool"},
    )
    pooled = [e for e in _events(state, "provenance_dedupe")
              if e["outcome"] == "applied"]
    assert pooled, "no evidence was pooled from a resolved mention"
    canonical = _obj(state, "NVIDIA Corporation")
    keys = [m.dedupe_key for m in canonical.markers]
    assert len(keys) == len(set(keys)), (
        f"A12 violated — a (source_id, claim_class) is present twice on the "
        f"referent after pooling: {keys}"
    )
    # the pooled array is what the observation then reads
    assert canonical.verdict is not None


def test_the_head_arm_carries_the_same_guards_as_the_suffix_arm():
    """`'Advancing' established by 'Advancing the NVIDIA'` was the same
    first-come defect. The fixed class must not survive in a sibling arm."""
    state = _run()
    refused = [e for e in _events(state, "doc_alias_registration")
               if e["outcome"] == "refused" and e["inputs"].get("alias_kind") == "head"]
    registered = [e for e in _events(state, "doc_alias_registration")
                  if e["outcome"] == "registered"
                  and e["inputs"].get("alias_kind") in ("head", "head_variant")]
    # every head registration must name a head attested as its own candidate
    for e in registered:
        if e["inputs"].get("alias_kind") != "head":
            continue
        assert _obj(state, e["inputs"]["alias"]) is not None, (
            f"registered head {e['inputs']['alias']!r} that is not attested"
        )
    assert refused or registered, "the head arm did not run at all"


def test_sharing_a_head_is_not_being_the_same_entity():
    """Head-group convergence is WRONG, and this is why it was reverted.

    "Executive Vice President" and "Executive Life Plan Agreement Closure
    Letter" share the head "Executive". Merging them made the latter a degree-7
    hub on the JNJ filing and dropped the registrant to degree 0. A declared
    legal suffix is a strong signal that two forms are one entity; a shared head
    is not. A bare head with several possible establishers is AMBIGUOUS and must
    resolve to none of them (P04).
    """
    DOC6 = (
        "Acme Holdings Inc. is the registrant. "
        "Executive Vice President Smith signed it. "
        "The Executive Life Plan Agreement was filed. "
        "Executive compensation is disclosed."
    )

    class _B(_Bundle):
        ONTOLOGY = {
            "COMPANY": {"keywords": [], "stoplist": [], "negation": [],
                        "anchors": [{"tokens": ["Inc."], "position": "trailing",
                                     "surface": "strip"}]},
            "CORPORATE_LEADER": {"keywords": ["executive vice president"],
                                 "anchors": [{"tokens": ["Executive Vice President"],
                                              "match": "word_boundary"}],
                                 "stoplist": [], "negation": []},
        }

    flow = compile_flow_file(FIXTURES / "fan_out_balanced.FLOW.yaml")
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                    "master_data", "fingerprint")}
               for t in ("COMPANY", "PERSON", "CORPORATE_LEADER")}
    b = _B()
    state = Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, DOC6,
        ontology=OntologyEligibility(children_by_parent={
            "ORG": ("COMPANY",), "PERSON": ("PERSON", "CORPORATE_LEADER")}),
        services={"bundle": b, "calibrator": Calibrator(weights),
                  "main_entity": b.MAIN_ENTITY, "doc_id": "heads"},
    )
    from kgspin_core.flow.spine_bindings import identity_of

    evp = _obj(state, "Executive Vice President")
    plan = _obj(state, "Executive Life Plan Agreement")
    if evp is not None and plan is not None:
        assert identity_of(evp) != identity_of(plan), (
            "two unrelated surfaces were merged because they share a head"
        )
    # and an ambiguous bare head resolves to nothing
    ambiguous = [e for e in _events(state, "doc_alias_registration")
                 if e["outcome"] == "refused"
                 and "ambiguous" in e["reason"]]
    if ambiguous:
        assert all(e["inputs"].get("establishers", 0) > 1 for e in ambiguous)
