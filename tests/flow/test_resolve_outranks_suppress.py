"""DEFECT-3 + P07 — suppression is adjudicated, and resolve outranks it.

ruling 2026-08-31, in their words: *"the company shouldn't be suppressed, it
should be slugged to the self ref."*

Two defects closed together:

* **DEFECT-3** — a `whole_surface` veto used to skip the anchor-assert loop and
  nothing else, so a vetoed candidate reached observation, binding and admission
  and could be admitted anyway. Measured on the final artifact: 17 (NVDA) and 46
  (JNJ) vetoes suppressed nothing downstream, and `The Company` was vetoed and
  admitted in the same run.
* **P07** — resolution must be evaluated BEFORE suppression, and the ORDERING is
  the ruling. Asserting only the outcome would pass on any document whose
  stoplist happened not to contain the token.

The bundle content half (a real `protagonist.self_reference` block) is the
tuner's; these tests use a synthetic bundle so the MECHANISM is proven before the
content lands.
"""

from __future__ import annotations

from typing import Any, Dict, List


from kgspin_core.algebra import Calibrator
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.compiler import compile_flow_file
from kgspin_core.flow.executor import Executor
from kgspin_core.flow.spine_bindings import identity_of, SPINE_BINDINGS

from tests._fixture_flows import served_fixture_dir

#: the vendored flows AS SERVED by this file's artifact double (no pack block): the
#: fixture-roster sweep, 2026-09-24 — see tests/_fixture_flows.py
FIXTURES = served_fixture_dir()
from _native_bundle_double import NativeBundleDouble  # noqa: F401  (see _ArtifactDouble)
from .test_phaseb_discovery_wiring import _ArtifactDouble

DOC = (
    "Acme Holdings Inc. is the registrant. The Company reported record revenue. "
    "Beta Corporation competes with Acme Holdings Inc. "
    "The Company acquired Gamma Systems Inc. last year."
)


# inherits the shared double so every
# NativeBundle accessor this test does NOT declare answers what a real artifact
# declaring nothing answers, instead of raising. Before the cutover the engine
# read config as `getattr(bundle, key, default)`, so a partial stub was enough;
# reads of served keys are direct now and an absent attribute RAISES, which is
# the point. See tests/_native_bundle_double.py. ADR-075: the content is written
# in the YAML schema's shape and served by a real NativeBundle (_ArtifactDouble).
class _Bundle(_ArtifactDouble):
    """A minimal v6.3-shaped bundle with BOTH a self-reference and a stoplist
    entry for the same surface — the configuration P07 is about."""

    MAIN_ENTITY = "Acme Holdings Inc."
    PROTAGONIST: Dict[str, Any] = {"self_reference": ["the company", "the registrant"]}

    ONTOLOGY: Dict[str, Dict[str, Any]] = {
        "COMPANY": {
            "keywords": [],
            "anchors": [{"tokens": ["Inc.", "Corporation"], "match": "word_boundary"}],
            # the same phrase is a self-reference AND a suppression entry
            "stoplist": [
                {"tokens": ["the company", "the registrant"], "match": "whole_surface"},
                {"tokens": ["holdings"], "match": "compositional"},
            ],
            "negation": [],
        },
    }
    RELATIONSHIPS: Dict[str, Dict[str, Any]] = {
        "acquired": {"anchors": ["acquired"], "signal_strength": 0.3,
                     "subject_types": ["COMPANY"], "object_types": ["COMPANY"]},
        "competes_with": {"anchors": ["competes with"], "signal_strength": 0.3,
                          "subject_types": ["COMPANY"], "object_types": ["COMPANY"]},
    }
    TIERS = {"ORG": ["COMPANY"]}


def _run(bundle=None):
    bundle = bundle or _Bundle()
    flow = compile_flow_file(FIXTURES / "fan_out_balanced.FLOW-v6.3.yaml")
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                    "master_data", "fingerprint")}
               for t in ("COMPANY", "PERSON")}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, DOC,
        ontology=OntologyEligibility(children_by_parent={"ORG": ("COMPANY",)}),
        services={"bundle": bundle, "calibrator": Calibrator(weights),
                  "main_entity": bundle.MAIN_ENTITY, "doc_id": "probe"},
    )


def _events(state, mechanism):
    return [e for e in state.signal_ledger()["mechanism_events"]
            if e["mechanism"] == mechanism]


def _obj(state, surface):
    """Find a candidate by normalized surface.

    Normalized, not literal: `birth_slugs` captures proper-noun runs and does
    not swallow a trailing period, so "Acme Holdings Inc." is born as
    "Acme Holdings Inc". Matching literally would make these tests assert the
    birth regex's punctuation habits rather than the resolve/suppress ordering
    they exist for.
    """
    from kgspin_core.flow.spine_bindings import _normalize

    want = _normalize(surface)
    for o in state.objects.values():
        if _normalize(o.attributes["surface"]) == want:
            return o
    return None


# --- P07: the ORDERING, observably -----------------------------------------


def test_resolve_applies_and_says_it_ran_before_suppress():
    """`use_precedence` must APPLY, not merely no_op — the failure the final
    extract measured (1,981 evaluations, 0 applied)."""
    state = _run()
    applied = [e for e in _events(state, "use_precedence") if e["outcome"] == "applied"]
    assert applied, "resolve never applied; P07's configuration is not exercised"
    assert any("BEFORE suppress" in e["reason"] for e in applied)
    assert any("never reached" in e["reason"] for e in applied)


def test_the_company_is_slugged_to_the_protagonist_not_suppressed():
    """The CEO's sentence, as an assertion."""
    state = _run()
    obj = _obj(state, "The Company")
    assert obj is not None, "the surface was never born as a candidate"
    # ruling 2026-08-31: resolution SUBSTITUTES IDENTITY, so resolves_to
    # carries the REFERENT'S OBJECT ID, not the placeholder word "protagonist".
    # The id is what binding and admission both read, and pinning the word
    # instead would let the mention keep an identity no consumer can act on.
    protagonist = _obj(state, "Acme Holdings Inc")
    assert protagonist is not None, "the protagonist was never born as a candidate"
    assert obj.attributes.get("resolves_to") == protagonist.object_id
    assert identity_of(obj) == protagonist.object_id, (
        "identity_of is THE identity function; a resolved mention must answer "
        "to its referent through it"
    )
    assert obj.attributes.get("resolved_by") == "self_reference"
    assert "suppressions" not in obj.attributes, (
        "the resolved mention reached the suppression decision — resolve did not "
        "outrank suppress"
    )


def test_a_resolved_mention_never_becomes_its_own_entity():
    state = _run()
    admitted = {o.attributes["surface"].lower() for o in state.get("admitted_entity")}
    assert "the company" not in admitted


def test_resolution_is_recorded_as_a_mention_on_the_protagonist():
    """'slugged to the self ref' — the mention lands on the referent."""
    state = _run()
    protagonist = _obj(state, "Acme Holdings Inc.")
    assert protagonist is not None
    assert int(protagonist.attributes.get("mentions", 1)) > 1


def test_the_non_resolving_branch_still_reports_the_ordering():
    """P07 asserts an ORDER; a surface that does NOT resolve must still show
    that resolve was consulted first, or the assertion has nothing to read."""
    state = _run()
    no_ops = [e for e in _events(state, "use_precedence") if e["outcome"] == "no_op"]
    assert no_ops
    assert all("BEFORE suppress" in e["reason"] for e in no_ops)


# --- DEFECT-3: the veto actually removes ------------------------------------


def test_a_whole_surface_veto_is_recorded_as_a_hard_veto():
    class NoSelfRef(_Bundle):
        PROTAGONIST: Dict[str, Any] = {"self_reference": []}

    state = _run(NoSelfRef())
    obj = _obj(state, "The Company")
    grades = [x["grade"] for x in (obj.attributes.get("suppressions") or ())]
    assert "veto" in grades, "a whole_surface stoplist hit must grade as a hard veto"


def test_a_hard_veto_removes_the_candidate_at_admission():
    """The DEFECT-3 hole: previously vetoed AND admitted in the same run."""
    class NoSelfRef(_Bundle):
        PROTAGONIST: Dict[str, Any] = {"self_reference": []}

    state = _run(NoSelfRef())
    admitted = {o.attributes["surface"].lower() for o in state.get("admitted_entity")}
    assert "the company" not in admitted
    vetoes = [e for e in _events(state, "entityhood_veto")
              if e["outcome"] == "vetoed" and "hard veto" in e["reason"]]
    assert vetoes, "the veto was not adjudicated at admission"


def test_compositional_suppression_is_outvotable_by_a_typed_verdict():
    """'compositional entries demote to suppression EVIDENCE (outvotable)'.

    `holdings` is a compositional entry and `Acme Holdings Inc.` contains it —
    so the protagonist carries soft suppression and must survive on its verdict.
    """
    state = _run()
    obj = _obj(state, "Acme Holdings Inc.")
    soft = [x for x in (obj.attributes.get("suppressions") or ())
            if x["grade"] == "outvotable"]
    assert soft, "the compositional entry did not record as outvotable"
    assert not [x for x in (obj.attributes.get("suppressions") or ())
                if x["grade"] == "veto"], "compositional must not grade as a veto"


def test_every_branch_emits_an_event_per_r10():
    """Four branches, four observable outcomes: resolve applied, resolve absent,
    suppression marker, hard veto."""
    state = _run()
    precedence = {e["outcome"] for e in _events(state, "use_precedence")}
    assert {"applied", "no_op"} <= precedence

    class NoSelfRef(_Bundle):
        PROTAGONIST: Dict[str, Any] = {"self_reference": []}

    vetoed = _run(NoSelfRef())
    suppression = {e["outcome"] for e in _events(vetoed, "suppression")}
    assert "vetoed" in suppression
    assert any(e["outcome"] == "vetoed" for e in _events(vetoed, "entityhood_veto"))


# --- ruling 2026-08-31: resolution SUBSTITUTES IDENTITY ----------------
#
# Measured cause of the first extract's central failure: the registrant finished
# with degree 0 on all three 10-Ks because binding saw the mention and admission
# saw the referent. Eleven NVDA relationships bound under `default:our`, then
# vanished when `our` resolved away — including
# `'offers' bound 'default:our' -> 'default:data center'`, which is NVIDIA
# offering data-center products, found and then discarded.


def test_a_resolved_endpoint_binds_under_its_referent():
    """"The Company acquired Gamma" is a claim about ACME, and must bind as one."""
    state = _run()
    protagonist = _obj(state, "Acme Holdings Inc")
    acquired = [r for r in state.get("relationship_candidate")
                if r["predicate"] == "acquired"]
    assert acquired, "the 'acquired' anchor never bound; the case is not exercised"
    assert all(r["subject"] == protagonist.object_id for r in acquired), (
        "a relationship whose subject is a resolved mention still carries the "
        "mention's id — this is the split the ruling removes: "
        f"{[r['subject'] for r in acquired]}"
    )
    mention = _obj(state, "The Company")
    assert not any(mention.object_id in (r["subject"], r["object"])
                   for r in state.get("relationship_candidate")), (
        "the mention's own id still appears as an endpoint"
    )


def test_admission_counts_a_mentions_relationships_on_the_referent():
    """Admission counts them ON THE REFERENT — the degree-0 defect, inverted.

    Asserted at the graduation gate rather than on the admitted graph: this
    fixture's ratified flow carries ``min_rel_support: 3`` and a four-sentence
    document cannot clear it, so admission is empty here for a reason that has
    nothing to do with identity. What the ruling changes is WHOSE support the
    gate counts — the protagonist's only relationship is one it holds through
    the mention "The Company", and before the ruling that support landed on the
    mention and the gate saw 0.
    """
    state = _run()
    protagonist = _obj(state, "Acme Holdings Inc")
    gates = [e for e in _events(state, "graduation_gate")
             if e["object_id"] == protagonist.object_id]
    assert gates, "the protagonist never reached the graduation gate"
    assert gates[0]["inputs"]["support"] >= 1, (
        "the protagonist was credited 0 relationship support even though "
        "'The Company acquired Gamma Systems' is a claim about it — the "
        "mention's support did not land on the referent"
    )
    mention = _obj(state, "The Company")
    assert not [e for e in _events(state, "graduation_gate")
                if e["object_id"] == mention.object_id], (
        "the mention was gated as an entity in its own right"
    )


def test_the_substitution_is_recorded_in_the_ledger():
    """R10: the substitution is a mechanism outcome, not a silent rewrite."""
    state = _run()
    applied = [e for e in _events(state, "rel_endpoint_binding")
               if e["outcome"] == "applied"]
    assert any("substituted" in e["reason"] for e in applied), (
        "no binding event records an endpoint substitution, so a reader cannot "
        "tell a bound referent from a bound mention"
    )
    resolved = [e for e in _events(state, "self_reference_registration")
                if e["outcome"] == "resolved"]
    assert all("identity is now" in e["reason"] for e in resolved)


def test_the_referent_never_resolves_to_itself():
    """A registrant whose own surface is a declared self-reference must survive.

    Resolving it would slug the protagonist onto its own id and then drop it at
    admission as "a mention, not an entity" — deleting the hub the run exists to
    build.
    """
    class _SelfNaming(_Bundle):
        PROTAGONIST = {"self_reference": ["the company", "the registrant", "acme holdings inc"]}

    state = _run(_SelfNaming())
    protagonist = _obj(state, "Acme Holdings Inc")
    assert protagonist.attributes.get("resolves_to") is None, (
        "the referent resolved to itself"
    )
    refused = [e for e in _events(state, "self_reference_registration")
               if e["outcome"] == "refused"]
    assert any("cannot resolve to itself" in e["reason"] for e in refused)
    # Not "is admitted" — this fixture cannot clear min_rel_support. The claim
    # is that it was never vetoed AS A MENTION, which is how self-resolution
    # would have deleted it.
    vetoed = [e for e in _events(state, "entityhood_veto")
              if e["object_id"] == protagonist.object_id
              and e["outcome"] == "vetoed"]
    assert not vetoed, f"the protagonist was vetoed: {[e['reason'] for e in vetoed]}"


def test_ampersand_names_are_born():
    """"Johnson & Johnson" must birth as ONE candidate.

    The birth regex treated `&` as a boundary, so the J&J registrant was never a
    candidate in its own filing — `protagonist_found_as_candidate=False` — and a
    protagonist that is never born cannot be the core of anything.
    """
    # held row C5 (rulings F12): the run is a token reader over the pack's name_connectives
    from kgspin_core.flow.spine_bindings import _connective_res, _normalize, _proper_runs

    def born(text):
        return [_connective_res()[0].sub("", m.group(0).strip()).strip()
                for m in _proper_runs(text)]

    assert "Johnson & Johnson" in born("Johnson & Johnson reported growth.")
    assert "The Procter & Gamble Company" in born(
        "The Procter & Gamble Company is the registrant.")
    # and the normalized identity must not depend on the deleted ampersand
    assert _normalize("Johnson & Johnson") == "johnson johnson"
    assert _normalize("Johnson  &  Johnson") == _normalize("Johnson & Johnson")


def test_declared_self_reference_surfaces_are_born_regardless_of_case():
    """A mention that is never born can never resolve.

    The proper-noun pass captures capitalized runs only, so mid-sentence "we"
    and "our" — nearly all of them in a 10-K — were never candidates. NVDA
    resolved 5 mentions against thousands of occurrences and the registrant
    finished at degree 2, because the substitution had almost nothing to
    substitute.
    """
    doc_lower = (
        "Acme Holdings Inc. is the registrant. "
        "In 2024 the company acquired Gamma Systems Inc. "
        "Beta Corporation competes with the company."
    )

    class _Bundle2(_Bundle):
        pass

    flow = compile_flow_file(FIXTURES / "fan_out_balanced.FLOW-v6.3.yaml")
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                    "master_data", "fingerprint")}
               for t in ("COMPANY", "PERSON")}
    bundle = _Bundle2()
    state = Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, doc_lower,
        ontology=OntologyEligibility(children_by_parent={"ORG": ("COMPANY",)}),
        services={"bundle": bundle, "calibrator": Calibrator(weights),
                  "main_entity": bundle.MAIN_ENTITY, "doc_id": "probe-lower"},
    )
    # lowercase "the company" appears twice mid-sentence and must be born
    mention = _obj(state, "the company")
    assert mention is not None, (
        "lowercase 'the company' was never born as a candidate, so it could "
        "never resolve to the registrant"
    )
    protagonist = _obj(state, "Acme Holdings Inc")
    assert mention.attributes.get("resolves_to") == protagonist.object_id
    born = [e for e in _events(state, "keyword_capture")
            if e["inputs"].get("self_reference_born")]
    assert born, "birth did not record any self-reference surface"


def test_repeated_assertions_dedupe_on_the_substituted_identity():
    """Substitution collapses mentions onto one id, multiplying identical triples.

    Measured on NVDA: 32 relationship edges standing on 11 distinct triples, one
    of them asserted six times. Counting those as six edges makes degree a
    measure of how often a filing repeats itself.
    """
    state = _run()
    rels = state.get("relationship_candidate")
    triples = [(r["subject"], r["predicate"], r["object"]) for r in rels]
    assert len(triples) == len(set(triples)), f"duplicate triples survived: {triples}"
    assert all("support" in r for r in rels), (
        "a deduped relationship must carry how many assertions stand behind it"
    )


def test_dedupe_does_not_starve_the_graduation_floor():
    """Support counts ASSERTIONS, not deduped edges.

    Caught on the real NVDA filing: deduping 32 edges into 11 triples dropped
    the admitted graph from 32 relationships to 2, because `admit` counted one
    support per surviving row. The gate never changed — the number feeding it
    did. An entity is supported by how often the document asserts something
    about it, which is exactly what dedupe moved into `support`.
    """
    state = _run()
    rels = state.get("relationship_candidate")
    gates = {e["object_id"]: e["inputs"]["support"]
             for e in _events(state, "graduation_gate")}
    for r in rels:
        assert r["support"] >= 1
    for oid, counted in gates.items():
        asserted = sum(r["support"] for r in rels
                       if oid in (r["subject"], r["object"]))
        assert counted == asserted, (
            f"{oid} was gated on {counted} support but the document makes "
            f"{asserted} assertion(s) about it — dedupe changed what the floor "
            f"is measuring"
        )
