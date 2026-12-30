"""`relationships.<REL>.formation.subject_gate`.

The sixth DEAD-WIRE-WATCH row. `relationships.offers.formation.subject_gate` is
declared `enabled` in `financial-v6.3.3` and the sweep read it as FLAT on all
five real filings (a held-out filing: `52/95` armed, `52/95` disabled).

**It is not a dead read.** Measured on a held-out filing, `discovery_deep`
at FINAL-5, the SAME `formation` block's two sibling sub-features fire 59 times
at `extract_relationships_trigger`::

    ('object_typing_by_role', 'applied'): 30
    ('subject_coreference',   'applied'): 29
    subject_gate events:                   0

So the block is loaded, the seam is reached, and the gate's own value is read
on every hit. What was missing is that **arm (A) could not be observed at all**.

The gate has three arms. (B) and (C) each `_mark` when they seat the
protagonist. (A) — the arm that REMOVES a suppressed candidate from the subject
pool — was a list comprehension::

    rejected = [(pos, o) for pos, o in before_all if spec_gate and suppressed(o)]
    before   = [(pos, o) for pos, o in before_all if not (spec_gate and suppressed(o))]

A list comprehension emits nothing. A bundle-armed decision that changes WHICH
candidate takes a seat is a contract-1.3 event; without one, "the field is flat"
and "the field acted and nothing downstream moved" are the same reading, and the
sweep could not tell them apart. That is the shape of an earlier defect, in the gate this
time.

This pins the event. It does not change what ships — arm (A) filtered exactly
as it filtered before.
"""

from __future__ import annotations

from tests._fixture_flows import served_fixture_dir  # fixture-roster sweep 2026-09-24

from .test_phaseb_discovery_wiring import _ArtifactDouble  # noqa: E402


# `Beta Division Corporation` is the descriptor arm (A) exists to remove: the
# trailing designator types it COMPANY and the stoplist token `division` marks
# it OUTVOTABLE — suppressed, still typed, and therefore still in the subject
# pool. It precedes the trigger, so without the gate it takes the subject seat
# that belongs to the registrant.
DOC = (
    "Acme Holdings Inc. is the registrant. "
    "Acme Holdings Inc. offers Gamma Platform to customers. "
    "Beta Division Corporation offers Gamma Platform to customers. "
    "Beta Division Corporation offers Gamma Platform again this year. "
)


class _GateBundle(_ArtifactDouble):
    """`offers` arms `subject_gate`, exactly as `financial-v6.3.3` does.

    the content is in the YAML schema's shape and served by a real
    NativeBundle."""

    MAIN_ENTITY = "Acme Holdings Inc."
    PROTAGONIST = {"self_reference": ["the company"]}
    ONTOLOGY = {
        "COMPANY": {
            "keywords": [],
            "anchors": [{"tokens": ["Inc.", "Corporation"], "position": "trailing"}],
            # OUTVOTABLE, not a veto: a `whole_surface` match would hard-veto
            # the candidate at admission and it would never reach the subject
            # pool at all, which tests admission rather than the gate.
            "stoplist": {"compositional": [{"tokens": ["division"]}]},
            "negation": [{"tokens": ["not"], "window": 3}],
            "evidence_weights": {"spacy": {"value": 0.8, "subtype_prior": {"value": 1.0, "lineage": "bootstrap"}}},
        },
    }
    TIERS = {"ORG": ["COMPANY"]}
    RELATIONSHIPS = {
        "offers": {"anchors": ["offers"], "signal_strength": 0.3,
                   "subject_types": ["COMPANY"], "object_types": ["COMPANY"],
                   "formation": {"subject_gate": "enabled"}},
    }


class _UnarmedGateBundle(_GateBundle):
    """The domain says nothing. No filtering, and so nothing to announce."""

    RELATIONSHIPS = {
        "offers": {k: v for k, v in _GateBundle.RELATIONSHIPS["offers"].items()
                   if k != "formation"},
    }


_RUNS: dict = {}


def _run(bundle_cls):
    key = bundle_cls.__name__
    if key in _RUNS:
        return _RUNS[key]

    from kgspin_core.algebra import Calibrator
    from kgspin_core.algebra.ontology import OntologyEligibility
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.compiler import compile_flow_file
    from kgspin_core.flow.executor import Executor
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS

    flow = compile_flow_file(
        served_fixture_dir()
        / "discovery_balanced.FLOW.yaml")
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                    "master_data", "seat_prior")}
               for t in ("COMPANY", "PERSON")}
    bundle = bundle_cls()
    state = Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, DOC,
        ontology=OntologyEligibility(children_by_parent={"ORG": ("COMPANY",)}),
        log_level="verbose",
        services={"bundle": bundle, "calibrator": Calibrator(weights),
                  "main_entity": bundle.MAIN_ENTITY,
                  "doc_id": "subject-gate"},
    )
    _RUNS[key] = state
    return state


def _suppressed_ids(state):
    return {o.object_id for o in state.get("entity_candidate")
            if o.attributes.get("suppressions")}


def _gate_events(state, gate: str):
    return [e for e in state.signal_ledger()["mechanism_events"]
            if e["mechanism"] == "endpoint_type_binding"
            and e["inputs"].get("gate") == gate]


# ---------------------------------------------------------------------------
# the mechanism — a declared event, not a new one
# ---------------------------------------------------------------------------


def test_arm_a_reuses_the_gates_own_mechanism_and_reason_code():
    """Arms (B) and (C) already report as `endpoint_type_binding` with
    `reason_code='subject_gate'`. Arm (A) is the same gate reaching the same
    kind of decision, so it reports under the same names — a third name for one
    gate would make "how often did subject_gate act?" three queries."""
    import inspect

    from kgspin_core.flow import spine_bindings

    source = inspect.getsource(spine_bindings)
    # arm (A)'s label is spelled out rather than the bare letter its siblings
    # use — see the comment at the emit site: a one-character "A" is the
    # English article to the domain-literal lint, which reads every string
    # constant in this file.
    for gate in ('gate="A-suppressed-subject"', 'gate="B"', 'gate="C"'):
        assert gate in source, f"{gate} must identify its arm"


def test_arm_a_announces_every_subject_it_removes():
    """THE DEFECT. Before this sprint the removal happened inside a list
    comprehension and left no line in the ledger."""
    state = _run(_GateBundle)
    # the fixture's own precondition, asserted rather than assumed: a skip here
    # would read exactly like the defect (no events) and pass forever.
    assert _suppressed_ids(state), (
        "the fixture no longer produces a suppressed typed candidate; nothing "
        "about arm (A) is being tested")
    events = _gate_events(state, "A-suppressed-subject")
    assert events, "arm (A) removed a subject and said nothing"
    for event in events:
        assert event["outcome"] == "refused"
        assert event["inputs"]["reason_code"] == "subject_gate"
        assert event["inputs"]["bundle_key"] == \
            "relationships.offers.formation.subject_gate"
        assert event["inputs"]["value_used"] == "enabled"
        assert event["inputs"]["seat"] == "subject"
        assert event["object_id"], "the removed candidate must be named"


def test_an_unarmed_predicate_removes_nothing_and_announces_nothing():
    """AC-6 arm C. The event exists because the gate acted, never because the
    code path was walked."""
    assert not _gate_events(_run(_UnarmedGateBundle), "A-suppressed-subject")


def test_every_announced_removal_names_a_candidate_that_carries_a_suppression():
    """The event must report the gate's OWN predicate, not the loop it sits in.

    Arm (A) removes a subject because `suppressed(o)` is true of it — a
    descriptor or conceptual surface that carries a suppression from
    `evidence_anchors`. An event naming a candidate with no suppression would
    mean the announcement had drifted from the decision, which is the failure
    an announcement is supposed to prevent.
    """
    state = _run(_GateBundle)
    events = _gate_events(state, "A-suppressed-subject")
    assert events, "arm (A) removed a subject and said nothing"
    carries = _suppressed_ids(state)
    named = {e["object_id"] for e in events}
    assert named <= carries, (
        f"arm (A) announced {sorted(named - carries)}, which carry no "
        f"suppression — the event does not match the gate's predicate")
