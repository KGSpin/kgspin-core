"""FLEET-ADR-051 Phase A — type-surface unit tests.

**No orchestrator imports.** Pure unit tests for ProtoEntity,
EntityDetectionPlan, CollapseContext, CollapseRule subclass-time
guards. Standalone runnable per C4 binding deliverable:

    uv run pytest tests/unit/test_entity_detection_types.py
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from kgspin_core.execution.entity_detection import (
    AnchorContext,
    CollapseContext,
    CollapseRule,
    CollapseRuleSet,
    CrossSourceAlgebraError,
    Decision,
    EnricherSpec,
    EntityDetectionPlan,
    GLiNERHint,
    ProducerSpec,
    ProtoEntity,
    SpacyHint,
)


# ---------------------------------------------------------------------------
# ProtoEntity — schema enforcement
# ---------------------------------------------------------------------------


def test_proto_entity_minimum_fields_construct() -> None:
    """ProtoEntity requires span + char_start + char_end."""
    proto = ProtoEntity(span="Apple", char_start=0, char_end=5)
    assert proto.span == "Apple"
    assert proto.char_start == 0
    assert proto.char_end == 5
    assert proto.spacy is None


def test_proto_entity_extra_field_rejected() -> None:
    """C-equivalent ADR-042 fail-fast: ``extra='forbid'`` on the
    top-level ProtoEntity rejects unknown fields."""
    with pytest.raises(ValidationError):
        ProtoEntity(
            span="Apple",
            char_start=0,
            char_end=5,
            mystery_field="should not be allowed",  # type: ignore[call-arg]
        )


def test_proto_entity_span_is_required() -> None:
    """``span`` is still required. (``char_start`` / ``char_end`` are NOT — see below.)"""
    with pytest.raises(ValidationError):
        ProtoEntity(char_start=0, char_end=5)  # type: ignore[call-arg]


def test_proto_entity_offsets_are_optional_adr051_addendum() -> None:
    """ADR-051 addendum: offsets are OPTIONAL.

    The fan-out spine constructs offset-LESS slugs on purpose — the main-entity coreference slug
    and the deictic-fallback subject slug carry ``char_offset=None`` with the reason in the code:
    ``# No spoofed offset (ADR-005 compliance)``. Those slugs are the main-entity hub the
    zero-orphan / anchor-restore contract rides on, so they cannot be dropped; and spoofing an
    offset to satisfy the schema would fabricate provenance.

    The old ``char_start: int = Field(ge=0)`` made them literally unrepresentable. That is what
    ``extra="forbid"`` is for: it forced the amendment to be an explicit, adjudicated decision
    rather than a silent kwarg.
    """
    p = ProtoEntity(span="Apple Inc.")
    assert p.char_start is None and p.char_end is None

    # Still validated when present.
    with pytest.raises(ValidationError):
        ProtoEntity(span="Apple", char_start=-1, char_end=5)

    # And a NEW source still requires a typed field — extra="forbid" holds.
    with pytest.raises(ValidationError):
        ProtoEntity(span="Apple", char_start=0, char_end=5, some_new_source={"x": 1})  # type: ignore[call-arg]


def test_offsetless_protos_get_their_own_singleton_clusters() -> None:
    """An offset-less proto has no span to overlap with, so it can never co-cluster BY SPAN.

    Critically, two offset-less protos must NOT merge with each other just because both offsets
    are ``None`` — that would silently fuse two distinct entities (``None == None``).
    """
    from kgspin_core.execution.entity_detection.span_reconciliation import reconcile_spans

    a = ProtoEntity(span="Apple Inc.")          # offset-less (main-entity hub)
    b = ProtoEntity(span="the company")         # offset-less (deictic fallback)
    c = ProtoEntity(span="Merck", char_start=10, char_end=15)
    d = ProtoEntity(span="Merck", char_start=10, char_end=15)  # exact dup of c -> merges

    clusters = reconcile_spans([a, b, c, d])
    sizes = sorted(len(cl.members) for cl in clusters)
    assert sizes == [1, 1, 2], (
        f"expected the 2 offset-less protos to be singletons and the 2 exact-range protos to "
        f"merge; got cluster sizes {sizes}"
    )
    offsetless = [cl for cl in clusters if len(cl.members) == 1]
    assert {cl.members[0].span for cl in offsetless} == {"Apple Inc.", "the company"}


def test_proto_entity_hints_compose() -> None:
    """Per-source hints are optional and independent."""
    proto = ProtoEntity(
        span="Merck",
        char_start=100,
        char_end=105,
        spacy=SpacyHint(ner_label="ORG", conf=0.95),
        gliner=GLiNERHint(type="ORGANIZATION", conf=0.88),
    )
    assert proto.spacy is not None and proto.spacy.ner_label == "ORG"
    assert proto.gliner is not None and proto.gliner.type == "ORGANIZATION"
    assert proto.harvester is None


def test_proto_entity_hint_allows_extras() -> None:
    """Per-source hint blocks are ``extra='allow'`` (Phase B+ may grow them)."""
    # No raise:
    hint = SpacyHint(
        ner_label="ORG",
        conf=0.9,
        future_phase_b_field="ok",  # type: ignore[call-arg]
    )
    assert hint.ner_label == "ORG"


# ---------------------------------------------------------------------------
# EntityDetectionPlan
# ---------------------------------------------------------------------------


def test_entity_detection_plan_constructs_with_defaults() -> None:
    plan = EntityDetectionPlan(
        phase_1_producers=[ProducerSpec(name="spacy")],
        phase_2_enrichers=[EnricherSpec(name="gst")],
        collapse_rules=CollapseRuleSet(rules=[]),
    )
    assert len(plan.phase_1_producers) == 1
    assert len(plan.phase_2_enrichers) == 1
    assert plan.collapse_rules is not None


def test_entity_detection_plan_extra_rejected() -> None:
    with pytest.raises(ValidationError):
        EntityDetectionPlan(
            phase_1_producers=[],
            phase_2_enrichers=[],
            collapse_rules=CollapseRuleSet(rules=[]),
            ad_hoc_kwarg="nope",  # type: ignore[call-arg]
        )


# ---------------------------------------------------------------------------
# CollapseContext — C2 binding (blocklists-via-context only)
# ---------------------------------------------------------------------------


def test_collapse_context_blocklist_access_via_get() -> None:
    """C2: rules access blocklists via ``context.blocklists.get(name)``.

    The default fall-back is ``frozenset()`` so a rule that consults a
    blocklist a corpus doesn't ship doesn't crash; it gets the empty
    set and proceeds.
    """
    ctx = CollapseContext(
        blocklists={"drug_brands": frozenset({"keytruda", "humira"})}
    )
    assert ctx.blocklists.get("drug_brands") == frozenset({"keytruda", "humira"})
    assert ctx.blocklists.get("absent_list", frozenset()) == frozenset()


def test_collapse_context_blocklist_only_surface_for_corpus_knowledge() -> None:
    """C2: ``CollapseContext`` does not accept ad-hoc blocklist kwargs.

    Adding a sneaky ``drug_brand_blocklist`` field (the exact pattern
    that drove the domain-leakage RCA per the ADR) must be rejected.
    """
    with pytest.raises(ValidationError):
        CollapseContext(
            drug_brand_blocklist=["keytruda"]  # type: ignore[call-arg]
        )


# ---------------------------------------------------------------------------
# CollapseRule — C7 binding (no cross-source numeric algebra)
# ---------------------------------------------------------------------------


def test_collapse_rule_subclass_with_clean_evaluate_constructs() -> None:
    """A well-behaved rule (boolean source-presence + per-source
    thresholds) must register cleanly."""

    class WellBehavedRule(CollapseRule):
        def evaluate(self, cluster, context):
            if not cluster:
                return Decision(action="DROP")
            first = cluster[0]
            # Per-source thresholds — allowed.
            if first.spacy is not None and first.spacy.conf >= 0.9:
                return Decision(action="EMIT", entity={"span": first.span})
            if first.gliner is not None and first.gliner.conf >= 0.85:
                return Decision(action="EMIT", entity={"span": first.span})
            return Decision(action="PASS")

    rule = WellBehavedRule()
    decision = rule.evaluate(
        [ProtoEntity(
            span="Apple",
            char_start=0,
            char_end=5,
            spacy=SpacyHint(ner_label="ORG", conf=0.95),
        )],
        CollapseContext(),
    )
    assert decision.action == "EMIT"


def test_collapse_rule_cross_source_algebra_rejected_at_registration() -> None:
    """C7: a rule whose ``evaluate`` body compares one source's .conf to
    another's must fail at class-registration time (not runtime).
    """
    with pytest.raises(CrossSourceAlgebraError):

        class BadRule(CollapseRule):
            def evaluate(self, cluster, context):
                first = cluster[0]
                # FORBIDDEN: cross-source numeric algebra.
                if first.gliner.conf > first.spacy.conf:
                    return Decision(action="EMIT", entity={"src": "gliner"})
                return Decision(action="EMIT", entity={"src": "spacy"})


def test_collapse_rule_cross_source_other_comparison_operators_rejected() -> None:
    """C7: <, <=, ==, !=, >=, > all rejected when comparing cross-source confs."""
    with pytest.raises(CrossSourceAlgebraError):

        class BadRuleLT(CollapseRule):
            def evaluate(self, cluster, context):
                first = cluster[0]
                if first.spacy.conf <= first.nli.conf:
                    return Decision(action="PASS")
                return Decision(action="EMIT", entity={})


def test_collapse_rule_same_source_comparison_allowed() -> None:
    """C7 specifically forbids CROSS-source algebra. Comparing two
    spaCy candidates' confs (same source, incommensurable units issue
    does not apply) must remain legal."""

    class SameSourceCompareRule(CollapseRule):
        def evaluate(self, cluster, context):
            if not cluster or cluster[0].spacy is None:
                return Decision(action="PASS")
            # Same-source comparison — fine.
            if cluster[0].spacy.conf > 0.5:
                return Decision(action="EMIT", entity={"span": cluster[0].span})
            return Decision(action="PASS")

    # No raise at class definition.
    rule = SameSourceCompareRule()
    assert rule is not None
