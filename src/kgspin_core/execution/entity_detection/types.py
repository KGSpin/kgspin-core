"""Phase A — entity-detection type surface.

Defines the shared contract that the unified ``detect_entities`` +
``quantum_collapse`` pipeline operates on. Phase A delivers the
**types only**; concrete adapter implementations land in Phases B–D.

Bound VP conditions implemented in this module:

- **C2** — ``CollapseContext.blocklists`` is the *only* path through
  which corpus-/domain-specific suppression data reaches a rule.
  ``CollapseRule`` reads ``context.blocklists.get(name, frozenset())``;
  rules MUST NOT embed corpus knowledge directly.
- **C7** — ``CollapseRule.__init_subclass__`` rejects subclasses whose
  ``evaluate`` body contains forbidden cross-source numeric algebra
  (``gliner.conf > spacy.conf`` and friends). The check is best-effort
  source-pattern matching; the standalone unit suite (test_quantum_collapse)
  pins specific positive + negative cases.

All proto-entity / hint dataclasses use ``model_config = ConfigDict(
extra="forbid")`` at the top level (``ProtoEntity``) per the
fail-fast policy; per-source hint models use ``extra="allow"`` so
Phase-B+ adapters can grow source-specific fields without bumping the
ProtoEntity schema (§Risks of the sprint plan).
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from abc import ABC, abstractmethod
from typing import Any, Dict, FrozenSet, List, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field



# ---------------------------------------------------------------------------
# Per-source hint blocks.
#
# Each hint dataclass is ``extra="allow"`` so Phase B/C/D adapters can add
# source-specific fields (spaCy NER label-variant codes, GLiNER token
# probabilities, etc.) without forcing a ProtoEntity schema bump. The
# top-level ProtoEntity remains ``extra="forbid"`` so a *new source* still
# requires an explicit schema change here, which is the whole point of the
# C2/C7 enforcement surface.
# ---------------------------------------------------------------------------


class SpacyHint(BaseModel):
    """spaCy NER output for one span."""

    model_config = ConfigDict(extra="allow")

    ner_label: str
    conf: float = Field(ge=0.0, le=1.0)


class GLiNERHint(BaseModel):
    """GLiNER classifier output for one span."""

    model_config = ConfigDict(extra="allow")

    type: str
    conf: float = Field(ge=0.0, le=1.0)
    type_distribution: Dict[str, float] = Field(default_factory=dict)


class HarvesterHint(BaseModel):
    """GreedyHarvester output — slug-anchored discovery."""

    model_config = ConfigDict(extra="allow")

    slug: str
    anchor_ref: Optional[str] = None


class GSTHint(BaseModel):
    """GST (Generalized Subject Tagger) output — head/title resolution."""

    model_config = ConfigDict(extra="allow")

    title: Optional[str] = None
    name: Optional[str] = None
    dep_path: Optional[str] = None


class NLIHint(BaseModel):
    """NLI rescan attachment — entailment of a candidate pair."""

    model_config = ConfigDict(extra="allow")

    pair_id: str
    entailment: float = Field(ge=0.0, le=1.0)
    conf: float = Field(ge=0.0, le=1.0)


class AnchorBinding(BaseModel):
    """Fan-out only — binds a proto-entity to a relationship-anchor window."""

    model_config = ConfigDict(extra="allow")

    predicate: str
    role: str  # subject | object


class FanOutHint(BaseModel):
    """Fan-out spine output for one *phrase occurrence* (addendum S2).

    The fan-out family's span proposer (``slug_fan_out``) carries evidence that has no home in
    the discovery-shaped hint blocks: a bundle-declared deterministic anchor, camelCase/ALLCAPS
    proper-noun structure, the section the sentence lives in, and the sentence text itself (the
    keyword-adjacency type signal is scanned over the *sentence*, not a char window).

    ``type_scores`` is the **retained type distribution** — the "bag". It is populated by the
    collapse rule, not by the proposer. Role-compatibility on the fan-out spine
    (``type_scorer._is_type_compatible``) consumes the whole distribution with a dominant-ratio
    superposition test; a single ``entity_type`` cannot express it. Collapse therefore *commits*
    a label without *destroying* the superposition (design.md §1, Option B:
    "collapse PRESERVES the type distribution").
    """

    model_config = ConfigDict(extra="allow")

    # --- identity (the ported text-identity relation: (normalized_text, section_id)) ---
    normalized_text: str
    section_id: str = "default"
    sentence_index: int = 0

    # --- typing inputs, per occurrence ---
    sentence_text: str = ""
    ner_type: Optional[str] = None          # gliner_type or spacy_type
    ner_confidence: Optional[float] = None
    deterministic_anchor: Optional[Dict[str, Any]] = None
    discovery_mode: str = "lexical"

    # --- proper-noun structure (feeds _resolve_type_for_constraint / _dominant_type) ---
    camelcase_proper_noun: bool = False
    allcaps_proper_noun: bool = False
    promoted: bool = False

    # --- collapse OUTPUT: the retained distribution ---
    type_scores: Optional[Dict[str, float]] = None
    recall_tier: str = "CORE"
    provenance_type: str = "lexical"
    anchor_signal: Optional[str] = None


# ---------------------------------------------------------------------------
# ProtoEntity — the unified sparse output type.
# ---------------------------------------------------------------------------


class ProtoEntity(BaseModel):
    """One entity-candidate row. Each source populates its own hint block;
    other source blocks stay None. ``quantum_collapse`` reads the populated
    blocks to decide the final Entity.

    The top-level schema is ``extra="forbid"`` (fail-fast): a new
    source MUST be added as a typed field here, not as a free-form kwarg.
    Per-source hint blocks are ``extra="allow"`` so Phase B/C/D adapters can
    grow source-specific fields without a ProtoEntity schema bump.
    """

    model_config = ConfigDict(extra="forbid")

    span: str

    # Addendum S2: offsets are OPTIONAL.
    #
    # The fan-out spine deliberately creates offset-LESS slugs: the main-entity coreference slug
    # and the deictic-fallback subject slug are constructed with ``char_offset=None`` and the code
    # says why — ``# No spoofed offset``. Those slugs are the main-entity hub
    # the zero-orphan / anchor-restore contract is built on, so they cannot be
    # dropped; and spoofing an offset to satisfy this schema would fabricate provenance, which is
    # disqualifying. Encoding "this entity has no textual offset" honestly is the point.
    #
    # ``reconcile_spans`` gives every offset-less proto its OWN singleton cluster — it has no span
    # to overlap with, so it can never be merged by span.
    char_start: Optional[int] = Field(default=None, ge=0)
    char_end: Optional[int] = Field(default=None, ge=0)

    spacy: Optional[SpacyHint] = None
    gliner: Optional[GLiNERHint] = None
    harvester: Optional[HarvesterHint] = None
    gst: Optional[GSTHint] = None
    nli: Optional[NLIHint] = None
    fanout: Optional[FanOutHint] = None

    anchor_binding: Optional[AnchorBinding] = None


# ---------------------------------------------------------------------------
# AnchorContext — fan-out only argument to detect_entities.
# ---------------------------------------------------------------------------


class AnchorContext(BaseModel):
    """Context passed to ``detect_entities`` in fan-out mode."""

    model_config = ConfigDict(extra="forbid")

    predicate: str
    anchor_position: int = Field(ge=0)
    expected_subject_type: Optional[str] = None
    expected_object_type: Optional[str] = None


# ---------------------------------------------------------------------------
# Producer / Enricher specifications.
#
# These are declarative shells in Phase A. Concrete producer + enricher
# classes (spaCy NER adapter, GLiNER adapter, GST enricher, ...) land in
# Phases B–D. The dispatcher (detect_entities.py) calls ``producer.run(...)``
# / ``enricher.run(...)`` — the protocol is duck-typed here to keep the
# Phase A contract small.
# ---------------------------------------------------------------------------


class ProducerSpec(BaseModel):
    """Declarative spec for one phase-1 producer.

    The Phase A delivery wires a stub-runnable interface; Phases B/C/D
    swap in concrete adapter classes. The ``name`` field is the human-
    readable identifier used in plan registration + dispatcher logs.
    """

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    name: str
    # ``runner`` is intentionally typed as Any in Phase A — the concrete
    # producer-class hierarchy lands in Phase B. The dispatcher invokes
    # ``runner.run(...)``; tests in Phase A use the stub ``EchoProducer``
    # in ``detect_entities.py``.
    runner: Any = None


class EnricherSpec(BaseModel):
    """Declarative spec for one phase-2 enricher."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    name: str
    runner: Any = None


# ---------------------------------------------------------------------------
# CollapseContext — the C2-binding surface.
#
# Blocklists, corpus-specific data, and any domain knowledge a rule needs
# flow through this struct. Rules read via ``context.blocklists.get(name,
# frozenset())`` — they MUST NOT embed corpus knowledge in their class body.
# ---------------------------------------------------------------------------


class CollapseContext(BaseModel):
    """Bundle + coref + blocklist surface available to every CollapseRule.

    **C2 binding:** ``blocklists`` is the only domain-knowledge channel into
    a rule. The dict is keyed by blocklist name (e.g. ``"drug_brands"``);
    rules consult via ``context.blocklists.get(name, frozenset())`` and
    fall back to an empty frozenset when the corpus doesn't ship that
    list. The frozenset value type prevents in-rule mutation.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    # ``Any`` here keeps the Phase A test surface free of the heavy
    # kgspin-interface Bundle import. Phase B+ pipeline integration passes
    # the real compiled bundle through.
    bundle: Any = None
    coref_map: Any = None
    self_ref_tokens: List[str] = Field(default_factory=list)
    blocklists: Dict[str, FrozenSet[str]] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Decision — the per-cluster output of a CollapseRule.
# ---------------------------------------------------------------------------


class Decision(BaseModel):
    """What one rule decided about one cluster of proto-entities.

    A rule may:
    - ``EMIT`` an Entity payload,
    - ``DROP`` the cluster (insufficient evidence per this rule's logic),
    - ``PASS`` the cluster downstream to the next rule.

    The verbatim L-Module port (Phase B+) needs at least these three
    branches to reproduce its current behaviour byte-for-byte.
    """

    model_config = ConfigDict(extra="allow")

    action: str = Field(pattern="^(EMIT|DROP|PASS)$")
    # The emitted entity payload — type/role/name/attribution/confidence.
    # Phase A leaves this as a free-form dict because the concrete Entity
    # dataclass that the L-Module port will populate lives in
    # ``execution/_extractor_types`` and Phase A does not depend on it
    # (keeps the unit-test suite orchestrator-free per C4).
    entity: Optional[Dict[str, Any]] = None
    # Optional rule-level diagnostic message; surfaces in logs but not
    # propagated to entity attribution unless the rule chooses to.
    reason: Optional[str] = None


# ---------------------------------------------------------------------------
# CollapseRule — abstract base with C7 enforcement at subclass time.
# ---------------------------------------------------------------------------


_CROSS_SOURCE_FIELDS = frozenset({"spacy", "gliner", "harvester", "gst", "nli"})


class CrossSourceAlgebraError(TypeError):
    """Raised at class-registration time when a CollapseRule subclass'
    ``evaluate`` body contains forbidden cross-source numeric algebra.

    **C7 binding:** confidences from spaCy / GLiNER / harvester / GST /
    NLI are in incommensurable units and MUST NOT be compared
    algebraically.
    """


def _extract_source_name(node: ast.AST) -> Optional[str]:
    """If ``node`` ends in ``<source>.conf`` (or ``.conf.<anything>``), return
    the source name. Walks any number of leading attribute/subscript
    chains so we match `proto.spacy.conf`, `cluster[0].spacy.conf`,
    `self.x.spacy.conf`, etc.

    Returns None if the node does not terminate in a recognized source's
    ``.conf``.
    """
    # Final attribute must be ``.conf``.
    if not isinstance(node, ast.Attribute) or node.attr != "conf":
        return None
    parent = node.value
    # The attribute *immediately under* .conf must be a source name
    # (proto.spacy.conf — parent is ``proto.spacy`` whose .attr is "spacy").
    if isinstance(parent, ast.Attribute) and parent.attr in _CROSS_SOURCE_FIELDS:
        return parent.attr
    return None


class _CrossSourceConfVisitor(ast.NodeVisitor):
    """Walks an evaluate() AST and raises when it finds a Compare node
    whose left and right both terminate in ``<source>.conf`` for two
    distinct sources.
    """

    def __init__(self, owner_name: str) -> None:
        self.owner_name = owner_name

    def visit_Compare(self, node: ast.Compare) -> None:  # noqa: N802
        operands: List[ast.AST] = [node.left, *node.comparators]
        sources = [_extract_source_name(op) for op in operands]
        # Distinct sources present in the same comparison → C7 violation.
        present = [s for s in sources if s is not None]
        if len(set(present)) >= 2:
            offending = " vs ".join(sorted(set(present)))
            raise CrossSourceAlgebraError(
                f"CollapseRule subclass {self.owner_name!r} has a forbidden "
                f"cross-source comparison in evaluate() between "
                f"{offending} confidences. Source-specific confidences are "
                f"in incommensurable units (C7). Use "
                f"boolean source-presence + per-source threshold predicates."
            )
        self.generic_visit(node)


class CollapseRule(ABC):
    """One rule that decides what to emit for a span-reconciled cluster.

    **C7 binding (enforced via __init_subclass__):** the ``evaluate`` body
    may NOT contain a Compare node whose operands terminate in two
    distinct ``<source>.conf`` attribute chains (``gliner.conf > spacy.conf``
    etc.). Rules that need to weigh evidence across sources must use
    boolean source-presence + per-source threshold predicates.

    The check is an AST walk on the ``evaluate`` source so it doesn't
    care about indentation, leading expressions (`cluster[0].spacy.conf`),
    or operator spacing. When the source is unavailable (e.g. dynamically
    generated rule classes), the check no-ops — C7 is a best-effort
    guard, not a soundness boundary; the unit-test suite pins the
    common positive + negative cases.
    """

    @classmethod
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        evaluate = cls.__dict__.get("evaluate")
        if evaluate is None:
            # Subclass inherits ``evaluate`` from a parent — already vetted.
            return
        try:
            source = textwrap.dedent(inspect.getsource(evaluate))
        except (TypeError, OSError):  # pragma: no cover — defensive
            # Source unavailable (e.g. dynamically generated class in
            # tests). C7 is a best-effort lint, not a soundness boundary.
            return
        try:
            tree = ast.parse(source)
        except SyntaxError:  # pragma: no cover — defensive
            return
        _CrossSourceConfVisitor(cls.__name__).visit(tree)

    @abstractmethod
    def evaluate(
        self,
        cluster: Sequence[ProtoEntity],
        context: CollapseContext,
    ) -> Decision:
        """Decide what to do with one span-reconciled cluster."""


class CollapseRuleSet:
    """Ordered collection of CollapseRules.

    The first rule that returns a non-PASS Decision wins. If every rule
    returns PASS, ``quantum_collapse`` drops the cluster (no rule claimed
    it). This mirrors the L-Module's pre-port "rule chain" behaviour.
    """

    def __init__(self, rules: Sequence[CollapseRule]) -> None:
        self._rules: List[CollapseRule] = list(rules)

    def __iter__(self):
        return iter(self._rules)

    def __len__(self) -> int:
        return len(self._rules)

    @property
    def rules(self) -> List[CollapseRule]:
        return list(self._rules)


# ---------------------------------------------------------------------------
# EntityDetectionPlan — what the dispatcher executes.
# ---------------------------------------------------------------------------


class EntityDetectionPlan(BaseModel):
    """Declarative plan: phase-1 producers, phase-2 enrichers, collapse
    rules. Wired into ``detect_entities`` + ``quantum_collapse``.

    **The plan IS the tier.**
    ``run_unified_fan_out_pass`` used to infer a tier *string* from the
    producer-name set (``_classify_plan_tier``) and then hard-code that
    tier's behaviour in an ``if/elif`` in the router. That string was
    carrying three pieces of behaviour that lived nowhere else. They are
    now plan DATA:

    * ``bundle_overrides`` — the per-call ``ExecutionContext`` overlay
      (the rapid tier's heavy-toggle disable). Note ``table_to_sentences``
      changes the *text the anchor scanner sees*, so this is a semantic
      declaration, not a performance hint.
    * ``drop_relationship_methods`` — the post-pass relationship filter
      (rapid drops harvester-augmented extraction methods).
    * ``label`` — observability only; surfaces as ``tier=`` in the logs.

    The phase-2 enricher dispatch was already plan-declared
    (``phase_2_enrichers``) and needed no new field.

    **Consequence:** a hand-built plan no longer inherits tier behaviour by
    producer-name inference. Behaviour is declared, not guessed. The three
    canonical ``build_fan_out_*_plan`` builders are the only production
    plan constructors, and each declares its own.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    phase_1_producers: List[ProducerSpec] = Field(default_factory=list)
    phase_2_enrichers: List[EnricherSpec] = Field(default_factory=list)
    # Note: ``collapse_rules`` is a CollapseRuleSet instance, not a list
    # of specs — the Phase A plans construct the set eagerly.
    collapse_rules: Any = None

    label: str = ""
    bundle_overrides: Dict[str, bool] = Field(default_factory=dict)
    drop_relationship_methods: List[str] = Field(default_factory=list)

    # Self-reference declaration mining, promoted into the plan.
    #
    # This was the FOURTH per-tier behaviour, and it lived OUTSIDE the plan: a block inside
    # ``FanOutRapidExtractor.extract`` that mined the filer's self-reference declaration
    # ("we / us / the Company refer to <FILER>") into the coref map — and was simply ABSENT from
    # balanced and deep. Because it was invisible to the plan-as-tier model, a careful
    # plan-based elimination could not find it: it is what actually separated rapid from balanced,
    # byte-exactly, and what an earlier analysis mis-attributed to ``table_to_sentences``.
    #
    # Its absence made the "richer" tiers STRICTLY WORSE on filings: without the declaration, the
    # filer's self-references never resolve, so the products they introduce ("we offer ... our
    # GPUs") never bind to the filer and fall out of the graph entirely. On NVDA's 10-K that is
    # 3 COMMERCIAL_OFFERING entities (GPUs/CPUs/DPUs) and their 3 ``offers`` edges — the canonical
    # connect entity type.
    #
    # Declaring it here, and dispatching it from ONE place, is what finally makes
    # "the plan IS the tier" true. It is not a block copy-pasted into three extractor files.
    declaration_mining: bool = False


__all__ = [
    "AnchorBinding",
    "AnchorContext",
    "CollapseContext",
    "CollapseRule",
    "CollapseRuleSet",
    "CrossSourceAlgebraError",
    "Decision",
    "EnricherSpec",
    "EntityDetectionPlan",
    "GLiNERHint",
    "GSTHint",
    "HarvesterHint",
    "NLIHint",
    "ProducerSpec",
    "ProtoEntity",
    "SpacyHint",
]
