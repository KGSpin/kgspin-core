"""
Q-Head: Consistency Validator for Uncertain Extractions

The Q-Head is triggered ONLY for low-confidence extractions (< 0.85).
It uses an LLM backend to validate that:
1. Entity types make semantic sense for the relationship
2. The evidence sentence actually supports the claimed relationship
3. There are no logical contradictions (negation, conditionals)

Every rule is read from the bundle of record (``relationships.<REL_NAME>``):
the seat types, the negation cues and the definition the prompt carries. The
engine holds no relationship vocabulary of its own; a predicate the bundle
does not describe is not constrained.

Without ``bundle=`` the validator applies NO rules. Until 2026-09-27 it fell
back to a built-in finance table (``RELATIONSHIP_CONSTRAINTS``); that table was
removed and there is no default.

Design principles:
- Only called for uncertain cases (cost control)
- Returns clear accept/reject decisions with rationale
- Tracks validation decisions for training feedback
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


from ..agents._call_site_overrides import (
    resolve_call_backend,
    validate_call_overrides,
)
from ..agents.backend_factory import DefaultBackendFactory
from ..agents.backends import ModelBackend
from ..models.lineage import Relationship


def _utc_now() -> datetime:
    """Return current UTC time as timezone-aware datetime."""
    return datetime.now(timezone.utc)


class ValidationDecision(Enum):
    """Q-Head validation decision."""
    ACCEPT = "accept"  # Extraction is valid
    REJECT = "reject"  # Extraction is invalid
    UNCERTAIN = "uncertain"  # Cannot determine, needs human review


@dataclass
class ValidationResult:
    """Result of Q-Head validation."""
    decision: ValidationDecision
    confidence: float  # Q-Head's confidence in its decision
    rationale: str  # Why this decision was made

    # For rejected extractions
    rejection_reason: Optional[str] = None
    violation_type: Optional[str] = None  # "entity_type", "evidence", "negation", "contradiction"
    #: The declared schema path a rule verdict rests on
    #: (``relationships.<REL_NAME>.subject_types`` …); ``None`` for LLM verdicts.
    constraint_source: Optional[str] = None

    # For accepted extractions
    corrected_relationship: Optional[Dict] = None  # If minor corrections needed

    # Metadata
    validator_version: str = "v1.0.0"
    validation_timestamp: datetime = field(default_factory=_utc_now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision.value,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "rejection_reason": self.rejection_reason,
            "violation_type": self.violation_type,
            "constraint_source": self.constraint_source,
            "corrected_relationship": self.corrected_relationship,
            "validator_version": self.validator_version,
            "validation_timestamp": self.validation_timestamp.isoformat(),
        }


@dataclass
class ValidationCandidate:
    """A candidate extraction to validate."""
    subject_text: str
    subject_type: str
    predicate: str
    object_text: str
    object_type: str
    evidence_sentence: str
    fingerprint_similarity: float
    chunk_id: str
    #  GlobalDocumentMemory context for resolution provenance
    memory_context: Optional[str] = None


@dataclass(frozen=True)
class RelationshipConstraint:
    """What the bundle declares about ONE predicate, as the validator reads it.

    Every field is a declared read of ``relationships.<REL_NAME>`` — the seat
    types and the definition through ``anchor_scan`` (the view the anchor
    scanner and the agentic prompt payload already read), the negation cues
    through ``negation``. An empty field is a predicate that declares nothing
    for it, and nothing is checked for it: the engine never supplies a type,
    a cue or a definition of its own.
    """

    predicate: str
    subject_types: Tuple[str, ...] = ()
    object_types: Tuple[str, ...] = ()
    anchors: Tuple[str, ...] = ()
    negation: Tuple[str, ...] = ()
    definition: str = ""

    def source(self, leaf: str) -> str:
        """The schema path a verdict cites, e.g. ``relationships.acquired.subject_types``."""
        return f"relationships.{self.predicate}.{leaf}"


def constraints_from_bundle(bundle: Any) -> Dict[str, RelationshipConstraint]:
    """Every predicate's :class:`RelationshipConstraint`, read from ``bundle.relationships``.

    ``None`` (no bundle) yields ``{}`` — no predicate is constrained. There is
    no fallback table: a relationship type the bundle does not declare, or
    declares without a signature, passes the rule checks untouched and is left
    to the LLM check (whose prompt then carries no definition for it either).
    """
    if bundle is None:
        return {}
    out: Dict[str, RelationshipConstraint] = {}
    for name, rel in bundle.relationships.items():
        scan = rel.anchor_scan
        out[name] = RelationshipConstraint(
            predicate=name,
            subject_types=tuple(str(t) for t in scan.get("source") or ()),
            object_types=tuple(str(t) for t in scan.get("target") or ()),
            anchors=tuple(str(t) for t in scan.get("keywords") or ()),
            negation=tuple(str(t) for t in rel.negation or ()),
            definition=str(scan.get("definition") or ""),
        )
    return out


def _negated_anchor(constraint: RelationshipConstraint, evidence: str) -> Optional[Dict[str, Any]]:
    """The first of the predicate's own anchors that one of its declared
    negation cues negates in ``evidence``, or ``None``.

    The schema's semantics, not a substring test: a ``relationships.<REL>.negation``
    cue is "bound to THIS rel's anchor matches" at the negation sugar's declared
    position and window (``capabilities.adornments``, default preceding / 3
    tokens), inside one sentence — so "the Company does not guarantee …" elsewhere
    in the evidence negates nothing. ``RelationshipView.negation`` serves the
    entries' tokens, so an entry-level position/window override is not seen
    here; the declared defaults apply.
    """
    from kgspin_core.capabilities.adornments import effective_adornments
    from kgspin_core.execution._type_negation import cue_tokens, marker_negation

    if not constraint.negation or not constraint.anchors or not evidence:
        return None
    cues = cue_tokens([effective_adornments("negation", {"tokens": list(constraint.negation)})])
    whole = [(0, len(evidence))]
    for anchor in constraint.anchors:
        hit = marker_negation(evidence, whole, anchor, cues)
        if hit is not None:
            return {"anchor": anchor, **hit}
    return None


class QHeadValidator:
    """
    Q-Head validator for uncertain extractions.

    Validates extractions using a combination of:
    1. Rule-based checks read from the bundle: seat types
       (``relationships.<REL>.subject_types`` / ``object_types``) and negation
       cues bound to the predicate's anchors (``relationships.<REL>.negation``).
    2. LLM-based semantic validation via ``ModelBackend`` (when rules are
       insufficient and a backend is configured).

    Async/sync note:
        ``validate()`` is ``async def`` but ``ModelBackend.complete()`` is
        synchronous — the LLM HTTP call will block the event loop for the
        duration of the request. In high-throughput async contexts,
        schedule this on an executor (``asyncio.to_thread(...)``). If the
        blocking becomes a real bottleneck, promote ``ModelBackend`` to
        expose an async protocol method — that's a separate design
        decision and out of scope for this class.
    """

    VERSION = "v1.0.0"

    def __init__(
        self,
        backend: Optional[ModelBackend] = None,
        use_rules_only: bool = False,
        *,
        alias_resolver: Optional[Any] = None,
        factory: Optional[Any] = None,
        bundle: Optional[Any] = None,
    ):
        """
        Initialize Q-Head validator.

        Args:
            backend: Optional ``ModelBackend`` for LLM-assisted semantic
                     validation. If ``None``, the validator uses rules
                     only and never issues an LLM call.
            use_rules_only: If ``True``, skip LLM validation entirely
                            even when a backend is configured.
            alias_resolver: :class:`LLMAliasResolver` injected so
                call-time ``llm_alias=`` overrides on :meth:`validate`
                resolve against admin.
            factory: :class:`BackendFactory` implementation (defaults to
                :class:`DefaultBackendFactory`).
            bundle: the :class:`~kgspin_core.flow.native_bundle.NativeBundle`
                of record. Its relationship signatures, negation cues and
                definitions are the ONLY source of rules and prompt
                definitions; without one no predicate is constrained.
        """
        self._backend = backend
        self.use_rules_only = use_rules_only
        self._alias_resolver = alias_resolver
        self._factory = factory or DefaultBackendFactory
        self.constraints: Dict[str, RelationshipConstraint] = constraints_from_bundle(bundle)

    def _check_entity_type_constraints(
        self,
        candidate: ValidationCandidate,
    ) -> Optional[ValidationResult]:
        """
        Check if entity types are valid for the relationship.

        Returns ValidationResult if constraint violated, None if OK.
        """
        constraint = self.constraints.get(candidate.predicate)
        if constraint is None:
            return None  # the bundle does not declare the predicate: no rule

        valid_subj = list(constraint.subject_types)
        if valid_subj and candidate.subject_type not in valid_subj:
            return ValidationResult(
                decision=ValidationDecision.REJECT,
                confidence=0.95,
                rationale=f"Subject type '{candidate.subject_type}' not valid for '{candidate.predicate}' relationship",
                rejection_reason=f"Expected subject type in {valid_subj}, got {candidate.subject_type}",
                violation_type="entity_type",
                constraint_source=constraint.source("subject_types"),
            )

        valid_obj = list(constraint.object_types)
        if valid_obj and candidate.object_type not in valid_obj:
            return ValidationResult(
                decision=ValidationDecision.REJECT,
                confidence=0.95,
                rationale=f"Object type '{candidate.object_type}' not valid for '{candidate.predicate}' relationship",
                rejection_reason=f"Expected object type in {valid_obj}, got {candidate.object_type}",
                violation_type="entity_type",
                constraint_source=constraint.source("object_types"),
            )

        return None  # Constraints satisfied

    def _check_negation(
        self,
        candidate: ValidationCandidate,
    ) -> Optional[ValidationResult]:
        """
        Check whether one of the predicate's declared negation cues negates
        one of its declared anchors in the evidence.

        Returns ValidationResult if negation detected, None if OK.
        """
        constraint = self.constraints.get(candidate.predicate)
        if constraint is None:
            return None

        hit = _negated_anchor(constraint, candidate.evidence_sentence)
        if hit is None:
            return None
        return ValidationResult(
            decision=ValidationDecision.REJECT,
            confidence=0.85,
            rationale=f"Evidence negates '{hit['anchor']}' with '{hit['token']}'",
            rejection_reason=f"Negation detected: '{hit['token']}' {hit['position']} '{hit['anchor']}' in evidence",
            violation_type="negation",
            constraint_source=constraint.source("negation"),
        )

    def validate_sync(
        self,
        candidate: ValidationCandidate,
    ) -> ValidationResult:
        """
        Synchronous validation using rules only.

        Use this when you don't have an async context or want fast validation.
        """
        # Check entity type constraints
        result = self._check_entity_type_constraints(candidate)
        if result:
            return result

        # Check declared negation
        result = self._check_negation(candidate)
        if result:
            return result

        # All rule checks passed
        return ValidationResult(
            decision=ValidationDecision.ACCEPT,
            confidence=0.80,  # Lower confidence since we didn't use LLM
            rationale="Passed all rule-based checks",
            validator_version=self.VERSION,
        )

    async def validate(
        self,
        candidate: ValidationCandidate,
        *,
        llm_alias: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
    ) -> ValidationResult:
        """
        Full validation with optional LLM check.

        Args:
            candidate: The extraction to validate
            llm_alias: Per-call override (alias id).
                Mutually exclusive with ``llm_provider``/``llm_model``.
            llm_provider: Direct-mode override (vendor name).
            llm_model: Direct-mode override (vendor's model
                string). Must pair with ``llm_provider``.

        Returns:
            ValidationResult with decision and rationale
        """
        # Validate the mutex contract even if rules short-circuit the
        # LLM call — misuse should surface at the call site, not hide
        # behind a rules-only happy path.
        validate_call_overrides(
            llm_alias=llm_alias,
            llm_provider=llm_provider,
            llm_model=llm_model,
            where="QHeadValidator.validate",
        )
        any_override = bool(llm_alias or llm_provider or llm_model)

        # First, apply rule-based checks
        result = self._check_entity_type_constraints(candidate)
        if result and result.decision == ValidationDecision.REJECT:
            return result

        result = self._check_negation(candidate)
        if result and result.decision == ValidationDecision.REJECT:
            return result

        # If rules only mode, or neither a backend nor an override is
        # available, stick to the rule-based verdict. Preserves the
        # earlier contract that ``backend=None`` means
        # heuristics-only.
        if self.use_rules_only or (not self._backend and not any_override):
            return ValidationResult(
                decision=ValidationDecision.ACCEPT,
                confidence=0.80,
                rationale="Passed all rule-based checks",
                validator_version=self.VERSION,
            )

        # Use LLM for semantic validation — may use per-call override.
        # Speculative / conditional language is judged there (criterion 3):
        # the schema declares no per-relationship hedging vocabulary, so no
        # rule checks for it.
        return self._validate_with_backend(
            candidate,
            llm_alias=llm_alias,
            llm_provider=llm_provider,
            llm_model=llm_model,
        )

    def _validate_with_backend(
        self,
        candidate: ValidationCandidate,
        *,
        llm_alias: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
    ) -> ValidationResult:
        """
        Use the configured ``ModelBackend`` for semantic validation of
        the extraction.

        Synchronous — see the class docstring's async/sync note.

        5.2: per-call override resolves a fresh backend via
        the factory when ``llm_alias`` or ``llm_provider``+``llm_model``
        are supplied; otherwise falls back to ``self._backend``.
        """
        backend = resolve_call_backend(
            self._backend,
            llm_alias=llm_alias,
            llm_provider=llm_provider,
            llm_model=llm_model,
            where="QHeadValidator._validate_with_backend",
            factory=self._factory,
            resolver=self._alias_resolver,
        )
        #  Inject memory context if available (anti-pattern guard: max 2-3 sentences)
        context_section = ""
        if candidate.memory_context:
            context_section = f"\nRESOLUTION CONTEXT:\n{candidate.memory_context}\n"

        prompt = f"""Validate this knowledge graph extraction.
{context_section}{self._definition_section(candidate.predicate)}
EXTRACTION:
- Subject: {candidate.subject_text} (type: {candidate.subject_type})
- Relationship: {candidate.predicate}
- Object: {candidate.object_text} (type: {candidate.object_type})
- Confidence: {candidate.fingerprint_similarity:.2f}

EVIDENCE SENTENCE:
"{candidate.evidence_sentence}"

VALIDATION CRITERIA:
1. Does the evidence sentence actually state or strongly imply this relationship?
2. Are the entity types semantically correct for this relationship?
3. Is the relationship stated as a fact (not speculative, conditional, or negated)?

Respond with ONLY a JSON object (no markdown):
{{
    "decision": "accept" | "reject" | "uncertain",
    "confidence": 0.0-1.0,
    "rationale": "Brief explanation",
    "violation_type": null | "evidence" | "entity_type" | "negation" | "contradiction"
}}"""

        try:
            # ARCH: INTENTIONAL_BOUND — Q-Head
            # validates yes/no decisions + a short rationale. 200
            # tokens is plenty for the structured JSON response. Do
            # NOT remove under an "unbound max_tokens" sweep.
            result_obj = backend.complete(
                prompt=prompt,
                max_tokens=200,
                temperature=0.0,
            )

            result_json = json.loads(result_obj.text)

            decision_map = {
                "accept": ValidationDecision.ACCEPT,
                "reject": ValidationDecision.REJECT,
                "uncertain": ValidationDecision.UNCERTAIN,
            }

            return ValidationResult(
                decision=decision_map.get(result_json["decision"], ValidationDecision.UNCERTAIN),
                confidence=float(result_json.get("confidence", 0.5)),
                rationale=result_json.get("rationale", "LLM validation"),
                rejection_reason=result_json.get("rationale") if result_json["decision"] == "reject" else None,
                violation_type=result_json.get("violation_type"),
                validator_version=self.VERSION,
            )

        except Exception as e:
            # On error, return uncertain
            from kgspin_core.surface.refusal import record_swallow
            record_swallow('q_head.validator._validate_with_backend', e)
            return ValidationResult(
                decision=ValidationDecision.UNCERTAIN,
                confidence=0.5,
                rationale=f"LLM validation error: {str(e)}",
                validator_version=self.VERSION,
            )

    def _definition_section(self, predicate: str) -> str:
        """The predicate as the bundle defines it, for the prompt: its
        ``definition`` and its declared seat types. Empty when the bundle
        declares neither — the template adds no text of its own."""
        constraint = self.constraints.get(predicate)
        if constraint is None:
            return ""
        lines = []
        if constraint.definition:
            lines.append(f"- Definition: {constraint.definition}")
        if constraint.subject_types:
            lines.append(f"- Subject types: {', '.join(constraint.subject_types)}")
        if constraint.object_types:
            lines.append(f"- Object types: {', '.join(constraint.object_types)}")
        if not lines:
            return ""
        return f"\nRELATIONSHIP '{predicate}' (as declared by the bundle):\n" + "\n".join(lines) + "\n"

    async def validate_batch(
        self,
        candidates: List[ValidationCandidate],
    ) -> List[ValidationResult]:
        """
        Validate multiple candidates.

        For efficiency, applies rule-based filtering first,
        then batches LLM calls for remaining candidates.
        """
        results = []

        for candidate in candidates:
            result = await self.validate(candidate)
            results.append(result)

        return results


def create_validation_candidate(
    relationship: Relationship,
    memory_context: Optional[str] = None,
) -> ValidationCandidate:
    """Create a ValidationCandidate from a Relationship."""
    return ValidationCandidate(
        subject_text=relationship.subject.text,
        subject_type=relationship.subject.entity_type,
        predicate=relationship.predicate,
        object_text=relationship.object.text,
        object_type=relationship.object.entity_type,
        evidence_sentence=relationship.evidence.sentence_text,
        fingerprint_similarity=relationship.fingerprint_similarity or 0.0,
        chunk_id=relationship.evidence.chunk_id,
        memory_context=memory_context,
    )
