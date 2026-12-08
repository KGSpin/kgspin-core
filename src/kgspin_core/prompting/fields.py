"""ONE bundle field reader for every prompt.

Everything a prompt may fill from a domain is read HERE, from the compiled v6.3
artifact through :class:`~kgspin_core.flow.native_bundle.NativeBundle`, and
nowhere else:

=============================================  =====================================
YAML path (schema 6.3.22)                      field
=============================================  =====================================
``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>``        :class:`TypeField` (name, parent)
``  .definition``                              ``TypeField.definition``
``  .positive_examples / .negative_examples``  ``TypeField.*_examples``
``relationships.<REL_NAME>.definition``        ``RelationshipField.definition``
``  .subject_types / .object_types``           ``RelationshipField.*_types``
``  .direction / .status``                     ``RelationshipField.direction/status``
``  .positive_examples / .negative_examples``  ``RelationshipField.*_examples``
``protagonist.self_reference``                 ``PromptFields.self_reference``
``identity.analyst_persona``                   ``PromptFields.persona``
``identity.description``                       ``PromptFields.description``
``scenarios.questions[]``                      ``PromptFields.questions``
=============================================  =====================================

It absorbs what consumers' own prompt-field readers read, so they can drop
their own readers when they migrate (the ADR's migration order).

**A missing definition REFUSES, by name.** A type or relationship with no
definition would be named in the prompt and described by nothing, which reads
downstream as a model failure. :class:`MissingField` lists every absent path;
it is never defaulted to an empty string.

**Optional fields are absent, never borrowed.** A persona the artifact does not
declare is ``None``, and the template omits its section. There is no fallback
to another field (the retired ``agentic.persona`` / ``identity.description``
chain gave a domain description where a reader role belonged).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple

from kgspin_core.prompting.slots import PromptRefused

__all__ = ["TypeField", "RelationshipField", "Question", "PromptFields", "MissingField", "read_fields",
           "TypeCues", "RelationshipCues", "CueFields", "read_cue_fields"]


class MissingField(PromptRefused):
    """A field a prompt needs is absent from the artifact. Names every path."""


@dataclass(frozen=True)
class TypeField:
    name: str
    definition: str
    #: The spaCy tier the type sits under (``ontology.<SPACY_TYPE>``), or ``None``.
    parent: Optional[str] = None
    positive_examples: Tuple[str, ...] = ()
    negative_examples: Tuple[str, ...] = ()


@dataclass(frozen=True)
class RelationshipField:
    name: str
    definition: str
    subject_types: Tuple[str, ...] = ()
    object_types: Tuple[str, ...] = ()
    symmetric: bool = False
    #: Schema 6.3.27: ``directed`` | ``undirected`` — the arrow a
    #: prompt draws. ``symmetric`` above is the same answer (``undirected``).
    direction: str = "directed"
    #: The artifact's own lifecycle mark, verbatim. Deciding what a ``deferred``
    #: predicate means is the caller's decision, never the reader's.
    status: Optional[str] = None
    positive_examples: Tuple[Mapping[str, str], ...] = ()
    negative_examples: Tuple[Mapping[str, str], ...] = ()


@dataclass(frozen=True)
class Question:
    text: str
    multi_hop: bool = False


@dataclass(frozen=True)
class PromptFields:
    """Everything a template may fill from ONE bundle."""

    domain: str
    types: Tuple[TypeField, ...]
    relationships: Tuple[RelationshipField, ...]
    self_reference: Tuple[str, ...] = ()
    persona: Optional[str] = None
    #: ``identity.description`` — the domain's own description. The persona slot
    #: reads it only when a caller's ``persona_source`` toggle names it; it is
    #: never a fallback for an absent persona.
    description: Optional[str] = None
    questions: Tuple[Question, ...] = ()
    #: The domain type each declared domain type is a child of, when the parent
    #: tier is itself a declared domain type (``PERSON`` over ``CORPORATE_LEADER``).
    #: Drives "a child fits a parent's seat" in both the prompt and the enforcer.
    domain_parent: Mapping[str, str] = field(default_factory=dict)

    def type(self, name: str) -> TypeField:
        for t in self.types:
            if t.name == name:
                return t
        raise MissingField(f"the bundle declares no entity type named {name!r} "
                           f"(declared: {[t.name for t in self.types]})")

    def relationship(self, name: str) -> RelationshipField:
        for r in self.relationships:
            if r.name == name:
                return r
        raise MissingField(f"the bundle declares no relationship named {name!r} "
                           f"(declared: {[r.name for r in self.relationships]})")

    @property
    def type_names(self) -> Tuple[str, ...]:
        return tuple(t.name for t in self.types)

    @property
    def relationship_names(self) -> Tuple[str, ...]:
        return tuple(r.name for r in self.relationships)

    def digest(self) -> str:
        """sha256 of the fields as rendered input — two bundles that fill every
        prompt identically share it, whatever else differs between them."""
        doc = json.dumps(_plain(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(doc.encode("utf-8")).hexdigest()


def _plain(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _plain(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def read_fields(bundle: Any, *, require_definitions: bool = True) -> PromptFields:
    """The prompt fields of a compiled artifact (a :class:`NativeBundle`).

    ``require_definitions`` REFUSES (:class:`MissingField`) when any type or
    relationship carries no definition, naming each one. Pass ``False`` only to
    inspect a partial artifact; a prompt must never be built from one.
    """
    missing = []
    types = []
    for name in bundle.ontology:
        view = bundle.ontology[name]
        definition = view.definition
        if not definition:
            missing.append(f"{view.key_path}.definition")
        types.append(TypeField(name=str(name), definition=definition or "", parent=view.parent,
                               positive_examples=tuple(view.positive_examples),
                               negative_examples=tuple(view.negative_examples)))
    rels = []
    for name in bundle.relationships:
        view = bundle.relationships[name]
        definition = view.definition
        if not definition:
            missing.append(f"relationships.{name}.definition")
        rels.append(RelationshipField(
            name=str(name), definition=definition or "",
            subject_types=tuple(view.subject_types), object_types=tuple(view.object_types),
            symmetric=view.direction == "undirected", direction=view.direction,
            status=view.status,
            positive_examples=tuple(view.positive_examples),
            negative_examples=tuple(view.negative_examples)))
    if require_definitions and missing:
        raise MissingField(
            f"{len(missing)} definition(s) absent from the artifact: {missing}. A prompt built "
            f"from it would name these and say nothing about them; the artifact must declare "
            f"them (blueprint), the engine never supplies one.")
    if not types and not rels:
        raise MissingField("the artifact declares no entity types and no relationships")

    questions = []
    for q in bundle.scenarios.get("questions") or ():
        if isinstance(q, Mapping) and isinstance(q.get("text"), str) and q["text"].strip():
            questions.append(Question(text=q["text"].strip(), multi_hop=bool(q.get("multi_hop"))))

    declared = {t.name for t in types}
    domain_parent = {t.name: t.parent for t in types
                     if t.parent and t.parent in declared and t.parent != t.name}
    return PromptFields(
        domain=bundle.identity.domain,
        types=tuple(types),
        relationships=tuple(rels),
        self_reference=tuple(bundle.protagonist.self_reference),
        persona=bundle.identity.analyst_persona,
        description=bundle.identity.description or None,
        questions=tuple(questions),
        domain_parent=domain_parent,
    )


# ---------------------------------------------------------------------------
# Anchor / cue / threshold fields
# ---------------------------------------------------------------------------
#
# =============================================  =====================================
# YAML path                                      field
# =============================================  =====================================
# ``ontology.<T>.anchors[]``                     ``TypeCues.anchors`` (tokens)
# ``ontology.<T>.keywords[]``                    ``TypeCues.keywords`` (tokens)
# ``ontology.<T>.confidence_floor``              ``TypeCues.confidence_floor``
# ``relationships.<R>.anchors[]``                ``RelationshipCues.anchors`` (tokens)
# ``relationships.<R>.signal_strength``          ``RelationshipCues.signal_strength`` (anchored only)
# ``relationships.<R>.cues.tokens[].token``      ``RelationshipCues.cue_tokens``
# ``relationships.<R>.cues.tokens[].weight``     ``RelationshipCues.cue_weights``
# ``relationships.<R>.cues.threshold``           ``RelationshipCues.cue_threshold``
# ``relationships.<R>.confidence_floor``         ``RelationshipCues.confidence_floor`` (per source)
# =============================================  =====================================
#
# Kept apart from :class:`PromptFields` on purpose: its ``digest()`` is stamped on every
# agentic pass already run, and a template that names no anchor/threshold slot must keep the
# stamp it had. A template that names one stamps ``CueFields.digest()`` beside it.


@dataclass(frozen=True)
class TypeCues:
    name: str
    anchors: Tuple[str, ...] = ()
    keywords: Tuple[str, ...] = ()
    confidence_floor: Optional[float] = None


@dataclass(frozen=True)
class RelationshipCues:
    name: str
    anchors: Tuple[str, ...] = ()
    #: the anchor edge's weight; read only when the predicate declares anchors (the
    #: artifact's scanner reads it for nothing else)
    signal_strength: Optional[float] = None
    cue_tokens: Tuple[str, ...] = ()
    cue_weights: Tuple[float, ...] = ()
    cue_threshold: Optional[float] = None
    confidence_floor: Tuple[Tuple[str, float], ...] = ()


@dataclass(frozen=True)
class CueFields:
    """The declared anchor / keyword / cue vocabulary and the numeric thresholds of ONE bundle."""

    types: Tuple[TypeCues, ...]
    relationships: Tuple[RelationshipCues, ...]

    @property
    def uncovered(self) -> Tuple[str, ...]:
        """Types and relationships that declare no anchor, keyword or cue token (ledgered:
        an anchor block says nothing about them)."""
        out = [f"type:{t.name}" for t in self.types if not (t.anchors or t.keywords)]
        out += [f"relationship:{r.name}" for r in self.relationships if not (r.anchors or r.cue_tokens)]
        return tuple(out)

    def digest(self) -> str:
        doc = json.dumps(_plain(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(doc.encode("utf-8")).hexdigest()


def read_cue_fields(bundle: Any) -> CueFields:
    """The anchor / cue / threshold fields of a compiled artifact (a :class:`NativeBundle`),
    in the artifact's order. Reads only through the bundle's views; a malformed cue block
    refuses there, by name."""
    from kgspin_core.flow.native_bundle import _tokens

    types = []
    for name in bundle.ontology:
        view = bundle.ontology[name]
        types.append(TypeCues(name=str(name), anchors=tuple(_tokens(view.anchors)),
                              keywords=tuple(view.keywords), confidence_floor=view.confidence_floor))
    rels = []
    for name in bundle.relationships:
        view = bundle.relationships[name]
        scan = view.anchor_scan
        anchors = tuple(scan["keywords"])
        cues = view.cues
        floor = view.confidence_floor or {}
        rels.append(RelationshipCues(
            name=str(name), anchors=anchors,
            signal_strength=float(scan["signal_strength"]) if anchors else None,
            cue_tokens=tuple(t.token for t in cues.tokens) if cues else (),
            cue_weights=tuple(float(t.weight) for t in cues.tokens) if cues else (),
            cue_threshold=float(cues.threshold) if cues else None,
            confidence_floor=tuple((str(k), float(v)) for k, v in floor.items())))
    return CueFields(types=tuple(types), relationships=tuple(rels))
