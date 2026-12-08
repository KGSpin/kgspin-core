"""A REFERENCE binding set -- test doubles, deliberately not shipped in src/.

These handlers exist to demonstrate that the eight ratified flows EXECUTE: that
the ordered list runs, the wire carries the declared kinds, decorators wrap the
right steps, and every step honours its emission cardinality.  They do no real
NLP and make no claim to.

They live in ``tests/`` on purpose.  Putting a plausible-looking handler in
``src/`` would make an unimplemented capability read as shipped -- the failure
mode WS-A A2 pinned and the reason ``Executor`` refuses to run a flow with any
unbound step.  The two capabilities with REAL implementations
(``observe_type``, ``re_observe``) are imported from
``kgspin_core.flow.bindings``, not doubled here: the point of the end-to-end run
is that the algebra is the real one.
"""

# Every handler takes (state, step, ctx) because StepHandler is a PROTOCOL:
# the executor calls all of them the same way.  A double that happens not to read
# its step or its context still has to accept them.
# ruff: noqa: ARG001

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Sequence

from kgspin_core.algebra import (
    Calibrator,
    Derivation,
    EvidenceMarker,
    MarkerArray,
    TypedObject,
)
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.executor import Bindings
from kgspin_core.flow.state import FlowState

#: A neutral corpus.  No real organisation, person or product appears: this repo
#: is declared domain-agnostic and its fixtures should not smuggle a domain in.
CORPUS = (
    "Alpha Systems Inc. is the registrant. Beta Holdings Inc. is a subsidiary.\n"
    "Ms. Quill serves as chief executive officer of Alpha Systems Inc.\n"
    "Gamma Works Inc. and Delta Group Inc. are counterparties.\n"
)

#: The domain-side calibration input the flows' observation steps read.  Passed
#: in as a service; the engine holds none of it.
EVIDENCE_WEIGHTS: Mapping[str, Mapping[str, float]] = {
    "ORGANIZATION": {
        "spacy": 0.80, "gliner": 0.70, "keyword": 0.55,
        "anchor": 0.85, "master_data": 0.95,
    },
    "PERSON": {
        "spacy": 0.80, "gliner": 0.70, "keyword": 0.55,
        "anchor": 0.85, "master_data": 0.95,
    },
    "LEADER": {
        "spacy": 0.80, "gliner": 0.70, "keyword": 0.55,
        "anchor": 0.85, "master_data": 0.95,
    },
}

_NAME = re.compile(r"\b(?:[A-Z][a-z]+ )+(?:Inc\.|Group Inc\.)")
_TITLED = re.compile(r"\b(?:Ms|Mr|Dr)\. [A-Z][a-z]+")
_REL = re.compile(r"\bserves as\b")


def _emit(**kinds: Sequence[Any]) -> Mapping[str, Sequence[Any]]:
    return {k: list(v) for k, v in kinds.items()}


def _candidates(state: FlowState) -> List[TypedObject]:
    return list(state.get("entity_candidate"))


def _surfaces(text: str) -> List[str]:
    return list(_spans(text))


def _spans(text: str) -> Dict[str, tuple]:
    """surface -> first (start, end) offsets.

    The calibration log needs a span to locate an emission for human
    adjudication, and it reads it off the candidate — a marker is
    ``(source_id, family, type, raw_score, derivation)`` and carries none.
    So any capability emitting ``entity_candidate`` owes it a ``span``
    attribute; these doubles honour that so the emission is demonstrable.
    """
    seen: Dict[str, tuple] = {}
    for match in list(_NAME.finditer(text)) + list(_TITLED.finditer(text)):
        surface = match.group(0).strip()
        seen.setdefault(surface, (match.start(), match.start() + len(surface)))
    return seen


def _birth_family(surface: str) -> str:
    return "PERSON" if _TITLED.fullmatch(surface) else "ORGANIZATION"


# --- handlers ---------------------------------------------------------------


def preprocess_layout(state, step, ctx):
    return _emit(layout_document=state.put("layout_document", [state.one("document")]))


def chunk_text(state, step, ctx):
    text = state.one("layout_document")
    size = step.knobs["max_chars"]
    chunks = [text[i : i + size] for i in range(0, max(len(text), 1), size)] or [text]
    return _emit(chunk=state.put("chunk", chunks))


def scan_relationship_signals(state, step, ctx):
    text = state.one("layout_document")
    signals = [{"span": m.span(), "cue": m.group(0)} for m in _REL.finditer(text)]
    return _emit(rel_signal=state.put("rel_signal", signals))


def birth_slugs(state, step, ctx):
    surfaces = _surfaces(state.one("layout_document"))
    return _emit(slug_candidate=state.put("slug_candidate", surfaces))


def coalesce_slugs(state, step, ctx):
    spans = _spans(state.one("layout_document"))
    objects = []
    for surface in dict.fromkeys(state.get("slug_candidate")):
        objects.append(state.register(TypedObject(
            surface, MarkerArray(),
            attributes={"surface": surface, "span": spans.get(surface)},
        )))
    return _emit(entity_candidate=state.put("entity_candidate", objects))


def detect_entities(state, step, ctx):
    """Emits candidates AND their birth markers -- 'birth labels are ordinary
    first markers' (MODEL s4)."""
    objects, markers = [], []
    seen: Dict[str, tuple] = {}
    for chunk in state.get("chunk"):
        seen.update({k: v for k, v in _spans(chunk).items() if k not in seen})
    for surface, span in seen.items():
        obj = state.register(TypedObject(
            surface, MarkerArray(), attributes={"surface": surface, "span": span},
        ))
        for family in step.knobs["components"]:
            markers.append(
                obj.markers.append(
                    EvidenceMarker(family, family, _birth_family(surface), 0.70)
                )
            )
        objects.append(obj)
    return _emit(
        entity_candidate=state.put("entity_candidate", objects),
        evidence_markers=markers,
    )


def _append(state, marker_factory) -> Mapping[str, Sequence[Any]]:
    markers = []
    for obj in _candidates(state):
        marker = marker_factory(obj)
        if marker is not None:
            markers.append(obj.markers.append(marker))
    return _emit(evidence_markers=markers)


def evidence_keywords(state, step, ctx):
    return _append(state, lambda o: EvidenceMarker(
        "keyword:suffix", "keyword", _birth_family(o.object_id), 0.60))


def evidence_model_ner(state, step, ctx):
    markers = []
    for obj in _candidates(state):
        for family in step.knobs["components"]:
            markers.append(obj.markers.append(
                EvidenceMarker(family, family, _birth_family(obj.object_id), 0.75)))
    return _emit(evidence_markers=markers)


def evidence_anchors(state, step, ctx):
    return _append(state, lambda o: EvidenceMarker(
        "anchor:legal_suffix", "anchor", _birth_family(o.object_id), 0.65))


def enrich_relation_model(state, step, ctx):
    rels = [{"subject": o.object_id, "predicate": "related_to", "object": None}
            for o in _candidates(state)[:1]]
    return _emit(relationship_candidate=state.put("relationship_candidate", rels))


def register_doc_aliases(state, step, ctx):
    aliases = [{"alias": o.object_id.split()[0], "referent": o.object_id}
               for o in _candidates(state)]
    return _emit(doc_alias=state.put("doc_alias", aliases), evidence_markers=[])


def identity_snap(state, step, ctx, _split=True):
    """Master data emits EVIDENCE and never retypes (MODEL s4, no finalizers). On a flow that composes
    `master_data_evidence` (ADR-106 Am4, D3) the evidence was cast there, so this step casts none."""
    if _split and any(getattr(getattr(s_, "capability", None), "name", None) == "master_data_evidence"
                      for s_ in getattr(getattr(ctx, "flow", None), "steps", ()) or ()):
        return _emit(evidence_markers=[])
    return _append(state, lambda o: EvidenceMarker(
        "master_data:reference", "master_data", _birth_family(o.object_id), 0.90)
        if o.object_id.endswith("Inc.") else None)


def master_data_evidence(state, step, ctx):
    """ADR-106 Amendment 4 (D3): identity_snap's EVIDENCE half, run before the collapse — the same reference
    master-data evidence the identity_snap double casts (that double casts nothing once this step has run)."""
    return identity_snap(state, step, ctx, _split=False)


def _discover(state, step, ctx):
    """A REFERENCE discover step (ADR-106 Amendment 4): births and votes nothing — a reference bed carries no
    relationship bind — and emits the kinds the capability declares, so a collapse-order flow is runnable here."""
    return _emit(entity_candidate=state.put("entity_candidate", []), evidence_markers=[])


def _claim_spans(state, step, ctx):
    """A REFERENCE span claim (AMENDMENT-7).

    The real step scores each sentence against the artifact's declared cues,
    births the proper-noun members of every claimed span, and types them WITHIN
    the claiming predicate's seat types. This double does the only part the
    executor's contracts care about: it emits the two kinds the capability
    declares, so a flow that composes the step is runnable here.

    It claims NOTHING — a reference bed carries no cue vector — which is also
    the honest double: an artifact with no `cues` is exactly the case where the
    real step returns at its first read.
    """
    return _emit(span_claim=state.put("span_claim", []),
                 entity_candidate=state.put("entity_candidate", []),
                 evidence_markers=[])


def _bind(state, step, ctx):
    rels, markers = [], []
    objects = _candidates(state)
    for subject, obj in zip(objects, objects[1:]):
        rels.append({"subject": subject.object_id, "predicate": "related_to",
                     "object": obj.object_id})
        markers.append(subject.markers.append(EvidenceMarker(
            "rel_endpoint", "anchor", _birth_family(subject.object_id), 0.50,
            derivation=Derivation("rel_endpoint", ((obj.object_id, obj.generation),)),
        )))
    return _emit(
        relationship_candidate=state.put("relationship_candidate", rels),
        evidence_markers=markers,
    )


def admit(state, step, ctx):
    """A REFERENCE admission.  Not shipped: the design does not say whether an
    abstaining candidate graduates, nor what an entityhood veto is (D-13)."""
    floor = step.graduation.min_rel_support
    rels = state.get("relationship_candidate")
    support: Dict[str, int] = {}
    for rel in rels:
        for endpoint in (rel.get("subject"), rel.get("object")):
            if endpoint:
                support[endpoint] = support.get(endpoint, 0) + 1
    admitted = [o for o in _candidates(state) if support.get(o.object_id, 0) >= floor]
    admitted_rels = [
        r for r in rels
        if r.get("subject") in {o.object_id for o in admitted}
    ]
    return _emit(
        admitted_entity=state.put("admitted_entity", admitted),
        admitted_relationship=state.put("admitted_relationship", admitted_rels),
    )


def suppressed_entity_registry(state, step, ctx):
    records = [{"surface": o.object_id,
                "type": None if o.verdict is None else o.verdict.type_name}
               for o in state.get("admitted_entity")]
    return _emit(suppression_record=state.put("suppression_record", records))


def clean_candidates(state, step, ctx):
    """A reference double for F4's cleaning step. Emits nothing, on purpose.

    Added when the six ratified flows gained the step
    (kgspin-blueprint 24c1593, SPEC F4) and the executor refused every flow that
    names it — `UnboundCapabilityError: flow 'discovery_balanced' names
    capabilities with no bound implementation: ['clean_candidates']`. That is
    the SAME omission shape this file already records for the trigger step, and
    it is caught by the same refusal, which is the executor doing its job:
    "a run that skipped a declared step would produce output indistinguishable
    from a complete one".

    It is a NO-OP rather than a re-implementation of the sieves. These are
    doubles: the real handler is `flow.spine_bindings.clean_candidates` and it
    is exercised on the real bindings by the ACTS probes. A double that
    filtered candidates would silently change what every other test in this
    file is measuring.
    """
    return _emit()


def sieve_relationships(state, step, ctx):
    """A reference double for the edge-side precision step. Emits nothing, on purpose.

    Same reason, same shape as `clean_candidates` above: the six ratified flows gained
    the step after this binding set was
    written, and since then the executor refused every flow naming it —
    `UnboundCapabilityError: ... ['sieve_relationships']`, 28 names of this file's
    suite, RED from 2026-09-08 until the fixture-roster sweep (2026-09-24). The real
    handler is `flow.spine_bindings.sieve_relationships`, exercised on the real
    bindings by its own capability tests; a double that filtered edges would change
    what every other test here measures. Emitting nothing leaves the wire as formed.
    """
    return _emit()


def agentic_extract(state, step, ctx):
    template = ctx.flow.prompts[step.knobs["template"]]
    payloads = [
        {"template": template.name, "chunk": index,
         "entities": _surfaces(chunk), "relationships": []}
        for index, chunk in enumerate(state.get("chunk"))
    ]
    return _emit(agentic_extraction=state.put("agentic_extraction", payloads))


def enforce_schema(state, step, ctx):
    """The vocabulary filter -- the ONLY agentic guard.  The model's type is one
    settled claim from source agentic: the reference stub
    carries it as the verdict the same way the real binding does, with no
    observation run."""
    from kgspin_core.algebra import Derivation, EvidenceMarker
    from kgspin_core.algebra.observation import STATE_TYPED, Verdict
    objects, seen = [], set()
    for payload in state.get("agentic_extraction"):
        for surface in payload["entities"]:
            if surface in seen:
                continue
            seen.add(surface)
            obj = TypedObject(surface, MarkerArray(), attributes={"surface": surface})
            obj.markers.append(EvidenceMarker(source_id="agentic", family="agentic", type_name="COMPANY", raw_score=1.0,
                                              derivation=Derivation("agentic_claim", detail={"score_source": "absent - uncalibrated 1.0"})))
            obj.verdict = Verdict(state=STATE_TYPED, type_name="COMPANY", reason="agentic_claim", dominance=None,
                                  dominance_test="none", active_families=("agentic",), distribution=(("COMPANY", 1.0),),
                                  universe=(("COMPANY", 1.0),), locked=False)
            objects.append(state.register(obj))
    return _emit(
        entity_candidate=state.put("entity_candidate", objects),
        relationship_candidate=state.put("relationship_candidate", []),
    )


REFERENCE_HANDLERS = {
    "preprocess_layout": preprocess_layout,
    "chunk_text": chunk_text,
    "scan_relationship_signals": scan_relationship_signals,
    "birth_slugs": birth_slugs,
    "coalesce_slugs": coalesce_slugs,
    "detect_entities": detect_entities,
    "evidence_keywords": evidence_keywords,
    "evidence_model_ner": evidence_model_ner,
    "evidence_anchors": evidence_anchors,
    "enrich_relation_model": enrich_relation_model,
    "register_doc_aliases": register_doc_aliases,
    "identity_snap": identity_snap,
    "clean_candidates": clean_candidates,
    "sieve_relationships": sieve_relationships,
    "claim_spans": _claim_spans,
    "master_data_evidence": master_data_evidence,
    "discover_relationship_candidates": _discover,
    "bind_relationships": _bind,
    # The ratified discovery flows name the TRIGGER step since the
    # 2026-09-04 update (it replaced the L-module, which WAS the fingerprint
    # mechanism), which dropped the L-module's
    # entry here and did not carry its replacement — the same omission shape
    # as the flow-side one, caught by the same executor refusal.
    "extract_relationships_trigger": _bind,
    "extract_relationships_hmodule": _bind,
    "admit": admit,
    "suppressed_entity_registry": suppressed_entity_registry,
    "agentic_extract": agentic_extract,
    "enforce_schema": enforce_schema,
}


def reference_bindings() -> Bindings:
    """The real algebra bindings, plus test doubles for everything else."""
    doubles = Bindings()
    for name, handler in REFERENCE_HANDLERS.items():
        doubles.bind(name, handler)
    return ALGEBRA_BINDINGS.extend(doubles)


def services() -> Mapping[str, Any]:
    return {"calibrator": Calibrator(EVIDENCE_WEIGHTS)}


#: The K-9 input the compiler would supply from the bundle's two-tier ontology.
#: Neutral types, matching EVIDENCE_WEIGHTS: ORGANIZATION and PERSON are spaCy
#: parents; LEADER is a domain child of PERSON, and no document in CORPUS gives
#: it evidence -- which is what makes the P02-shaped refusal observable here.
def ontology() -> OntologyEligibility:
    return OntologyEligibility(children_by_parent={"PERSON": ("LEADER",)})
