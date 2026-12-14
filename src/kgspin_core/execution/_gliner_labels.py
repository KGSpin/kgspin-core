"""Where GLiNER's zero-shot labels come from.

AMENDMENT-5 PROPOSED that the types' semantic definitions join
the label set: a bare ``COMMERCIAL_OFFERING`` is a token the model has never
seen, and *"a named product, service, platform or model offered by an
organization"* is a sentence it has seen many of.  The argument is good and it
is not what happened.

**R2 RETRACTS it, on measurement.**  Both
arms of the offers confirmation ran the SAME engine (``d81d7ff``) over the same
texts of record; ``gliner_labels`` is decided at ``detect_entities`` purely by
whether the artifact declares definitions, BEFORE any cue or anchor difference
can act, so the two arms are a controlled comparison of this one input.  On
GOOGL ``discovery_deep``:

    v6.3.8  {source: 'anchors', n: 4}   COMPANY 464 · CORPORATE_LEADER 47
    v6.3.10 {source: 'both',    n: 8}   COMPANY 301 · CORPORATE_LEADER  13

and the product names *YouTube TV* and *YouTube Music and Premium* lost every
COMMERCIAL_OFFERING vote while *NFL Sunday Ticket* stopped being a candidate at
all.  On GS the same change took COMMERCIAL_OFFERING 174 -> 361, the securities
sense — the definition did not sharpen the label, it MOVED it.

A zero-shot prompt is a tunable, not an engine default.  The engine cannot know
whether a given definition helps a given model on a given corpus; only a sweep
can, and that belongs to tuning, against a bundle field it measures.  So the
labels are the TYPE NAMES again, and definitions stay compiled through
(blueprint ``7c325bb``) for the readers that are not GLiNER.

WHAT SURVIVES THE RETRACTION, deliberately.  A type declared with a DEFINITION
and no anchor still contributes its bare type name as a label.  That was
AMENDMENT-5's second finding and it is untouched by the measurement: a genuine
v0 bootstrap said in prose what its types are, and asking the model for nothing
is not the alternative to asking it for too much.  On every artifact where the
defined types also carry anchors — which is all four of them on v6.3.10 — this
changes no label, and the determinism check in the sprint's demo-output shows
it reproducing v6.3.8's marker totals exactly.

WHAT CORE SUPPLIES, WHICH IS THE SHAPE AND NOTHING ELSE
--------------------------------------------------------
The type names are the artifact's.  This module holds no type, no definition
and no domain word.  Declared in one place because two call sites read it
(``evidence_model_ner`` and ``detect_entities``) and two derivations of one
label set is how two detectors come to disagree about what they were asked.

THE LABEL IS NOT THE TYPE, AND THE MAP STAYS
-----------------------------------------------------------------------
``_gliner_extract_entities`` returns the LABEL it matched as ``gliner_type``.
Today every label IS a type name, so ``type_of`` is an identity map — and it
stays, because the day a tunable label source lands the caller must already be
translating.  A caller that resolved by assuming identity would emit markers
for a type no ontology declares, and ``assert_family`` would not catch it
because the family is right and the type is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Tuple

__all__ = [
    "GLINER_LABELS_MECHANISM",
    "LabelPlan",
    "gliner_hits",
    "gliner_hits_batch",
    "label_plan",
]

#: The R10 mechanism this module's decision is ledgered under.
GLINER_LABELS_MECHANISM = "gliner_labels"

#: Schema 6.3.25, ``gliner_label_mode: plain_set``:
#: the labels are the artifact's ``ontology.<TYPE>.model_label`` — one per type,
#: asked together in ONE call, every hit mapped back to its TYPE_ID. The measured
#: usage (a GLiNER label smoke: one plain label
#: 15/59 offerings vs the bare id 0/59). Labels are the artifact's words; core
#: holds none.
SOURCE_MODEL_LABELS = "model_labels"

#: What the label set was built from.  ONE answer since R2:
#: the type names.  The constant is kept —
#: rather than the field dropped — because the ledger event is the retraction's
#: own proof: a reader diffing a run against the 2026-09-11 arms needs to SEE
#: `source: 'anchors'` where that arm said `'both'`, and a field that vanished
#: would read as a step that stopped running.
SOURCE_ANCHORS = "anchors"


@dataclass(frozen=True)
class LabelPlan:
    """What GLiNER is asked for, and how to read what it answers."""

    labels: Tuple[str, ...] = ()
    #: label -> the ontology type it stands for. An IDENTITY map since R2;
    #: kept because the translation is the caller's contract, not an artefact
    #: of what the labels happened to be on any one day.
    type_of: Mapping[str, str] = None            # type: ignore[assignment]
    source: str = SOURCE_ANCHORS
    #: Types that DECLARE a definition. Reported, never asked for (R2) — the
    #: number is how a reader tells "this artifact has no prose" from "this
    #: artifact has prose and the engine is deliberately not prompting with it".
    defined: int = 0
#: The artifact's `gliner_label_aliases` texts for the plan's
    #: types, asked in a SECOND pass of their own (never mixed into
    #: ``labels``: GLiNER is a competitive decoder, and appending texts to the
    #: type-name pass moves the argmax of spans the type names already typed).
    #: Empty for an artifact that declares none — then only the base pass runs
    #: and every call below is byte-identical to the pre-alias engine.
    alias_labels: Tuple[str, ...] = ()
    #: casefolded alias text -> the TYPE_ID it stands for (the join key).
    alias_type_of: Mapping[str, str] = None      # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.type_of is None:
            object.__setattr__(self, "type_of", {})
        if self.alias_type_of is None:
            object.__setattr__(self, "alias_type_of", {})

    @property
    def armed(self) -> bool:
        return bool(self.labels)

    def resolve(self, returned: str) -> str:
        """The ONTOLOGY TYPE for a label GLiNER returned.

        Falls back to the returned string, which is correct whenever the label
        IS the type name — every label, today. A miss here is not silently a
        new type: the caller's own ontology check rejects a type no artifact
        declares, and that is the right place for it.
        """
        if returned in self.type_of:
            return self.type_of[returned]
        return self.alias_type_of.get(str(returned).casefold(), returned)

    def ledger(self) -> Dict[str, Any]:
        out = {"source": self.source, "n": len(self.labels),
               "types_with_definition": self.defined}
        if self.source == SOURCE_MODEL_LABELS:
            # plain_set only: the exact label set asked, and the map back
            out["mode"] = "plain_set"
            out["labels"] = list(self.labels)
            out["label_types"] = dict(self.type_of)
        # Only when declared: an artifact with no aliases keeps the exact
        # payload it had before label aliases were served, so its ledger digests hold.
        if self.alias_labels:
            out["alias_labels"] = list(self.alias_labels)
            out["alias_types"] = sorted(set(self.alias_type_of.values()))
        return out


def label_plan(bundle: Any, types: Any = None) -> LabelPlan:
    """Build the label set from the artifact's types and their definitions.

    ``types`` RESTRICTS the plan to a named set — the correction
    for the fan-out path: *"types them only within the types the
    relationship admits for its seats"*. A span claimed for one predicate is
    evidence about THAT predicate's seats and about nothing else, so asking a
    zero-shot model the whole ontology there would let a cue sum — which says
    nothing about typing — propose any type in the domain, and the quorum would
    then be arbitrating a vote nobody meant to cast.

    ``None`` means the whole vocabulary, which is what the general detector
    steps ask for and what the discovery path needs.
    """
    # DIRECT reads, and an absent attribute RAISES
    # (tests/architecture/test_no_defaulted_bundle_reads_20260908). A
    # `getattr(..., None)` here would swallow the AttributeError, and a key no
    # artifact declares would read as its fallback forever while the code above
    # it looked merely switched off. A `NativeBundle` always has `ontology` —
    # it may declare no type — so an AttributeError here means the caller
    # handed this seam something that is not a compiled v6.3 artifact, and
    # stopping is the cutover's stated posture.
    declared = [t for t in bundle.ontology]
    definitions = {t: spec.definition for t, spec in bundle.ontology.items()
                   if spec.definition}
    if types is not None:
        keep = {str(t) for t in types}
        declared = [t for t in declared if str(t) in keep]
        definitions = {k: v for k, v in definitions.items() if str(k) in keep}
    # GLiNER is NER, and a sub-type of the
    # reserved parent OTHER is typed by anchors, a structured field, an ent/rel rule
    # or the agentic path ONLY — it is never a zero-shot label
    from kgspin_core.capabilities.vocabularies import OTHER_PARENT
    other = {str(t) for t in bundle.ontology.children_by_parent.get(OTHER_PARENT, ())}
    if other:
        # Census #43: the OTHER sub-types this plan would otherwise
        # ask are never asked -- configuration, recorded once per type per step.
        asked = {str(t) for t in declared} | {str(t) for t in definitions}
        from kgspin_core.surface.refusal import record_suppression
        record_suppression(
            "gliner_label_plan",
            "a sub-type of the reserved parent OTHER is never a GLiNER zero-shot label "
            "(typed by anchors, a structured field, a rule or the agentic path only)",
            [{"label": t, "rule": "ontology.children_by_parent.OTHER",
              "reason_code": "other_subtype_not_asked"} for t in sorted(other & asked)],
            dedupe=True)
        declared = [t for t in declared if str(t) not in other]
        definitions = {k: v for k, v in definitions.items() if str(k) not in other}

    # `gliner_label_mode: plain_set`. The served
    # map is validated at load (every type labelled, no label shared, no alias
    # pass declared beside it); a type reaching here without one is refused
    # again by name, never asked for by its bare id.
    model_labels = bundle.gliner_model_labels
    if model_labels is not None:
        return _plain_set_plan(declared, definitions, model_labels)

    labels: list = []
    type_of: Dict[str, str] = {}
    defined = 0
    for type_name in sorted(set(declared) | set(definitions)):
        name = str(type_name)
        # THE TYPE NAME, AND ONLY THE TYPE NAME (R2). A type that declares a
        # definition and no anchor is still asked for — by name — which is
        # AMENDMENT-5's bootstrap finding, kept.
        if name not in type_of:
            labels.append(name)
            type_of[name] = name
        # Counted, never asked. `types_with_definition` is what makes the
        # retraction legible in a ledger diff: the definitions ARE there and
        # this step is deliberately not using them, which is a different fact
        # from an artifact that has none.
        if str(definitions.get(type_name) or "").strip():
            defined += 1

    # The served alias map. Validated against the WHOLE vocabulary
    # (collision / shadowing / undeclared type refuse loudly, in
    # `build_gliner_label_plan`), then restricted to this plan's types: a
    # seat-scoped plan asks only its seats' aliases, for the reason the
    # restriction exists at all.
    alias_labels: list = []
    alias_type_of: Dict[str, str] = {}
    if bundle.gliner_label_aliases:
        from kgspin_core.execution.gliner_label_aliases import (
            build_gliner_label_plan,
        )
        vocabulary = sorted({str(t) for t in bundle.ontology})
        full = build_gliner_label_plan(bundle, vocabulary)
        for text in full.alias_labels:
            type_id = full.label_to_type[text.casefold()]
            if type_id in type_of:
                alias_labels.append(text)
                alias_type_of[text.casefold()] = type_id

    return LabelPlan(labels=tuple(labels), type_of=type_of,
                     source=SOURCE_ANCHORS, defined=defined,
                     alias_labels=tuple(alias_labels),
                     alias_type_of=alias_type_of)


def _plain_set_plan(declared: Any, definitions: Mapping[str, Any],
                    model_labels: Mapping[str, str]) -> LabelPlan:
    """``plain_set``: exactly one ``model_label`` per (kept) type, in one pass."""
    labels: list = []
    type_of: Dict[str, str] = {}
    defined = 0
    for type_name in sorted(set(declared) | set(definitions)):
        name = str(type_name)
        label = model_labels.get(name)
        if label is None:
            raise ValueError(
                f"gliner_label_mode is plain_set and type {name!r} declares no "
                f"model_label — refusing rather than asking for its bare id; "
                f"declare ontology.<SPACY_TYPE>.{name}.model_label")
        if label not in type_of:
            labels.append(label)
            type_of[label] = name
        if str(definitions.get(type_name) or "").strip():
            defined += 1
    return LabelPlan(labels=tuple(labels), type_of=type_of,
                     source=SOURCE_MODEL_LABELS, defined=defined)


def _with_alias_pass(base: List[Dict[str, Any]], alias: List[Dict[str, Any]],
                     plan: LabelPlan) -> List[Dict[str, Any]]:
    """Base hits verbatim, then the alias pass's hits folded to their TYPE_ID.

    The alias pass is folded max-over-aliases per span (one hit per span and
    type, the strongest paraphrase — never a sum; see
    ``gliner_label_aliases.fold_alias_hits``) and APPENDED. On this path a GLiNER
    hit is a VOTE (an evidence marker the quorum weighs), not a final type, so
    the vote-level rule of the alias design applies: the alias vote joins the
    pool mapped to its canonical id, and the base pass's own vote on the same
    span is kept beside it. The quorum — not the order of two model calls —
    decides between them. Every base hit survives, so no candidate the type
    names produced can be lost to the second pass.
    """
    if not plan.alias_labels:
        return base
    from kgspin_core.execution.gliner_label_aliases import fold_alias_hits

    return list(base) + fold_alias_hits(alias, plan.alias_type_of)


def gliner_hits(text: str, plan: LabelPlan) -> List[Dict[str, Any]]:
    """GLiNER over one text under ``plan`` — base pass, plus the alias pass."""
    from kgspin_core.execution.ner.gliner import _gliner_extract_entities

    base = list(_gliner_extract_entities(text, list(plan.labels)))
    if not plan.alias_labels:
        return base
    alias = list(_gliner_extract_entities(text, list(plan.alias_labels)))
    return _with_alias_pass(base, alias, plan)


def gliner_hits_batch(texts: List[str], plan: LabelPlan) -> List[List[Dict[str, Any]]]:
    """Batched sibling of :func:`gliner_hits`, positionally aligned."""
    from kgspin_core.execution.ner.gliner import _gliner_extract_entities_batch

    base = _gliner_extract_entities_batch(texts, list(plan.labels))
    if not plan.alias_labels:
        return base
    alias = _gliner_extract_entities_batch(texts, list(plan.alias_labels))
    return [_with_alias_pass(b, a, plan) for b, a in zip(base, alias)]
