"""R4 -- the evidence-family id list.  ONE authority, two consumers.

MODEL s4 declares the enum PROVISIONALLY and says so:

    PROVISIONAL evidence-family enum (one authority, both consumers, registry
    supersedes): spacy | gliner | keyword | anchor | master_data | fingerprint
    (A6/C4).

A4/A6 then rule that the registry SUPERSEDES the provisional enum.  This module
is that supersession, read by both consumers named in A6 --

``fingerprint`` is GONE: the
centroid mechanism that emitted it was dropped on measurement, so the family
has no producer.  ``agentic`` was added later.  The list is
therefore the s4 order minus fingerprint, plus agentic.

  * pipeline files' ``components:`` lists (``[spacy, gliner]`` in the ratified
    flows), and
  * the domain bundle's per-type ``evidence_weights`` keys.

Adding a family here is a design act, not a code act: quorum counts FAMILIES, so
a seventh family changes what ``quorum_min_families: 2`` means everywhere.

THE CROSS-REPO RECEIPT.
kgspin-blueprint's bootstrap emits an ``evidence_weights`` cell per (type,
family) and its validator refuses an artifact that OMITS a family core can
produce.  That question is only answerable against an export derived from this
module, so each entry now carries the four fields the contract names --
``scored``, ``read_site``, ``sign`` beside the prose -- and
``scripts/spec/export_evidence_families.py`` projects them to
``docs/contracts/core-evidence-families.json``.  The prose stays here: a second
copy of it in the JSON would be a second authority, which is the exact drift the
receipt exists to prevent.

``WEIGHT_ONLY_FAMILIES`` is the other half of the receipt and deliberately NOT
part of the marker enum: ``type_signature`` is an ``evidence_weights`` cell core
READS (a relationship's carried confidence) and never a marker it EMITS, so the
bootstrap must emit the cell while the quorum must not count a family nothing
votes with.  Folding it into ``EVIDENCE_FAMILIES`` would change what
``quorum_min_families: 2`` means in exchange for nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

__all__ = [
    "EVIDENCE_FAMILIES",
    "WEIGHT_ONLY_FAMILIES",
    "DETECTOR_FAMILIES",
    "FamilySpec",
    "SIBLING_NEUTRAL_WEIGHT",
    "LABEL_VOTE_NEUTRAL_WEIGHT",
    "MODEL_LABEL_DROP_KEY",
    "MODEL_LABEL_DROP",
    "SIGN_AGAINST",
    "against_family_ids",
    "BOOTSTRAP_SURFACES",
    "bootstrap_family_ids",
    "family_ids",
    "is_family",
    "assert_family",
]


#: SIGN — every marker family but the ``SIGN_AGAINST`` one is POSITIVE by construction: ``raw_score`` is
#: range-checked into [0, 1] by ``EvidenceMarker.__post_init__``, so no family
#: can vote AGAINST a type with a marker.  ``anchor`` also drives VETOES, but it
#: does so through the suppression channel (``ontology.suppress`` /
#: ``use: suppress``, which appends to a suppressions list, not to
#: ``markers``) — a distinction the receipt has to carry, because a validator
#: that read "anchor is negative" would look for a weight cell that means
#: nothing.
SIGN_POSITIVE = "positive"
SIGN_POSITIVE_WITH_VETO = "positive+veto"
#: dropped-label vote:
#: a family whose vote is AGAINST the type it names. Its marker is
#: still a range-checked raw score in [0, 1] and its weight a cell in [0, 1]; the SIGN is the family's, applied
#: by the observation (``algebra/observation.py``): it subtracts its one vote from the type's pooled and agreeing
#: mass, is never an agreeing family and never an active one.
SIGN_AGAINST = "against"


@dataclass(frozen=True)
class FamilySpec:
    """One evidence family, as the cross-repo receipt states it.

    ``scored`` answers the question D6 is about: does the producer expose a real
    per-observation score, or does it emit a CONSTANT that the artifact's weight
    is the only calibration for?  A constant outvotes a scored family by
    construction (the FLAG-1 finding: nine spaCy votes at raw 1.0 against GLiNER
    at 0.46-0.59), which is why the pack normalises the scoreless ones — and why
    the receipt has to say which those are rather than let each consumer guess.

    ``read_site`` is ``<module path>::<symbol>`` and is checked to RESOLVE by
    ``tests/architecture/test_core_evidence_families_export.py``; a family whose
    producer is renamed fails that test rather than shipping a receipt that
    points at nothing.
    """

    description: str
    scored: bool
    read_site: str
    sign: str = SIGN_POSITIVE
    #: Which SURFACE the family's weight cell is on. ``TUNABLE``: a typing weight the calibrator
    #: multiplies into mass — a bootstrap emits it, a validator requires it, the
    #: lorem bed must exercise it. ``FORMATION_CONFIDENCE``: read as an edge's
    #: carried confidence, never a vote (type_signature). ``AGENTIC``: not a
    #: sensitivity surface; out of the tunable set, no
    #: lorem scenario, and a bootstrap does not emit a live weight for it.
    surface: str = "TUNABLE"
    #: The flow STEPS whose presence lets the family emit (or, for a
    #: weight-only family, read) its cell. The receipt derives
    #: ``emitted_on_flows`` from these against the flows of record, so "which
    #: flows can emit this family" is computed, never typed.
    emitted_by_steps: tuple = ()
    #: The ONE neutral scalar core applies when an artifact declares no cell for
    #: this family (identical for every type — core branches on no type). ``None``
    #: for every family but ``sibling``: an absent cell is otherwise a refusal.
    default_weight: object = None
    #: A KEYED cell: ``evidence_weights.<T>.<family>`` is a mapping ``{<key>: weight}`` — one
    #: row per (key x type) — and each marker names its key in ``derivation.detail[cell_key]``; the calibrator reads
    #: that key's row. ``None`` for every family but ``model_label_drop`` (keyed by the dropped model label).
    cell_key: object = None
    #: DECLARED-ONLY (schema `evidence_family_defaults.<family>.scope: declared_only`): the family
    #: votes only for a type whose artifact DECLARES its cell, and an absent cell is no vote - never a refusal. So the
    #: bootstrap emits no cell for it and a compile never requires one (`bootstrap_family_ids`). ``capitalization``
    #: and ``model_label_drop``.
    declared_only: bool = False

#: The AGAINST family's core default: ``0.0``, so an artifact that declares no row reads exactly today. Its producer
#: also casts nothing for a (label, type) pair whose row is absent or 0 (weight 0 = no marker at all).
LABEL_VOTE_NEUTRAL_WEIGHT = 0.0
#: the dropped-label family: one row per (dropped model label x engine type), ``evidence_weights.<T>.model_label_drop.<LABEL>``
MODEL_LABEL_DROP = "model_label_drop"
#: the key a ``model_label_drop`` marker names its row by
MODEL_LABEL_DROP_KEY = "label"

#: ``sibling``'s neutral default: the bootstrap's own
#: scalar for a structural prior, applied to every type identically until the
#: artifact declares ``evidence_weights.<T>.sibling``.
SIBLING_NEUTRAL_WEIGHT = 0.5

#: family id -> its spec.  Order is the MODEL s4 order, preserved so the
#: registry reads as the same list rather than a re-sorted one.
EVIDENCE_FAMILIES: Mapping[str, FamilySpec] = {
    "spacy": FamilySpec(
        description="The spaCy NER producer.",
        # FLAG-1: spaCy exposes no per-entity score, so every mention lands at
        # the same constant.  D6 is the
        # consequence: the pack's `detector_families.spacy.normalization`
        # substitutes for the constant, and this flag is how a consumer knows
        # the substitution is needed at all.
        scored=False,
        read_site="kgspin_core/flow/spine_bindings.py::evidence_model_ner",
        emitted_by_steps=("evidence_model_ner", "detect_entities"),
    ),
    "gliner": FamilySpec(
        description="The GLiNER producer.",
        scored=True,
        read_site="kgspin_core/flow/spine_bindings.py::evidence_model_ner",
        emitted_by_steps=("evidence_model_ner", "detect_entities", "claim_spans"),
    ),
    "keyword": FamilySpec(
        description="Keyword-walk capture evidence (anchor object: use: capture).",
        scored=False,
        read_site="kgspin_core/flow/spine_bindings.py::evidence_keywords",
        emitted_by_steps=("evidence_keywords",),
    ),
    "anchor": FamilySpec(
        description=(
            "Anchor assertions and vetoes (anchor object: use: assert / "
            "suppress)."
        ),
        scored=False,
        read_site="kgspin_core/flow/spine_bindings.py::evidence_anchors",
        sign=SIGN_POSITIVE_WITH_VETO,
        emitted_by_steps=("evidence_anchors", "bind_relationships", "claim_spans",
                          "promote_types_from_relationships"),
    ),
    "master_data": FamilySpec(
        description=(
            "Master-data identity evidence.  MODEL s4: NO FINALIZER CLASS -- "
            "master data emits evidence adjudicated by thresholds like "
            "everything else."
        ),
        # The record may carry a `confidence`; absent one the emit falls back
        # to 1.0.  A service that answers with confidences makes this family
        # scored, so the receipt reports the WEAKER guarantee.
        scored=False,
        read_site="kgspin_core/flow/spine_bindings.py::identity_snap",
        emitted_by_steps=("identity_snap", "register_doc_aliases"),
    ),
    "role": FamilySpec(
        description=(
            "TYPING BY STRUCTURAL ROLE, as an independent family. A "
            "candidate seated as the OBJECT of a relationship whose anchor entry "
            "declares `bind.role_types: true` receives a marker for that "
            "predicate's declared object type, at the weight the artifact declares "
            "for (type, role). This is the document-internal, master-data-free "
            "typing path the offers RCA (2026-09-10) identified as the third root "
            "cause: no other family can say `product` without a registered-mark "
            "delimiter, so a drug brand in prose draws ONE observing family and "
            "abstains at `quorum_gate refused (1 of 2)`. With role in the universe "
            "the quorum is met by anchor + role.\n\n"
            "IT IS ITS OWN FAMILY BECAUSE QUORUM COUNTS FAMILIES. Emitting this as "
            "`anchor` (which is what the pre-existing `object_typing_by_role` seat "
            "does) makes the vote invisible to the quorum exactly when the "
            "candidate has no second observer — which is every case the vote is "
            "for. The independence claim is real: the anchor family observes the "
            "SURFACE (a mark, a suffix, a keyword) and this one observes the "
            "candidate's SYNTACTIC POSITION, and the two can disagree."
        ),
        scored=False,
        read_site="kgspin_core/flow/spine_bindings.py::_role_vote",
        emitted_by_steps=("extract_relationships_trigger",),
    ),
    "seat_prior": FamilySpec(
        description=(
            "THE "
            "REL'S SEAT TYPES ARE THE PRIOR FOR ITS MEMBERS. Wherever a "
            "relationship FIXED POINT exists for a sentence — a cue claim "
            "(`claim_spans`), an H-module proposal, or a declared anchor — "
            "every member the rel seats receives the seat's declared type as "
            "one vote of this family, at the weight the artifact declares in "
            "`evidence_weights.<T>.seat_prior`. The vote is a CONSTANT (a "
            "prior is not an observation), so the artifact's weight is its "
            "only calibration.\n\n"
            "IT IS ITS OWN FAMILY BECAUSE QUORUM COUNTS FAMILIES, for the "
            "reason `role` is: the measured failure is a product name in prose "
            "that draws ONE observing family and abstains at `quorum_gate "
            "refused (1 of 2)`. Its independence claim is neither `role`'s nor "
            "`anchor`'s: `anchor` observes the SURFACE, `role` observes a "
            "candidate's SYNTACTIC POSITION inside one construction, and this "
            "observes THAT A RELATIONSHIP WAS INFERRED AT ALL and what its "
            "seats therefore expect. All three can disagree.\n\n"
            "IT RENAMES `span_claim`, which no artifact ever declared and "
            "which was therefore refused at every read site "
            "(`evidence_weights.<T>.span_claim` missing → 261 claimed "
            "sentences across GOOGL/MSFT/AMZN/GS typed nothing). `span_claim` "
            "is refused at load with a pointer to this name. It is also no "
            "longer cue-path-only: the prior lives in rel formation, so it "
            "applies on EVERY flow and to a model-proposed member as much as "
            "to a cue-claimed one.\n\n"
            "A candidate born this way is `endpoint_only` and graduates only "
            "where it is seated in an admitted relationship, so the "
            "family cannot put an un-adjudicated node in the graph on its own."
        ),
        scored=False,
        read_site="kgspin_core/execution/_seat_prior.py::seat_prior_markers",
        emitted_by_steps=("bind_relationships", "claim_spans", "enrich_relation_model",
                          "extract_relationships_hmodule",
                          "extract_relationships_trigger"),
    ),
    "sibling": FamilySpec(
        description=(
            "LIST CO-TYPING (schema 6.3.42). A "
            "recognised colon or comma list is ONE structural unit with an "
            "EXPECTED TYPE: each member's OWN evidence (its live typing markers "
            "minus `seat_prior` and `sibling`) is normalised to per-type shares, "
            "the shares are averaged over the members that carry own evidence, "
            "and the argmax — when it passes `minimum_members` and "
            "`list_vote.min_margin` — is voted on EVERY member, raw score = the "
            "member's leave-one-out expected share. The weight is "
            "`evidence_weights.<T>.sibling`; an artifact declaring none runs on ONE "
            "neutral scalar, the same for every type.\n\n"
            "IT IS ITS OWN FAMILY BECAUSE QUORUM COUNTS FAMILIES: the list is an "
            "observer independent of the models (which read each member alone), "
            "of `seat_prior` (which says what the relationship expects, not what "
            "the other members are) and of `anchor` (the surface). A member whose "
            "own evidence outweighs the list keeps its own type, and admission "
            "then refuses its edge."
        ),
        scored=True,
        read_site="kgspin_core/execution/_list_unit.py::sibling_markers",
        # The unbound list vote also runs at the end of the fan-out binder.
        emitted_by_steps=("bind_relationships", "extract_relationships_trigger"),
        default_weight=SIBLING_NEUTRAL_WEIGHT,
    ),
    MODEL_LABEL_DROP: FamilySpec(
        description=(
            "A DROPPED MODEL LABEL IS A VOTE AGAINST THE CANDIDATE, PER PAIR. "
            "A declared `ner` model's label that the artifact's `ner_models.<model>.label_map` maps "
            "to `drop` (a statute, a place, a date, a number, a work of art, ...), written on the SAME span as one of "
            "a candidate's recorded mentions (exact, or the same name-core span under the declared decorations), "
            "casts ONE vote AGAINST each type T in the candidate's pool whose row "
            "`evidence_weights.<T>.model_label_drop.<LABEL>` is above 0 — the strongest such row among the labels on "
            "the candidate's mentions (the family counts once per type). A label on part of a name, or on a span "
            "holding the name and more, casts nothing. The vote creates and removes no candidate; it lowers T's "
            "pooled and agreeing mass by the row's weight and the collapse decides. It is cast AT the collapse "
            "(`observe_type`), after every seat decision, and the seat steps after it never read it, so it costs "
            "exactly its weight. Absent row = 0 = today."
        ),
        scored=False,
        read_site="kgspin_core/flow/spine_bindings.py::_cast_label_votes",
        sign=SIGN_AGAINST,
        emitted_by_steps=("observe_type",),
        default_weight=LABEL_VOTE_NEUTRAL_WEIGHT,
        cell_key=MODEL_LABEL_DROP_KEY,
        declared_only=True,
    ),
    "capitalization": FamilySpec(
        description=(
            "MID-SENTENCE CAPITALISATION as a "
            "corroborating signal. A candidate a model (spaCy / GLiNER) proposed, written capitalised mid-sentence "
            "(never a sentence's or a line's first word, never a Title-Case line), gets one vote toward each type "
            "the model proposed. The weight is `evidence_weights.<T>.capitalization`; a type declaring none gets "
            "no vote (no core default): undeclared is the bootstrap, and it changes nothing. A signal, never a "
            "birth: it votes only on a candidate a model already proposed."
        ),
        scored=False,
        read_site="kgspin_core/flow/spine_bindings.py::_capitalisation_votes",
        emitted_by_steps=("evidence_anchors",),
        declared_only=True,
    ),
    "embedded_master": FamilySpec(
        description=(
            "THE EMBEDDED-MASTER CLAIM. When a "
            "predicate declares `relationships.<P>.embedded_master: subj | obj`, a "
            "token-bounded longest-alias match of a master surface of the flagged "
            "seat's type, standing at the HEAD of a proper-noun run, births the whole "
            "run as a host and casts one vote toward each flagged predicate's "
            "OTHER-seat type. raw = naked-bound factor x common-alias penalty (the "
            "artifact's `embedded_master_factors`, each in [0, 1]); the weight is "
            "`evidence_weights.<T>.embedded_master`, refused when absent.\n\n"
            "IT IS ITS OWN FAMILY BECAUSE QUORUM COUNTS FAMILIES. Its independence "
            "claim: it observes THAT A MASTERED NAME HEADS THE RUN — neither the "
            "surface the models read (`gliner`, `spacy`), nor a seated position "
            "(`role`), nor an inferred relationship (`seat_prior`), nor the whole "
            "candidate snapping to a record (`master_data`). The claim is ASSERTED "
            "here; validating it against the other families is the A12 sprint's "
            "(DS-4). A host born this way is `endpoint_only`."
        ),
        # The raw signal is the product of two factors the ARTIFACT declares, not
        # an observation's score: the weight is the calibration (D14(g)).
        scored=False,
        read_site="kgspin_core/flow/spine_bindings.py::_cast_embedded_master_markers",
        emitted_by_steps=("coalesce_slugs", "detect_entities"),
    ),
    "agentic": FamilySpec(
        description=(
            "The agentic family's model claim: ONE settled "
            "typing claim per candidate from source_id=agentic, raw_score = the "
            "model's confidence when it gives one, else 1.0 marked uncalibrated in "
            "the derivation. enforce_schema keeps it inside the ontology; no typing "
            "machinery runs beyond that."
        ),
        scored=True,
        read_site="kgspin_core/flow/agentic_bindings.py::agentic_extract",
        # NOT a sensitivity surface. The agentic
        # flows run `agentic_extract` -> `enforce_schema` with no `observe_type`,
        # so no calibrator ever multiplies this cell; it stays a marker family
        # (the marker is real) and leaves the tunable set.
        surface="AGENTIC",
        emitted_by_steps=("agentic_extract", "enforce_schema"),
    ),
}

#: THE OTHER HALF OF THE RECEIPT — ``evidence_weights`` cells core READS that no
#: marker family EMITS.  The bootstrap must emit these (an artifact without the
#: cell forms nothing and says so), and the quorum must not count them, because
#: nothing votes with them.  Same shape as above so one export covers both.
WEIGHT_ONLY_FAMILIES: Mapping[str, FamilySpec] = {
    "type_signature": FamilySpec(
        description=(
            "THE ENT-FIRST FORMATION'S CARRIED CONFIDENCE, not a typing vote. "
            "A predicate that arms `formation.type_signature` forms an edge "
            "from the TYPES that co-occur in a sentence, and the edge's "
            "confidence is `evidence_weights.<OBJECT_TYPE>.type_signature`. "
            "Core holds no number: a predicate armed against an artifact that "
            "declares no such cell for any of its object types forms NOTHING "
            "and ledgers the refusal once per run. D4 "
            "narrows WHEN it contributes — "
            "it triangulates with a declared cue and never binds on "
            "co-occurrence alone — but not what the cell means."
        ),
        scored=False,
        read_site="kgspin_core/flow/spine_bindings.py::_form_by_type_signature",
        # B7: WIRED as a
        # formation confidence on the discovery trigger step, and never a
        # typing vote — the grid's MECHANISM-ABSENT read it as a typing family.
        # The `type_signatures` key (plural; type_scorer.py) is a different,
        # orphaned legacy key that only shares the name.
        surface="FORMATION_CONFIDENCE",
        emitted_by_steps=("extract_relationships_trigger",),
    ),
}


def against_family_ids() -> frozenset:
    """The families whose vote is AGAINST the type it names (``SIGN_AGAINST``)."""
    return frozenset(n for n, s in EVIDENCE_FAMILIES.items() if s.sign == SIGN_AGAINST)


def family_ids() -> tuple:
    """Every family id a bootstrap must emit a weight cell for, sorted.

    Marker families AND weight-only cells: blueprint's validator asks one
    question ("does the artifact carry a cell for everything core can read?")
    and the answer is one list.
    """
    return tuple(sorted({*EVIDENCE_FAMILIES, *WEIGHT_ONLY_FAMILIES}))


#: The surfaces a bootstrap emits a LIVE weight cell for and a validator requires.
BOOTSTRAP_SURFACES: tuple = ("TUNABLE", "FORMATION_CONFIDENCE")


def bootstrap_family_ids() -> tuple:
    """The families a bootstrap MUST emit a live weight for — every family whose
    surface is not ``AGENTIC`` AND that carries no
    core ``default_weight``.

    An ABSENT-SAFE
    family is never a bootstrap requirement. ``sibling`` reads
    ``SIBLING_NEUTRAL_WEIGHT`` when its cell is absent, so requiring the cell
    would refuse every landed instance for omitting what core's own field spec
    calls safe to omit. It stays in the family vocabulary (the export's
    ``families``); it leaves this set only."""
    specs = {**EVIDENCE_FAMILIES, **WEIGHT_ONLY_FAMILIES}
    # A DECLARED-ONLY family (absent cell = no vote) is never a bootstrap requirement either - the
    # same rule as an absent-safe default, from the schema's `scope: declared_only`
    return tuple(sorted(n for n, s in specs.items()
                        if s.surface in BOOTSTRAP_SURFACES
                        and getattr(s, "default_weight", None) is None
                        and not getattr(s, "declared_only", False)))


#: The subset legal in a ``components:`` list on a DETECTION step.  Read off the
#: ratified flows: detect_entities and evidence_model_ner both take
#: ``[spacy]`` or ``[spacy, gliner]`` and nothing else.  The other four families
#: are emitted by their own dedicated steps (evidence_keywords, evidence_anchors,
#: identity_snap), so naming one as a component would declare a producer twice.
DETECTOR_FAMILIES: tuple = ("spacy", "gliner")


def is_family(family_id: str) -> bool:
    return family_id in EVIDENCE_FAMILIES


#: RENAMED FAMILIES — old id -> the sprint that renamed it and the new id.  A
#: rename is the one case where "unknown family" is an unhelpful answer: the
#: caller is not guessing, they are holding a name that used to be right.
RENAMED_FAMILIES: Mapping[str, str] = {
    "span_claim": (
        "renamed to 'seat_prior' (D1). No "
        "artifact ever declared evidence_weights.<T>.span_claim, so the family "
        "failed closed at every read site and 261 claimed sentences typed "
        "nothing; the prior it stands for is now applied wherever a rel fixed "
        "point exists, on every flow, and its weight cell is "
        "evidence_weights.<T>.seat_prior"
    ),
}


def assert_family(family_id: str) -> str:
    if family_id not in EVIDENCE_FAMILIES:
        pointer = RENAMED_FAMILIES.get(family_id)
        raise ValueError(
            f"unknown evidence family {family_id!r}; the registry declares "
            f"{sorted(EVIDENCE_FAMILIES)} (R4 -- one authority for pipeline "
            f"components: and domain evidence_weights: keys)"
            + (f".  {pointer}" if pointer else "")
        )
    return family_id
