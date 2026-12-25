"""R10 -- the mechanism-event roster.  NO SILENT MECHANISMS.

    Every capability that evaluates a gate, an ordering, a suppression, a
    registration, or a tie-break EMITS a mechanism event into the per-document
    signal ledger, INCLUDING refusals and no-ops (a considered-and-refused
    promotion is an event; silent absence is a defect).  The ledger = marker
    arrays + observation verdicts + mechanism events.  Minimal event shape:
    (step, mechanism, inputs, outcome, reason).
        -- the capability-registry requirements, R10

WHY A CLOSED ROSTER.  R10's consumer is the T2 probe suite
(an external contract), and a probe asserts on a
mechanism BY NAME.  If the engine could emit any string, a probe would go green
the day someone renamed the mechanism it was watching -- which is precisely the
"passes after the mechanism breaks" failure T2 exists to prevent.  So the roster
is closed, and every entry names the probe that consumes it.

THE FAILURE FAMILY THIS CLOSES.  The registry's own phrasing: "a considered-and-
refused promotion is an event; silent absence is a defect".  Two mechanisms in
this roster produce NOTHING observable in the output when they fire correctly --
``type_promotion`` refusing (P02) and ``suppression`` vetoing without asserting
(P10) -- so the ledger is the only place their correctness is visible at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

__all__ = [
    "MECHANISMS",
    "MechanismSpec",
    "EVENT_FIELDS",
    "OUTCOMES",
    "is_mechanism",
    "assert_mechanism",
    "probes_covered",
    "CONTRACT_1_3_INPUT_KEYS",
    "CONTRACT_1_4_INPUT_KEYS",
    "RETIRED_REASON_CODES",
    "RUN_WIDE_MECHANISMS",
    "NON_STEP_HOSTS",
]

#: R10's minimal event shape, verbatim.  ``seq`` is added by the ledger, not by
#: the emitter: probe P07 asserts an ORDERING ("resolve evaluated BEFORE
#: suppress"), and an ordering that depends on list position in a serialised blob
#: is not an assertion anyone can make robustly.
EVENT_FIELDS: Tuple[str, ...] = ("step", "mechanism", "inputs", "outcome", "reason")

#: Outcome vocabulary.  ``refused`` and ``no_op`` are the load-bearing two: they
#: are what makes "the gate ran and declined" distinguishable from "the gate
#: never ran", which R10 says is the difference between a mechanism and a defect.
OUTCOMES: Tuple[str, ...] = (
    "applied",
    "refused",
    "no_op",
    "vetoed",
    "registered",
    "resolved",
    "retracted",
    "barred",
    # Condition M1: a multi-part pass whose
    # SOME parts failed. Every part failed = refused; none = applied. A summary
    # may never read applied over failures.
    "partial",
    # A gate that found its evidence JUST OUTSIDE its own
    # window. It is not ``applied`` (nothing fired), not ``refused`` (the gate
    # did not decline on the merits) and emphatically not ``no_op`` (there WAS
    # something there). Before this outcome existed, a filing whose office
    # titles sit three lines below its names was indistinguishable in the
    # ledger from a filing that names no officers at all — the silent absence
    # R10 exists to forbid, and the one the easy-cases RCA had to work around.
    "near_miss",
    # R10 completion: the outcome of
    # a SUPPRESSION RECORD (``algebra.ledger.SuppressionRecord``) -- items a mechanism
    # withheld, recorded after the fact. Not ``refused`` (that is a gate's verdict on
    # one candidate). One mechanism EVENT carries it too: ``null_prior/withheld`` (row D),
    # where the null hypothesis won and master evidence was withheld from an object.
    "withheld",
)


#: Reason classes a mechanism USED to emit and no longer does. RETIRED, never
#: deleted: a reader of an older ledger (a refusal-class census) still
#: meets them, and the entry says what replaced them and when.
RETIRED_REASON_CODES: Mapping[str, str] = {
    # TYP-4: `endpoint_type_binding` refused an identical-seat
    # predicate whose type-eligible candidates all stood on one side of the
    # anchor ("... no type-eligible candidate on both sides of its anchor").
    # It now binds: symmetric on the two nearest the anchor, directed on
    # reading order with `endpoint_direction` reason_code
    # `direction_undetermined_one_side` (determined=false).
    "identical_seats_one_side": "retired 2026-10-13 (TYP-4): binds on reading "
                                "order; see endpoint_direction "
                                "direction_undetermined_one_side",
}


@dataclass(frozen=True)
class MechanismSpec:
    name: str
    summary: str
    #: Probe ids from the probe suite whose ``ledger:`` block reads this
    #: mechanism.  Empty means no probe consumes it YET -- recorded, not hidden.
    probes: Tuple[str, ...] = ()
    #: The linguistic-pack vocabulary block this mechanism needs, or ``None``.
    #:
    #: AMENDMENT-2 §3.  ``capabilities/sieves.py`` has carried
    #: ``requires_pack_block`` since F4 and the capability export derives
    #: ``required_pack_blocks`` from it, which is the key blueprint's
    #: ``receive_sieve_blocks.from_export`` reads to decide what a
    #: self-contained compile must inline.  D7(b) needs ``list_delimiters`` and
    #: is NOT a sieve, so the declaration had nowhere to live and the block
    #: would never have been inlined — core would ask for it forever and the
    #: pack would never carry it.  That is the defect's shape exactly: a
    #: requirement one side holds and the other cannot see.
    #:
    #: Declared HERE rather than as a second list beside the export, so the
    #: derived key still has exactly one authority per contributor and cannot
    #: disagree with itself.
    requires_pack_block: Optional[str] = None


def _m(name: str, summary: str, *probes: str,
       requires_pack_block: Optional[str] = None) -> MechanismSpec:
    return MechanismSpec(name=name, summary=summary, probes=tuple(probes),
                         requires_pack_block=requires_pack_block)


def required_pack_blocks() -> Tuple[str, ...]:
    """Every pack block SOME declared mechanism needs, sorted.

    The sieve half lives in ``capabilities/sieves.py``; the export unions the
    two, because a self-contained compile has to inline both and asking it to
    read two keys would be asking it to know which of core's declaration sites
    a block came from.
    """
    return tuple(sorted({m.requires_pack_block for m in MECHANISMS.values()
                         if m.requires_pack_block}))


MECHANISMS: Mapping[str, MechanismSpec] = {
    m.name: m
    for m in (
        # -- observation ---------------------------------------------------
        _m("quorum_gate",
           "Independent-family AGREEMENT quorum evaluated; outcome applied or "
           "refused. The reason reads `agreeing=N present=M`: N is the number "
           "of families whose vote is for the CANDIDATE type (the top of the "
           "distribution) and is what `quorum_min_families` is compared "
           "against; M is the number active anywhere on the candidate, which "
           "is what the count USED to be "
           "(agreement quorum, build 1 — a seat prior plus one "
           "disagreeing detector is one agreeing family, not two).",
           "P14"),
        # `definitive_claim` STOOD HERE and is RETIRED by
        # AMENDMENT-2 §2: a `role: delimiter` anchor no
        # longer settles a type without the dominance ratio, the producer is
        # gone, and a mechanism with no producer is a name a probe can go green
        # against forever. The mark is an ordinary `anchor` vote; the FACT that
        # a delimiter entry matched survives as provenance in the marker's
        # derivation (`detail.role`), which is what the alias contract reads.
        _m("dominance_test",
           "The conflict test between the top candidates, with its ratio/share. "
           "Compared with the declared DOMINANCE_EPSILON (contracts.py, 1e-6): a "
           "value within it is a near tie and the verdict is AMBIGUOUS by "
           "contract, never decided by float noise.",
           "P14"),
        _m("protection_lock",
           "A verdict-protection rule evaluated (identity_confirmed_entropy_lock)."),
        _m("k_truncation",
           "The carried universe bounded to top-k; reports what was dropped."),
        _m("provenance_dedupe",
           "A12: a source's second claim inside one claim class suppressed.",
           "P13"),
        _m("abstention",
           "The pool declined, naming which abstention verdict and why.",
           "P14"),
        _m("type_promotion",
           "A type promotion CONSIDERED. Emitted on refusal as loudly as on "
           "application -- P02 asserts the refusal exists, because a silent "
           "absence and a refused promotion look identical in the output.",
           "P01", "P02"),
        # -- re-entry ------------------------------------------------------
        _m("monotone_gate",
           "strictly_improving evaluated: a challenger admitted or held off.",
           "P14"),
        _m("marker_retraction",
           "A derivation-stale marker retracted (annotated, never deleted).",
           "P12"),
        _m("reinforcement_floor",
           "A11: a cross-object marker barred for lack of independent sources."),
        _m("re_entry_fixed_point",
           "Re-entry settled; names whether it settled at an abstention.",
           "P14"),
        # -- anchors and surfaces -----------------------------------------
        _m("anchor_assert", "An assert entry matched and emitted a marker. A COMPANY anchor "
           "entry sourced from `company_cue_words` types COMPANY (typing only, never a strip), so this mechanism "
           "DECLARES `requires_pack_block: company_cue_words`; a token of an entry sourced from "
           "`corporate_legal_forms` has no case of its own (E1: one key, case and punctuation "
           "ignored).", "P01",
           requires_pack_block="company_cue_words"),
        _m("anchor_adjacency",
           "A `position: adjacent` entry adjudicated against the "
           "document's LAYOUT — a name line and an adorning line, separated by "
           "blank lines only. Carries the side and the LINE DISTANCE measured, "
           "so a layout adjacency is never mistaken for one decided across a "
           "separator run in running text. Emitted `near_miss` when the "
           "adorning token opened a line just outside the window: that case "
           "used to produce no event on either outcome."),
        _m("suppression",
           "A suppress entry evaluated. The exclusion-only case (asserts: []) "
           "produces nothing observable in the output, so this event is the "
           "only evidence it fired. A type's `whole_surface` stoplist entry is "
           "compared on the normalized surface with the pack's "
           "`definite_determiners` stripped; a `compositional` entry "
           "matches WHOLE TOKENS only and is outvotable evidence, reason_code "
           "`stoplist_suppression_evidence`. "
           "Per-type events carry bundle_key `ontology.<S>.<T>.stoplist`. An entry declaring "
           "`case: positional` + `zero_determiner: true` reads the pack's determiners of both classes, so this "
           "mechanism declares `indefinite_determiners` (the definite class is declared by its own readers).",
           "P10", requires_pack_block="indefinite_determiners"),
        _m("negation_bind",
           "A negation cue bound to an anchor match inside the declared window.",
           "P08"),
        _m("identity_record",
           "One record per admitted entity at `admit`: within a document one identity key has exactly one "
           "admitted entity and one type verdict. `applied` with object_id, identity_key, surface, verdict, "
           "mention_count and inserted_mention_count (its placing spans in the document and in text the layout "
           "pass inserted), mentions (the first ten, in document offsets) and sources (family, source_id, type of every vote its "
           "verdict counted). Two admitted entities on one identity key are an engine defect: the run is refused "
           "with both named, never emitted."),
        _m("relationship_fields",
           "EXPERIMENTAL (schema 6.3.49). At `admit`, after every admission decision: the relationship fields "
           "(`relationships.<REL>.fields`: when, tense, version, amount, title) each admitted edge's stating sentence "
           "states, read by one rule per field from the run's field data (`--relationship-fields-data`), the bundle's "
           "`office_titles` and the sentence parse. One `applied` / `no_op` event per edge of a predicate that "
           "declares fields (declared, written, the readers' notes, the producer), `no_op` with reason_code "
           "`fields_sentence_unlocated` for an edge with no located sentence, and one summary. Decides no edge: a "
           "bundle that declares no field emits no event.", requires_pack_block="office_titles"),
        _m("mentions_record",
           "EXPERIMENTAL (schema 6.3.49). At `admit`, when the bundle switches `mentions_record` on: the document's "
           "mentions record (every span the syntax model labels with a kept label, and the governing verb of every "
           "sentence that carries an admitted edge). `applied` with the counts; `refused` with reason_code "
           "`mentions_over_cap` when the record is over an interface cap (refused whole, never cut; none written)."),
        _m("surface_strip",
           "A suffix stripped, consuming its separator with boundary collapse. The legal part of "
           "every strip set, and every legal-form reader (signature blocks, the identity fold, surface cuts, the "
           "period and initialism readers), reads the one compiled `corporate_legal_forms` list through "
           "`surface/legal_forms.py`, so this mechanism DECLARES `requires_pack_block: corporate_legal_forms`.",
           "P09", requires_pack_block="corporate_legal_forms"),
        _m("capture_delimiter",
           "A delimiter terminated a capture; the mark is not part of the name.",
           "P05"),
        _m("keyword_capture", "A capture entry anchored a candidate."),
        _m("model_detection",
           "A model-NER component ran and contributed evidence -- or could not. "
           "Added 2026-08-31 for the first real extract: a detector that fails "
           "to load contributes nothing and, without an event, is "
           "indistinguishable from a document containing no entities. That is "
           "the silent-degradation class, in the producer this time. "
           "Schema 6.3.27: when the bundle "
           "spreads a spaCy label over its children's `subtype_prior`s, one hit "
           "casts one marker per child at raw_score = prior and the step stamps "
           "reason_code `spacy_subtype_prior_spread` (spread_hits, subtype_priors); "
           "a bundle declaring no prior, or the legacy-shaped bootstrap, never does."),
        _m("list_maker",
           "IMPACT BATCH 3 item 5 (2026-09-22) — the co-member invariant "
           "extended to maker/product. In a list, a member's maker is the "
           "subject-seat name written inside its own member span (inside its "
           "mention, or right before it with nothing but whitespace or a mark "
           "between), else whatever seats it otherwise — never the name inside "
           "another member's span. `refused` per edge at admission, reason_code "
           "`maker_outside_member` / `another_members_maker`, and once per run "
           "with the count."),
        _m("seat_verdict",
           "Element T — typing is read AT THE SEAT. A candidate's TYPE "
           "distribution as ONE SEAT (predicate, role) reads it: observe() over its intrinsic "
           "markers plus the seat_prior / sibling markers THAT seat cast, under the same policy, "
           "floors and reinforcement bar as re_observe. One record per (edge, seat) judged at "
           "admission: `applied` = seated, `refused` = not seated, reason_code the seat decision "
           "(seated / ambiguous_not_seated / endpoint_untyped / endpoint_outside_seat_family), "
           "with the seat universe, rho, threshold, the global verdict beside it and the excluded "
           "markers; one `seat_verdict_summary` per admission. The admission arms read this "
           "decision. `no_op` global_verdict_read when the flow has no observation step."),
        _m("structural_token_endpoint",
           "Formation landing 2026-09-25 (element S, C3; armed by "
           "`relationships.<REL>.formation.structural_token_endpoint`, S1's floor the TUNABLE "
           "`structural_token_min_lower_occurrences`) — an edge whose "
           "endpoint SURFACE has a structural-token shape (lower_single / lower_phrase / "
           "plural_acronym / deal_noun / possessive_head / code_fragment / section_label: "
           "orthography, the document's own casing from one pre-indexed lower-case token map, "
           "and the artifact's own deal-anchor words) is refused at admission before the support "
           "tally: `refused` per edge, reason_code `structural_token_<shape>`. Refusal cases: a "
           "brand-marked surface; a single token a cue-claimed list seated."),
        _m("clause_licence",
           "Formation landing 2026-09-25 (element K, C2; armed by "
           "`relationships.<REL>.formation.acquirer_clause_licence`, K2's gap the TUNABLE "
           "`subject_clause_gap_tokens`) — on a predicate "
           "whose agent takes the SUBJECT seat and whose seats share a type, the acquirer is "
           "licensed by the clause: the trigger's reading-order subject must stand in its clause "
           "(`refused`, `subject_outside_clause`); the trigger records per (predicate, sentence) "
           "which agent the clause licenses (`applied`/`no_op`, `clause_licence_read`); admission "
           "refuses a model proposal whose subject that reading did not license "
           "(`refused`, `model_proposal_agent_unlicensed`)."),
        _m("possessor_parent",
           "Formation landing 2026-09-25 (element O, C6; armed by "
           "`relationships.<REL>.formation.possessor_parent`) — on a predicate whose "
           "PARENT takes the object seat, a possessive `<X>’s` standing between the reading-order "
           "subject and the anchor (only lower-case modifiers between it and the anchor) that "
           "resolves to a typed candidate takes the parent seat; the child is the first typed "
           "object after the anchor. `applied` per re-seated hit."),
        _m("identity_refused",
           "IMPACT BATCH 3.5 item 2 — an ambiguity "
           "refusal is BINDING. A bare form heading two or more distinct legal "
           "entities (full forms carrying an artifact-declared legal suffix, "
           "possessive variants folded; the declared registrant's group exempt) is "
           "bound by no doc-alias arm and seated by no producer: `refused` per edge "
           "at admission naming the seat(s), reason_code "
           "`identity_refused_ambiguous`, text `identity: refused (ambiguous: N "
           "full forms)`. The identity distribution is a later batch."),
        _m("co_member_pairs",
           "The co-member list id (superseding "
           "RR-4 `co_member_invariant`, with the pairs carried on the wire) — "
           "co-member pairs decided at the COLLAPSE by a mention-level `list_id` (sentence "
           "index, list span, kind). The GLiREL proposer (`enrich_relation_model` / "
           "`extract_relationships_hmodule`): where the `rel_endpoint_binding`/"
           "`coordinated_members` refusal fires AND the two endpoint mentions share a "
           "list_id, `applied` reason_code `co_member_provisional` — the instance goes ON THE "
           "WIRE as an ordinary `relationship_candidate` tagged `co_member: {list_id, "
           "decided: false}`, casting no seat prior; every later step (the sieve included) "
           "judges it as an edge, and no producer's dedupe map merges another instance into "
           "it (Decision 5). `re_observe`: per undecided tagged edge still on the wire, by "
           "`relationships.<REL>.formation.co_member_pairs` for the settled type (unlisted -> "
           "refuse; unsettled endpoint or mixed-type pair -> retract), `refused` reason_code "
           "`co_member_retracted` (why, list_id, the cell read; the edge is REMOVED from the "
           "wire) or `applied` reason_code `co_member_kept` (the edge stays, `decided: "
           "true`; a copy whose triple already stands on another instance is removed, "
           "`already_on_wire`). `re_observe` emits nothing. `why` is one of "
           "`unsettled_type`, `mixed_type`, `unlisted_type`, `cell_refuse`, "
           "`outside_seat_types`, `list_id_absent_in_export`, `inverse_direction` (a "
           "retraction) or `cell_cross` (kept). `admit`: an edge still tagged undecided (no "
           "`re_observe` after its proposer) is `refused` reason_code `co_member_retracted`, "
           "why `undecided_at_end_of_flow`, `closed_at` `admit`, its list_id; never admitted."),
        _m("mention_index",
           "THE POSITIONAL MENTION "
           "INDEX (execution/_mention_index): every tagged span in document coordinates; "
           "a vote attaches to the mention it OVERLAPS, whatever its own string. "
           "detect_entities: one summary per run, reason_code `cluster_merged_variants` "
           "(mentions_indexed, clusters, clusters_merged, variant_mentions_merged, "
           "variant_keys_absorbed, votes_pooled_by_family, spans_over_several) and, when "
           "typer votes exist, `vote_placed_by_position` (placed_by_position / "
           "placed_by_identity / unborn); evidence_model_ner: `vote_placed_by_position` "
           "(placed_by_position, placed_on_other_than_own_surface, placed_by_identity, "
           "unplaced); claim_spans: runs that overlap a candidate typed there, not born."),
        _m("mention_projection",
           "MENTION PROJECTION "
           "(execution/_mention_projection), identity_snap, knob `project_mentions` "
           "(default true): every word-bounded occurrence of a TYPED object's canonical "
           "surface or doc-alias form becomes a projected mention (`projected_spans`, "
           "`projected_from`), read by the relation stage only; no typing vote. Per "
           "object `applied` (projected); per (object, reason) `refused` with decision "
           "`projection_refused` and reason_code `surface_of_several_objects` / "
           "`form_never_detected` / `not_proper_noun_shaped` (form level) or "
           "`inside_other_mention` / `not_name_shaped_as_written` (occurrence "
           "level) — length never refuses by itself; one summary per run (projected, untyped, "
           "already_placed, refused_by_reason); `no_op` reason_code `knob_off` when "
           "the flow turns it off."),
        _m("mention_cluster",
           "One event per object that is ONE object over overlapping mentions "
           "bounded several ways: `applied` with object_id, surface_basis "
           "(maximal_proper_span / longest_span), variants, absorbed_forms (its aliases), "
           "families pooled. Overlap never merges disjoint mentions (layer 2). Freeze 6 "
           "(the maker split): the object is the scored best NAME CORE — declared honorifics and "
           "the pack's `office_titles` stripped and cast as evidence, lower-case generic edges "
           "stripped by shape, a leading maker split off on master / own-GLiNER / standalone "
           "evidence (`maker_split`), `surface_basis`, `aliases`.",
           requires_pack_block="office_titles"),
        _m("vote_attribution",
           "SPAN-ATTRIBUTED "
           "VOTES (execution/_vote_attribution): identity stays by cluster, but a "
           "detector vote COUNTS toward an object only when the span it was cast on "
           "(EvidenceMarker.cast_span) is that object's name-core span at that occurrence "
           "(declared decorations are the tolerance). One event per object carrying a span "
           "vote (`applied` when a vote was excluded, else `no_op`): counted, "
           "counted_marker_ids, excluded, excluded_by_reason, excluded_votes (family, type, "
           "raw_score, cast_span, reason `span_mismatch` | `compound_to_lead`); plus one "
           "`scope: document` summary per step with totals and by_type. `compound_to_lead` is "
           "the DEFAULT surface policy for a vote on a maker-split compound, pending the "
           "blueprint `surface_policy` slot. Mechanism counts, not a quality measure."),
        _m("seat_basis",
           "WHY each seat of a "
           "trigger-formed pair holds who it holds. The trigger binder seats by the "
           "dependency parse first (execution/_dependency_seating: nsubj / agent -> "
           "subject; dobj / pobj-of-a-governed-prep / nsubjpass / acl-antecedent -> "
           "object), the protagonist fills an EMPTY seat through the existing arms, and "
           "linear position is the fallback only where the parse yields no role. "
           "`applied` once per seat of every seated pair with `basis` (dep:<label>, "
           "position:rightmost, position:first_after, protagonist:empty_seat, "
           "nominal:<shape>, possessor:parent, bind:<kind>) and, for a position basis, "
           "`fallback_reason` (no_verb_frame / no_role / parse_unavailable); `refused` "
           "once per seat the parse EMPTIED, reason_code `role_without_candidate` or "
           "`agentless_passive`. UD labels only; core names no words."),
        _m("birth_anchor_vote",
           "A positioned birth anchor is a producer like a NER model (own "
           "weight row, one vote per name): at discovery, where a trigger seat has no candidate on independent "
           "evidence, the anchor votes the seat's ONE declared type (family `anchor`, raw = "
           "`seat_choice.weights.birth_anchor`) on the nearest untyped name on that side, before the collapse. "
           "`applied` per vote; `refused` once per (predicate, seat) declaring several types."),
        _m("seat_choice",
           "A relationship's entities chosen by ONE weighted "
           "choice over seat signals (execution/_seat_choice): every candidate of the hit's stretch "
           "competes for both seats; each signal (type, role, coordination, aside, preposition, "
           "possessive, self_reference, position, list_member, master_data, filer_unwritten, "
           "construction) gives a raw value per seat with a sign fixed in core and a weight from the "
           "bundle's `relationship_defaults.seat_choice`. `applied` once per chosen hit with every "
           "candidate's mass per seat and its contributors (signal, weight, raw, part), the chosen "
           "subjects and objects and `thin_margin`; `no_op` where no candidate reaches a seat's floor. "
           "Armed only by a bundle that declares the block; absent, every site keeps its rule."),
        _m("nominal_seating",
           "IMPACT BATCH 3.5 item 1 — a trigger whose first "
           "token the parse tags a noun is seated by the nominal's own markers, "
           "for every predicate whose two seats share a type (where the seats "
           "differ, the types orient the pair): a possessor (a candidate closed by a possessive "
           "clitic) directly before it is the AGENT; a candidate directly before it "
           "with no clitic is the PATIENT (the AGENT when an of-phrase patient "
           "follows); the first candidate after it across pack `function_words` "
           "only is the of-phrase patient; a pack `semantics.agent_markers` token "
           "directly after the trigger or its of-phrase patient introduces the "
           "AGENT (a possessor then is the patient). An empty agent seat is filled "
           "only by `protagonist_role` (schema v6.3.16 clause_subject_precedence). "
           "`applied` per seated hit with the shape; `no_op` once per run, reason "
           "`agent_markers_absent`, when the artifact's pack carries no "
           "agent_markers block (the marker shapes are inert, pack < 6.4.0).",
           requires_pack_block="agent_markers"),
        _m("birth_refused",
           "IMPACT BATCH 3 item 1 (2026-09-22) — the instance-shape test of "
           "`formation.list_member_birth` bound (4) applied to EVERY detector "
           "birth: a detected span that is a number or carries no name-shaped "
           "token is not born. `refused` once per class per run, reason_code "
           "`number` / `common_noun` / `function_word` (item 4: "
           "`defined_common_noun` — a phrase the document defines in a quoted "
           "parenthetical with a lower-case head), with the count per "
           "detector family and the surfaces. The refused detection's vote "
           "stays a typer vote (attached only to a born candidate of the same "
           "identity)."),
        # -- resolution and registration ----------------------------------
        _m("doc_alias_registration",
           "A full form established a doc-scoped alias.", "P03"),
        _m("doc_alias_resolution",
           "A bare form resolved through a registered alias rather than through "
           "a fresh typing decision.",
           "P03", "P04"),
        _m("self_reference_registration",
           "A parenthetical self-designation registered a doc-scoped self-ref.",
           "P06"),
        _m("protagonist_resolution",
           "HOW THE RUN'S DECLARED PROTAGONIST WAS "
           "RESOLVED, once per run at the resolving step (`evidence_anchors`, "
           "`resolve_self_reference`). `reason_code` is `matched_candidate` (a "
           "candidate matched `main_entity` or an alias; the match basis and "
           "whether it was anchored are recorded), `placeholder_created` (no "
           "candidate is the protagonist, so a placeholder carrying the declared "
           "name was created and self-references resolve onto it) or "
           "`none_declared`. `aliases` and `identity` are the run's opaque inputs, "
           "recorded as given. A candidate born by `protagonist_declaration` "
           "carries `born_by` here.",
           ),
        _m("protagonist_declaration",
           "A DECLARED PROTAGONIST PRESENT "
           "VERBATIM IN THE TEXT IS A CANDIDATE. At `evidence_anchors`, when no "
           "candidate matches the declared protagonist, the layout text is searched "
           "for `main_entity` and its aliases (literal, word-bounded, the match's "
           "normalized identity) and ONE candidate with no marker is born on the "
           "admissible occurrences: `applied` reason_code `declared_name_born` "
           "(object_id, spans). `no_op` `declared_name_not_in_text` (no occurrence) "
           "or `no_admissible_occurrence` (every occurrence refused by a guard) "
           "precedes the placeholder path. Guards, each `refused`: `name_below_minimum_length` "
           "(min_chars + its basis: the instance's `protagonist.declared_name_min_chars`, "
           "else the schema's `bootstrap:` — schema 6.3.27), `occurrence_inside_candidate` (shares characters "
           "with a candidate already on the wire), `occurrence_lower_case` (an "
           "all-lower-case form of a capitalized name), `occurrence_not_scanned` "
           "(across a sentence boundary, before the start signal, or in an excluded "
           "section), `declared_name_removed_earlier` (an earlier step removed a "
           "candidate of that identity). SECOND SOURCE "
           ": when the name is not admissibly written and a placeholder "
           "is created, the bundle's `protagonist.self_reference` tokens written in "
           "the text ATTEST it — one mention candidate per written form, "
           "`attested_by: self_reference`, resolved onto the placeholder by the "
           "existing self-reference resolution: `applied` `self_reference_attested` "
           "(spans, count). `no_op` `no_self_reference_declared`, "
           "`self_reference_not_in_text`, `self_reference_identity_on_wire` or "
           "`no_admissible_self_reference`; `refused` `self_reference_unqualified` "
           "(the mention fails the self-reference anchor rule), "
           "`self_reference_other_subject` (a different candidate of the declared "
           "type precedes it in its sentence), and the shared guards with "
           "`source: self_reference`."),
        _m("use_precedence",
           "The resolve-outranks-suppress ordering evaluated FOR A SURFACE. "
           "P07 asserts the ORDER, not the outcome: asserting the outcome alone "
           "would pass whenever the stoplist happened not to contain the token.",
           "P07"),
        _m("gliner_labels",
           "AMENDMENT-5 — WHAT GLiNER WAS ASKED FOR. The "
           "detector is zero-shot: what it finds depends entirely on the "
           "labels it is given, and core gave it the bare TYPE NAMES read off "
           "`ontology.<TYPE>`. `source` says where this run's labels came from: "
           "`anchors` (type names only — the pre-amendment state, and what an "
           "artifact whose types carry no prose still reads), `definition` (a "
           "bundle with no anchors at all, where the types' semantic "
           "definitions are the only thing that can be asked for), or `both`. "
           "`n` is how many labels were sent and `types_with_definition` how "
           "many types contributed prose.\n\n"
           "WHY IT IS A MECHANISM AND NOT A DETAIL: a zero-shot detector that "
           "was asked the wrong question produces a run that looks exactly "
           "like a document with nothing in it, and a tuning sweep spent "
           "a round on precisely that ambiguity. One event per run per "
           "detector-bearing step settles it from the ledger alone. It is "
           "emitted whether or not GLiNER then runs, because 'the labels were "
           "empty' and 'the labels were fine and the model found nothing' are "
           "the two answers a reader needs to tell apart."),
        _m("relation_model_enrichment",
           "GLiREL proposed relationships over existing candidates. An "
           "ENRICHMENT: it adds proposals beside the anchor-bound ones and "
           "never replaces them, and its endpoints are substituted and deduped "
           "on the same identity as every other consumer."),
        _m("chunk_boundary",
           "The document was split into bounded, overlapping chunks. The "
           "boundary count IS the discovery family's model-invocation count, "
           "which is why it is a recorded mechanism rather than a detail. "
           "Under boundary_rule content_defined one event per chunk "
           "names the cut that closes it (cut_rule, block_kind, rule "
           "structural+hash, min/max in force, content_sha256, span and "
           "input_span), and a later piece of an oversized list block that "
           "repeats the block's header says so (reason_code header_carry)."),
        _m("aggregation_policy",
           "Which observation aggregation ran: "
           "family_collapsed, span_pooled_bounded or interval_lb. Recorded on "
           "every observation because two runs of one document are not "
           "comparable without it -- prereg discipline, not decoration. The "
           "counted claim at equal mass follows the declared stable order "
           "(most occurrences, earliest marker, source_id)."),
        _m("layout_normalization",
           "preprocess_layout's declared text normalizations: "
           "signature_blocks=sentences inserts one synthetic clause per "
           "recognised signature block (legacy signature_to_sentences), and "
           "the linguistic pack's abbreviations mask sentence-final periods "
           "before splitting (legacy masker). Both absent = byte-identical."),
        _m("list_field_header",
           "The run header of the list fields the flow's mechanisms read "
           "(flow/list_fields.LIST_FIELDS): per field its schema path, entry type, entry count, "
           "the sha256 of its value and its source, and the compiled shape. Emitted on every run, "
           "in the position of the retired linguistic_pack_provenance record."),
        _m("identity_coalescence", "Two candidates merged under the identity rule."),
        _m("master_data_match",
           "Master data matched a candidate and emitted evidence -- never a retype."),
        _m("master_stoplist",
           "The master-data stoplist, read by path and "
           "sha256 and applied as ONE filtered view of the master records at every site "
           "that reads them. One event per document per reading `site` "
           "(`identity_snap`, `embedded_master`, `decoration_context`): the stoplist's "
           "path, sha256, version, status and declared domain, the entries in force, the "
           "suppressed record count, `kind_check` (`exact` | `kind_unverified`) and each "
           "suppressed alias occurrence in the document (alias, master_id, span; capped at "
           "200, counted exactly in `suppressed_hit_count`); `master_version` when the run "
           "has one. `applied` (`stoplist_applied`), or `no_op` `already_applied_by_pack` "
           "when the pack baked the same stoplist. No stoplist bound: no event."),
        _m("embedded_master",
           "The embedded-master claim. A master "
           "alias at the head of a proper-noun run births the whole run as a host "
           "(applied, one event per claimed occurrence: master id, alias, `common`, "
           "naked-bound and its span, the two factors, the strength, the predicates "
           "and seats); refused heads are counted by reason (`no_remainder`, "
           "`possessive_clitic`, `head_not_name_shaped`, `straddle`, `nested_head`, "
           "`zero_signal`, `out_of_scope`); `no_op` `declared_off` when the artifact "
           "declares the lever and no predicate is on for the genre. The maker split's "
           "deferral is `mention_cluster` `deferred_to_embedded_master`. At formation: "
           "the edge, once per fact (`embedded_master_bound` / `_support`), or the "
           "refusal (`embedded_master_seat_type`). An unflagged artifact writes none."),
        # -- relationships and admission ----------------------------------
        _m("anchor_bind",
           "The SYNTACTIC CONSTRAINT on one anchor entry, evaluated. "
           "`relationships.<REL>.anchors[].bind` names, per seat, the "
           "construction an edge must stand on; this event names the KIND that "
           "held (applied) or the kinds that all failed (refused). `no_op` is "
           "the entry that declares no bind — the unconstrained pre-bind "
           "behaviour, which is ledgered rather than silent because 'the "
           "constraint was not declared' and 'the constraint held' produce the "
           "same edge and are not the same run. The RCA's measurement: the "
           "same token unconstrained sprayed 76% noise, and the word was never "
           "the problem."),
        _m("role_vote",
           "A bound object voted on its own TYPE by virtue of its "
           "SYNTACTIC ROLE, family `role`, at the weight the artifact declares "
           "for (type, role). `refused` when the artifact declares no such "
           "weight: core holds none, so an artifact without the key is the "
           "pre-bind behaviour and says so rather than defaulting to a number "
           "nobody chose."),
        _m("sibling_vote",
           "LIST CO-TYPING — a cue-headed colon or "
           "comma list is one structural unit. `applied` with reason_code "
           "`list_unit_member` per member seated under the registrant's subject "
           "seat (the object-seat prior cast on EVERY member), and with "
           "reason_code `sibling_vote` per member vote of family `sibling`. "
           "List expected value (schema 6.3.42, type source "
           "`list_expected_value`, every unit bound and unbound): the members' "
           "OWN evidence (seat prior and sibling excluded) as per-type shares, "
           "averaged over the evidence-carrying members; the argmax is cast on "
           "EVERY member at its leave-one-out expected share (weight "
           "`evidence_weights.<T>.sibling` or the family's one neutral default). "
           "`no_op` with reason_code `below_minimum_members` / `below_min_margin` "
           "when a unit fails a guard (`minimum_members` schema default; "
           "`list_vote.min_margin`), `no_observation_step` in a flow with no "
           "observation. Findings, `applied`: `list_type_disagrees_with_seat` "
           "(per bound unit whose type is outside the seat's) and "
           "`list_member_typed_against_list` (per member whose final type is not "
           "its unit's). `refused` with reason_code "
           "`list_member_settled_outside_seat` at admission when a member's "
           "final verdict did not settle in the seat's types."),
        _m("list_owner",
           "The OWNER of a "
           "cue-claimed colon-row list. `refused` with reason_code `category_head` "
           "when a named candidate before the cue is the label of one of the "
           "list's own rows (a category of the list): it does not take the "
           "clause-subject seat, and the pick falls to the next named candidate "
           "or to the registrant. Names the candidate, its settled type and the "
           "row it labels."),
        _m("enumeration_fan_out",
           "One bound object seat FANNED OUT to the constituents of "
           "the list it opened, with the item count. Distinct from the "
           "`relationship_formation` enumeration seating in the anchor binder: "
           "this is the trigger step's, over a colon-list row set as well as a "
           "coordinated list, and a colon-list ROW SET is enumerated per row "
           "while enumeration applies INSIDE a row (ADR precedence)."),
        _m("list_unit",
           "SCHEMA v6.3.15 `sibling.applies_when` (item 2) "
           "— every enumerated list the three declared recognisers find "
           "(find_list_unit without its cue, signature-block signers, officer-"
           "table rows) is INDEXED as one object: reason_code "
           "`list_unit_indexed` per unit with its members, header and claim, "
           "and once per run with the unit-size distribution; `no_op` with "
           "reason_code `piece_skipped` per unit for the short unrecorded pieces "
           "the chain stepped over. The unit's votes are "
           "`sibling_vote` events (type source `list_expected_value`, "
           "leave_one_out; `sibling_collapsed` per unit)."),
        _m("list_member_birth",
           "A member of a BOUND list row that no detector born was "
           "SYNTHESISED as a candidate. `applied` names the row and the count; "
           "`no_op` says the row's members were all already born, carried no "
           "name token, or ran past the member token budget. The measurement "
           "this closes: on a real product block the detectors born about half "
           "the members and the rest were never proposed, refused or ledgered "
           "— a filing whose forty product facts do not exist reads exactly "
           "like a filing that names no products. A member born here carries "
           "`birth: list_member`, its row span and `endpoint_only`, so it "
           "graduates only where it is seated in an admitted relationship "
           "(an endpoint-only birth).\n\n"
           "It DECLARES `requires_pack_block: copulas`. "
           "Element L5 of the formation landing opens a comma list on a pack "
           "copula standing just after the cue (\"Our <cue> products are A, B, "
           "C\") and births its members here; a copula is language vocabulary, "
           "so core holds none. Without the declaration no self-contained "
           "compile inlined the block and L5 was inert on every seed of record. "
           "An artifact without the block runs L5-off; the other list shapes "
           "are unaffected.",
           requires_pack_block="copulas"),
        _m("offers_span_claim",
           "Offers mode T1, design §3.1 — the REL-FIRST "
           "span claim. A predicate may declare a weighted CUE SET instead of "
           "exact trigger phrases; the cues present in a sentence are summed "
           "(order-free, each cue once, a declared `use: trigger` mark counting "
           "its own weight) and a sentence reaching the threshold CLAIMS the "
           "span. `applied` carries the cues, the sum and the threshold, and "
           "then one event per object seated by `object_seat: "
           "typed_offerings_in_span`. `refused` is the load-bearing outcome "
           "and it comes in four shapes, each with its own reason_code: the "
           "cues fell short of the threshold (the tuning signal for "
           "where the threshold belongs), no subject stood in the claimed "
           "span, no candidate in it was seatable, and — the one the design "
           "exists for — a candidate whose settled verdict is outside the "
           "declared object types, or which carries no proper-noun content at "
           "all. The measurement: the trigger-phrase rule missed 63 of 92 "
           "adjudicated product edges on five filings, 37 of them colon lists "
           "whose lead-in was some other wording, while the same entry seated "
           "geography in the object seat because a syntactic walk lands on a "
           "HEAD rather than on a typed thing.\n\n"
           "AMENDMENT-3 made this a BIRTH SEAM as well, on "
           "the dev-bed diagnosis that the object seat was STARVED rather than "
           "mis-ruled: the span was claimed 56 times on one filing, a subject "
           "was seated 44 times, and every refusal was `no_object` because the "
           "flow's candidate cap had born none of the products. Two further "
           "reason codes, both `applied`: `span_member` — a proper-noun-shaped "
           "run in the claimed span that no detector born, SYNTHESISED as a "
           "candidate carrying the predicate's object type as `span_claim` "
           "evidence at the cue sum, `endpoint_only` so it graduates only "
           "where it is seated (an endpoint-only birth); and `span_claim_typing` — the same "
           "evidence placed on a name-shaped candidate the detectors DID born "
           "and left untyped, which is the half that reaches a filing whose "
           "product names are written in prose with no mark. Neither settles a "
           "type: the claim votes and the observation decides. A candidate "
           "already settled OUTSIDE the declared object types receives "
           "neither, because a marker placed there would survive into "
           "`re_observe` as a real vote for a company being its own product."),
        # -- seat prior ----------------------------------------------------
        _m("seat_prior",
           "D1 — THE REL'S SEAT TYPES ARE THE PRIOR FOR ITS "
           "MEMBERS. Wherever a relationship FIXED POINT exists for a sentence "
           "— a cue claim (`cue_claim`), an H-module proposal "
           "(`model_proposal`) or a declared trigger (`declared_anchor`) — "
           "every member the rel seats receives the seat's declared type as "
           "one vote of the `seat_prior` evidence family, at "
           "`evidence_weights.<T>.seat_prior`. It is a CONSTANT vote: a prior "
           "is not an observation, so the artifact's weight is its only "
           "calibration and what convinced us (a cue sum, a model score) goes "
           "in the derivation.\n\n"
           "IT RENAMES `span_claim`, which was cue-path-only and whose weight "
           "cell NO ARTIFACT EVER DECLARED — measured on the 2026-09-12 offers "
           "confirmation, 261 claimed sentences across GOOGL/MSFT/AMZN/GS "
           "typed nothing and the ledger said so 261 times. `refused` is the "
           "same posture and it now fires ONCE per (predicate, seat, run): a "
           "missing weight is one fact about the artifact, and repeating it "
           "per sentence is how the finding came to be invisible. An artifact "
           "declaring the retired key is refused at load with a pointer.\n\n"
           "The prior also enters the SEAT TEST directly, because "
           "`observe_type` runs before every formation step on every ratified "
           "flow: a marker cast here reaches `re_observe`, one step too late "
           "to seat anything in this pass, and testing the seat against the "
           "pre-prior verdict is the circularity GOOGL sentence 331 is — the "
           "seat named COMMERCIAL_OFFERING and refused the member for not "
           "already being it.\n\n"
           "SEEDING FLOOR (TYP-3, on both families): where "
           "`relationships.<REL>.seat_prior_seeding_floor.<seat>` is declared, each "
           "cast onto a seated member is one decision event carrying "
           "`seeding_floor`, the member's agreeing seat-type mass and `cast` "
           "(applied = cast, refused = below the floor, nothing cast)."),
        # -- compound formation --------------------------------------------
        _m("compound_formation",
           "Schema 6.3.24 `compound_formation` (decision A2): a "
           "maker split forms the bundle's DECLARED, EXISTING predicate "
           "lead -> remainder from the compound itself, only when the block is "
           "`enabled: true`. Per occurrence: `applied` (reason "
           "`compound_formation_bound`, the predicate, both object ids, the compound "
           "span, the lead), `refused` (`compound_formation_seat_type` — a seat not "
           "settled in the predicate's declared types — or "
           "`compound_formation_lead_missing`), `no_op` (`compound_formation_support` "
           "— the edge was already on the wire; support raised); plus one "
           "`scope: document` summary (formed / splits / refused). A declared but "
           "disabled block logs one `no_op` (`compound_formation_disabled`); an "
           "absent block logs nothing. Never adds a predicate: the loader refuses an "
           "undeclared one. Discovery flows only — fan-out runs no maker split."),
        # -- possessive fixed point ----------------------------------------
        _m("possessive_fixed_point",
           "The FOURTH relationship fixed point. Armed per predicate "
           "by `relationships.<REL>.formation.possessive_is_rel_marker: true` "
           "with `formation.possessor_seat` declared `subject` or `object` "
           "(the seat the possessor takes; the possessed takes the other; an "
           "armed marker without one is refused at load; declaring it arms no "
           "weighted seat choice): a possessive "
           "(`X's Y`) or attributive adjacency (`X Y`, one space, no verb) "
           "between a candidate typeable in the possessor's types (the "
           "`subject_coreference` list when one is declared, a subset of the "
           "possessor seat's types; else that seat's types, the main entity "
           "only on the object seat) and "
           "the name-shaped span after it. Each construction is judged by the "
           "admission gate's own rule BEFORE it casts anything, on the members' "
           "own evidence, master data included on both flows (`claim_spans`, "
           "which runs before the flow's master-data step, snaps every "
           "candidate and every birth once between its two passes): "
           "`refused` (no vote, no claim) where it fails, and a member only "
           "refused constructions bore is withdrawn at the end of the votes "
           "pass (`refused`, reason code `possessive_birth_withdrawn`: no "
           "entity, mention, support or edge). `applied` per construction, naming "
           "the construction, the possessor span, the possessed span and "
           "whether the possessed was BORN (no detector covered it) or "
           "pre-existing; the seats take the `seat_prior` family under basis "
           "`possessive`; the possessed member is born on BOTH flows "
           "(`claim_spans` on fan-out, the trigger step on discovery), and the "
           "edge is seated by `bind_relationships` / the trigger step under "
           "evidence source `anchor`. `refused` where the possessed IS the "
           "registrant, and at `admit` where an endpoint's final verdict is "
           "not settled inside its seat types (the possessor inside the "
           "possessor's types) — a mistyped possessed is never "
           "flipped by the prior alone and never ships as the object. `no_op` "
           "once per step where a predicate declares the possessive marker and "
           "no possessor seat (reachable only by a bundle that skipped the load "
           "check)."),
        _m("endpoint_untyped",
           "AMENDMENT-5 (a) — an edge whose endpoint's type "
           "verdict is UNKNOWN after `re_observe` is refused at admission AND "
           "contributes no graduation support. Measured on the AAPL text of "
           "record: the quorum refused `COVID-19` (a lone seat prior at the "
           "type floor is not strictly greater than it) and the candidate then "
           "graduated on the support of the very `offers` edge whose "
           "precondition it had failed — the edge justified the node and the "
           "node was the edge's only missing precondition. Ordered BEFORE the "
           "support tally, so the circular support is never counted rather "
           "than counted and then discounted. Batch 4a: "
           "an endpoint whose verdict is AMBIGUOUS (any reason, any producer) "
           "is refused here too, under reason_code `ambiguous_not_seated` — a "
           "seat prior adds mass but never seats, and the 2026-09-03 tie rule "
           "is retired. A candidate carrying no verdict at all (a flow with no "
           "observation step) is still not refused.",
           "P14"),
        _m("rel_evidence_source",
           "Agreement quorum, build 2 — an edge reached the "
           "confidence floor carrying no `evidence_source` stamp, so core "
           "cannot say which of the artifact's per-source floors the edge's "
           "producer was meant to be judged by. It is judged by the STRICTEST "
           "cell the predicate declares, and this event names the producer "
           "(source / formation) so the missing stamp is fixed at the binder "
           "rather than inherited. Fires only on an unstamped producer: every "
           "binder core ships stamps one, so on a clean run this mechanism is "
           "silent — which is why it is a REFUSAL and not a routine no_op.",
           "P14"),
        _m("rel_confidence_floor",
           "D4 — `relationships.<p>.confidence_floor`, adjudicated at "
           "admission. There was no relationship-level floor anywhere in the "
           "bundle: the per-TYPE `confidence_floor` judges whether a candidate "
           "IS that type and says nothing about whether an EDGE holds, so an "
           "edge between two confidently-typed candidates cleared every floor "
           "in the artifact while nothing asked whether the relationship was "
           "likely. Measured on AMZN discovery_deep: `amazoncom inc "
           "--offers--> notes` and `--> codm`, source `type_signature`, "
           "confidence 0.5, admitted, from sentences with no offers cue in "
           "them. `refused` carries the CARRIED value beside the declared "
           "floor; the `no_op` reports a floor that refused nothing, because "
           "'never consulted' and 'let everything through' are different runs. "
           "Core holds no number: a predicate declaring no floor is judged by "
           "none."),
        _m("rel_typing_vote",
           "Rule R1 — for one name and one type, all "
           "relationship typing evidence (the `role` vote and the `seat_prior`, from any hit of any relationship) is "
           "ONE vote, the strongest after its weight, decided at observation (`algebra.observation."
           "one_relationship_vote`). `applied` / `weaker_vote_not_counted` names the counted marker and the ones not "
           "counted (both stay on the array and in the export). `no_candidate_on_independent_evidence`: a hit's "
           "seat found no candidate on independent evidence (R2), so that seat cast no vote. "
           "`voted_candidate_not_seated`: a candidate the hit voted on was not the one the bind seated (R5)."),
        _m("collapse_order",
           "ONE collapse. `discover_relationship_candidates` reads the relationship anchors "
           "before `observe_type` and, around each, births the missing candidates onto the wire and casts the "
           "relationship's votes (seat_prior and role as ordinary weighted families, D1/D2; the list's "
           "expected-type vote); its `applied` / `no_op` summary counts them. The trigger rule and the fan-out "
           "binder only SEAT on the final types: the first time a run asks one of them for a birth or a vote it "
           "used to make, a `no_op` names what moved (`what`, `moved_to`). `re_observe` left the flows: a flow "
           "still declaring it runs a ledgered no-op."),
        _m("anchor_producer",
           "\"All discovery of "
           "candidates happen prior to quantum collapse\" — an `anchors` entry declaring "
           "`birth: true` is a PRODUCER: every occurrence of its token proposes the capitalised run beside it (the "
           "side its `position` names, at most `birth_max_tokens` tokens), run and token as the "
           "span (the run alone for a `role: delimiter` + `surface: strip` mark). Discovery flows: in "
           "`detect_entities`, before the mention clusters resolve; fan-out flows: in `evidence_anchors`, placed by "
           "position on the candidates on the wire. Overlap decides: `joined_detector_mention` (one `anchor` vote, "
           "the entry's type, raw 1.0, weighted by `evidence_weights.<T>.anchor`, on the mention it overlaps) or "
           "`stood_alone` (a candidate of its own, `born_by: anchor_birth`). One vote per entry per name: "
           "`duplicate_vote_dropped` when the same entry also matches inside the name's own surface. The summary "
           "event (`anchor_producer`) counts what proposed nothing and why (guard, no run)."),
        _m("capitalization",
           "The capitalisation vote: a model-proposed candidate written "
           "capitalised MID-SENTENCE (never a sentence's or a line's first word, never a Title-Case line) gets one "
           "`capitalization` marker toward each type the model proposed, weighted by "
           "`evidence_weights.<T>.capitalization`. A type declaring no such cell gets no vote, so the bootstrap "
           "changes nothing. `applied` counts the votes cast; `no_op` says none were."),
        _m("label_vote",
           "Dropped-label vote, per pair: a declared `ner` model's label mapped "
           "to `drop`, on the SAME span as a candidate's recorded mention (exact, or the same name-core span under "
           "the declared decorations), casts one `model_label_drop` marker against each pool type T whose row "
           "`evidence_weights.<T>.model_label_drop.<LABEL>` is above 0 (the strongest row among the labels seen; one "
           "vote per type). Cast at the collapse (`observe_type`), after every seat decision (idempotent). "
           "`applied` counts the votes cast and lists them; `no_op` says none were. No event at all when no row is "
           "declared."),
        _m("rel_evidence_collapse",
           "Schema 6.3.35 — a predicate declaring `evidence_weights` and "
           "`confidence_floor: {mass}` is judged on the SUMMED mass of every producer that formed the edge "
           "(anchor, bind, cue_claim, embedded_master, model_proposal; each its weight x its strongest "
           "confidence), summed in that fixed order and admitted at or above the one floor (no epsilon). "
           "`applied` / `refused` per edge carry every contributor; the admitted edge carries the record "
           "(`producers`, `evidence_collapse`) for tuning. An anchor-type producer with no declared "
           "strength counts 1.0. Absent: the per-source floors judge, unchanged."),
        _m("shadow_governance",
           "Record only: a contrast marker (`precision.licensing_cue.inversion_cues`) governs the constituent it "
           "introduces, read from the sentence's parse. Each item is one formation a contrast reaches: `mixed` (it "
           "reads something inside the constituent and something outside it, so it would be refused) or `inside` "
           "(wholly inside, so it would be kept). Decides nothing."),
        _m("shadow_contrast_kill",
           "Record only: a contrast whose constituent holds the relationship's own trigger word and names nobody "
           "contradicts the word. The items are those words and the edges the negation gate would then refuse. "
           "Decides nothing."),
        _m("shadow_worth",
           "Record only: each edge's formations at their own worth (their confidence less a failed licence, a failed "
           "clause licence, a declared contradictor and the sentences their parts lie apart, never below 0), the "
           "floor each would meet, and whether the edge would be admitted, beside what the headline's judgment says "
           "today. Decides nothing."),
        _m("shadow_independence",
           "Record only: whether each endpoint of an edge settles in its seat's types without the votes "
           "relationships and lists cast. Decides nothing."),
        _m("provenance_invariant",
           "D7 — WHAT THE ENGINE EMITS MUST BE IN THE DOCUMENT IT READ, "
           "enforced at emission because nine sites write an `evidence` string "
           "and a check at each is a check the tenth producer escapes. Three "
           "reason codes. `not_in_text_of_record`: an evidence string or a "
           "surface that does not occur in the ingested text — for example, where "
           "edges quoted \"<officer> holds a position at Company.\", a "
           "sentence THIS ENGINE wrote into the text so a signature-block "
           "executive could be seated. The synthesis stays; the edge now "
           "carries the RECORD LINES the clause was derived from. "
           "`member_spans_a_delimiter`: a BORN run crossing a declared list "
           "delimiter (two product names fused into one) — scoped to born "
           "runs, because a detector-born \"X and Y\" is a model's "
           "reading of the document and not the engine's guess about where a "
           "name ends. `registrant_on_both_endpoints`: an edge from a "
           "thing to itself, which the seat's own identity test cannot catch "
           "because the two mentions are distinct candidates when the seat "
           "compares and only resolution — later — makes them one. It REFUSES "
           "and never repairs: a repaired string is a claim about what the "
           "engine meant, and the point is that the engine does not get to "
           "say.\n\n"
           "It DECLARES `requires_pack_block: list_delimiters` (AMENDMENT-2 §3, "
           "en-linguistic 6.3.0). The word half of "
           "the enumeration boundary — \"and\", \"or\" — is language "
           "vocabulary and core must hold none; the punctuation half is "
           "orthography and lives at the run producer. Until the block is "
           "inlined the word half reports a `no_op` naming it, which is the "
           "posture every other pack reader takes and the opposite of a "
           "silent version.",
           requires_pack_block="list_delimiters"),
        _m("evidence_offsets",
           "WHERE IN THE INPUT EACH EMITTED QUOTE SITS. "
           "One event per run at `admit`, after the provenance gate. Each "
           "admitted edge whose `evidence` can be placed carries "
           "`evidence_offsets = {char_start, char_end[, surface_start, "
           "surface_end]}`: offsets in the run's INPUT text (the text whose "
           "sha256 is `doc_digest`), never the layout text the engine spliced "
           "synthetic clauses into. The engine's own record places a quote "
           "first (the layout sentence it was cut from, or a synthetic "
           "clause's source block); a quote the record does not name (an "
           "agentic model's quotation) is searched for whitespace-tolerantly "
           "and placed only when it occurs once. `mapped` / `unmapped` / "
           "`multiple` are counted here; an unplaced quote carries NO offsets "
           "(absent, never 0), so a consumer cannot mistake it for the start "
           "of the document."),
        _m("edge_admission",
           "THE ADMITTING EVENT OF EVERY ADMITTED EDGE. "
           "One `applied` event per admitted relationship at `admit` (after the "
           "provenance gate and the input offsets), naming the edge (subject, "
           "predicate, object), its producing step (`formation_step`) and "
           "`chain_reads`: the bundle field paths every event naming the edge "
           "cited (contract 1.3 `bundle_key` + 1.4 `reads`). Its content identity "
           "(`event_id`: a digest of step, mechanism, outcome and inputs, "
           "recomputable from the ledger line) is the edge's "
           "`rule_provenance` anchor, so a store holding only the edge answers "
           "\"which edges depend on field X\". One `summary` event per run counts "
           "the edges stamped, the entities anchored on their own "
           "`graduation_gate` event and the spans placed (source, "
           "subject, object, cue — input offsets, absent never 0). Source-link "
           "decisions: each "
           "anchored edge and entity also carries `decision`, a kgspin-interface "
           "`LinkDecision` whose `ledger_event_id` is this event_id, and "
           "`decision_payload`, its sidecar; the summary event counts "
           "`decision_fields_present` per field (edges / entities), "
           "`unmapped_score_path_count` and `unmappable_occurrence_count` with "
           "`unmappable_occurrence_reasons`."),
        _m("endpoint_provenance",
           "EVERY EXPORTED ENDPOINT HAS A POSITION OR A DECLARED "
           "BASIS. One `summary` event per run at `admit`, after "
           "`edge_admission`. Each admitted edge carries `endpoint_provenance` "
           "= {format, subject, object}: per seat a `basis` (the enum in "
           "`execution/_endpoint_provenance.py`), an `origin` (engine | "
           "export_recorded), a `span` in INPUT offsets or None, and the blocks "
           "that explain it (`resolving_token` for a declared self-reference, "
           "`declaration` for a document-level registrant seat, `completion`, "
           "`validation`, `master_data`, `candidates`). Additive: it reads what "
           "admit decided and changes no span, seat, type or score. The event "
           "counts `by_basis` / `by_origin`, the `residual` endpoints and the "
           "span-correctness `invariant_failure_count` (expected 0). It "
           "DECLARES `requires_pack_block: brand_symbols` (the written-form "
           "fold treats the pack's brand symbols as optional).",
           requires_pack_block="brand_symbols"),
        _m("evidence_policy",
           "WHAT ADMIT DOES WITH A FLAGGED EDGE WHOSE QUOTE IS NOT IN THE "
           "TEXT. One event per edge that carries an evidence verdict and "
           "fails the not-in-text evidence check at `admit`. `inputs.policy` is "
           "the caller's `evidence_policy` service (`keep` default: outcome "
           "applied, the edge passes flagged by its verdict; `drop`: outcome "
           "refused, the not-in-text refusal follows), `policy_source` "
           "caller | default, with the verdict's `evidence_status` and "
           "`evidence_reason`. Edges with no verdict (every deterministic "
           "producer) never reach it."),
        _m("evidence_validated",
           "THE AGENTIC EDGE'S ASSERTED EVIDENCE, CHECKED "
           "AGAINST THE TEXT. One event per relation `enforce_schema` keeps. "
           "The model's quote and/or positions are located in the window of "
           "the prepared text it was shown (NFC + whitespace-collapsed, "
           "case-preserved; the quote by plain substring search, each endpoint "
           "surface and cue as a whole word, a stemmed cue at its left word "
           "edge only) and both endpoint surfaces must occur in the "
           "located sentence. `evidence_status` verified | unverified with "
           "`reason_code` (located, quote_not_found, surface_missing, "
           "position_out_of_bounds, no_evidence_returned, ambiguous, "
           "digest_mismatch), the spans and `doc_text_digest`; the "
           "predicate's bundle cue list under `inputs.reads`. An unverified "
           "edge is KEPT and carries the verdict under "
           "`metadata.evidence_validation`. Verified means containment, not "
           "truth."),
        _m("evidence_validation_summary",
           "Every kept agentic edge counted by status and "
           "reason, once per run, the unverified count beside the verified "
           "one; the sizes of the abbreviation sets the sentence split used."),
        _m("family_normalization",
           "D6 — THE RAW SCORE A SCORELESS FAMILY DOES NOT HAVE. spaCy "
           "publishes no per-entity confidence, so every one of its markers "
           "lands at the same constant (`score_source: \"absent - spaCy "
           "exposes none (FLAG-1)\"`, raw 1.0), and a constant outvotes a "
           "scored family BY CONSTRUCTION: measured, the surface \"Notes\" "
           "carried nine spaCy votes at a calibrated 0.7 against GLiNER's "
           "0.46-0.59. The pack's `detector_families.<family>.normalization` "
           "is substituted as the raw score for any family named there, and "
           "the per-type evidence weight still scales it — the pack says what "
           "a scoreless observation is worth as an observation, the domain "
           "says how much that type cares. Emitted ONCE PER FAMILY PER "
           "DOCUMENT: the substitution is one fact about the run, and putting "
           "it beside each of nine hundred markers would bury it in the "
           "population it governed. The `no_op` reports an absent block, "
           "because 'the pack declares none' and 'the pack declares one and it "
           "changed nothing' are different runs. An entry naming a SCORED "
           "family is refused at load — substituting a constant for a real "
           "confidence is the same defect pointed the other way."),
        _m("evidence_weight_applied",
           "B1 — AN "
           "EVIDENCE-WEIGHT CELL BECAME MASS. `Calibrator.calibrate` multiplies "
           "`evidence_weights.<T>.<family>.value` into every marker's calibrated "
           "mass and keeps no ledger, so the leaves the surface declares TUNABLE "
           "were consumed on every run and named on none, and a read-site check "
           "could prove entry only by inference from `quorum_gate`. Emitted by "
           "the observation step ONCE PER (TYPE, FAMILY) PER DOCUMENT, carrying "
           "the instantiated `bundle_key` and the value and lineage used. A "
           "declared cell no marker reached emits nothing — declared and "
           "consumed are different facts."),
        _m("type_signature",
           "Offers mode T2, design §3.2 — the ENT-FIRST "
           "family. The entities are typed first (definitively where a mark "
           "settled them) and the relationship is TRIANGULATED from "
           "the pair of types that co-occur in a sentence. OPT-IN per "
           "predicate (`formation.type_signature`), because 'whichever "
           "predicate admits the pair' is a hidden global dependency — a later "
           "predicate declaring the same pair would silently change this one — "
           "and an artifact where two flagged predicates admit one pair is "
           "REFUSED at load (`ambiguous_type_signature`) rather than guessed "
           "at. Cues ADD weight and never gate: on this path the relationship "
           "anchor is 'less impactful'. `refused` names "
           "the two ways it declines: the artifact declares no "
           "`evidence_weights.<T>.type_signature` (core holds no number of its "
           "own), and a candidate co-occurring with a subject whose type NO "
           "flagged predicate admits — which is the geography case, closed by "
           "the type rule rather than by a gazetteer. AMENDMENT-3 added a "
           "third: `object_not_proper_noun_shaped`, a common noun a detector "
           "settled as an offering with no capitalised run and no ALL-CAPS "
           "token behind it. The type was this path's ONLY guard until then, "
           "and the dev bed showed the cost — on one filing the single edge "
           "the family formed was exactly that."),
        _m("self_reference_match",
           "HOW a candidate surface met a "
           "declared `protagonist.self_reference` token. The token is a HEAD "
           "NOUN ANCHOR matched at a word boundary; the residue outside it must "
           "be entirely `function_words` plus a possessive clitic. `applied` "
           "with `anchor_qualified` names the DECLARED TOKEN, the SURFACE and "
           "the RESIDUE; `refused` with `residue_not_function_word` names the "
           "residue that carried reference of its own, which is what keeps "
           "`use: resolve` from relabelling another company as the filer. A "
           "run-level `no_op` REPORTS residue words the artifact's block omits "
           "— core adds none of them; a determiner a filing uses and an "
           "artifact lacks is a finding for whoever owns the pack.\n\n"
           "AMENDMENT-2 moved the residue class from "
           "`function_words` to the pack's `definite_determiners` — the WHOLE "
           "class, because a subset is a judgement about which determiners are "
           "self-referential enough and that judgement has no home in an "
           "engine — and SPLIT the refusal: `indefinite` when the FIRST "
           "non-admitted residue token is a declared indefinite determiner "
           "(a generic reference to SOME company), `content_word` otherwise (a "
           "DIFFERENT company named outright). One reason code could serve "
           "neither reader.\n\n"
           "A HOTFIX made the residue class a LADDER "
           "of three rungs, each of them a class the ARTIFACT declared: "
           "`definite_determiners`; else the pre-AMENDMENT-2 `function_words`, "
           "reported once per run with `residue_class_fallback`; else nothing "
           "at all — the anchor must be the whole surface — reported once per "
           "run with `determiner_block_absent`. Reading \"absent block\" as "
           "\"no residue\" was measured wrong: every artifact on a pre-6.2.0 "
           "pack still inlines `function_words`, so `the Company` stopped "
           "resolving to the registrant on all of them and was born as an "
           "entity of its own with junk edges hanging off it. Rungs 2 and 3 "
           "both keep `residue_not_function_word` on their refusals, because "
           "neither carries the vocabulary to make the new distinction with."),
        _m("name_token_gate",
           "The delta's 2(c)/2(d) classes — a candidate SURFACE "
           "judged against what the artifact declares about OTHER surfaces. "
           "`refused` with reason_code `no_name_token`: the surface's head is "
           "a token some type declares `position: adjacent`, so the surface "
           "names the OFFICE and not its holder (`chief accounting officer`, "
           "`board of directors`). `refused` with reason_code "
           "`adornment_only`: every content token is declared `surface: strip`, "
           "so the surface is a name's decoration with the name gone (`Inc.`, "
           "`LLC`). Both are READS of the artifact's own declarations — core "
           "contributes the head-position shape and not one word — and an "
           "artifact declaring neither entry kind never reaches either arm. "
           "The PERSON-SEAT SCREEN is its admission arm: "
           "`refused` with reason_code `not_a_person_shape` when an edge's "
           "endpoint in a person-family seat (a type the pack's honorifics "
           "assert, and its `children_by_parent` family) has no written form "
           "shaped like a person's name — an initialism, a lower-case common "
           "noun, a determiner-led phrase, or declared role/stoplist vocabulary "
           "(`CRO`, `employees`). `no_op` when no seat is a person seat."),
        _m("type_negation",
           "`ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.negation` (use: negate), "
           "as the schema declares it: a cue BOUND to the anchor match it modifies, "
           "emitting negation of the marker that anchor emitted. `applied` "
           "(reason_code `anchor_marker_negated`): a declared cue stands within the "
           "entry's `window` tokens on its `position` side of EVERY located "
           "occurrence of one of the type's anchor matches (in the surface or "
           "adjacent to it), in the sentence, span-disjoint — and that anchor "
           "marker is RETRACTED (kept on the array). Evidence, not a refusal: the "
           "observation types the candidate from what remains. A cue with a "
           "predicate's declared trigger between it and the anchor (that "
           "predicate's own `negation` carrying the cue) modifies the relation "
           "instead. `no_op` once per run when no type declares a cue."),
        _m("enumeration_applied",
           "`relationships.<REL>.formation.enumeration` on the DISCOVERY "
           "trigger path (it was read only where the fan-out binder seats objects). "
           "After the seated object, the coordinated list it opens is walked by the "
           "same producer (`_object_enumeration`) over the step's own candidate "
           "index. `applied`: a further member formed its own edge (`formed: true`, "
           "own evidence span, `formation: enumeration`) or raised the support of "
           "a triple a proposal already put on the wire (`formed: false`). "
           "`refused`: a member settled outside the object seat. `no_op`: the list "
           "is present and the switch is not armed — the members NOT formed are "
           "named, so the read is on the ledger at both arms."),
        _m("cue_lever",
           "The weighted cue vector's READ on the ent-first "
           "type-signature seam, attributed. The schema's mode there is \"cues "
           "adding weight but not being required\" (`formation.type_signature`): "
           "the distinct present cues' sum is added to the type-signature weight "
           "(capped at 1.0) and the ledger names it, per formed edge — `applied`, "
           "reason_code `cue_weight_added`, bundle_key "
           "`relationships.<REL>.cues.tokens` with the weights read. "
           "`cues.threshold` is the rel-first claim boundary (the span-claim "
           "seat) and is NOT compared on this seam; before this event the weights "
           "moved the edge's confidence with no attributed read."),
        _m("sieve_exemption",
           "A candidate matched a surface the artifact DECLARED — a "
           "`protagonist.self_reference` token or a type's own anchor — and "
           "therefore skipped the generic cleaning sieves, which judge shape "
           "rather than declaration. It is still typed, still quorumed, still "
           "admitted or not, and still suppressible: the exemption is from the "
           "SHAPE rules only, on the ground that a domain that wrote a surface "
           "down has already answered the question those rules ask."),
        _m("rel_endpoint_binding",
           "A relationship endpoint bound, emitting endpoint-derived evidence.",
           "P01"),
        _m("relationship_formation",
           "An edge FORMED by a declared `relationships.<REL>.formation` "
           "sub-feature rather than by the ordinary one-seat binding "
           "(SPEC-feature-parity-v632 F7, decision C7). `enumeration` is the "
           "producing case: a coordinated object list makes one edge per "
           "constituent, each with its own evidence span. Its own mechanism "
           "name and not `rel_endpoint_binding`, because the question a reader "
           "asks of an enumerated edge -- WHICH list member, joined by WHICH "
           "separator, under WHICH declared field -- is not the question they "
           "ask of a seated one, and one name for both would make the "
           "producer's yield unmeasurable."),
        _m("anchor_participant_exclusion",
           "The anchor match was barred from being a PARTICIPANT NODE in the "
           "binding it triggered (D-6 decision A). It remains EVIDENCE for both "
           "its claims -- rel-presence and endpoint typing -- which are "
           "distinct A12 claim classes and so are not deduped against each "
           "other."),
        _m("endpoint_type_binding",
           "A seat's declared endpoint type evaluated against a candidate's "
           "verdict (D-6 decision B). Refusal is the common outcome and the "
           "point: an office title cannot sit in a COMPANY seat."),
        _m("endpoint_bound_on_mass",
           "A seat was filled on CARRIED-UNIVERSE MASS rather than a settled "
           "verdict (A10: rel binding consumes universes), paired with whether "
           "the verdict later settled to that seat type. The pairing is the "
           "tuning signal: mass that never settles is a calibration problem."),
        _m("endpoint_direction",
           "Which candidate takes which seat: structurally determined when the "
           "seat types differ, by the parse where it seats the pair, and "
           "otherwise AMBIGUOUS and recorded as such "
           "(the residual s5.1 population). TYP-4: when every type-eligible "
           "candidate stands on one side of the anchor the binder binds on "
           "reading order (reason_code direction_undetermined_one_side, "
           "determined=false, first_seat from "
           "relationships.<REL>.reading_order_first_seat) instead of refusing. "
           "The discovery trigger rule reaches the same "
           "implementation (module=trigger). A pair whose two ends are written "
           "is never turned by protagonist_role, which seats the registrant "
           "only in an empty seat (reason_code clause_subject where the pair "
           "leaves it opposite that seat). Q-M1: where the parse seats one "
           "role and no type-eligible candidate stands on the other side, the next "
           "in reading order takes the other seat (seat basis parse+reading_order, "
           "reason_code direction_undetermined_parse_one_side, determined=false) "
           "on both families. At admit a relation model's proposal that reverses "
           "the seats an anchor's declared bind gave the pair in the same "
           "sentence is refused (reason_code "
           "model_proposal_reverses_bound_anchor). The admitted edge carries the outcome in "
           "rule_provenance.direction (basis, determined, first_seat)."),
        # `excludes_tie_break` STOOD HERE and is REMOVED (decision S5). It was declared on
        # bind_relationships and
        # extract_relationships_hmodule and emitted nowhere: the tie-break it named is
        # decided and recorded at admit as `predicate_exclusion` (census #61), which now
        # carries P15. A name with no producer is a name a probe can go green against.
        _m("section_scoping",
           "Genre sections (E8, 2026-09-02): preprocess_layout stamps every "
           "sentence with the engine-recognised shape and, when exactly one "
           "genre section declares that shape, its name (the census event); "
           "scan_relationship_signals and detect_entities skip the sentences / "
           "chunks whose domain features mark them disabled. No genre = no "
           "sections = byte-identical."),
        _m("window_scoping",
           "Fan-out window scoping (re-test E1, 2026-09-02): per anchor, the "
           "sentence window the birth / model-NER / binding steps are confined "
           "to, and the summary triage_ratio = sentences model-processed over "
           "total sentences. Legacy at defaults was the anchor sentence only "
           "(window formula 50/100 => 0 neighbours); the v6.3 whole-document "
           "sweep is the absent-knob behaviour."),
        _m("nli_entailment",
           "A cross-encoder entailment check on one relationship hypothesis "
           "(the legacy nli_rescore stage, default OFF as production had it). "
           "On the H-module it VERIFIES a heavy proposal. Refused per candidate below "
           "the declared entailment floor, and refused once when the model "
           "cannot load — a missing verifier is not an absence of relations. "
           "Every event names the cross-encoder that scored (`model`, `revision`)."),
        _m("graduation_gate", "Admission's graduation rule evaluated."),
        _m("entityhood_veto",
           "An entityhood veto evaluated at admission. A veto from a TYPE's own "
           "`whole_surface` stoplist carries reason_code `stoplist_refused` and "
           "bundle_key `ontology.<S>.<T>.stoplist`."),
        _m("edge_unseated",
           "A BOUND relationship left the wire because an endpoint was not "
           "admitted. Previously the drop was a bare list "
           "comprehension and recorded nothing, so an edge could carry a "
           "`bound` attribution record, no `withdrawn`, and be absent from the "
           "output — the one shape of edge for which a card could not say what "
           "happened. The endpoint's own refusal is recorded by "
           "`graduation_gate` / `entityhood_veto`; this is the JOIN to the "
           "edges that went with it."),
        _m("predicate_exclusion",
           "A declared PAIRWISE PREDICATE EXCLUSION evaluated at admission: "
           "`relationships.<pred>.excludes` names rels that cannot BOTH hold "
           "between the same two entities, and the first-listed one wins. The "
           "v6.4 read-site triage found the field with ZERO readers while every "
           "compiled artifact since v6.3.1 declared it, so a domain could state "
           "the contradiction and the engine emitted both edges anyway. Refused "
           "per losing edge, naming the winner; the summary counts what left. "
           "An all-empty declaration is an exact identity and emits nothing. "
           "Serves P15 since `excludes_tie_break` was removed.",
           "P15"),
        _m("suppression_registration",
           "An end-of-flow (surface, type) suppression recorded."),
        _m("agentic_call",
           "One LLM call of an agentic_extract pass: "
           "which provider and model ran (declared or resolved from the "
           "environment), the prompt and response digests, tokens used, the "
           "cost class, and — when the provider fails or no key is present — "
           "the refusal with its reason. A failure never reports as success."),
        _m("vocabulary_filter",
           "The agentic vocabulary filter -- the ONLY agentic guard -- evaluated."),
        # -- hybrid agentic modes (T2, arm M3)
        _m("prose_selection",
           "A select_prose step's sentence selection: how many sentences it kept of how many, "
           "how many were seeded by a relationship signal and how many by >= min_candidate_mentions "
           "candidate mentions, the +-context, and the sha256 of the post_typing state export it read. "
           "`refused` reason_code `no_selection_source` (the run named none) or `selection_refused` "
           "(boundary, engine or layout-text guard); nothing is selected then."),
        # -- hybrid agentic modes (T3, arm M4)
        _m("agentic_correction",
           "An agentic_correct pass: the prior extract it checked (path, sha256 pinned in the "
           "<doc>.a0.sha256 sidecar before the run and recomputed after), the drops and adds it kept and "
           "each item it refused. `refused` reason_code `drop_without_reason`, `drop_unknown_edge`, "
           "`add_without_evidence` or `add_malformed` (one item, not used), or for the whole pass "
           "`no_prior_extraction`, `prior_extraction_refused`, `prior_extraction_changed`, "
           "`not_a_correct_pass`, `evidence_unlocatable`, `prompt_refused`, `no_windows`, `no_provider`."),
        # -- agentic spine: the output-schema repair
        _m("output_schema_repair",
           "The output-schema refusal / repair seam of one agentic chunk (template toggle "
           "`schema_repair`): the reply did not carry the output structure the prompt stated "
           "(violation `reply_not_a_json_object` or `reply_keys_missing`, with the missing keys), "
           "so ONE repair call was made with the template's `schema_repair` section and the "
           "structure restated. `applied` reason_code `output_schema_repaired` (the compliant "
           "repair reply is used); `refused` `output_schema_noncompliant` (still non-compliant: "
           "the reply with fewer missing keys is parsed as it came, and its yield is not a "
           "finding about the document) or `output_schema_repair_call_failed`. Codes: "
           "capabilities.vocabularies.OUTPUT_SCHEMA_REASON_CODES."),
        # -- the agentic consensus pattern
        _m("consensus_merge",
           "The deterministic merge of an agentic_consensus step's N shots: the "
           "distinct edges, their agreement histogram, how many were kept by "
           "agreement >= k and how many by the judge, and the entities kept."),
        _m("consensus_judge",
           "One disputed edge (1 <= agreement < k) graded by the shared template's "
           "grade task on its pooled evidence: the verdict, the reason, and whether "
           "the edge was kept. A failed or unparseable judge call keeps nothing."),
        # -- feature parity, --------------
        #
        # Five names, one per feature that had no mechanism to assert on. Each
        # exists because its feature's ACTS probe (AC-1) has to name the
        # mechanism it watches: a probe written against `applied`/`refused` on
        # a shared mechanism would go green the day a DIFFERENT gate in the
        # same handler fired, which is the failure family the closed roster
        # exists to prevent.
        _m("precision_lever",
           "F1. One of the five D1 precision levers evaluated on the native "
           "seams -- span completion and its malformed refusal at `admit` "
           "(entity side), the generic-endpoint, citation-shape and "
           "licensing-cue guards at `bind_relationships` (edge side). The "
           "ORDER is the mechanism (a generic-endpoint judgement made before "
           "span completion judges a fragment the completion would have "
           "repaired), so every lever reports under one name with its "
           "`reason_code`, and the sequence in the ledger IS the order. Built "
           "2026-08-08, never enabled: the levers had no reader on any flow "
           "of record until then."),
        _m("confidence_floor_gate",
           "F3. A candidate's graduation judged against a DECLARED floor, with "
           "the floor and the score both in the event (contract 1.3: "
           "thresholds are inputs, not prose). The per-type floor is the "
           "domain's (`ontology.<T>.confidence_floor`); the fan-out floor is "
           "the pipeline's (`policy.confidence_floor`) -- two different values "
           "with one home each, and the event says which it used."),
        _m("candidate_sieve",
           "F4. One cleaning sieve from `clean_candidates.policy.sieves` "
           "evaluated: the legacy SieveRegistry's surface rules, re-homed as a "
           "pipeline capability. Which sieves run is the flow's declaration; "
           "the per-type stoplist they consult stays the domain's. An empty "
           "`sieves` list is an exact identity and the step reports a no_op."),
        _m("policy_cap",
           "F8. A fan-out cap from the flow step's `policy` block BOUND -- the "
           "candidate pool, the promotion set or the type-compat ratio cut, "
           "naming the `policy_key` and the `value_used`. Absent policy = no "
           "cap = nothing emitted, which is why the summary event reports the "
           "declared block even when nothing was cut: a cap that never bound "
           "and a cap that was never set must not read the same. The values "
           "were `FanOutConfig`/`ScoringConfig` literals in the engine and are "
           "now the flow's."),
        _m("relation_kind_stamp",
           "F11. `relationships.<REL>.relation_kind` read and stamped on an "
           "emitted edge. Six predicates have declared it since v6.3.1 and "
           "NOTHING read it -- the artifact stated what kind of relation each "
           "predicate is and every edge left the engine without saying. No "
           "new field; the gap was entirely core's. Stamped by the anchor "
           "binder on its own edges and by `admit` on every other producer's "
           "edges."),
        _m("relation_direction",
           "Schema 6.3.27. `relationships.<REL>.direction` "
           "(or its one-version alias `symmetric`) read: an UNDIRECTED edge is "
           "written ONCE at `admit`, endpoints in the canonical order "
           "(identity id UTF-8 bytes, then NFC surface bytes; "
           "`kgspin_core.relation_direction.canonical_pair`), stamped "
           "`direction: undirected`; a proposal in either order maps to the same "
           "edge (records carry the proposed and the canonical order). The "
           "inverse-direction refusals (GLiREL pair, co-member collapse) do not "
           "apply to an undirected predicate: both orders are one edge. Directed "
           "predicates are untouched."),
        # `selectivity_term` STOOD HERE and is REMOVED. It was declared on no
        # capability and emitted nowhere: the term it named lived in a coalescence scorer no v6.3 flow
        # imported (since removed, docs/removed-modules.md), so an emitter there would never have run.
        # A name with no producer is a name a probe can go green against.
        _m("declared_input",
           "A step CONSUMED a declared value and names it: the flow's "
           "own `policy_key` (`chunk_text.max_chars`, "
           "`observe_type.policy.quorum_min_families`) or the artifact's "
           "`bundle_key` (`relationships.<REL>.anchors`), with the "
           "`value_used`. Contract 1.3 admits ONE key per event and several "
           "gates consume two coordinates, so the flow constant is recorded "
           "once per step per run rather than restamped onto every gate event "
           "it governed. Emitted at the point of consumption ONLY -- a sweep "
           "over the declared block would report an unread coordinate as "
           "consumed, which is the declared-and-inert state this closes. "
           "Before it, seven flow coordinates and the whole relationship "
           "anchor scan read DARK-ON-REAL-FILINGS while the engine used them "
           "on every run of every filing."),
        _m("oracle_typing",
           "ORACLE TYPING at "
           "the pre-typing boundary (flow/oracle_typing; `resume_from_state(oracle_typing=)`, "
           "step `resume_from_state`, no flow step emits it). One summary per resumed "
           "document: `applied` reason_code `oracle_applied` (oracle_sha256, "
           "oracle_document, unlisted, entities, matched_entities, born_entities, "
           "unplaced_entities, candidates_typed, candidates_born, conflicts, "
           "nested_skipped, unlisted_held_unknown) or `no_op` reason_code "
           "`document_not_in_oracle` (typing ran deterministically); per candidate a "
           "second oracle entity of another type claims, `refused` reason_code "
           "`conflicting_oracle_type` (first claim in file order wins). Oracle verdicts "
           "are locked, reason `oracle_typing`; observe_type and re_observe skip them."),
        _m("oracle_entity_unplaced",
           "An oracle entity no candidate carries and that is "
           "written nowhere un-nested in a scanned sentence: `refused` reason_code "
           "`not_found_in_text` (oracle_entity, surface, type_name). Nothing is born."),
        # -- R10 completion ---------------------------------------------------
        # The ten mechanisms the 2026-11-02 suppression census found UNREGISTERED. Each
        # writes a SUPPRESSION RECORD (``algebra.ledger.SuppressionRecord``, outcome
        # ``withheld``): the items it withheld, outside every decision's chain. None of
        # them changes what it does; the hard-coded thresholds are declared at their
        # current values, as constants on the record, not as knobs.
        _m("short_surface_drop",
           "Census #13. A detector / model-NER / slug surface shorter than two characters "
           "(and, for slugs, an all-caps run under three) is not born. Items: surface, span."),
        _m("slug_fragment_in_name",
           "Census #14. A proper-noun run lying wholly inside the declared registrant's "
           "name match is a fragment of it, not a second mention, and is not born."),
        _m("spacy_label_drop",
           "Census #42. A spaCy hit whose label the bundle maps to nothing (unmapped) or to "
           "DROP is discarded at the wrapper. Items: surface, span, label."),
        _m("gliner_label_plan",
           "Census #43. The GLiNER label plan leaves OTHER sub-types unasked; the labels "
           "never asked are configuration, recorded once per step."),
        _m("gliner_score_threshold",
           "Census #44. GLiNER's hard-coded score threshold (0.4): hits below it are "
           "withheld inside the model and never reach the engine, so the record carries "
           "the constant and no items."),
        _m("glirel_score_threshold",
           "Census #73. GLiREL's internal threshold / top_k (tools/glirel_tool.py): "
           "proposals below it are withheld inside the model; the record carries the "
           "constants and no items."),
        _m("relation_model_score_threshold",
           "The relex relation model's entity and relation thresholds (tools/relex_tool.py): spans and "
           "relations below them are withheld inside the model; the record carries the constants and no items."),
        _m("relation_model_span_dropped",
           "A candidate span offered to the relex relation model that cannot be used: it cannot be placed in the "
           "window (span_not_located), its ends are off the model's word boundaries, or the model did not detect "
           "it above its entity threshold (supplied spans are a decode-time mask). One item per span: surface, "
           "span, sentence, reason_code."),
        _m("coordinated_subject_type",
           "Census #75. In the trigger extractor, a coordinated subject member whose type "
           "is outside the predicate's subject_types is not seated."),
        _m("input_cap",
           "Census #82. `record_cap`: a hard limit cut its input. One item per "
           "cut (site, limit, observed, dropped); the trace record stays. Run-wide."),
        _m("hook_swallow",
           "Census #83. `record_swallow`: a broad except caught an error and "
           "the run carried on. One item per swallow (site, error); the trace record "
           "stays. Run-wide."),
        _m("master_edge_dedupe",
           "Census #84. `master_binding.bind_master`: an edge whose endpoints the master id "
           "map re-pointed onto an edge that already exists is collapsed into it. One "
           "item per collapsed edge (kept and dropped index, predicate, endpoints)."),
        # -- phase 2: section dispatch, the null prior ------------------------
        _m("section_dispatch",
           "D0. The genre's section classes routed at "
           "preprocess_layout: a `skip` region or sub-region is consumed like a heading line "
           "(blanked same-length, kept for sectioning) and ledgered once, `applied` "
           "reason_code `region_skipped`; a `table` region runs as prose, `no_op` "
           "`no_table_flow`; `signature` / `key_value` read as today, `no_op` "
           "`route_reads_as_default`; one summary per document. A genre declaring no "
           "section class emits nothing (byte-identical)."),
        _m("null_prior",
           "Row D (schema 6.3.33 `identity_resolution.null_prior`). At identity_snap, a "
           "master record flagged `common: true` competes with the null hypothesis "
           "(\"just the word\") by a context rule fixed in advance "
           "(d-null-prior-design.md): `applied` = the master wins and its marker carries "
           "the posterior confidence x (1 - weight); `withheld` = the null wins, no master "
           "marker; `no_op` reason_code `alias_common_unreported` / `weight_unavailable`. "
           "Per object. Absent or `arm: off` emits nothing (byte-identical)."),
        _m("genre_identity",
           "F13. WHICH genre a run used: name, `identity.version`, digest and "
           "the sections it declares. The genre already reached the engine as "
           "a raw mapping in a service slot, so two runs of one document under "
           "two genres produced indistinguishable ledgers. This is the record "
           "that makes `genre_digest` in the contract-1.3 header checkable "
           "against something."),
        _m("master_growth",
           "`master_binding.grow.decide_growth`, run by the binder program for types whose "
           "growth settings are `snap_only` or `grow`: a name the ladder left unbound is "
           "bound to a source's candidate by an equal name or a close variant (core, source "
           "or blended score; fixed margin; makers may be asked to agree), held as evidence, "
           "or admitted as a new master by the settings' document, genre and same-maker "
           "tests. One growth decision per entity decided, in a fixed order; writes are "
           "returned, never made. Off or absent settings emit nothing (byte-identical)."),
    )
}

#: Mechanisms accepted from EVERY step, because their emitter is a
#: SHARED routine any step may call, not a step: the loud-failure sink (``surface.refusal``)
#: records a cap or a swallow for whichever step cut or swallowed, and the model wrappers
#: (spaCy, GLiNER, GLiREL) record their own drops for whichever step ran the model -- GLiNER
#: runs inside seat scoping as well as in the two entity-model steps. Each is ALSO declared on
#: its primary capability in the registry; this set is what keeps a new caller from turning
#: a record into a ContractBreach (an emitted, undeclared mechanism once killed
#: fan_out_deep on 10 of 14 filings).
RUN_WIDE_MECHANISMS: Tuple[str, ...] = (
    "input_cap", "hook_swallow",
    # R1: emitted by `observe` wherever it runs (observe_type, the seat verdict)
    "rel_typing_vote",
    "spacy_label_drop", "gliner_label_plan", "gliner_score_threshold", "glirel_score_threshold",
    # the relex relation model (tools/relex_tool.py), emitted from the tool wherever the proposer runs
    "relation_model_score_threshold", "relation_model_span_dropped",
)

#: Mechanisms whose emitter is not a flow step, with the host that emits them.
#: A mechanism is REGISTERED when it is on this roster and is declared by a
#: capability, run-wide, or here.
NON_STEP_HOSTS: Mapping[str, str] = {
    "oracle_typing": "flow.oracle_typing.apply_oracle_typing (resume_from_state boundary)",
    "oracle_entity_unplaced": "flow.oracle_typing.apply_oracle_typing (resume_from_state boundary)",
    "master_edge_dedupe": "master_binding.bind.bind_master (post-extraction binder program)",
    "master_growth": "master_binding.grow.decide_growth (post-extraction binder program)",
}

#: Structured-input keys contract 1.3 adds to a mechanism event's ``inputs``.
#: Declared here, beside the roster, because they are part of the same
#: obligation: R10 says a mechanism must report that it fired, and 1.3 says it
#: must report WHICH declared input it fired on and WHAT VALUE it used.
#: :mod:`kgspin_core.provenance.ledger_contract` owns the assertion.
CONTRACT_1_3_INPUT_KEYS: Tuple[str, ...] = (
    "bundle_key", "policy_key", "value_used", "reason_code",
)

#: Contract 1.4 adds
#: ``reads``: the decision's other consulted bundle fields, each a
#: ``{bundle_key, value_used}``.
CONTRACT_1_4_INPUT_KEYS: Tuple[str, ...] = CONTRACT_1_3_INPUT_KEYS + ("reads",)


def is_mechanism(name: str) -> bool:
    return name in MECHANISMS


def assert_mechanism(name: str) -> str:
    if name not in MECHANISMS:
        raise ValueError(
            f"unknown mechanism {name!r}; the registry declares "
            f"{sorted(MECHANISMS)} (R10).  The roster is CLOSED because probes "
            f"assert on mechanism NAMES: an open roster means a rename turns a "
            f"probe green without anyone noticing."
        )
    return name


def probes_covered() -> Tuple[str, ...]:
    """Probe ids some declared mechanism serves."""
    seen: dict = {}
    for spec in MECHANISMS.values():
        for probe in spec.probes:
            seen.setdefault(probe, None)
    return tuple(sorted(seen))
