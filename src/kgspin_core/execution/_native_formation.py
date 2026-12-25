"""F7 — where relationship FORMATION reads its configuration, per predicate.

row **F7**, decision **C7**. ONE module,
for the same reason :mod:`._native_precision` is one module: the failure this
row exists to fix was a config home that answered on one path and not the other.

THE RULING, AND WHY IT IS SHAPED THIS WAY
------------------------------------------
Ruling C7 (2026-09-07): ``relationships.<REL>.formation`` is **ONE policy
block** carrying all four sub-features — ``enumeration``, ``subject_gate``,
``subject_coreference``, ``object_typing_by_role`` — and the anchor-object
roles are INPUTS to it, never four conditionally-wired switches. The single block is
what keeps the coverage question answerable: a test can only say WHICH
sub-features act if all four are declared in one place.

WHAT MOVED, AND WHY THE OLD HOME IS DELETED RATHER THAN KEPT
--------------------------------------------------------------
Three of the four already existed, as KNOBS on the
``extract_relationships_trigger`` capability (the E3b decision):

    F7 sub-feature          former flow knob
    ----------------------  ------------------------------------------
    subject_gate            subject_specificity_gate
    subject_coreference     subject_synthesis_from_self_reference
    object_typing_by_role   object_typing_by_role

Two things were wrong with that home and neither is cosmetic:

* the knobs are **flow-wide**, so no domain could arm a formation rule for ONE
  relation. "Seat the protagonist when a self-reference precedes the trigger"
  is right for ``offers`` and wrong for ``competes_with``, and a flow-wide
  switch could only ever be right for one of them;
* they sit on a **discovery-family** capability, so no fan-out flow reaches
  them at all — the shape the reachability contract exists to catch.

The flow-wide READS are therefore DELETED rather than kept as a fallback. Two
homes answering on different paths is exactly the state that made F1's five
measured levers inert for a month. The knob DECLARATIONS survive one more
release so a flow written before this change still compiles, and they ANNOUNCE
themselves as inert on every run that declares them — see ``_MIGRATED_KNOB`` in
:mod:`kgspin_core.flow.spine_bindings`.

``enumeration`` is the fourth, and it had no cover anywhere: a coordinated
object list ("we offer X, Y and Z") is a NEW producer, not a read. It lives in
:mod:`._object_enumeration` and is seated by ``bind_relationships``.

THE VOCABULARY IS CLOSED, AND IT IS NOT ``bool()``
----------------------------------------------------
``bool("disabled")`` is ``True``. A domain that wrote ``disabled`` and got the
sub-feature armed would see MORE edges and have no way to find out — which
reads as the engine working. So every value goes through a closed per-feature
vocabulary and an undeclared word is a REFUSAL at load, not a coercion. That
lesson is AC-6b's, paid for once already on the precision levers.

ABSENT ⇒ UNARMED ⇒ BYTE-IDENTICAL (AC-6 arm C). An artifact with no
``formation`` block reads every accessor as unarmed and the engine does
precisely what it did before this sprint.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Optional, Tuple

__all__ = [
    "FORMATION_DESIGN_CONSTANTS",
    "FORMATION_FEATURES",
    "FORMATION_FEATURES_BR6",
    "FORMATION_KEYS",
    "FORMATION_MAPS",
    "FORMATION_PARAMETERS",
    "FORMATION_SEATS",
    "FORMATION_WEIGHTS",
    "clause_licence_weight",
    "FORMATION_FEATURES_C7",
    "FORMATION_FEATURES_TWO_MODES",
    "FORMATION_VOCABULARY",
    "any_formation_enabled",
    "bundle_key_for_formation",
    "formation_block",
    "formation_enabled",
    "formation_parameter",
    "formation_value",
    "formation_switch",
    "possessor_seat",
    "possessor_types",
    "subject_coreference_types",
]

#: The four sub-features ``relationships.<REL>.formation`` carries, in the
#: order the spec lists them. Declared as data so the ACTS probe, the coverage
#: test and the declared-vs-wired contract can enumerate them without importing
#: a producer.
FORMATION_FEATURES_C7: tuple = (
    "enumeration",
    "subject_gate",
    "subject_coreference",
    "object_typing_by_role",
)

#: DESIGN-20260911-offers-formation-two-modes §2.2.
#: THREE MORE, in the SAME block and for
#: exactly decision C7's reason: they decide the same thing the four decide —
#: which construction forms an edge for THIS predicate — and a second home
#: would put the coverage question back out of reach.
#:
#: ``possessive_is_rel_marker`` — on a resolved self-reference, the possessive
#: marks the RELATIONSHIP, never an entity surface.
#: ``object_seat`` — WHERE the object seat looks: the pre-sprint first-typed-
#: after-the-trigger walk, or every typed offering in the claimed span.
#: ``type_signature`` — the ent-first family: the predicate forms on the TYPES
#: of the candidates that co-occur, cues adding weight rather than gating.
#: Opt-in per predicate because the alternative (whichever predicate happens to
#: admit the pair) is a hidden global dependency — a later predicate declaring
#: the same pair would silently change this one.
FORMATION_FEATURES_TWO_MODES: tuple = (
    "possessive_is_rel_marker",
    "object_seat",
    "type_signature",
)

#: BR-6 (formation landing,
#: schema v6.3.21). Three STRUCTURAL switches, in the same block for decision C7's
#: reason — each decides whether a construction forms (or is refused as) an edge
#: for THIS predicate:
#:
#: ``acquirer_clause_licence`` — K: the agent seat is licensed by the clause
#: (K2 the reading-order subject stands in its clause; K1 a model proposal
#: agrees with its sentence's reading; a nominal with no written agent leaves
#: the seat empty).
#: ``possessor_parent`` — O: the clause's possessor ``<X>’s … <anchor>`` takes
#: the parent seat.
#: ``structural_token_endpoint`` — S: an edge whose endpoint surface has a
#: structural-token shape is refused at admission.
FORMATION_FEATURES_BR6: tuple = (
    "acquirer_clause_licence",
    "possessor_parent",
    "structural_token_endpoint",
)

#: ``subject_typing_by_role`` mirrors ``object_typing_by_role`` on the
#: SUBJECT seat: with no typed subject before a fired trigger, an unsettled
#: candidate carrying the seat's type takes the seat on the seat prior. Armed
#: ONLY when the artifact declares it; absent = the arm does not run (no hidden
#: default). A schema candidate.
FORMATION_FEATURES_FIXWIN_B: tuple = (
    "subject_typing_by_role",
)

#: The CLOSED set, which is what the load-time check reads. It GROWS by design
#: hop and never by accident: an unrecognised sub-feature is a refusal at load.
FORMATION_FEATURES: tuple = (FORMATION_FEATURES_C7 + FORMATION_FEATURES_TWO_MODES
                             + FORMATION_FEATURES_BR6 + FORMATION_FEATURES_FIXWIN_B)

#: BR-6's two TUNABLE integers, keyed to the lowest legal value. NO DEFAULT is
#: declared (the hierarchy rule): an artifact that leaves one unset gets the
#: element's DESIGN CONSTANT (:data:`FORMATION_DESIGN_CONSTANTS`), and the
#: ledger says so (``value_source``). They are parameters, not switches, so they
#: are not in :data:`FORMATION_FEATURES` and arm nothing on their own.
FORMATION_PARAMETERS: Mapping[str, int] = {
    "subject_clause_gap_tokens": 0,
    "structural_token_min_lower_occurrences": 1,
}

#: Weights, each a number of 0 or more: what a failed check of this block takes off a reading's worth at admission. Not
#: declared: the reading is taken to 0.
FORMATION_WEIGHTS: tuple = ("clause_licence_weight",)

#: The value the R&D branch measured for each parameter (design rev 1 §4, §5).
FORMATION_DESIGN_CONSTANTS: Mapping[str, int] = {
    "subject_clause_gap_tokens": 4,
    "structural_token_min_lower_occurrences": 3,
}

#: DESIGN-20261006 §6 (supersedes RR-4's
#: ``co_member_invariant``): MAPS, keyed by entity type, each value in a closed
#: vocabulary. Not a switch and not an integer: ``co_member_pairs`` is read by the
#: collapse (``execution/_co_member``), never by :func:`formation_enabled`, so it
#: arms nothing on its own and an absent map is today's behaviour (``refuse``).
FORMATION_MAPS: Mapping[str, tuple] = {
    "co_member_pairs": ("cross", "refuse"),
}

#: SEATS, each a closed set of seat names. Not a switch: ``possessor_seat`` names the seat the possessor takes in a
#: possessive ("X's Y" / "X Y"), beside the marker it completes; it arms nothing on its own, and declaring it does
#: not arm the weighted seat choice (that stays the ``seat_choice`` block's). An armed
#: ``possessive_is_rel_marker`` without it is refused at load; absent otherwise = the possessive says nothing.
FORMATION_SEATS: Mapping[str, tuple] = {
    "possessor_seat": ("subject", "object"),
}

#: Every key the block may carry.
FORMATION_KEYS: tuple = (FORMATION_FEATURES + tuple(FORMATION_PARAMETERS) + tuple(FORMATION_MAPS)
                         + tuple(FORMATION_SEATS) + FORMATION_WEIGHTS)

VALUE_SOURCE_DECLARED = "declared"
VALUE_SOURCE_STRUCTURAL_FALLBACK = "structural_fallback"
VALUE_SOURCE_DESIGN_CONSTANT = "design_constant"

#: The CLOSED vocabulary each sub-feature accepts, and which words ARM it.
#: ``subject_coreference`` is the one that is not a plain switch: it names WHO
#: the coreferent subject is, and ``protagonist`` (the registrant) is the only
#: referent the v6.3 spine can resolve without a coreference model on the wire.
#:
#: The three added by the two-modes hop are declared as BOOLEANS in the schema
#: (blueprint T1.3), and ``true``/``false`` are therefore their closed words —
#: ``formation_value`` lower-cases whatever the artifact wrote, so a YAML
#: ``true`` and a JSON ``true`` arrive here spelled the same. ``object_seat``
#: is the one that is not a switch: it NAMES the seat, and the pre-sprint rule
#: (``first_typed_after_trigger``) is a legal word that arms nothing, so an
#: artifact can state that it means the old behaviour rather than say nothing
#: and be guessed at.
#:
#: AMENDMENT 1: ``subject_coreference`` takes the two
#: WORDS below or a LIST OF DOMAIN TYPES. The earlier word ``any_company`` is
#: retired — it put a domain word into a generic engine vocabulary — and the
#: list replaces it. Blueprint compiles ``<type or [types]>`` to the list and
#: expands a parent name to its children, so core never sees a parent and
#: never compares a single type name: the question is set membership, over ONE
#: OR MORE types, and a singleton list is the same rule with one member (a
#: parent is a set by logical necessity, so "one type" is not a case).
#:
#: A list is a SUPERSET of ``protagonist`` — the registrant's self-reference
#: still resolves and still takes the subject seat — and, with
#: ``possessive_is_rel_marker`` also true, it arms the THIRD-PARTY possessive /
#: attributive fixed point for a possessor typeable in THAT SET. The list is not
#: in this table because it is not a word: ``RelationshipView.formation``
#: judges it at load against the artifact's declared types.
FORMATION_VOCABULARY: Mapping[str, Mapping[str, bool]] = {
    "enumeration": {"enabled": True, "disabled": False},
    "subject_gate": {"enabled": True, "disabled": False},
    "subject_coreference": {"protagonist": True, "disabled": False},
    "object_typing_by_role": {"enabled": True, "disabled": False},
    "subject_typing_by_role": {"enabled": True, "disabled": False},
    "possessive_is_rel_marker": {"true": True, "false": False},
    "object_seat": {"typed_offerings_in_span": True,
                    "first_typed_after_trigger": False},
    "type_signature": {"true": True, "false": False},
    "acquirer_clause_licence": {"true": True, "false": False},
    "possessor_parent": {"true": True, "false": False},
    "structural_token_endpoint": {"true": True, "false": False},
}


def bundle_key_for_formation(predicate: Optional[str], feature: str) -> str:
    """The contract-1.3 ``bundle_key`` for a formation event."""
    return (f"relationships.{predicate}.formation.{feature}" if predicate
            else "relationships")


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def formation_block(bundle: Any, predicate: Optional[str]) -> Mapping[str, Any]:
    """``relationships.<REL>.formation`` for one predicate, or ``{}``.

    ``{}`` is what an unarmed predicate reads, and it is what a caller with no
    predicate in hand must get: formation is an EDGE decision and an edge
    always has a predicate. An artifact with no ``formation`` block anywhere, a
    predicate with none, and a predicate that declares every sub-feature
    ``disabled`` all converge on the same unarmed answer without any of them
    needing a special case.
    """
    if not predicate:
        return {}
    # A DIRECT read, and an absent accessor RAISES
    # (tests/architecture/test_no_defaulted_bundle_reads_20260908). A
    # `NativeBundle` always has it — it may answer `{}` — so an AttributeError
    # here means the caller handed this seam something that is not a compiled
    # v6.3 artifact, and stopping is the cutover's stated posture: a fallback
    # nobody chose is how a starved branch reads as merely switched off.
    #
    # A later change made that reachable from `discovery_l_module`, which
    # has no caller in `src/`. If a consumer repo turns out to drive that seam
    # with its own bundle shape, the fix is a declared read helper
    # (`BUNDLE_READ_HELPERS`), never a default here.
    rel = bundle.relationships.get(predicate)
    return _mapping(rel.formation if rel is not None else None)


def _declared(bundle: Any, predicate: Optional[str], feature: str) -> Any:
    """The raw declaration: the bare enum, or the block spelling's ``enabled``."""
    raw = formation_block(bundle, predicate).get(feature)
    if isinstance(raw, Mapping):
        raw = raw.get("enabled")
    return raw


def formation_value(bundle: Any, predicate: Optional[str], feature: str) -> Any:
    """The DECLARED word for one sub-feature, or ``None`` when it is absent.

    The word rather than the boolean, because the ledger's ``value_used`` must
    carry what the domain actually wrote: ``protagonist`` and ``enabled`` are
    different claims and a ledger that recorded ``True`` for both would lose
    the distinction the vocabulary exists to draw. ``None`` is "the domain said
    nothing", which is not the same as ``disabled`` and is not recorded as it.

    A ``subject_coreference`` TYPE LIST (amendment 1) comes back as the
    list, as written: type names are case-significant, and lower-casing them
    would record a value the artifact never declared.
    """
    raw = _declared(bundle, predicate, feature)
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return [str(t).strip() for t in raw]
    return str(raw).strip().lower()


def subject_coreference_types(bundle: Any, predicate: Optional[str]) -> frozenset:
    """The domain types a coreferent subject may be typed in.

    EMPTY for ``protagonist``, ``disabled`` and an absent declaration: those
    name no third-party referent at all. Otherwise the compiled list as a set —
    one or more members, never a special case for one — and the possessor
    question every consumer asks is "typeable in THIS set".
    """
    raw = _declared(bundle, predicate, "subject_coreference")
    if not isinstance(raw, (list, tuple)):
        return frozenset()
    return frozenset(str(t).strip() for t in raw if str(t).strip())


def possessor_types(bundle: Any, predicate: Optional[str], seat: str, subject_types: Iterable[str],
                    object_types: Iterable[str]) -> Tuple[frozenset, bool]:
    """WHO MAY BE THE POSSESSOR of ``predicate``'s possessive fixed point: ``(types, self_reference_only)``, for the
    seat the possessor takes (``formation.possessor_seat``, ``subject`` or ``object``). The one rule, computed here
    and read by the load check, discovery, the left look and the admission gate:

    * a declared ``formation.subject_coreference`` TYPE LIST limits the possessor to those types (the list must be a
      subset of the types of the seat the possessor takes; load and compile refuse any other list);
    * no list, possessor on the SUBJECT seat: the subject seat's types;
    * no list, possessor on the OBJECT seat: the object seat's types, the resolved self-reference only (a third-party
      name never takes the object seat on its possessive alone).

    An EMPTY set means no type may possess; an armed marker with one is refused at load."""
    seat_types = frozenset(str(t) for t in (subject_types if seat == "subject" else object_types))
    declared = subject_coreference_types(bundle, predicate)
    if declared:
        return declared & seat_types, False
    return seat_types, seat == "object"


def possessor_seat(bundle: Any, predicate: Optional[str]) -> Optional[str]:
    """``formation.possessor_seat`` as declared for ``predicate`` (``subject`` or ``object``), else None. A value
    outside the set reads None here; it is refused at load, where the message can name it."""
    raw = formation_block(bundle, predicate).get("possessor_seat")
    return raw if isinstance(raw, str) and raw in FORMATION_SEATS["possessor_seat"] else None


def clause_licence_weight(bundle: Any, predicate: Optional[str]) -> Optional[float]:
    """``formation.clause_licence_weight`` as declared for ``predicate``, or None."""
    raw = formation_block(bundle, predicate).get("clause_licence_weight")
    return None if raw is None else float(raw)


def formation_enabled(bundle: Any, predicate: Optional[str],
                      feature: str) -> bool:
    """Is this sub-feature ARMED for this predicate?

    An undeclared word reads UNARMED here rather than raising: the refusal
    belongs at LOAD, where ``RelationshipView.formation`` sees the
    artifact whole and can name it in the message, and raising a second time
    per edge would turn one malformed field into a per-document crash.
    """
    value = formation_value(bundle, predicate, feature)
    if value is None:
        return False
    if isinstance(value, list):
        # Only `subject_coreference` takes a list, and a list ARMS it — it is a
        # superset of `protagonist`. Any other feature holding one was refused
        # at load; reading it unarmed here is the per-edge half of that rule.
        return (feature == "subject_coreference"
                and bool(subject_coreference_types(bundle, predicate)))
    return bool(FORMATION_VOCABULARY.get(feature, {}).get(value, False))


def any_formation_enabled(bundle: Any, predicate: Optional[str]) -> bool:
    """Fast path: does this predicate arm ANY formation sub-feature?

    One attribute read and four ``.get``s on an artifact that declares no
    ``formation`` block, which is what keeps "the block exists" from costing
    anything on a run that does not use it.
    """
    return any(formation_enabled(bundle, predicate, f) for f in FORMATION_FEATURES)


def artifact_declares(bundle: Any, feature: str) -> bool:
    """Does ANY predicate of this artifact declare ``feature`` (true or false)?

    BR-6's transitional rule reads this: an artifact compiled before the schema
    carried the key (v6.3.20 and earlier) declares it nowhere, and core then arms
    the element by the design's structural rule (the rule the R&D branch
    measured). The moment one predicate declares it, the artifact speaks for
    every predicate — absent is UNARMED — and the fallback is gone for it."""
    for predicate in bundle.relationships:
        if feature in formation_block(bundle, predicate):
            return True
    return False


def formation_switch(bundle: Any, predicate: Optional[str], feature: str,
                     structural_rule: Callable[[], bool]) -> Tuple[bool, str]:
    """(armed, value_source) for one BR-6 switch on one predicate.

    ``declared`` when the artifact declares the switch anywhere (then only this
    predicate's own declaration counts); otherwise ``structural_fallback``,
    answered by ``structural_rule`` — the design's arming, read from the
    predicate's existing seat declarations, never from a predicate name."""
    if artifact_declares(bundle, feature):
        return formation_enabled(bundle, predicate, feature), VALUE_SOURCE_DECLARED
    return bool(structural_rule()), VALUE_SOURCE_STRUCTURAL_FALLBACK


def formation_parameter(bundle: Any, predicate: Optional[str], key: str) -> Tuple[int, str]:
    """(value, value_source) for one BR-6 TUNABLE on one predicate: the declared
    integer, or the design constant when the artifact leaves it unset."""
    raw = formation_block(bundle, predicate).get(key)
    if raw is None or isinstance(raw, bool):
        return int(FORMATION_DESIGN_CONSTANTS[key]), VALUE_SOURCE_DESIGN_CONSTANT
    return int(raw), VALUE_SOURCE_DECLARED
