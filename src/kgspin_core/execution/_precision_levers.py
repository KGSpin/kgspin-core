"""The shared lever-ordering seam for the relationship precision levers.

Core has TWO relationship-emission seams — the fingerprint path
(``kg_orchestrator._extract_relationships``) and the keyword-rule path
(``RelationshipRule._emit_pair``) — and the D1 diagnosis' levers must behave
identically at both. (The fingerprint path was later DELETED on measurement;
its successor as the non-keyword emission
seam is the v6.3 spine, whose producers converge on
``flow/spine_bindings.admit``. The sentence above is kept as written because it
is the reason this module exists, and the rule it states did not change with the
seam.) ``_symmetric_self_loop`` learned this the hard way and
wrote it down: *"ONE shared test both emission seams call, so they cannot
drift."* Same discipline here. The four mechanism modules stay pure and
independently testable; this module owns only the ORDER and the gating, and
both seams call :func:`apply_levers`.

CONFIG HOME
-----------
All four blocks live under ``entity_constraints.precision_pass``, the shape
adopted from a consumer's schema proposal, which established by probing
the real compile path that this is
the only home that both compiles and reaches ``bundle.json``: a new top-level
key hard-fails ``assert_known_top_level_keys`` (correct — not to be relaxed),
``sieve_registry`` is a closed vocabulary, and a key nested inside a
``relationship_patterns`` entry is SILENTLY DROPPED. ``precision_pass`` is
already registered in ``compile/_known_keys.CONSUMED_KEYS`` and its compile
propagator (``post_process`` Row #26) is a deliberate pass-through, so no
compile-path change was needed for any of this — and, as of this sprint, the
key finally has the runtime readers that make "CONSUMED" true end to end.

THE ORDER IS LOAD-BEARING
-------------------------
1. **T2 span completion** (``_span_completion``) — a REWRITE, so it must run
   before anything that judges the surface. The diagnosis' §4.1 note that
   levers 1 and 2 must "land together or neither shows much" has a mechanical
   corollary: ``R1_FRAGMENT`` and ``R4_GENERIC`` co-occur on 112 facts, and
   judging ``Memory`` (generic-lexicon bait) instead of the completed
   ``Memory Bandwidth Engine`` would have lever 2 kill what lever 1 just
   repaired.
2. **T2 malformed refusal** — decidable on the completed surface alone.
3. **T1 generic-endpoint sieve** (``_generic_endpoint_sieve``).
4. **Lever 4 citation shape** (``_citation_shape_sieve``) — cheap, closed,
   and it runs before the clause window so a citation endpoint never has to
   be reasoned about linguistically.
5. **T3 licensing clause window** (``_licensing_clause_window``).

Every lever is independently flag-gated and every gate defaults OFF, so a
bundle that opts into none of them pays four dict lookups and gets
byte-identical behavior.

THE SECOND SEAM: PAIRWISE PREDICATE EXCLUSION (2026-09-06)
----------------------------------------------------------
:func:`apply_levers` judges ONE candidate pair at a time, which is all four
levers above need. ``relationships.<pred>.excludes`` cannot be decided that way:
"these two rels cannot BOTH hold between the same two entities" is a statement
about a SET of edges, so its pass is a batch one and it runs where the set is
final. :func:`apply_exclusions` is that seam — the same "one shared entry point,
so the emission paths cannot drift" discipline, applied to a pass with a
different shape. The mechanism itself lives in
:mod:`kgspin_core.execution._predicate_exclusion`, which stays pure; this module
owns only the read of the spec off the bundle and the C0b trace of the drops.

It has NO ``precision_pass`` flag, deliberately, and that is not an oversight:
the four levers above are core-invented heuristics that a domain opts into,
while ``excludes`` is DECLARED CONTENT in the compiled artifact. A declared
lever acts (the determinism doctrine); an empty list is the off switch and
is an exact identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

# Direct, aliased FUNCTION imports rather than `from . import mod as alias`.
# The bundle-flag registry's static call-graph walk resolves a bare-name call
# through the import map but cannot resolve `alias.fn(...)` where `alias` is a
# module — so the module-alias form would leave every lever key OFF-PATH in
# `bundle-flag-read-sites.json`, i.e. indistinguishable from dead config. That
# is the dead-config shape the reachability contract exists to catch, and it is
# cheaper to import in the shape the contract can see than to baseline it.
from ._citation_shape_sieve import (
    CITATION_SHAPE_REASON,
    admit_relationship as _citation_admit,
    citation_shape_sieve_enabled,
    matched_pattern as _citation_matched,
    policy_from_bundle as _citation_policy,
)
from ._generic_endpoint_sieve import (
    admit_relationship as _sieve_admit,
    generic_endpoint_sieve_enabled,
    policy_from_bundle as _sieve_policy,
)
from ._licensing_clause_window import (
    INVERTED_CUE_REASON,
    admit_relationship as _window_admit,
    licensing_clause_window_enabled,
    policy_from_bundle as _window_policy,
)
from ._predicate_exclusion import (
    ExclusionDrop,
    exclusion_reason,
    resolve_exclusions,
    triple_of,
)
from ._span_completion import (
    MALFORMED_SURFACE_REASON,
    extend_surface,
    is_malformed_surface,
    policy_from_bundle as _span_policy,
    span_completion_enabled,
)


@dataclass(frozen=True)
class LeverOutcome:
    """What the lever block decided.

    ``subject_text``/``object_text`` are the surfaces the seam should carry
    forward — span-completed when T2 fired, verbatim otherwise.
    ``subject_extended``/``object_extended`` say whether T2 rewrote that
    endpoint, so a seam can keep the completion out of its coreference
    lineage (a span completion is not a coreference event).
    ``refusal`` is the C0b reason code of the first lever that refused, or
    ``None`` when every armed lever admitted.
    """

    subject_text: str
    object_text: str
    subject_extended: bool = False
    object_extended: bool = False
    refusal: Optional[str] = None
    #: WHAT the refusing lever matched — the lexicon tokens, the inversion
    #: phrase, the citation pattern. Contract 1.3's ``value_used`` for the
    #: refusal event, and the F1-CONTENT sprint's reason for existing: with the
    #: lists now DOMAIN vocabulary, "a lever refused" is not actionable and
    #: "the `generic_noun_lexicon` entry 'memory' matched" is. ``None`` on an
    #: admitting outcome, and on a refusal whose lever matches no content
    #: (the malformed-surface arm judges a shape, not a list).
    matched: Optional[Any] = None
    #: The licensing window's CUE WINDOW (``cue_window_tokens``, as the policy
    #: resolved it) when the inversion lookback actually ran over a cue on this
    #: edge, else ``None``. The window participates in the decision only then:
    #: with no cue in a shared clause, or no inversion cue declared, no value of
    #: it can move the edge, and a read key stamped there would claim a read
    #: that decided nothing.
    cue_window_consulted: Optional[int] = None

    @property
    def admitted(self) -> bool:
        return self.refusal is None


def any_lever_enabled(bundle: Any, predicate: Optional[str] = None,
                      subject_type: Optional[str] = None,
                      object_type: Optional[str] = None) -> bool:
    """True when at least one lever is armed FOR THIS EDGE (fast-path check).

    F1 re-home: the levers are now armed per TYPE (span completion) and per
    PREDICATE (the three edge guards), so "is anything on?" is a question about
    one edge rather than about the bundle. A caller with neither in hand gets
    ``False``, which is the unarmed answer and the byte-identical one.
    """
    return (
        span_completion_enabled(bundle, subject_type)
        or span_completion_enabled(bundle, object_type)
        or generic_endpoint_sieve_enabled(bundle, predicate)
        or citation_shape_sieve_enabled(bundle, predicate)
        or licensing_clause_window_enabled(bundle, predicate)
    )


def cues_from_constraints(constraints: Any) -> tuple:
    """Licensing cues for a predicate out of its ``relationship_constraints``.

    The FALLBACK source, used when the bundle's
    ``licensing_cue_windows.per_predicate_cues`` does not name the predicate.
    Reads the compiled ``anchor_keywords.keywords`` list (what
    ``pattern_compiler`` routes a bundle's authored anchors into), then
    ``positive_examples``. Returns an empty tuple when the predicate declares
    neither — and T3's ``no_licensing_cue`` arm is a no-op on an empty cue
    set, so a predicate with no anchors is never refused for lacking one it
    could not have.
    """
    if not isinstance(constraints, dict):
        return ()
    anchors = constraints.get("anchor_keywords")
    if isinstance(anchors, dict):
        keywords = anchors.get("keywords")
        if keywords:
            return tuple(str(k) for k in keywords if str(k).strip())
    examples = constraints.get("positive_examples")
    if examples:
        return tuple(str(k) for k in examples if str(k).strip())
    return ()


#: F1 CONTENT (schema v6.3.3: "the lists are DOMAIN
#: vocabulary, tuned like a stoplist"). Each edge lever and the field that
#: carries its content.
#:
#: THE PROBLEM THIS TABLE EXISTS TO MAKE VISIBLE. v6.3.2 shipped the levers'
#: SWITCHES and left their CONTENT behind: `generic_noun_lexicon`,
#: `inversion_cues` and `reject_pattern` all default to EMPTY in the 08-08 D1
#: design, and a sieve with an empty lexicon admits everything. The v6.8 sweep
#: measured the consequence exactly — **3 256 admitted, 0 refused** across the
#: whole sweep, three levers that never once reached their refusing branch.
#: Read as a feature verdict that is "the levers do nothing"; read correctly it
#: is "the levers were never given anything to do", and NOTHING IN THE RUN SAID
#: WHICH.
#:
#: So an ARMED lever with EMPTY content announces itself, once per run per
#: predicate, and the seam ledgers it as `lexicon_empty`. It still admits — the
#: alternative, refusing on an empty list, would refuse everything — but it
#: never admits SILENTLY again. "Armed and empty" and "armed and satisfied" are
#: different facts about a run and they must not produce the same ledger.
#: The LEAF coordinate a refusal names.
#:
#: The seam used to stamp `relationships.<REL>.precision`, the SUBTREE ROOT, on
#: every refusal. The artifact's declared coordinates are that subtree's
#: leaves, so one event was joinable to four levers at once and per-lever
#: attribution — the whole reason contract 1.3 exists — was simply not in the
#: ledger. On the v6.8 ledgers that state covered 42 relationship-lever
#: coordinates.
#:
#: Keyed by the refusal REASON CODE each lever returns, because that is what
#: the outcome carries and it is already the event's `reason_code`: the two
#: fields then agree by construction rather than by a reader's convention.
#: The value is the leaf whose CONTENT decided the refusal — the list or the
#: window the domain authored — which is the row a tuning pass can act on.
REFUSAL_LEAF_KEYS: dict = {
    "generic_endpoint": "generic_endpoint_sieve.generic_noun_lexicon",
    "citation_shape": "citation_shape_sieve.reject_pattern",
    # `no_licensing_cue` and `cross_clause` are decided before any
    # inversion cue or cue window is looked at — the first by the cue list
    # (the formation's own anchor tokens), the second by clause
    # sharing alone. The schema declares no clause-boundary leaf, so the one
    # TUNABLE whose change can move either refusal is the lever's switch.
    # Naming `cue_window_tokens` here sent round 13 to sweep a window that
    # cannot reach a cross-clause refusal.
    "no_licensing_cue": "licensing_cue.enabled",
    "inverted_licensing_cue": "licensing_cue.inversion_cues",
    "cross_clause": "licensing_cue.enabled",
    "licensing_endpoint_unlocated": "licensing_cue.enabled",
}


def refusal_bundle_key(predicate, refusal) -> str:
    """The contract-1.3 ``bundle_key`` for one precision refusal.

    A reason code with no leaf falls back to the predicate's precision block —
    ``malformed_surface`` is the case, and it is honest: that arm is armed off
    ``ontology.<TYPE>.span_completion``, an ENTITY-side coordinate keyed by
    type rather than by predicate, so naming a `precision` leaf for it would
    point a reader at a field that did not decide anything.
    """
    leaf = REFUSAL_LEAF_KEYS.get(str(refusal or ""))
    if not predicate:
        return "relationships"      # no predicate: the section, never a template
    base = f"relationships.{predicate}.precision"
    return f"{base}.{leaf}" if leaf else base


LEVER_CONTENT_KEYS: tuple = (
    ("generic_endpoint_sieve", "generic_noun_lexicon"),
    ("licensing_cue", "inversion_cues"),
    ("citation_shape_sieve", "reject_pattern"),
)


def empty_content_levers(bundle: Any, predicate: Optional[str] = None) -> tuple:
    """Armed edge levers whose CONTENT list is empty, as ``(lever, key)`` pairs.

    Cheap by construction: it asks each lever's own master gate first, so a
    predicate that arms nothing pays three dict lookups. A lever that is NOT
    armed is not reported — an empty list on a disarmed lever is not a defect,
    it is a domain that did not opt in.
    """
    from ._native_precision import edge_precision_block

    out = []
    for lever, content_key in LEVER_CONTENT_KEYS:
        block = edge_precision_block(bundle, predicate, lever)
        if not block.get("enabled", False):
            continue
        content = block.get(content_key)
        if isinstance(content, (str, bytes)):
            content = [content] if str(content).strip() else []
        if not content:
            out.append((lever, content_key))
    return tuple(out)


def apply_levers(
    *,
    bundle: Any,
    subject_text: str,
    object_text: str,
    subject_type: Optional[str],
    object_type: Optional[str],
    confidence: float,
    sentence: str,
    predicate: Optional[str] = None,
    cues: Sequence[str] = (),
    coref_keys: Iterable[str] = (),
    subject_span: Optional[tuple] = None,
    object_span: Optional[tuple] = None,
    seat_spans: Optional[dict] = None,
    evidence_at: Optional[int] = None,
    list_cue_at: Optional[int] = None,
) -> LeverOutcome:
    """Run the armed levers in order and return the first refusal.

    ``coref_keys`` names the surfaces that must NOT be span-completed: a
    coreference-map key's whole purpose is to be replaced by the resolved
    main entity downstream, and extending ``The Company`` to
    ``The Company Products`` would silently defeat that lookup.

    ``subject_span``/``object_span`` are optional ``(char_start, char_end)``
    offsets into ``sentence``. They are
    VERIFIED against the source before use (see
    ``_span_completion.verified_anchor``); an offset in a different coordinate
    system simply falls back to the sentence-scoped search.

    ``predicate`` selects the bundle's ``per_predicate_cues`` entry when one
    exists; ``cues`` is the seam's own fallback vocabulary.
    """
    subj = subject_text or ""
    obj = object_text or ""
    subj_extended = False
    obj_extended = False
    window_consulted: Optional[int] = None

    # --- T2: span completeness (rewrite) then the malformed refusal ---
    #
    # F1 re-home: armed PER TYPE, so each endpoint asks about its OWN type.
    # An edge whose subject type arms completion and whose object type does not
    # completes one side only — which is the whole point of moving the field
    # off the bundle, and is not expressible in the home it came from.
    if span_completion_enabled(bundle, subject_type) or span_completion_enabled(bundle, object_type):
        protected = {str(k).strip().lower() for k in (coref_keys or ())}
        if span_completion_enabled(bundle, subject_type) and subj.strip().lower() not in protected:
            policy = _span_policy(bundle, subject_type)
            extended = extend_surface(
                subj, sentence, policy,
                char_start=(subject_span or (None, None))[0],
                char_end=(subject_span or (None, None))[1],
            )
            subj_extended = extended != subj
            subj = extended
        if span_completion_enabled(bundle, object_type) and obj.strip().lower() not in protected:
            policy = _span_policy(bundle, object_type)
            extended = extend_surface(
                obj, sentence, policy,
                char_start=(object_span or (None, None))[0],
                char_end=(object_span or (None, None))[1],
            )
            obj_extended = extended != obj
            obj = extended
        # THE MALFORMED ARM IS JUDGED PER ENDPOINT, under that endpoint's own
        # policy. Judging both surfaces under whichever policy happened to be
        # built last was possible when there was one bundle-wide policy and is
        # not any more: an unarmed type's surface must not be condemned by an
        # armed type's malformed rule.
        for text, side_type in ((subj, subject_type), (obj, object_type)):
            if not span_completion_enabled(bundle, side_type):
                continue
            side_policy = _span_policy(bundle, side_type)
            if side_policy.malformed_arm_armed and is_malformed_surface(text, side_policy):
                return LeverOutcome(
                    subj, obj, subj_extended, obj_extended,
                    MALFORMED_SURFACE_REASON,
                )

    # --- T1: generic-endpoint admission sieve ---
    if generic_endpoint_sieve_enabled(bundle, predicate):
        verdict = _sieve_admit(
            subject_text=subj,
            object_text=obj,
            subject_type=subject_type,
            object_type=object_type,
            confidence=confidence,
            policy=_sieve_policy(bundle, predicate),
        )
        if not verdict.admitted:
            return LeverOutcome(
                subj, obj, subj_extended, obj_extended, verdict.reason,
                list(verdict.matched_tokens) or None,
            )

    # --- Lever 4 (citation half): a closed shape, checked before the window ---
    if citation_shape_sieve_enabled(bundle, predicate):
        _cit_policy = _citation_policy(bundle, predicate)
        if not _citation_admit(
            subject_text=subj, object_text=obj, policy=_cit_policy,
        ):
            return LeverOutcome(
                subj, obj, subj_extended, obj_extended, CITATION_SHAPE_REASON,
                (_citation_matched(subj, _cit_policy)
                 or _citation_matched(obj, _cit_policy)),
            )

    # --- T3: licensing-cue clause window + inversion guard ---
    if licensing_clause_window_enabled(bundle, predicate):
        policy = _window_policy(bundle, predicate)
        # Bundle-authored per-predicate cues win over the seam's own
        # vocabulary — the proposal's §1 row-4 finding is that per-relation
        # nested config is silently dropped, so this block is the only place
        # a bundle can express them at all.
        effective_cues = policy.cues_for(predicate) or cues
        verdict = _window_admit(
            sentence=sentence,
            subject_text=subj,
            object_text=obj,
            cues=effective_cues,
            policy=policy,
            predicate=predicate,
            seat_spans=seat_spans,
            evidence_at=evidence_at,
            list_cue_at=list_cue_at,
        )
        # The lookback ran iff a cue was seen in a shared clause and the lever
        # declares inversion cues to look for: an admission licensed by a cue,
        # or the inverted refusal. Every other outcome never reached it.
        if policy.inversion_markers and (
                verdict.reason == INVERTED_CUE_REASON
                or (verdict.admitted and verdict.matched_cue)):
            window_consulted = policy.inversion_lookback_tokens
        if not verdict.admitted:
            return LeverOutcome(
                subj, obj, subj_extended, obj_extended, verdict.reason,
                verdict.matched_cue, window_consulted,
            )

    return LeverOutcome(subj, obj, subj_extended, obj_extended, None,
                        cue_window_consulted=window_consulted)


def exclusions_from_bundle(bundle: Any) -> Any:
    """The bundle's pairwise-exclusion declaration: ``relationships.<REL>.excludes``,
    per predicate, in the artifact's own ``relationships`` order.

    Both emission seams read it here and nowhere else. Block ORDER is part of
    the value ("first-listed wins"), so nothing here sorts it: the mapping is
    built by iterating ``bundle.relationships`` in order.

    Absent or empty ⇒ ``{}`` ⇒ the exclusion pass is an exact identity.

    Deliberately NOT falling back to ``relationship_constraints``: a second
    source for one lever means two places to look when it does not fire, and
    the field it would look for there is one nothing writes.
    """
    return {name: rel.excludes for name, rel in bundle.relationships.items()}


def apply_exclusions(
    *,
    bundle: Any,
    edges: Sequence[Any],
    source: str,
    key: Any = triple_of,
    describe: Optional[Any] = None,
) -> tuple:
    """The SHARED pairwise-exclusion pass. Returns ``(kept, dropped)``.

    Both relationship-emission seams call THIS rather than
    :func:`~kgspin_core.execution._predicate_exclusion.resolve_exclusions`
    directly, so the read of the spec and the C0b trace cannot drift between
    them — the ``_symmetric_self_loop`` rule, applied to a batch pass.

    ``source`` is the C0b ``source`` field (the pipeline sub-path). ``describe``
    optionally maps an edge to ``(subject_text, object_text, sentence_index)``
    for the trace; without it the resolved identities are traced, which is what
    the spine has and is the join key its ledger uses anyway.

    Caller obligations, because this function cannot check them: the edges must
    already carry RESOLVED endpoint identities, and the self-loop / sieve /
    admission drops must already have happened. See the POSITION section of
    :mod:`kgspin_core.execution._predicate_exclusion`.
    """
    kept, dropped = resolve_exclusions(
        edges, exclusions_from_bundle(bundle), key=key,
    )
    if dropped:
        _trace_exclusions(dropped, source=source, key=key, describe=describe)
    return kept, dropped


def _trace_exclusions(
    dropped: Sequence["ExclusionDrop"], *, source: str, key: Any,
    describe: Optional[Any],
) -> None:
    """One ``CANDIDATE_DROPPED`` per excluded edge, reason ``excluded_by:<winner>``."""
    from . import _candidate_trace as _ct

    if not _ct.is_enabled():
        return
    for drop in dropped:
        subject, predicate, obj = key(drop.edge)
        sentence_index = None
        if describe is not None:
            subject, obj, sentence_index = describe(drop.edge)
        _ct.emit(
            _ct.EVENT_DROPPED, predicate=predicate,
            subject_text=subject, object_text=obj,
            source=source, reason_code=exclusion_reason(drop.winner),
            reason_message=(
                f"{predicate!r} cannot hold between the same two entities as "
                f"{drop.winner!r}; {drop.winner!r} is listed first and wins"
            ),
            sentence_index=sentence_index,
            extra={"winner": drop.winner, "pair": list(drop.pair)},
        )


__all__ = [
    "LEVER_CONTENT_KEYS",
    "REFUSAL_LEAF_KEYS",
    "refusal_bundle_key",
    "LeverOutcome",
    "any_lever_enabled",
    "apply_exclusions",
    "apply_levers",
    "cues_from_constraints",
    "empty_content_levers",
    "exclusions_from_bundle",
]
