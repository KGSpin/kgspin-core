"""Pairwise predicate exclusion — the reader for ``relationships.<pred>.excludes``.

A v6.4 read-site triage found
``excludes`` with **zero** readers in core: every grep hit was prose. The
compiled artifact has carried the field since the v6.3.1 schema
(``acquired: [divested]``, ``divested: [acquired]``, the other four ``[]``), so
a domain could declare that two relations cannot both hold and the engine would
emit both anyway.

The schema (kgspin-blueprint ``references/schemas/v6.3.1.yaml`` §relationships)
says exactly this much and no more:

    ``excludes`` — "Rels that cannot BOTH hold between the same two entities.
    First-listed wins ties." value: list of REL_NAME keys.

Everything below is that sentence made mechanical. Nothing here is
domain-specific: the predicate names, and which of them exclude which, come from
the bundle. Core supplies the mechanism and no vocabulary.

THE FOUR DECISIONS THE SENTENCE LEAVES OPEN, RESOLVED ONCE
----------------------------------------------------------
1. **"the same two entities" is the RESOLVED endpoint pair, and the conflict
   test is DIRECTION-INSENSITIVE.** ``acquired(A, B)`` and ``divested(B, A)``
   are still a claim about the same two entities, and a domain that says the two
   relations cannot both hold has not said "in the same direction". The pair key
   is therefore the unordered pair of endpoint identities
   (:func:`pair_key`), taken AFTER identity/coreference resolution — see
   POSITION below.
2. **"First-listed wins" reads the bundle's ``relationships`` block order.**
   The winner is whichever of the two predicates appears FIRST in that mapping,
   and the loser's edges on that pair are dropped. Note for whoever tunes this:
   the v6.3 compile emits ``relationships`` ``sorted()`` by name, so the order
   in a compiled artifact is ALPHABETICAL and stable — ``acquired`` beats
   ``divested`` because 'a' < 'd', not because someone chose it. Changing who
   wins is a content decision in blueprint (rename, or an authored order the
   compiler preserves), never a core one.
3. **Exclusion is MUTUAL even when only one side declares it.** The schema says
   the two "cannot BOTH hold"; that is a statement about the pair, not a
   direction of authority. So ``P.excludes = [Q]`` with ``Q.excludes = []``
   still conflicts, and rule 2 still picks the winner. A predicate never
   excludes ITSELF: two edges with the same predicate on the same pair are a
   duplicate (someone else's problem), not a contradiction.
4. **An absent or empty list is the OFF switch, and it is an IDENTITY.**
   :func:`resolve_exclusions` returns its input unchanged, from a short-circuit
   at the top, BEFORE any pair is grouped or compared — so a bundle that
   declares no exclusion pays one scan of the spec and gets byte-identical
   output. There is deliberately NO ``precision_pass`` flag: the field is
   declared in the compiled artifact, and a declared lever acts (the
   determinism doctrine). The list IS the gate.

POSITION IN THE PIPELINE (an invariant, not a preference)
---------------------------------------------------------
This pass runs **after** identity/coreference resolution and **after** the
self-loop / sieve / admission drops, and **before** the ledger records the
survivors. Both halves are load-bearing:

* running it EARLIER would compare unresolved surfaces, so ``acquired(NVDA, X)``
  and ``divested(NVIDIA Corporation, X)`` would look like different pairs and
  neither would be dropped — the exact case the field exists for;
* running it LATER, after the ledger, would mean the output and the ledger
  disagree about what shipped, which is the silent-drop shape (an edge that leaves
  the wire and nothing says so).

Callers reach it through one shared seam,
:func:`kgspin_core.execution._precision_levers.apply_exclusions`, for the
``_symmetric_self_loop`` reason written down there: ONE shared test both
emission seams call, so they cannot drift.

Drops are reason-coded ``excluded_by:<winner>`` (:func:`exclusion_reason`) in
the C0b candidate trace, and carry an ``excluded`` decision in the
entry-attribution ledger.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

#: C0b reason-code prefix for an exclusion drop. The WINNER is appended, because
#: "this edge was excluded" without naming what excluded it sends the reader
#: back to the bundle to guess.
EXCLUSION_REASON_PREFIX = "excluded_by:"

#: The attribution-ledger decision word for an excluded edge.
#: NEW, and deliberately not an overload of an existing one: ``withdrawn`` means
#: "withdrawn in favour of its INVERSE" and ``unseated`` means "an endpoint did
#: not survive admission". This edge bound, kept both its endpoints, and lost to
#: a DIFFERENT PREDICATE on the same pair — a third thing.
EXCLUSION_DECISION = "excluded"


def exclusion_reason(winner: str) -> str:
    """``excluded_by:acquired`` — the C0b reason code for one drop."""
    return f"{EXCLUSION_REASON_PREFIX}{winner}"


class UnknownExcludedPredicate(ValueError):
    """``excludes`` names a predicate the bundle does not declare.

    Raised at LOAD (see ``flow/native_bundle``), never at extraction time: an
    exclusion that silently matches nothing is the same defect class the field
    was found in — a declared lever with no effect. ``key_path`` names the
    bundle key so the operator does not have to search for it.
    """

    def __init__(self, key_path: str, unknown: str, known: Sequence[str]) -> None:
        self.key_path = key_path
        self.unknown = unknown
        self.known = tuple(known)
        super().__init__(
            f"{key_path} names {unknown!r}, which is not a declared relationship. "
            f"Declared relationships: {', '.join(self.known) or '(none)'}. "
            f"An `excludes` entry that matches no predicate can never fire, so it "
            f"is refused at load rather than ignored at extraction."
        )


@dataclass(frozen=True)
class ExclusionPolicy:
    """The bundle's exclusion declaration, in the shape the pass needs.

    ``order`` is the ``relationships`` block order (rule 2). ``excludes`` maps a
    predicate to the set it declares; the MUTUAL closure of rule 3 is applied by
    :func:`conflict_winner` rather than baked in here, so a reader of a policy
    still sees what the bundle actually said.
    """

    order: Tuple[str, ...]
    excludes: Mapping[str, frozenset]

    @property
    def armed(self) -> bool:
        """True iff at least one predicate declares a non-empty ``excludes``.

        The identity short-circuit (rule 4) reads exactly this.
        """
        return any(self.excludes.values())

    def rank(self, predicate: str) -> int:
        """Position in the ``relationships`` block; undeclared sorts last.

        An edge can carry a predicate the spec never declared (a producer that
        invents one). It cannot participate in an exclusion — nothing may list
        it, since :func:`validate_relationships_excludes` refuses unknown names
        — so its rank only has to be deterministic.
        """
        try:
            return self.order.index(predicate)
        except ValueError:
            return len(self.order)


#: The empty policy — what an absent/empty declaration compiles to.
EMPTY_POLICY = ExclusionPolicy(order=(), excludes={})


@dataclass(frozen=True)
class ExclusionDrop:
    """One edge removed, and what removed it."""

    edge: Any
    predicate: str
    winner: str
    pair: Tuple[str, str]

    @property
    def reason(self) -> str:
        return exclusion_reason(self.winner)


def policy_from_relationships(relationships_spec: Any) -> ExclusionPolicy:
    """Build a policy from the artifact's ``relationships`` mapping.

    Accepts the compiled shape (``{name: {"excludes": [...], ...}}``) and the
    already-flattened shape (``{name: [...]}``) so a caller that has only the
    lists does not have to fabricate wrapper dicts. Anything else yields the
    empty policy — a bundle with no relationships block declares no exclusion,
    which is not an error.
    """
    if not isinstance(relationships_spec, Mapping):
        return EMPTY_POLICY
    order: List[str] = []
    excludes: Dict[str, frozenset] = {}
    for name, spec in relationships_spec.items():
        key = str(name)
        order.append(key)
        excludes[key] = frozenset(excludes_of(spec))
    return ExclusionPolicy(order=tuple(order), excludes=excludes)


def excludes_of(spec: Any) -> List[str]:
    """The ``excludes`` list out of one relationship spec, or an empty list."""
    if isinstance(spec, Mapping):
        raw = spec.get("excludes")
    elif isinstance(spec, (list, tuple)):
        raw = spec
    else:
        raw = None
    if not raw:
        return []
    return [str(x) for x in raw if str(x).strip()]


def validate_relationships_excludes(
    relationships_spec: Any, *, key_prefix: str = "relationships",
) -> None:
    """Refuse an ``excludes`` entry naming an undeclared predicate.

    Fail LOUD at load, naming the bundle key path — ``relationships.acquired.
    excludes[0]`` — rather than dropping the entry and extracting a graph the
    domain did not ask for.
    """
    if not isinstance(relationships_spec, Mapping):
        return
    known = [str(k) for k in relationships_spec]
    known_set = set(known)
    for name, spec in relationships_spec.items():
        raw = spec.get("excludes") if isinstance(spec, Mapping) else spec
        # the RAW list, not the normalized one: the index in the message is a
        # JSON path an operator opens the artifact and counts to, so it has to
        # be the position in the file, not the position after filtering.
        for index, entry in enumerate(raw or ()):
            entry = str(entry)
            if entry.strip() and entry not in known_set:
                raise UnknownExcludedPredicate(
                    f"{key_prefix}.{name}.excludes[{index}]", entry, known,
                )


def conflict_winner(
    left: str, right: str, policy: ExclusionPolicy,
) -> Optional[str]:
    """THE truth table, as one pure function. ``None`` when there is no conflict.

    ============================  =========================================
    ``P.excludes`` lists ``Q``    conflict; winner = first-listed of the two
    ``Q.excludes`` lists ``P``    conflict; winner = first-listed of the two
    both list each other          conflict; winner = first-listed of the two
    neither lists the other       no conflict — ``None``
    ``P is Q``                    no conflict — a duplicate, not a
                                  contradiction (rule 3)
    ============================  =========================================

    Direction never enters: the caller has already reduced the two edges to the
    same unordered endpoint pair (:func:`pair_key`).
    """
    if left == right:
        return None
    if right not in policy.excludes.get(left, ()) and \
            left not in policy.excludes.get(right, ()):
        return None
    return left if policy.rank(left) <= policy.rank(right) else right


def pair_key(subject: Any, obj: Any) -> Tuple[str, str]:
    """The DIRECTION-INSENSITIVE endpoint pair — rule 1."""
    a, b = str(subject), str(obj)
    return (a, b) if a <= b else (b, a)


def triple_of(edge: Any) -> Tuple[str, str, str]:
    """``(subject, predicate, object)`` off a spine dict or a legacy object.

    The spine carries relationships as dicts keyed by resolved identity; the
    legacy keyword-rule path carries ``Relationship`` objects whose endpoints
    are ``Entity`` objects. Both reduce to the same triple of strings, and
    neither shape is imported here — this module stays pure.
    """
    if isinstance(edge, Mapping):
        return (str(edge.get("subject", "")), str(edge.get("predicate", "")),
                str(edge.get("object", "")))
    return (_endpoint_id(getattr(edge, "subject", "")),
            str(getattr(edge, "predicate", "") or ""),
            _endpoint_id(getattr(edge, "object", "")))


def _endpoint_id(endpoint: Any) -> str:
    """The identity of an endpoint on the keyword-rule path.

    ``normalized_text``, falling back to ``text``, lowercased and stripped —
    **the same rule as that path's own**
    ``relationship_rule._semantic_triple_key``, deliberately and not by
    coincidence. ``normalized_text`` is what `_build_relationship` resolves
    coreference INTO, so it is the identity two differently-surfaced mentions of
    one entity share; and if this function disagreed with the semantic dedup
    about what one entity is, two edges could be one fact to the dedup and two
    pairs to the exclusion, which is the drift the shared seam exists to stop.

    ``id`` is deliberately NOT consulted: it is provenance-unique, so falling
    back to it would make every endpoint its own pair and silently disarm the
    pass for exactly the endpoints that carry no surface.
    """
    if endpoint is None:
        return ""
    if isinstance(endpoint, str):
        return endpoint.lower().strip()
    value = getattr(endpoint, "normalized_text", None) or getattr(
        endpoint, "text", "")
    return str(value or "").lower().strip()


def resolve_exclusions(
    edges: Sequence[Any],
    relationships_spec: Any,
    *,
    key: Callable[[Any], Tuple[str, str, str]] = triple_of,
) -> Tuple[List[Any], List[ExclusionDrop]]:
    """Apply pairwise predicate exclusion. Returns ``(kept, dropped)``.

    IDENTITY SHORT-CIRCUIT (rule 4). When no predicate declares a non-empty
    ``excludes``, the input list is returned unchanged and :func:`conflict_winner`
    is never called — no pair is grouped, no comparator is entered. This is the
    property ``tests/execution/test_predicate_exclusion_20260906.py`` pins by
    replacing the comparator with one that raises.

    Otherwise, per unordered endpoint pair: walk the predicates present in
    ``relationships`` block order and keep the first of any conflicting set;
    every later predicate that conflicts with something already kept loses, and
    ALL of its edges on that pair are dropped naming the winner. Walking in
    declaration order is what makes "first-listed wins" hold transitively (with
    ``A`` before ``B`` before ``C``, ``A`` excluding both leaves only ``A``)
    and makes the result independent of the order the edges arrived in.
    """
    policy = policy_from_relationships(relationships_spec)
    if not policy.armed:
        return list(edges), []

    # group by unordered endpoint pair, preserving arrival order within a pair
    grouped: Dict[Tuple[str, str], List[Tuple[str, Any]]] = {}
    for edge in edges:
        subject, predicate, obj = key(edge)
        grouped.setdefault(pair_key(subject, obj), []).append((predicate, edge))

    losers: Dict[Tuple[str, str], Dict[str, str]] = {}
    for pair, members in grouped.items():
        present: List[str] = []
        for predicate, _edge in members:
            if predicate not in present:
                present.append(predicate)
        if len(present) < 2:
            continue
        present.sort(key=lambda p: (policy.rank(p), p))
        kept_predicates: List[str] = []
        for predicate in present:
            beaten_by = None
            for standing in kept_predicates:
                if conflict_winner(predicate, standing, policy) == standing:
                    beaten_by = standing
                    break
            if beaten_by is None:
                kept_predicates.append(predicate)
            else:
                losers.setdefault(pair, {})[predicate] = beaten_by

    if not losers:
        return list(edges), []

    kept: List[Any] = []
    dropped: List[ExclusionDrop] = []
    for edge in edges:
        subject, predicate, obj = key(edge)
        pair = pair_key(subject, obj)
        winner = losers.get(pair, {}).get(predicate)
        if winner is None:
            kept.append(edge)
        else:
            dropped.append(ExclusionDrop(edge=edge, predicate=predicate,
                                         winner=winner, pair=pair))
    return kept, dropped


__all__ = [
    "EMPTY_POLICY",
    "EXCLUSION_DECISION",
    "EXCLUSION_REASON_PREFIX",
    "ExclusionDrop",
    "ExclusionPolicy",
    "UnknownExcludedPredicate",
    "conflict_winner",
    "exclusion_reason",
    "excludes_of",
    "pair_key",
    "policy_from_relationships",
    "resolve_exclusions",
    "triple_of",
    "validate_relationships_excludes",
]
