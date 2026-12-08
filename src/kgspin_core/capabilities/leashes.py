"""R7 -- pinned semantics for the four leashes.

R7 asks the registry to PIN, not merely name: the strictly_improving
definition, the keep_distribution invariant, the min_independent_sources floor,
and the claim-class dedupe key -- plus, since decision K-3, the dedupe
COLLISION WINNER that A12 left open.  Each constant below is paired with the decision
that fixed it, because the whole point of pinning is that a later reader can
tell a decision from a default.

The algebra imports these; it does not restate them.  A second spelling of a
leash is how a leash quietly stops holding.
"""

from __future__ import annotations

from typing import Mapping, Tuple

__all__ = [
    "COLLISION_RULE",
    "MONOTONE_STRICTLY_IMPROVING",
    "MONOTONE_MODES",
    "RETIRED_MONOTONE_MODES",
    "STRICTLY_IMPROVING_DEFINITION",
    "KEEP_DISTRIBUTION",
    "KEEP_DISTRIBUTION_RATIONALE",
    "MIN_INDEPENDENT_SOURCES_FLOOR",
    "RETRACTION_MODES",
    "CLAIM_CLASSES",
    "DEDUPE_KEY_FIELDS",
    "dedupe_key",
]

# ---------------------------------------------------------------------------
# Leash 1 -- monotone (A8)
# ---------------------------------------------------------------------------

MONOTONE_STRICTLY_IMPROVING = "strictly_improving"

#: A8 RULED + EDIT: "``monotone: strictly_improving`` replaces up_family_only".
#: The enum has exactly one member.  It is an enum and not a constant because
#: the pipeline schema declares it as a knob, and a knob whose value is never
#: checked is a knob that accepts typos.
MONOTONE_MODES: Tuple[str, ...] = (MONOTONE_STRICTLY_IMPROVING,)

#: Named so the compiler can say WHY a legacy value is rejected instead of
#: emitting a bare "not in enum".  A8 replaced up_family_only; a flow still
#: carrying it is stale against the decision, which is a different problem from a
#: typo and deserves a different message.
RETIRED_MONOTONE_MODES: Mapping[str, str] = {
    "up_family_only": (
        "retired by decision A8, replaced by strictly_improving: "
        "'a verdict may change at most once per pass and only to a type whose "
        "calibrated evidence strictly exceeds the incumbent's. Enforceable with "
        "no lattice; kills oscillation.'"
    ),
}

STRICTLY_IMPROVING_DEFINITION = (
    "Within one re-entry pass a verdict may change AT MOST ONCE, and only to a "
    "type whose CALIBRATED evidence strictly exceeds the incumbent's.  Strictly: "
    "equality does not move a verdict.  No type ordering or lattice is consulted "
    "-- the comparison is on calibrated mass alone, which is what makes the rule "
    "enforceable without one and what kills oscillation (A8)."
)

# ---------------------------------------------------------------------------
# Leash 2 -- keep_distribution (A10)
# ---------------------------------------------------------------------------

#: A10 RULED + EDIT: keep_distribution is NOT config.  It is an INVARIANT, and
#: its value is true, always.  The field was REMOVED from the pipeline schema; a
#: flow that declares it is declaring a knob that does not exist.
KEEP_DISTRIBUTION: bool = True

KEEP_DISTRIBUTION_RATIONALE = (
    "The verdict SELECTS; the marker array always survives (rel binding consumes "
    "endpoint universes).  A value that cannot vary is not config (A10), so the "
    "invariant lives here and the knob does not exist."
)

# ---------------------------------------------------------------------------
# Leash 3 -- min_independent_sources (A11)
# ---------------------------------------------------------------------------

#: A11 RULED + EDIT: ``min_independent_sources: integer >= 2`` -- the floor is
#: normative.  A flow may raise it; nothing may lower it.
MIN_INDEPENDENT_SOURCES_FLOOR: int = 2

#: The only retraction mode the ratified flows and schema evidence.
RETRACTION_MODES: Tuple[str, ...] = ("derived_markers",)

# ---------------------------------------------------------------------------
# Leash 4 -- claim-class provenance dedupe (A12)
# ---------------------------------------------------------------------------

#: A12: "One source may back one typing claim AND one rel-presence claim; never
#: twice within a claim class through any path."  The two classes named by the
#: decision are the two classes that exist.
CLAIM_CLASSES: Tuple[str, ...] = ("typing", "rel_presence")

#: A12 RULED + EDIT: "claim class IS part of the provenance-dedupe key:
#: (source_id, claim_class)".
DEDUPE_KEY_FIELDS: Tuple[str, ...] = ("source_id", "claim_class")

#: Which marker REPRESENTS a source when that source emitted more than one
#: inside one claim class.  A12 pinned the KEY and not the collision winner;
#: ``max_calibrated`` was implemented provisionally and put up for decision.
#:
#: RATIFIED (K-3):
#:
#:   "RATIFIED max-calibrated.  Order-independent (determinism-probe compatible)
#:    and consistent with the calibration doctrine -- the collision winner
#:    should be the claim the system trusts most after calibration, not an
#:    arrival-order accident."
#:
#: It lives HERE, in the registry, rather than in the algebra that applies it,
#: because R7's job is to pin leash semantics in one place.
COLLISION_RULE = "max_calibrated"


def dedupe_key(source_id: str, claim_class: str) -> Tuple[str, str]:
    """The A12 provenance-dedupe key.  One spelling, used by every path.

    Raises on an undeclared claim class rather than accepting it: a claim class
    the registry does not know cannot be deduplicated against anything, so
    admitting it would silently disable the leash for that path -- which is the
    exact failure A12 exists to close ("never twice within a claim class through
    ANY path").
    """
    if claim_class not in CLAIM_CLASSES:
        raise ValueError(
            f"unknown claim class {claim_class!r}; the registry declares "
            f"{list(CLAIM_CLASSES)} (A12).  An unrecognised class would bypass "
            f"provenance dedupe rather than be checked by it."
        )
    return (source_id, claim_class)
