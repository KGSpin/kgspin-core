"""r10 tie-break seam — INERT, and structurally confined to the ambiguity band.


The seam exists so B-beta/WS-C can plug a tie-breaker into the resolution policy
without re-opening B1. It ships carrying **no strategy at all**, and these tests
exist to keep both halves of that true:

* **inert** — the default leaves B1's frozen semantics byte-identical;
* **confined** — a tie-breaker, once one exists, can only ever move
  ``AMBIGUOUS -> typed``. It cannot rescue an UNKNOWN and it cannot overturn a
  consensus.

The confinement is not enforced by a runtime check that could be bypassed; it is
a property of WHERE the call site is. Control reaches it only after quorum has
been satisfied and after the dominance ratio has been found inside the band —
both other outcomes have already returned. The AST test below pins that there is
exactly one call site and that it lives in that branch, because a second call
site added elsewhere would silently break the contract while every behavioural
test still passed.
"""

from __future__ import annotations

import ast
import inspect

import pytest

from kgspin_core.execution import typing_policy as tp
from kgspin_core.execution.type_resolution import TypeSignal, resolve_entity_type

# Signal sets chosen to land in each of the three outcomes. Values are not
# tuned — they are the same shapes the B1 unit tests already use.
IN_BAND = (
    ["DRUG", "ORGANIZATION"],
    [TypeSignal("keyword", "DRUG", 1.0), TypeSignal("semantic_anchor", "ORGANIZATION", 1.0)],
)
OUT_OF_BAND = (
    ["A", "B"],
    [TypeSignal("keyword", "A", 1.0), TypeSignal("spacy", "B", 0.7)],
)
NO_QUORUM = (["A"], [TypeSignal("keyword", "A", 1.0)])


# ---------------------------------------------------------------------------
# Inert
# ---------------------------------------------------------------------------


def test_no_tie_breaker_is_registered():
    """The registry is empty BY DESIGN — r10 landed a seam, not a strategy.

    A stubbed entry here would be the "declared but undispatchable capability"
    WS-A spent battery A2 pinning: it reads as shipped and does nothing.
    """
    assert tp.TIE_BREAKERS == {}, (
        f"a tie-breaker was registered: {sorted(tp.TIE_BREAKERS)}. That is a "
        "behaviour change to frozen B1 semantics and needs its own review."
    )


def test_default_is_none_and_resolves_to_no_breaker():
    assert tp.TIE_BREAK_NONE == "none"
    assert tp.get_tie_breaker(None) is None
    assert tp.get_tie_breaker("none") is None


def test_unknown_tie_breaker_fails_loudly():
    """Silently ignoring an unknown name would let a bundle believe a policy is
    active that is not — the A1/A2 defect class."""
    with pytest.raises(ValueError, match="unknown tie_break"):
        tp.get_tie_breaker("argmax")


@pytest.mark.parametrize("case", [IN_BAND, OUT_OF_BAND, NO_QUORUM], ids=["in_band", "out_of_band", "no_quorum"])
def test_seam_is_inert_at_the_default(case):
    """Default tie_break must leave every outcome byte-identical to no seam."""
    vocab, signals = case
    explicit = resolve_entity_type(vocab, signals, tie_break=tp.TIE_BREAK_NONE)
    implicit = resolve_entity_type(vocab, signals)
    assert (explicit.state, explicit.resolved_type, explicit.top_score) == (
        implicit.state, implicit.resolved_type, implicit.top_score,
    )
    assert explicit.ledger["tie_break"] == "none"


def test_frozen_parameters_are_untouched():
    """Guard the guard: r10 must not have moved a frozen value."""
    assert tp.Q_MIN == 2
    assert tp.RHO_DEFINITIVE == 1.25


# ---------------------------------------------------------------------------
# Confined
# ---------------------------------------------------------------------------


def test_seam_is_reached_only_inside_the_ambiguity_band():
    """Behavioural proof, using an unknown name as a tripwire.

    ``get_tie_breaker`` raises on an unknown name, so passing one tells us
    exactly whether the seam was consulted. It must be consulted for an in-band
    ambiguity and NOT consulted for the other two outcomes — which is the
    ``AMBIGUOUS -> typed only`` contract, demonstrated rather than asserted.
    """
    vocab, signals = IN_BAND
    with pytest.raises(ValueError, match="unknown tie_break"):
        resolve_entity_type(vocab, signals, tie_break="ghost_strategy")

    for vocab, signals in (OUT_OF_BAND, NO_QUORUM):
        result = resolve_entity_type(vocab, signals, tie_break="ghost_strategy")
        assert result.state in ("typed", "UNKNOWN"), (
            "an outcome other than typed/UNKNOWN reached the non-ambiguous "
            "paths — the case shapes need re-siting"
        )


def test_unknown_can_never_be_rescued_by_a_tie_break():
    """The contract's sharpest edge, stated as its own test.

    Quorum failure is not a tie. If a future tie-breaker could see a
    quorum_not_met verdict it could manufacture a type from a single family,
    which is precisely the defect B1 exists to remove.
    """
    vocab, signals = NO_QUORUM
    result = resolve_entity_type(vocab, signals, tie_break="ghost_strategy")
    assert result.state == "UNKNOWN"
    assert result.abstention_reason == "quorum_not_met"


def test_tie_break_seam_is_structurally_confined_to_the_ambiguity_band():
    """AST: exactly ONE ``get_tie_breaker`` call site, inside ``decide``, and
    positioned after both early returns.

    A behavioural test cannot catch a second call site added on the UNKNOWN
    path — there is no strategy yet, so it would be inert and invisible. This
    reads the syntax tree instead.
    """
    tree = ast.parse(inspect.getsource(tp))
    call_sites = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "get_tie_breaker"
    ]
    assert len(call_sites) == 1, (
        f"expected exactly one get_tie_breaker call site, found "
        f"{len(call_sites)}. A second site breaks the AMBIGUOUS-only contract "
        "regardless of what the behavioural tests say."
    )

    decide = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "decide"
    )
    assert decide.lineno < call_sites[0].lineno <= decide.end_lineno, (
        "the tie-break call site left QuorumConsensusPolicy.decide"
    )

    # Every early ``return PolicyDecision(...)`` for UNKNOWN/consensus must come
    # BEFORE the seam, which is what makes the confinement structural.
    returns_before = [
        n.lineno for n in ast.walk(decide)
        if isinstance(n, ast.Return) and n.lineno < call_sites[0].lineno
    ]
    assert len(returns_before) >= 3, (
        f"expected the quorum-failure and consensus branches to return before "
        f"the seam; only {len(returns_before)} returns precede it"
    )
