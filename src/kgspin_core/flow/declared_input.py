"""The seam where a step SAYS which declared value it consumed.

## The failure this closes

Contract 1.3 (``provenance/ledger_contract.py``) says a mechanism event that
consumed a bundle or a policy input must name it: ``bundle_key`` or
``policy_key``, plus ``value_used``. The contract landed; its adoption did not
reach every seam. The consequence is not a crash — it is a **confident wrong
answer** to the question the fleet now promotes and retires fields on.

The fleet's rule is that the proof of a field is a ledger event on a
REAL EXTRACT. Where the ledger does not name the key, a field the engine read on
every run of every filing is indistinguishable from one nothing has ever
touched, and the rule then retires it. The corpus-yield census measured
exactly that: ``chunk_text`` emitted ``inputs: {chunks: 116, max_chars: 4000,
overlap: 200}`` — the flow's own declared values, right there in the event, with
no ``policy_key`` — and the trigger-fire matrix reported all seven such
coordinates DARK-ON-REAL-FILINGS.

## Why a mechanism of its own rather than more fields on the gates

Two reasons, and the first is arithmetic. ``input_provenance()`` admits exactly
ONE key per event, because a value claiming two homes is the conflict the
placement rule refuses. ``dominance_test`` consumes two coordinates
(``dominance.test`` and ``dominance.threshold``); ``chunk_text``'s boundary
event consumes two. There is no way to name both on one event without breaking
the contract's own rule.

The second is granularity. A flow-declared value is a RUN CONSTANT: it does not
vary per candidate, per sentence or per edge. Stamping it onto every gate event
would multiply one fact by the population the gate ran over, and the question a
tuning run actually asks of it — *which runs used quorum 2?* — is answered once per
step per run. The gate events stay joinable to the run, and the run says what it
ran under.

So: ``declared_input``, emitted AT THE POINT OF CONSUMPTION, once per step
execution per coordinate.

## What ``applied`` means here, and why there is no unconditional sweep

``applied`` means the handler READ the value on this run. It is emitted from the
consumption site, never from a sweep over the flow's declared block — a sweep
would report every declared coordinate as consumed, including ones the handler
never reads, which is the declared-and-inert state this whole family of bugs is
about. A coordinate the flow declares and the handler does not read produces NO
event here, and ``tests/flow/test_ledger_input_provenance.py`` is what turns
that silence into a failing test rather than a field that quietly goes dark.

``no_op`` is available for a handler that reached the read and found the value
did not apply on this document.
"""

from __future__ import annotations

from typing import Any, Optional

from kgspin_core.algebra.ledger import event

__all__ = ["DECLARED_INPUT", "declared_input"]

#: The mechanism name, as one constant, so the emitter, the registry check and
#: the contract test cannot drift on a string literal.
DECLARED_INPUT = "declared_input"


def declared_input(state: Any, step: Any, *, value_used: Any, reason: str,
                   policy_key: Optional[str] = None,
                   bundle_key: Optional[str] = None,
                   outcome: str = "applied", **extra: Any) -> None:
    """Record that ``step`` consumed one declared coordinate, and what it said.

    Exactly one of ``policy_key`` (a flow step's declared value) or
    ``bundle_key`` (a domain artifact key path) — ``input_provenance`` enforces
    it, and the refusal is deliberate: naming both would claim one value has two
    homes, naming neither leaves the value in the prose, which is the state 1.3
    replaces.
    """
    from kgspin_core.provenance.ledger_contract import input_provenance

    state.emit(event(
        step.capability.name, DECLARED_INPUT, outcome, reason,
        **input_provenance(policy_key=policy_key, bundle_key=bundle_key,
                           value_used=value_used),
        **extra,
    ))
