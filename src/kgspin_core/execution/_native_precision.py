"""F1 — where the precision levers read their configuration, after the re-home.

row **F1**. ONE module, because the failure
this row exists to fix was a config home nothing read.

THE HISTORY, WHICH IS THE ARGUMENT
------------------------------------
The D1 diagnosis (2026-08-07) measured the two dominant relationship-precision
losses on the corpus of record — R1 fragments at 274/640 and R4 generic
endpoints at 245/640 — and five levers were BUILT on 2026-08-08 to answer them.
They were then **never enabled**, and the reason is structural rather than a
missed to-do: their config home was
``entity_constraints.precision_pass.<block>``, a LEGACY compiled-bundle
key path. On the v6.3 flow engine ``NativeBundle.__getattr__`` raises, so a
the defaulted ``entity_constraints`` read on the native path takes its
default — ``{}`` — every single time. Five levers, four master gates, and every
one of them read ``False`` on the engine we ship, forever, silently.

That is why F1 is a WIRING row and not a tuning row, and why the legacy read is
DELETED rather than kept as a fallback: a fallback would leave a second home
that answers on one path and not the other, which is exactly the state that
made a measured, built, reviewed set of levers inert for a month.

THE NEW HOME, AND WHY IT IS SHAPED THIS WAY
---------------------------------------------
``ontology.<T>.span_completion``      — per TYPE.      Entity side, at ``admit``.
``relationships.<REL>.precision``     — per PREDICATE. Edge side, at ``bind_relationships``.

Per type and per predicate, where the legacy home was per BUNDLE. That is the
substantive gain and not a cosmetic one: completing ``Tensor`` to ``Tensor
Processing Unit`` is right for an offering and wrong for a surname, and an
inverted-cue guard that is right for ``licensed_from`` is wrong for
``competes_with``. One global switch could only ever be correct for one of
them, which is a second reason nobody turned it on.

**THE ORDER IS PRESERVED**, and it is load-bearing:

  1. span completion (a REWRITE — before anything judges the surface),
  2. the malformed refusal (decidable on the completed surface alone),
  3. the generic-endpoint sieve,
  4. the citation-shape sieve (cheap and closed).

The licensing-cue clause window refuses no pair: it lowers what one reading is worth at admission.

``_precision_levers.apply_levers`` still owns that order. This module owns only
WHERE THE BLOCKS COME FROM, so the two concerns cannot drift into each other.

ABSENT ⇒ UNARMED ⇒ BYTE-IDENTICAL (AC-6 arm C). Every accessor returns an empty
mapping for an artifact with no v6.3.2 blocks, every gate then reads ``False``,
and the engine does precisely what it did before this sprint.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

__all__ = [
    "HARD_BOUNDARY_CHARS",
    "PRECISION_BLOCKS",
    "SIEVE_BLOCKS",
    "SPAN_COMPLETION_KEY",
    "bundle_key_for_span_completion",
    "bundle_key_for_precision",
    "edge_precision_block",
    "span_completion_for_type",
    "span_completion_block",
    "any_edge_lever_enabled",
]

#: The three sub-blocks ``relationships.<REL>.precision`` may carry, in the
#: order the levers run. Declared as data so the ACTS probe and the
#: declared-vs-wired contract can enumerate them without importing the levers.
PRECISION_BLOCKS: tuple = (
    "generic_endpoint_sieve",
    "citation_shape_sieve",
    "licensing_cue",
)

#: The sub-blocks that refuse a pair at the edge sieves. ``licensing_cue`` is not one: it is judged per reading at
#: admission (``flow/_reading_worth``).
SIEVE_BLOCKS: tuple = ("generic_endpoint_sieve", "citation_shape_sieve")

#: The per-type entity-side key, as the schema spells it.
SPAN_COMPLETION_KEY = "span_completion"

#: Punctuation that always ENDS A CLAUSE. A comma is deliberately absent, and so
#: is the hyphen (legitimate inside a name: ``Bristol-Myers``). ONE home for the
#: two levers that ask where a clause ends — the licensing-cue clause window and
#: span completion — so they cannot answer differently. Punctuation is
#: a tokenization fact and stays in core (pack ``list_delimiters`` governance).
HARD_BOUNDARY_CHARS = ";:—–"


def bundle_key_for_span_completion(type_name: Optional[str]) -> str:
    """The contract-1.3 ``bundle_key`` for an entity-side lever event."""
    return f"ontology.{type_name or '<type>'}.{SPAN_COMPLETION_KEY}"


def bundle_key_for_precision(predicate: Optional[str], block: str) -> str:
    """The contract-1.3 ``bundle_key`` for an edge-side lever event."""
    return (f"relationships.{predicate}.precision.{block}" if predicate
            else "relationships")


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def span_completion_for_type(bundle: Any, type_name: Optional[str]) -> bool:
    """Is span completion armed for this candidate's settled type?

    A candidate with no settled type answers ``False``. That is deliberate and
    is the conservative direction: span completion REWRITES a surface, and
    rewriting on the strength of a type nobody has decided yet would put the
    completed form into every downstream comparison — identity, dedupe,
    alias registration — on evidence that has not been adjudicated.
    """
    if not type_name:
        return False
    spec = bundle.ontology.get(type_name)
    block = spec.span_completion if spec is not None else None
    return bool((block or {}).get("enabled", False))


def span_completion_block(bundle: Any, type_name: Optional[str]) -> Mapping[str, Any]:
    """The per-type span-completion block: arming AND the lever's parameters.

    ``{}`` for a type that declares nothing, which is what an unarmed lever
    reads — every gate is ``block.get("enabled", False)``, so an artifact with
    no blocks, a type with none, and an explicitly disabled type all converge
    on the same answer without a special case for any of them.
    """
    if not type_name:
        return {}
    spec = bundle.ontology.get(type_name)
    return _mapping(spec.span_completion if spec is not None else None)


def edge_precision_block(bundle: Any, predicate: Optional[str],
                         block: str) -> Mapping[str, Any]:
    """One sub-block of ``relationships.<REL>.precision``, or ``{}``.

    ``{}`` is what an unarmed lever reads, and every lever's master gate is
    ``block.get("enabled", False)`` — so an artifact with no ``precision``
    block, a predicate with none, or a predicate whose block omits this lever
    all converge on the same unarmed answer without any of them needing a
    special case.
    """
    if not predicate:
        return {}
    rel = bundle.relationships.get(predicate)
    return _mapping(_mapping(rel.precision if rel is not None else None).get(block))


def any_edge_lever_enabled(bundle: Any, predicate: Optional[str]) -> bool:
    """Fast path: does this predicate arm ANY edge lever?

    The seams call this before assembling policies. On an artifact with no
    ``precision`` blocks it is one attribute read and one ``.get``, which is
    what keeps "the levers exist" from costing anything on a run that does not
    use them.
    """
    return any(
        bool(edge_precision_block(bundle, predicate, block).get("enabled", False))
        for block in SIEVE_BLOCKS
    )
