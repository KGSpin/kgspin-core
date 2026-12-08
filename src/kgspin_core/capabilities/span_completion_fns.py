"""The SPAN-COMPLETION FUNCTION ROSTER — which completion runs when a type arms the lever.

Two decisions, two
homes:

* the BUNDLE arms the lever per type (``ontology.<T>.span_completion``) — whether this type's
  surfaces may be completed at all is a domain decision;
* the PIPELINE chooses the completion FUNCTION that runs when it is armed (``admit``'s
  ``span_completion_fn`` knob) — how a surface is completed depends on what located it. A
  deterministic producer cuts spans out of the text, so a truncated span is a tokenizer artefact
  the rightward walk repairs (``extend``). An agentic producer's span is the model's adjudicated
  reading, so widening it is a deterministic heuristic over a decision already made (e.g.
  a maker widened over a product tail no entity claims); ``identity`` keeps the span
  the model gave.

One closed roster, in the shape of :mod:`kgspin_core.capabilities.sieves`: the knob's members are
these names, so a flow naming an unknown function FAILS COMPILE, and
``execution._span_completion.COMPLETION_FNS`` is checked against it at import. This module is
import-light on purpose (the capability registry and the ledger reader both read it).

THE LEDGER FIELD (additive). Every span-completion event and every candidate's
``precision_verdicts`` carry ``fn``: the function that ran. Records written before this sprint
lack it, and they were all written by ``extend`` (the only function there was), so
:func:`completion_fn_of` reads an absent field as :data:`DEFAULT_SPAN_COMPLETION_FN`. Every reader
goes through it.
"""

from __future__ import annotations

from typing import Any, Mapping, Tuple

__all__ = [
    "EXTEND",
    "IDENTITY",
    "DEFAULT_SPAN_COMPLETION_FN",
    "SPAN_COMPLETION_FNS",
    "SPAN_COMPLETION_FN_NAMES",
    "SPAN_COMPLETION_FN_FIELD",
    "completion_fn_of",
]

#: The three-phase rightward walk (capitalised run, organisational suffixes, one designator),
#: with the sibling boundary inside it. Unchanged; the default.
EXTEND = "extend"
#: Returns the span it was given: no rewrite, so no widened form reaches presentation or aliases.
IDENTITY = "identity"

#: name -> one-line summary. Adding a function is one entry here and its callable in
#: ``execution._span_completion.COMPLETION_FNS``.
SPAN_COMPLETION_FNS: Mapping[str, str] = {
    EXTEND: "extend the located span rightward through the evidence sentence (three phases, "
            "sibling boundary); for producers that cut spans out of the text",
    IDENTITY: "keep the located span as given; for producers whose span is an adjudicated "
              "reading (a model's entity list)",
}

#: The knob's members, in declaration order (default first).
SPAN_COMPLETION_FN_NAMES: Tuple[str, ...] = tuple(SPAN_COMPLETION_FNS)

#: Every flow that predates the knob ran this function, so it is both the knob's default and the
#: value an old ledger record without the field is read as.
DEFAULT_SPAN_COMPLETION_FN = EXTEND

#: The field name, on a span-completion event's ``inputs`` and on ``precision_verdicts``.
SPAN_COMPLETION_FN_FIELD = "fn"


def completion_fn_of(record: Mapping[str, Any]) -> str:
    """The completion function a record names, or the default for a record that predates it.

    ``record`` is a span-completion ledger event (the field sits in its ``inputs``), the event's
    ``inputs`` themselves, or a candidate's ``precision_verdicts``.
    """
    inputs = record.get("inputs") if isinstance(record.get("inputs"), Mapping) else record
    value = inputs.get(SPAN_COMPLETION_FN_FIELD)
    return str(value) if value else DEFAULT_SPAN_COMPLETION_FN
