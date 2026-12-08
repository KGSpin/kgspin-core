"""R5 -- decorator names and legal attachment shapes.

R5 asks for two things: the names, and "whether 'pipeline' is legal per
decorator".  The second half is the interesting one -- ``decorates: pipeline``
means "everywhere", and a feature that has no meaning applied to the whole flow
must not be able to say it.

The pipeline schema's decorator block:

    decorates:  a step name, tag, list of either, or "pipeline"
    disposition: wired | {excluded: reason}
    priority:   ordering among stacked decorators on one target

DISPOSITION IS NOT OPTIONAL and ``excluded`` must carry a reason: "Every feature
either occupies a flow position or names its attachment point -- no bare
toggles."  An excluded decorator still names a REAL target; the exclusion is a
recorded decision about a live attachment point, not a way to name a dead one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

__all__ = [
    "DecoratorSpec",
    "DECORATORS",
    "PIPELINE_TARGET",
    "DISPOSITION_WIRED",
    "DISPOSITION_EXCLUDED",
    "is_decorator",
]

#: The literal that means "the whole flow" in a ``decorates:`` field.
PIPELINE_TARGET = "pipeline"

DISPOSITION_WIRED = "wired"
DISPOSITION_EXCLUDED = "excluded"


@dataclass(frozen=True)
class DecoratorSpec:
    name: str
    summary: str
    provenance: str
    #: R5's explicit question: may this decorator name ``pipeline``?
    pipeline_target_legal: bool
    #: Kinds a decorator may wrap when it names a step or tag.  Empty means "any
    #: step" -- used by pipeline-wide features that may ALSO be narrowed.
    step_targets_legal: bool = True


DECORATORS: Mapping[str, DecoratorSpec] = {
    "provenance_stamping": DecoratorSpec(
        name="provenance_stamping",
        summary=(
            "Stamps derivation provenance onto everything a step emits.  "
            "Flow-wide by nature: provenance that covered only some steps would "
            "produce a ledger with silent holes."
        ),
        provenance=(
            "All eight ratified flows declare it as "
            "``decorates: pipeline, disposition: wired``."
        ),
        pipeline_target_legal=True,
    ),
    "assertion_semantics": DecoratorSpec(
        name="assertion_semantics",
        summary=(
            "Applies assertion/negation semantics at relationship binding.  "
            "Attaches to the binding position only -- 'assertion semantics' "
            "applied to layout preprocessing or to admission has no referent."
        ),
        provenance=(
            "Six ratified flows declare it as ``decorates: [bind_relationships]`` "
            "with ``disposition: {excluded: \"no demonstrated output effect\"}``. "
            "In the discovery family that target resolves through the TAG "
            "``bind_relationships`` carried by extract_relationships_{lmodule,"
            "hmodule}, not through a step of that name -- which is why the "
            "schema admits tags as targets."
        ),
        pipeline_target_legal=False,
    ),
}


def is_decorator(name: str) -> bool:
    return name in DECORATORS
