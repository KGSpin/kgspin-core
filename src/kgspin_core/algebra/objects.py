"""The object a verdict is about -- candidate plus its marker array.

Deliberately thin.  The engine's rich candidate types live in
``kgspin_core.execution``; this is the minimum the ALGEBRA needs, so that the
algebra can be tested and reasoned about without dragging in a document model.
Convergence works in this direction: the algebra gets a narrow object, and the
two legacy engines' candidate types adapt to it, rather than the algebra growing
a union of both.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.observation import Verdict

__all__ = ["TypedObject"]


@dataclass
class TypedObject:
    """One object under typing: an identity, a marker array, a current verdict."""

    object_id: str
    markers: MarkerArray = field(default_factory=MarkerArray)
    verdict: Optional[Verdict] = None
    #: Anything the surrounding pipeline carries (surface, spans, section).
    #: The algebra never reads it -- a resolution policy that could look at the
    #: text would be a typing technique wearing a policy's name.
    attributes: Mapping[str, Any] = field(default_factory=dict)

    @property
    def generation(self) -> int:
        return 0 if self.verdict is None else self.verdict.generation

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "markers": self.markers.to_ledger(),
            "verdict": None if self.verdict is None else self.verdict.to_ledger(),
        }
