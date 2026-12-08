"""ONE enforcer for a model's extraction reply: it REFUSES, it never coerces.

Always on: an entity type must be declared, a predicate must be declared, and
each member of a relationship must fit its seat, where a declared child type
fits a seat that names its parent. Optional filters, each a toggle:

* ``self_reference_type`` — accept a member emitted under this type when its
  text is a declared self-reference token (the ``emit`` mode); any other
  member claiming the type is refused. Off (``None``) = the type is simply
  undeclared and refused like any other.
* ``value_types`` — types the caller treats as values, not graph nodes; a
  member claiming one is refused. Injected by the caller, empty by default:
  the engine names no type.
* ``stoplist`` — refuse a member whose whole surface is a stoplist token the
  bundle declares for the type it claims.
* ``evidence_in_source`` — refuse a relationship whose quoted evidence is not
  in the text it was extracted from.

Every check returns a :class:`Refusal` (or ``None``); the caller ledgers it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Collection, FrozenSet, Mapping, Optional, Sequence

__all__ = ["EnforcerConfig", "Refusal", "Enforcer"]


@dataclass(frozen=True)
class EnforcerConfig:
    self_reference_type: Optional[str] = None
    value_types: FrozenSet[str] = frozenset()
    stoplist: bool = False
    evidence_in_source: bool = False


@dataclass(frozen=True)
class Refusal:
    kind: str          # entity_type / predicate / seat / self_reference / value_type / stoplist / evidence
    reason: str
    detail: Mapping[str, Any] = field(default_factory=dict)


def _norm(text: str) -> str:
    return " ".join(str(text or "").lower().split())


class Enforcer:
    """The vocabulary of one bundle, with the toggles in force.

    ``types`` and ``seats`` are the compiled ontology's type names and each
    predicate's ``(subject_types, object_types)``; ``parent_of`` maps a type to
    its parent tier. ``stoplists`` maps a type to its whole-surface stoplist
    tokens and ``self_reference`` lists the declared self-reference tokens.
    """

    def __init__(self, *, types: Collection[str], seats: Mapping[str, tuple],
                 parent_of: Mapping[str, str], config: EnforcerConfig = EnforcerConfig(),
                 stoplists: Optional[Mapping[str, Collection[str]]] = None,
                 self_reference: Sequence[str] = (),
                 self_reference_sensitive: Sequence[str] = ()) -> None:
        self.types = frozenset(types)
        self.seats = dict(seats)
        self.parent_of = dict(parent_of)
        self.config = config
        self._stop = {t: {_norm(x) for x in toks} for t, toks in (stoplists or {}).items()}
        self._self_ref = {_norm(t) for t in self_reference if str(t).strip()}
        # BUG-979: a `case: sensitive` token is a self-reference only as WRITTEN; with none, today's set test
        from kgspin_core.execution._self_reference_case import declared_test
        self._is_self_ref = (declared_test(self_reference, self_reference_sensitive, _norm)
                             if any(str(t).strip() for t in self_reference_sensitive)
                             else (lambda text: _norm(text) in self._self_ref))

    # -- entities ------------------------------------------------------------
    def is_self_reference(self, text: str, type_name: str) -> bool:
        cfg = self.config
        return bool(cfg.self_reference_type) and type_name == cfg.self_reference_type \
            and self._is_self_ref(text)

    def check_entity(self, text: str, type_name: str) -> Optional[Refusal]:
        cfg = self.config
        if cfg.self_reference_type and type_name == cfg.self_reference_type:
            if self._is_self_ref(text):
                return None
            return Refusal("self_reference",
                           f"{text!r} emitted as {type_name!r} but is not a declared self-reference "
                           f"token — refused, not coerced", {"surface": text, "entity_type": type_name})
        if type_name in cfg.value_types:
            return Refusal("value_type", f"{text!r} typed {type_name!r}: a value type, not a graph node",
                           {"surface": text, "entity_type": type_name})
        if type_name not in self.types:
            return Refusal("entity_type",
                           f"{text!r} typed {type_name!r} by the model: not in the compiled ontology "
                           f"({sorted(self.types)}) — refused, not coerced",
                           {"surface": text, "entity_type": type_name})
        if cfg.stoplist and _norm(text) in self._stop.get(type_name, ()):
            return Refusal("stoplist", f"{text!r} is a declared stoplist surface for {type_name!r}",
                           {"surface": text, "entity_type": type_name})
        return None

    # -- relationships -------------------------------------------------------
    def fits(self, type_name: str, allowed: Sequence[str]) -> bool:
        if not allowed or type_name in allowed:
            return True
        if self.config.self_reference_type and type_name == self.config.self_reference_type:
            return True   # resolved by the caller to the protagonist, whose seat it then takes
        return self.parent_of.get(type_name) in allowed

    def check_predicate(self, predicate: str) -> Optional[Refusal]:
        if predicate not in self.seats:
            return Refusal("predicate", f"predicate {predicate!r} from the model is not in the compiled "
                                        f"roster ({sorted(self.seats)}) — refused", {"predicate": predicate})
        return None

    def check_seats(self, predicate: str, subject_type: str, object_type: str) -> Optional[Refusal]:
        source, target = self.seats[predicate]
        if not self.fits(subject_type, source) or not self.fits(object_type, target):
            return Refusal("seat", f"{predicate!r} seats {subject_type!r} -> {object_type!r}; the roster "
                                   f"declares {list(source)} -> {list(target)} — refused",
                           {"predicate": predicate, "subject_type": subject_type, "object_type": object_type})
        return None

    def check_evidence(self, evidence: str, source_text: str) -> Optional[Refusal]:
        if not self.config.evidence_in_source or not evidence:
            return None
        if _norm(evidence) not in _norm(source_text):
            return Refusal("evidence", "the quoted evidence is not in the text it was extracted from",
                           {"evidence": evidence[:200]})
        return None
