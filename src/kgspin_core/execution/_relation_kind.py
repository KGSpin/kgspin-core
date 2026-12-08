"""``relationships.<REL>.relation_kind`` on EVERY emitted edge (F11).

WHAT WAS WRONG
--------------
F11 (``30c492ee6``) read the declared field in ONE producer — the anchor binder,
``bind_relationships`` — and the capability registry wrote "stamped on every
emitted edge". Twelve producers form edges; one stamped. The trigger rule and
its type-signature / list-unit / enumeration arms (discovery), the H-module,
GLiREL, the span claim, the possessive fixed point, the compound and officer-
table formations and the agentic schema all emitted edges of a predicate that
declares its kind, and every one of them left the engine without saying it.

THE FIX
-------
The stamp is applied where every producer's edges meet: ``admit``, which every
registered flow ends in (deterministic and agentic alike). The anchor binder
keeps its own stamp — its per-hit event names the sentence — and ``admit``
stamps whatever reached it unstamped. A thirteenth producer is covered without
being touched, which is the reason ``admit`` adjudicates ``rel_evidence_source``
and ``rel_confidence_floor`` too.

ONE INDEX, BUILT ONCE. ``relation_kind_index`` reads the artifact's predicates
a single time per step; the edge loops do a dict lookup per edge, never a scan
of the relationships block.

No new field, no default: a predicate that declares no ``relation_kind`` is
absent from the index and its edges carry none. Core names no kind.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, MutableMapping, Optional

#: The edge key the kind is stamped on — the field's own YAML name.
RELATION_KIND = "relation_kind"


def relation_kind_index(bundle: Any) -> Dict[str, str]:
    """``{predicate: declared relation_kind}`` for every predicate that declares one.

    Read once per step. A predicate declaring none is absent, so a lookup
    miss and an undeclared field are the same answer.
    """
    index: Dict[str, str] = {}
    for name, rel in bundle.relationships.items():
        kind = rel.relation_kind
        if kind is not None:
            index[str(name)] = kind
    return index


def stamp_relation_kind(rel: MutableMapping[str, Any],
                        index: Mapping[str, str]) -> Optional[str]:
    """Stamp the predicate's declared kind on ``rel``; return what was stamped.

    ``None`` when the edge already carries a kind (its producer stamped it)
    or the predicate declares none. O(1).
    """
    if RELATION_KIND in rel:
        return None
    kind = index.get(str(rel.get("predicate") or ""))
    if kind is None:
        return None
    rel[RELATION_KIND] = kind
    return kind
