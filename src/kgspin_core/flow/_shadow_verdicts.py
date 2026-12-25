"""Whether each endpoint of an edge settles in its seat's types on its own evidence, recorded and never applied.

One record per step (``shadow_independence``), one item per edge: the type each endpoint settles in without the votes
relationships and lists cast (``NOT_OWN_EVIDENCE``), and whether its seat takes that type. It refuses nothing, changes no
value and is read by nothing (the ledger's part 5: no sequence number, no event count, outside every decision's chain).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from kgspin_core.flow import _formations as _FM

INDEPENDENCE = "shadow_independence"


def _sb() -> Any:
    from kgspin_core.flow import spine_bindings
    return spine_bindings


def shadow(state: Any, step: Any, ctx: Any, rels: Sequence[Dict[str, Any]]) -> None:
    """Record what the judgment would decide on ``rels``."""
    sb = _sb()
    bundle = sb._bundle(ctx)
    keys = list(dict.fromkeys((str(r.get("subject")), str(r.get("predicate")), str(r.get("object")))
                              for r in rels if r.get(_FM.FORMATIONS_KEY)))
    if not keys:
        return
    independent = _independent(state, ctx, step, {i for k in keys for i in (k[0], k[2])})
    items: List[Dict[str, Any]] = []
    for key in keys:
        settled, sides = _seat_independence(sb._rel_seats(bundle, key[1]), key, independent)
        items.append({"predicate": key[1], "subject": key[0], "object": key[2], "seats": sides,
                      "would": "kept" if settled else "refused"})
    state.signals.suppress(step.capability.name, INDEPENDENCE, "recorded, not applied: each edge's endpoints on the "
                           "evidence no relationship and no list cast", items, outcome="no_op")


def _independent(state: Any, ctx: Any, step: Any, who: set) -> Dict[str, Tuple[str, float]]:
    """Per endpoint identity, the type its own evidence settles (``_possessive_independent_types``)."""
    sb = _sb()
    own = [o for o in state.get("entity_candidate") if sb.identity_of(o) in who]
    return sb._possessive_independent_types(SimpleNamespace(get=lambda _port: own), ctx, step)


def _seat_independence(seats: Mapping[str, Any], key: Tuple[str, str, str], independent: Mapping[str, Tuple[str, float]]
                       ) -> Tuple[bool, Dict[str, Any]]:
    sides = {}
    for seat, who in (("subject", key[0]), ("object", key[2])):
        own = independent.get(who)
        types = list(seats[f"{seat}_types"])
        sides[seat] = {"types": types, "independent": list(own) if own else None,
                       "settled": own is not None and own[0] in types}
    return all(s["settled"] for s in sides.values()), sides


__all__: Sequence[str] = ("INDEPENDENCE", "shadow")
