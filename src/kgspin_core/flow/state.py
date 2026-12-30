"""The wire a flow's steps pass artifacts along.

One dict, keyed by the registry's DATA KINDS.  Not a rich pipeline object: the
registry's I/O contracts are stated in kinds, so the runtime state is stated in
kinds too, and a mismatch between what a step declared and what it produced is
checkable without a translation layer in between.

``objects`` is the exception, and it earns it: the typed objects are addressed
by id from several kinds (``entity_candidate`` holds them, ``evidence_marker``
lands on them, ``type_verdict`` is read off them), so they live in one place and
the wire holds references.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional

from kgspin_core.algebra.attribution import AttributionRecord
from kgspin_core.algebra.ledger import MechanismEvent, SignalLedger
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.capabilities.data_kinds import DATA_KINDS
from kgspin_core.provenance.models_ran import ModelsRan

__all__ = ["FlowState", "UnknownKindError"]


class UnknownKindError(KeyError):
    """A handler emitted or asked for a data kind the registry does not declare."""


@dataclass
class FlowState:
    """Everything a running flow has produced so far."""

    #: kind -> the items on the wire for that kind.
    wire: Dict[str, List[Any]] = field(default_factory=dict)
    #: object_id -> TypedObject.  The typing substrate.
    objects: Dict[str, TypedObject] = field(default_factory=dict)
    #: THE SIGNAL LEDGER (WORKS-DEFINITION Amendment 1) -- part 3, the mechanism
    #: events, plus the run trace.  Parts 1 and 2 (marker arrays and verdicts)
    #: live on the objects, which is where they belong: they are per-object, and
    #: copying them into a second structure is how "never destroyed" turns into
    #: "never destroyed in one of the two copies".
    signals: SignalLedger = field(default_factory=SignalLedger)
    #: The MENTION-level list index
    #: (``execution/_co_member``): ``"<sentence>:<doc start>"`` -> ``list_id``.
    #: On the mention, never on the entity. Plain JSON; carried by the state
    #: export (1.3.0) and by ``resume_from_state``. (The co-member EDGES are not
    #: held here: they ride on the wire, tagged.)
    mention_lists: Dict[str, Any] = field(default_factory=dict)
    #: Each admitted decision's full
    #: dependent-events list, keyed by its content address (the ``chain_digest.sha256`` its
    #: ``decision_payload`` carries; kept off the graph for output size). Written at
    #: ``admit``; part of :meth:`signal_ledger`, never of the graph.
    decision_chains: Dict[str, List[List[str]]] = field(default_factory=dict)
    #: Dropped-label vote: every DROPPED model label carried to the vote, as
    #: ``{model, label, target, span (document), text}``. Empty unless an artifact declares a `model_label_drop` row.
    model_label_spans: List[Dict[str, Any]] = field(default_factory=list)
    #: The detector votes cast on a PART of a compound name, each with the name-core span it was cast on: no whole's
    #: evidence, and the part's own when the readings are chosen (``spine_bindings._choose_readings``). Plain JSON.
    part_votes: List[Dict[str, Any]] = field(default_factory=list)
    #: EXPERIMENTAL: the document's mentions record (interface ``kgspin.mentions.v0-experimental``, JSON form), set at
    #: ``admit`` only when the bundle switches it on. Its own record: never part of the graph or the extract.
    mentions_record: Optional[Dict[str, Any]] = None
    #: The models that ran, each written at its first use.
    models_ran: ModelsRan = field(default_factory=ModelsRan)

    def put(self, kind: str, items: Iterable[Any]) -> List[Any]:
        _check(kind)
        bucket = self.wire.setdefault(kind, [])
        added = list(items)
        bucket.extend(added)
        return added

    def replace(self, kind: str, items: Iterable[Any]) -> List[Any]:
        """REWRITE a kind's bucket — the shape a FILTERING step needs.

        ``put`` appends, which is right for a PRODUCER and wrong for a step
        whose whole job is to remove. ``sieve_relationships`` is the first such
        step: it judges relationship candidates other steps formed, and a
        refusal it could only append to would leave the refused candidate on the
        wire for ``admit`` to read — a ledger recording a refusal the graph did
        not honour.

        IN PLACE, not a reassignment. ``get`` hands back the live bucket, so a
        handler that took its reference before this call must see the same list
        afterwards; rebinding ``self.wire[kind]`` would leave that handler
        reading the pre-sieve set while everything else read the post-sieve one.
        """
        _check(kind)
        bucket = self.wire.setdefault(kind, [])
        bucket[:] = list(items)
        return bucket

    def get(self, kind: str) -> List[Any]:
        _check(kind)
        return self.wire.get(kind, [])

    def one(self, kind: str) -> Any:
        """The single item of an ``EXACTLY_ONE`` kind."""
        items = self.get(kind)
        if len(items) != 1:
            raise ValueError(
                f"expected exactly one {kind!r} on the wire, found {len(items)}"
            )
        return items[0]

    def has(self, kind: str) -> bool:
        _check(kind)
        return bool(self.wire.get(kind))

    def emitted(self, kind: str) -> bool:
        """A producer PUT this kind, even if it put nothing.

        ``has`` answers "is there anything on the wire"; it cannot tell a kind no
        step produces from a kind a step produced empty. Those are two states:
        ``fan_window`` undeclared (no anchor windows exist) and ``fan_window``
        declared on a document with zero anchors (windows exist, none here).
        """
        _check(kind)
        return kind in self.wire

    def object(self, object_id: str) -> TypedObject:
        return self.objects[object_id]

    def register(self, obj: TypedObject) -> TypedObject:
        if obj.object_id in self.objects:
            raise ValueError(f"object {obj.object_id!r} is already registered")
        self.objects[obj.object_id] = obj
        return obj

    def record(self, entry: Mapping[str, Any]) -> None:
        """Add a run-trace note (timings, emission counts, decorator stamps)."""
        self.signals.note(entry)

    def emit(self, event: MechanismEvent) -> MechanismEvent:
        """Add a mechanism event (R10).  Typed, so a name cannot drift."""
        return self.signals.record(event)

    # -- the verbose entry-attribution stream ----------------------------

    @property
    def verbose(self) -> bool:
        """Is this run at the verbose logging level?

        Every attribution site GUARDS ON THIS FIRST, before assembling a single
        argument.  That is the whole cost model: at default level a producer
        does one boolean read per decision and allocates nothing, so the flag
        cannot show up as a latency or a memory difference between the two
        levels -- which is half of what output invariance means in practice.
        """
        return self.signals.attributions.enabled

    def attribute(self, step: Any, producer: str, decision: str, reason: str,
                  **fields: Any) -> Optional[AttributionRecord]:
        """Record one producer decision about one candidate edge.

        ``step`` takes a CompiledStep or a plain name, so a probe driving a
        binding by hand records the same shape the executor does.
        """
        name = getattr(getattr(step, "capability", None), "name", None) or str(step)
        return self.signals.attributions.record(
            name, producer, decision, reason, **fields)

    @property
    def ledger(self) -> List[Dict[str, Any]]:
        """The run trace, under its former name.  Read-only."""
        return self.signals.trace

    def signal_ledger(self) -> Dict[str, Any]:
        """The whole three-part record, as the T2 probes read it."""
        return {
            "marker_arrays": {
                oid: obj.markers.to_ledger() for oid, obj in self.objects.items()
            },
            "verdicts": {
                oid: (None if obj.verdict is None else obj.verdict.to_ledger())
                for oid, obj in self.objects.items()
            },
            "mechanism_events": [e.to_ledger() for e in self.signals.events],
            # Part 4, non-contract: empty at default level, and carrying its own
            # level so "no attributions" and "not asked for any" stay different
            # answers.
            "attributions": self.signals.attributions.to_ledger(),
            # the decision record's dependent-events lists, by content address (additive)
            "decision_chains": {k: [list(c) for c in v] for k, v in sorted(self.decision_chains.items())},
            # Part 5: what the silent / count-only mechanisms withheld.
            # Its own key: never inside mechanism_events, whose count is an output field.
            # NOT the wire data kind "suppression_record" (capabilities/data_kinds.py), which is
            # the suppressed_entity_registry step's end-of-flow (surface, type) entry held in
            # this FlowState's data store via put("suppression_record", ...). This key holds
            # LEDGER PART 5 records (algebra.ledger.SuppressionRecord, ``_record:
            # suppression_record``). Same name, different layers.
            "suppression_records": [r.to_ledger() for r in self.signals.suppressions],
        }


def _check(kind: str) -> None:
    if kind not in DATA_KINDS:
        raise UnknownKindError(
            f"undeclared data kind {kind!r}; the registry declares "
            f"{sorted(DATA_KINDS)}"
        )
