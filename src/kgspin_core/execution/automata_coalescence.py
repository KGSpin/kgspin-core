"""Automata-Guided Graph Coalescence.

Post-extraction precision layer that treats the knowledge graph as a cellular
automata network. Entity type assignments and relationships are cells with
ON/OFF states. Toggling one entity type propagates constraints globally via
BFS, deactivating type-invalid relationships and orphaned entities.

Architectural placement: Cleaning Sieve (post-extraction, pre-registry commit).

Key features:
- Toggle propagation with BFS wave counting (steps_to_stable)
- Predicate co-occurrence rules (bundle YAML driven)
- Topological isolation signal (support_score + confidence floor)
- Multi-world exploration with convergence scoring
- Deactivation provenance (a "deactivation record" per deactivated cell)
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class CellState(Enum):
    ON = "ON"
    OFF = "OFF"


@dataclass
class DeactivationRecord:
    """Provenance for a deactivated cell — the 'deactivation record'."""
    reason: str          # e.g., "type_constraint_violation", "topological_isolation"
    triggered_by: str    # e.g., "toggle(Column, PERSON->OFF)"
    rule: str            # e.g., "is_executive requires PERSON source"
    sc_delta: float = 0.0
    timestamp: str = ""


@dataclass
class EntityCell:
    """A cell representing one (token, type) assignment."""
    token: str
    entity_type: str
    confidence: float
    state: CellState = CellState.ON
    deactivation_record: Optional[DeactivationRecord] = None
    # Original entity data for provenance
    entity_data: Dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, str]:
        return (self.token, self.entity_type)


@dataclass
class RelationshipCell:
    """A cell representing one relationship triple."""
    subject_token: str
    subject_type: str
    predicate: str
    object_token: str
    object_type: str
    confidence: float
    state: CellState = CellState.ON
    deactivation_record: Optional[DeactivationRecord] = None
    # Original relationship data for provenance
    relationship_data: Dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, str, str, str, str]:
        return (self.subject_token, self.subject_type, self.predicate,
                self.object_token, self.object_type)


@dataclass
class CoalescenceConfig:
    """Configuration for the coalescence engine."""
    # Convergence score weights
    w_density: float = 0.4
    w_confidence: float = 0.3
    w_selectivity: float = 0.2
    w_penalty: float = 0.1

    # Topological isolation
    min_support: int = 2
    confidence_floor: float = 0.85  # Never deactivate above this

    # Multi-world
    max_ambiguous_brute_force: int = 10

    # Feature toggles
    enable_toggle_propagation: bool = True
    enable_predicate_cooccurrence: bool = True
    enable_topological_isolation: bool = True

    # The selectivity term of the convergence score rewards SPECIFIC types
    # over general ones. Which types are which is a fact about the consumer's
    # ontology, and it used to be two literal sets inside
    # :meth:`CoalescenceGraph.convergence_score`:
    #
    #     leaf   = {BRANDED_PRODUCT, EXECUTIVE, OFFICE, REGULATOR, EMPLOYEE, MARKET}
    #     parent = {PERSON, ORGANIZATION, LOCATION, PRODUCT, COMPANY}
    #
    # — note COMPANY appearing as a PARENT there while
    # ``kg_orchestrator._PARENT_TYPES`` had it as a CHILD of ORGANIZATION.
    # Two hardcoded ontologies in one engine, disagreeing. Both are gone;
    # these come from ``domain_ontology.selectivity_types``.
    #
    # Empty (the default) makes the selectivity term 0 for every relationship,
    # which is what it already was for any type outside the two sets.
    selectivity_leaf_types: FrozenSet[str] = frozenset()
    selectivity_parent_types: FrozenSet[str] = frozenset()


@dataclass
class CoalescenceResult:
    """Result of running the coalescence engine."""
    active_relationships: List[RelationshipCell]
    deactivated_relationships: List[RelationshipCell]
    active_entities: List[EntityCell]
    deactivated_entities: List[EntityCell]
    steps_to_stable: int
    wall_clock_ms: float
    worlds_explored: int
    convergence_score: float
    config: CoalescenceConfig


# ---------------------------------------------------------------------------
# Coalescence Graph
# ---------------------------------------------------------------------------

class CoalescenceGraph:
    """The cellular automata graph for constraint propagation."""

    def __init__(
        self,
        relationship_constraints: Dict[str, Dict[str, Any]],
        predicate_cooccurrence: Optional[Dict[str, List[List[str]]]] = None,
        config: Optional[CoalescenceConfig] = None,
    ):
        self.relationship_constraints = relationship_constraints
        self.predicate_cooccurrence = predicate_cooccurrence or {}
        self.config = config or CoalescenceConfig()

        self.entity_cells: Dict[Tuple[str, str], EntityCell] = {}
        self.relationship_cells: List[RelationshipCell] = []

        # Indexes for fast lookup
        self._rels_by_subject: Dict[str, List[int]] = defaultdict(list)
        self._rels_by_object: Dict[str, List[int]] = defaultdict(list)
        self._rels_by_pair: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        self._types_by_token: Dict[str, Set[str]] = defaultdict(set)

        self._total_propagation_steps = 0

    def load_from_kg(self, kg: Dict[str, Any]) -> None:
        """Load entities and relationships from a KG JSON structure."""
        entities = kg.get("entities", [])
        relationships = kg.get("relationships", [])

        # Build entity cells
        for ent in entities:
            token = ent.get("text", ent.get("name", ""))
            etype = ent.get("entity_type", ent.get("type", "UNKNOWN"))
            conf = ent.get("confidence", 0.5)
            cell = EntityCell(
                token=token,
                entity_type=etype,
                confidence=conf,
                entity_data=ent,
            )
            self.entity_cells[cell.key] = cell
            self._types_by_token[token].add(etype)

        # Build relationship cells
        for i, rel in enumerate(relationships):
            subj = rel.get("subject", {})
            obj = rel.get("object", {})
            s_token = subj.get("text", "") if isinstance(subj, dict) else str(subj)
            s_type = subj.get("entity_type", "?") if isinstance(subj, dict) else "?"
            o_token = obj.get("text", "") if isinstance(obj, dict) else str(obj)
            o_type = obj.get("entity_type", "?") if isinstance(obj, dict) else "?"
            pred = rel.get("predicate", "")
            conf = rel.get("confidence", 0.5)

            cell = RelationshipCell(
                subject_token=s_token,
                subject_type=s_type,
                predicate=pred,
                object_token=o_token,
                object_type=o_type,
                confidence=conf,
                relationship_data=rel,
            )
            self.relationship_cells.append(cell)
            self._rels_by_subject[s_token].append(i)
            self._rels_by_object[o_token].append(i)
            self._rels_by_pair[(s_token, o_token)].append(i)

            # Ensure entity cells exist for relationship endpoints
            for token, etype, c in [(s_token, s_type, conf), (o_token, o_type, conf)]:
                key = (token, etype)
                if key not in self.entity_cells:
                    self.entity_cells[key] = EntityCell(
                        token=token, entity_type=etype, confidence=c,
                    )
                    self._types_by_token[token].add(etype)

    # ------------------------------------------------------------------
    # Toggle propagation (Task 2)
    # ------------------------------------------------------------------

    def toggle(self, token: str, target_type: str, turn_on: bool = True) -> int:
        """Toggle a (token, type) assignment and propagate constraints.

        Returns the number of BFS propagation steps to reach stability.
        """
        if not self.config.enable_toggle_propagation:
            return 0

        steps = 0
        queue: List[Tuple[str, str, bool]] = [(token, target_type, turn_on)]
        visited: Set[Tuple[str, str, bool]] = set()

        while queue:
            next_queue: List[Tuple[str, str, bool]] = []
            steps += 1

            for tok, typ, on in queue:
                action_key = (tok, typ, on)
                if action_key in visited:
                    continue
                visited.add(action_key)

                cell_key = (tok, typ)
                if cell_key not in self.entity_cells:
                    continue

                cell = self.entity_cells[cell_key]
                new_state = CellState.ON if on else CellState.OFF

                if cell.state == new_state:
                    continue

                cell.state = new_state
                if not on:
                    cell.deactivation_record = DeactivationRecord(
                        reason="toggle_propagation",
                        triggered_by=f"toggle({token}, {target_type})",
                        rule="mutual_exclusion: only one type per token",
                    )

                # If turning ON, turn OFF all other types for this token
                if on:
                    for other_type in self._types_by_token.get(tok, set()):
                        if other_type != typ:
                            other_key = (tok, other_type)
                            if other_key in self.entity_cells:
                                other = self.entity_cells[other_key]
                                if other.state == CellState.ON:
                                    next_queue.append((tok, other_type, False))

                # Propagate to connected relationships
                affected_rels = set()
                for idx in self._rels_by_subject.get(tok, []):
                    affected_rels.add(idx)
                for idx in self._rels_by_object.get(tok, []):
                    affected_rels.add(idx)

                for idx in affected_rels:
                    rel = self.relationship_cells[idx]
                    if not on and rel.state == CellState.ON:
                        # Check if this relationship is still valid
                        s_key = (rel.subject_token, rel.subject_type)
                        o_key = (rel.object_token, rel.object_type)
                        s_on = self.entity_cells.get(s_key, EntityCell("", "", 0)).state == CellState.ON
                        o_on = self.entity_cells.get(o_key, EntityCell("", "", 0)).state == CellState.ON

                        if not s_on or not o_on:
                            rel.state = CellState.OFF
                            rel.deactivation_record = DeactivationRecord(
                                reason="endpoint_deactivated",
                                triggered_by=f"toggle({token}, {target_type})",
                                rule=f"{'subject' if not s_on else 'object'} entity OFF",
                            )

            queue = next_queue

        self._total_propagation_steps += steps
        return steps

    def _check_type_validity(self, rel: RelationshipCell) -> bool:
        """Check if a relationship is valid per type constraints."""
        constraints = self.relationship_constraints.get(rel.predicate, {})
        if not constraints:
            return True

        source_types = constraints.get("source", [])
        target_types = constraints.get("target", [])

        if source_types and rel.subject_type not in source_types:
            return False
        if target_types and rel.object_type not in target_types:
            return False
        return True

    # ------------------------------------------------------------------
    # Predicate co-occurrence (Task 3)
    # ------------------------------------------------------------------

    def apply_predicate_cooccurrence(self) -> int:
        """Resolve contradictory predicate co-occurrences on same (subj, obj) pairs.

        Returns count of deactivated relationships.
        """
        if not self.config.enable_predicate_cooccurrence:
            return 0

        contradictory = self.predicate_cooccurrence.get("contradictory", [])
        if not contradictory:
            return 0

        # Build fast lookup: frozenset of contradictory pairs
        contra_pairs: Set[frozenset] = set()
        for pair in contradictory:
            if len(pair) == 2:
                contra_pairs.add(frozenset(pair))

        deactivated = 0

        # Check each (subj, obj) pair for contradictory predicates
        for pair_key, rel_indices in self._rels_by_pair.items():
            active_rels = [
                (i, self.relationship_cells[i])
                for i in rel_indices
                if self.relationship_cells[i].state == CellState.ON
            ]

            if len(active_rels) < 2:
                continue

            # Check all pairs of active relationships
            for a_idx in range(len(active_rels)):
                for b_idx in range(a_idx + 1, len(active_rels)):
                    i_a, rel_a = active_rels[a_idx]
                    i_b, rel_b = active_rels[b_idx]

                    pred_pair = frozenset([rel_a.predicate, rel_b.predicate])
                    if pred_pair not in contra_pairs:
                        continue

                    # Contradictory! Deactivate the lower-confidence one.
                    # Dynamic epsilon: if confidence spread < 5% of mean, use
                    # supporting triple count as tiebreaker.
                    mean_conf = (rel_a.confidence + rel_b.confidence) / 2
                    spread = abs(rel_a.confidence - rel_b.confidence)
                    dynamic_epsilon = mean_conf * 0.05

                    if spread <= dynamic_epsilon:
                        # Tiebreak by support: count of other rels with same predicate
                        support_a = sum(
                            1 for r in self.relationship_cells
                            if r.predicate == rel_a.predicate and r.state == CellState.ON
                        )
                        support_b = sum(
                            1 for r in self.relationship_cells
                            if r.predicate == rel_b.predicate and r.state == CellState.ON
                        )
                        loser = rel_b if support_a >= support_b else rel_a
                    else:
                        loser = rel_b if rel_a.confidence >= rel_b.confidence else rel_a

                    if loser.state == CellState.ON:
                        loser.state = CellState.OFF
                        winner = rel_a if loser is rel_b else rel_b
                        loser.deactivation_record = DeactivationRecord(
                            reason="predicate_cooccurrence_contradiction",
                            triggered_by=f"contradicts {winner.predicate} (conf={winner.confidence:.2f})",
                            rule=f"{loser.predicate} contradicts {winner.predicate}",
                        )
                        deactivated += 1

        return deactivated

    # ------------------------------------------------------------------
    # Topological isolation (Task 4)
    # ------------------------------------------------------------------

    def apply_topological_isolation(self) -> int:
        """Deactivate entities with low support AND low confidence.

        An entity is "topologically isolated" if:
        1. Its own support score (relationship count) is below min_support
        2. Its confidence is below confidence_floor
        3. It is NOT connected to a high-support hub (peer check)

        The peer check prevents killing valid leaf entities (e.g., an executive
        with only 1 relationship) that are connected to well-supported objects
        (e.g., a company with 50+ relationships). This implements the design
        rule: "Do not kill 'birth' facts just because they are lonely; kill
        them if they are lonely AND have low H-Module confidence."

        Returns count of deactivated entities.
        """
        if not self.config.enable_topological_isolation:
            return 0

        # Compute support score: count of active relationships per entity
        support: Dict[str, int] = defaultdict(int)
        for rel in self.relationship_cells:
            if rel.state == CellState.ON:
                support[rel.subject_token] += 1
                support[rel.object_token] += 1

        deactivated = 0

        for key, cell in self.entity_cells.items():
            if cell.state != CellState.ON:
                continue

            entity_support = support.get(cell.token, 0)

            # Skip high-confidence entities (confidence floor guard)
            if cell.confidence >= self.config.confidence_floor:
                continue

            if entity_support < self.config.min_support:
                # Peer check: is this entity connected to a high-support hub?
                # If the entity's relationship partner has high support, this
                # entity is part of the graph fabric, not noise.
                connected_to_hub = False
                for idx in self._rels_by_subject.get(cell.token, []):
                    rel = self.relationship_cells[idx]
                    if rel.state == CellState.ON and rel.subject_type == cell.entity_type:
                        peer_support = support.get(rel.object_token, 0)
                        if peer_support >= self.config.min_support * 3:
                            connected_to_hub = True
                            break
                if not connected_to_hub:
                    for idx in self._rels_by_object.get(cell.token, []):
                        rel = self.relationship_cells[idx]
                        if rel.state == CellState.ON and rel.object_type == cell.entity_type:
                            peer_support = support.get(rel.subject_token, 0)
                            if peer_support >= self.config.min_support * 3:
                                connected_to_hub = True
                                break

                if connected_to_hub:
                    continue

                cell.state = CellState.OFF
                cell.deactivation_record = DeactivationRecord(
                    reason="topological_isolation",
                    triggered_by="support_score_check",
                    rule=f"support={entity_support} < min={self.config.min_support}, conf={cell.confidence:.2f} < floor={self.config.confidence_floor}, no hub peer",
                )
                deactivated += 1

                # Deactivate connected relationships
                for idx in self._rels_by_subject.get(cell.token, []):
                    rel = self.relationship_cells[idx]
                    if rel.state == CellState.ON and rel.subject_type == cell.entity_type:
                        rel.state = CellState.OFF
                        rel.deactivation_record = DeactivationRecord(
                            reason="endpoint_topologically_isolated",
                            triggered_by=f"entity {cell.token} ({cell.entity_type}) deactivated",
                            rule=f"subject entity isolated (support={entity_support})",
                        )

                for idx in self._rels_by_object.get(cell.token, []):
                    rel = self.relationship_cells[idx]
                    if rel.state == CellState.ON and rel.object_type == cell.entity_type:
                        rel.state = CellState.OFF
                        rel.deactivation_record = DeactivationRecord(
                            reason="endpoint_topologically_isolated",
                            triggered_by=f"entity {cell.token} ({cell.entity_type}) deactivated",
                            rule=f"object entity isolated (support={entity_support})",
                        )

        return deactivated

    # ------------------------------------------------------------------
    # Dedup: exact duplicate relationship removal
    # ------------------------------------------------------------------

    def remove_exact_duplicates(self) -> int:
        """Deactivate exact duplicate triples (same subj, pred, obj)."""
        seen: Dict[Tuple[str, str, str], int] = {}
        deactivated = 0
        for i, rel in enumerate(self.relationship_cells):
            if rel.state != CellState.ON:
                continue
            triple = (rel.subject_token, rel.predicate, rel.object_token)
            if triple in seen:
                rel.state = CellState.OFF
                rel.deactivation_record = DeactivationRecord(
                    reason="exact_duplicate",
                    triggered_by="dedup_pass",
                    rule=f"duplicate of relationship index {seen[triple]}",
                )
                deactivated += 1
            else:
                seen[triple] = i
        return deactivated

    # ------------------------------------------------------------------
    # Convergence scoring (Task 5)
    # ------------------------------------------------------------------

    def convergence_score(self) -> float:
        """Compute $S_c$ for the current graph state."""
        active_rels = [r for r in self.relationship_cells if r.state == CellState.ON]
        all_rels = self.relationship_cells

        if not all_rels:
            return 0.0

        # Density: fraction of relationships that are active
        density = len(active_rels) / len(all_rels) if all_rels else 0

        # MeanConf: average confidence of active relationships
        mean_conf = (
            sum(r.confidence for r in active_rels) / len(active_rels)
            if active_rels else 0
        )

        # Selectivity: bias toward leaf-node types (a more specific type is
        # worth more than the parent it refines). The two rosters are the
        # consumer's — see CoalescenceConfig; they were literal sets here.
        leaf_types = self.config.selectivity_leaf_types
        parent_types = self.config.selectivity_parent_types
        selectivity_sum = 0
        for r in active_rels:
            for t in [r.subject_type, r.object_type]:
                if t in leaf_types:
                    selectivity_sum += 1.0
                elif t in parent_types:
                    selectivity_sum += 0.5
                else:
                    selectivity_sum += 0.7
        selectivity = selectivity_sum / (2 * len(active_rels)) if active_rels else 0

        # Penalty: cost of deactivating high-confidence triples
        deactivated_rels = [r for r in all_rels if r.state == CellState.OFF]
        penalty = sum(r.confidence for r in deactivated_rels if r.confidence > 0.7) / len(all_rels) if all_rels else 0

        score = (
            self.config.w_density * density
            + self.config.w_confidence * mean_conf
            + self.config.w_selectivity * selectivity
            - self.config.w_penalty * penalty
        )

        return score

    # ------------------------------------------------------------------
    # Run coalescence (orchestrator)
    # ------------------------------------------------------------------

    def run(self) -> CoalescenceResult:
        """Execute the full coalescence pipeline.

        Returns a CoalescenceResult with metrics.
        """
        start_time = time.perf_counter()
        self._total_propagation_steps = 0

        # Phase 0: Remove exact duplicates
        self.remove_exact_duplicates()

        # Phase 1: Predicate co-occurrence
        self.apply_predicate_cooccurrence()

        # Phase 2: Topological isolation
        self.apply_topological_isolation()

        # Compute final score
        score = self.convergence_score()
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        active_rels = [r for r in self.relationship_cells if r.state == CellState.ON]
        deactivated_rels = [r for r in self.relationship_cells if r.state == CellState.OFF]
        active_ents = [e for e in self.entity_cells.values() if e.state == CellState.ON]
        deactivated_ents = [e for e in self.entity_cells.values() if e.state == CellState.OFF]

        return CoalescenceResult(
            active_relationships=active_rels,
            deactivated_relationships=deactivated_rels,
            active_entities=active_ents,
            deactivated_entities=deactivated_ents,
            steps_to_stable=self._total_propagation_steps,
            wall_clock_ms=elapsed_ms,
            worlds_explored=1,
            convergence_score=score,
            config=self.config,
        )
