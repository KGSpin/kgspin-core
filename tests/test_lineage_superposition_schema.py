"""Task 1 schema tests for the superposition lineage.

Covers the new AmbiguousActorCandidate dataclass and the
Relationship.ambiguous_actor_pool optional field, including the VP Eng
CRITICAL mandate that to_dict() MUST omit the key entirely when the
field is None (no payload bloat on the standard extraction path).
"""

from kgspin_core.models.lineage import (
    AmbiguousActorCandidate,
    Entity,
    Evidence,
    ExtractionMethod,
    Relationship,
)


def _make_entity(text: str, entity_type: str = "PERSON") -> Entity:
    ev = Evidence(
        source_document="doc.txt",
        chunk_id="c0",
        sentence_index=0,
        sentence_text="She acquired Xilinx.",
    )
    return Entity(
        id="",
        text=text,
        normalized_text=text.lower(),
        entity_type=entity_type,
        confidence=0.9,
        evidence=ev,
        extraction_method=ExtractionMethod.FAN_OUT,
    )


def _make_relationship(pool=None) -> Relationship:
    subj = _make_entity("She")
    obj = _make_entity("Xilinx", "ORGANIZATION")
    ev = Evidence(
        source_document="doc.txt",
        chunk_id="c0",
        sentence_index=0,
        sentence_text="She acquired Xilinx.",
    )
    return Relationship(
        id="",
        subject=subj,
        predicate="acquired",
        object=obj,
        confidence=0.8,
        evidence=ev,
        extraction_method=ExtractionMethod.FAN_OUT,
        ambiguous_actor_pool=pool,
    )


def test_ambiguous_actor_candidate_dataclass_defaults():
    cand = AmbiguousActorCandidate(
        surface_text="Dr. Smith",
        confidence=0.8,
        origin="seed_anchor",
        distance_tokens=12,
    )
    assert cand.entity_id is None
    assert cand.rationale == ""


def test_ambiguous_actor_candidate_to_dict_omits_optional_fields():
    cand = AmbiguousActorCandidate(
        surface_text="John Doe",
        confidence=0.3,
        origin="local_proper_noun",
        distance_tokens=40,
    )
    d = cand.to_dict()
    assert "entity_id" not in d
    assert "rationale" not in d
    assert d["surface_text"] == "John Doe"
    assert d["confidence"] == 0.3
    assert d["origin"] == "local_proper_noun"
    assert d["distance_tokens"] == 40


def test_ambiguous_actor_candidate_round_trip():
    cand = AmbiguousActorCandidate(
        surface_text="Dr. Smith",
        confidence=0.7,
        origin="seed_anchor",
        distance_tokens=8,
        entity_id="ent-abc123",
        rationale="Distance=8, seed match",
    )
    d = cand.to_dict()
    restored = AmbiguousActorCandidate.from_dict(d)
    assert restored == cand


def test_relationship_schema_backwards_compat_omits_null_pool():
    """VP Eng CRITICAL: to_dict() must NOT emit the key when null."""
    rel = _make_relationship(pool=None)
    d = rel.to_dict()
    assert "ambiguous_actor_pool" not in d, (
        "Null ambiguous_actor_pool must be omitted from the serialized payload"
    )


def test_relationship_with_populated_pool_serializes():
    pool = [
        AmbiguousActorCandidate(
            surface_text="Lina Ro",
            confidence=0.7,
            origin="seed_anchor",
            distance_tokens=10,
        ),
        AmbiguousActorCandidate(
            surface_text="Mark Papermaster",
            confidence=0.4,
            origin="local_proper_noun",
            distance_tokens=30,
        ),
    ]
    rel = _make_relationship(pool=pool)
    d = rel.to_dict()
    assert "ambiguous_actor_pool" in d
    assert len(d["ambiguous_actor_pool"]) == 2
    assert d["ambiguous_actor_pool"][0]["surface_text"] == "Lina Ro"


def test_relationship_pool_defaults_to_none():
    rel = _make_relationship()
    assert rel.ambiguous_actor_pool is None
