"""Within a document one identity key has exactly one admitted entity and one type verdict.

Every birth path keys a candidate by its identity and the flow state refuses a second object on one id, so this
holds by construction; ``admit`` makes it a checked contract on what ships (``_record_identities``): two admitted
entities on one identity key refuse the run as an engine defect, and every admitted entity gets one
``identity_record`` event naming its key, its mention counts, its first mentions (in document offsets) and the
sources of the votes its verdict counted.
"""
import pytest

from kgspin_core.algebra.calibration import BOOTSTRAP, CalibratedMarker, CalibrationBasis
from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import STATE_TYPED, Verdict
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.executor import ExecutionError
from kgspin_core.flow.state import FlowState

_STEP = CompiledStep(0, CAPABILITIES["admit"], (), {})


def _vote(family, source_id, type_name, mass):
    return CalibratedMarker(marker=EvidenceMarker(source_id=source_id, family=family, type_name=type_name,
                                                  raw_score=mass),
                            calibrated=mass, basis=CalibrationBasis.SCALAR_ONE_BIN, basis_ref="test",
                            lineage=BOOTSTRAP)


def _entity(name, spans, votes=(), **attrs):
    obj = TypedObject(object_id=f"default:{name.lower()}", markers=MarkerArray(),
                      attributes={"surface": name, "all_spans": list(spans), **attrs})
    if votes:
        t = votes[0].type_name
        obj.verdict = Verdict(state=STATE_TYPED, type_name=t, reason="test", dominance=None, dominance_test="none",
                              active_families=tuple(sorted({v.family for v in votes})),
                              distribution=((t, 1.0),), universe=((t, 1.0),), locked=False, counted=tuple(votes))
    return obj


def _records(state):
    return [e for e in state.signals.events if e.mechanism == sb.IDENTITY_RECORD]


def test_one_record_per_admitted_entity_names_its_key_mentions_and_sources():
    state = FlowState()
    lorem = _entity("Lorem Corporation", [(0, 17), (40, 57), (80, 97)],
                    votes=(_vote("gliner", "gliner", "COMPANY", 0.6), _vote("spacy", "spacy", "COMPANY", 0.3)))
    ipsum = _entity("Ipsum Corporation", [(20, 37)])
    sb._record_identities(state, _STEP, [lorem, ipsum])
    first, second = _records(state)
    assert first.outcome == "applied"
    assert first.inputs["identity_key"] == "default:lorem corporation"
    assert first.inputs["mentions"] == [[0, 17], [40, 57], [80, 97]] and first.inputs["mention_count"] == 3
    assert first.inputs["sources"] == [{"family": "gliner", "source_id": "gliner", "type": "COMPANY"},
                                       {"family": "spacy", "source_id": "spacy", "type": "COMPANY"}]
    assert first.inputs["verdict"] == "typed:COMPANY"
    assert second.inputs["identity_key"] == "default:ipsum corporation"
    assert second.inputs["sources"] == [] and second.inputs["verdict"] == "unobserved"


def test_one_source_voting_on_every_occurrence_is_one_source():
    state = FlowState()
    votes = tuple(_vote("gliner", "gliner", "COMPANY", 0.6) for _ in range(4))
    lorem = _entity("Lorem Corporation", [(0, 17), (20, 37), (40, 57), (60, 77)], votes=votes)
    sb._record_identities(state, _STEP, [lorem])
    (record,) = _records(state)
    assert record.inputs["sources"] == [{"family": "gliner", "source_id": "gliner", "type": "COMPANY"}]


def test_mentions_are_document_offsets_and_inserted_text_is_counted_not_listed():
    # the layout pass inserted two blocks: [10, 30) and [50, 60); layout offsets after a block shift back by its length
    state = FlowState()
    state.put("layout_document", [{"inserted_blocks": [[10, 30], [50, 60]]}])
    lorem = _entity("Lorem Corporation", [(0, 5), (12, 17), (35, 40), (70, 75)])
    sb._record_identities(state, _STEP, [lorem])
    (record,) = _records(state)
    assert record.inputs["mentions"] == [[0, 5], [15, 20], [40, 45]]
    assert record.inputs["mention_count"] == 3 and record.inputs["inserted_mention_count"] == 1


def test_the_record_lists_the_first_ten_mentions_and_counts_them_all():
    state = FlowState()
    lorem = _entity("Lorem Corporation", [(i * 20, i * 20 + 17) for i in range(25)])
    sb._record_identities(state, _STEP, [lorem])
    (record,) = _records(state)
    assert record.inputs["mention_count"] == 25
    assert record.inputs["mentions"] == [[i * 20, i * 20 + 17] for i in range(10)]


def test_two_admitted_entities_on_one_identity_key_refuse_the_run():
    # A FAKED collision. Every birth path registers its object through the flow state, which refuses a second object
    # on one id, so no real path reaches this; `admit` never admits a mention carrying a resolution (it is vetoed as
    # a mention, not an entity). The second object here is exactly such an alias, handed to the check directly,
    # because it is the one object whose identity key differs from its own id.
    state = FlowState()
    lorem = _entity("Lorem Corporation", [(0, 17)])
    alias = _entity("Lorem", [(30, 35)], **{sb.RESOLVES_TO: "default:lorem corporation"})
    with pytest.raises(ExecutionError, match="identity key"):
        sb._record_identities(state, _STEP, [lorem, alias])
    assert _records(state) == []


def test_no_admitted_entity_no_record():
    state = FlowState()
    sb._record_identities(state, _STEP, [])
    assert _records(state) == []


def test_admit_declares_the_mechanism():
    assert sb.IDENTITY_RECORD in CAPABILITIES["admit"].mechanisms
