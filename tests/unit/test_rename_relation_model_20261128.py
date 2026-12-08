"""The step and event names that said "glirel" are relation-model names .

relex became the relation model of record (59cd86f6), so ``enrich_glirel`` / ``glirel_enrichment`` named one of
two backends. The rename is total: no alias and no fallback. An old step id in a flow is refused at compile,
naming the new one. What IS the GLiREL backend (``tools/glirel_tool.py``, ``relation_model.backend: glirel``, its
``glirel_score_threshold`` record, the ``glirel`` extra) keeps its name.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.mechanisms import MECHANISMS
from kgspin_core.execution import _rule_provenance as rp
from kgspin_core.execution.rejection_codes import RejectionCode
from kgspin_core.flow.compiler import RENAMED_STEPS, FlowCompileError, compile_flow_file

ROOT = Path(__file__).resolve().parents[2]


FAN_OUT_DEEP = ROOT / "tests/fixtures/flows/v63/fan_out_deep.FLOW-v6.3.yaml"


def test_the_old_step_id_is_refused_naming_the_new_one(tmp_path):
    """A ratified flow written with the old id (fan_out_deep composes the step) is refused at compile."""
    text = FAN_OUT_DEEP.read_text().replace("step: enrich_relation_model", "step: enrich_glirel")
    assert "step: enrich_glirel" in text
    old = tmp_path / "fan_out_deep.FLOW-v6.3.yaml"
    old.write_text(text)
    with pytest.raises(FlowCompileError) as exc:
        compile_flow_file(old)
    msg = str(exc.value)
    assert "'enrich_glirel'" in msg and "'enrich_relation_model'" in msg and "no alias" in msg


def test_the_new_step_id_is_a_capability_and_the_old_one_is_not():
    assert "enrich_relation_model" in CAPABILITIES
    assert "enrich_glirel" not in CAPABILITIES
    assert RENAMED_STEPS == {"enrich_glirel": "enrich_relation_model"}


def test_the_mechanism_is_renamed_and_the_backend_record_keeps_its_name():
    names = set(MECHANISMS)
    assert "relation_model_enrichment" in names and "glirel_enrichment" not in names
    # the GLiREL backend's own internal-threshold record (census #73) names the backend: kept
    assert "glirel_score_threshold" in names
    assert "relation_model_enrichment" in CAPABILITIES["enrich_relation_model"].mechanisms


def test_the_fan_out_source_label_is_relation_model():
    assert rp.FORMATION_STEP_BY_SOURCE["relation_model"] == "enrich_relation_model"
    assert "glirel" not in rp.FORMATION_STEP_BY_SOURCE
    assert "relation_model" in rp.MODEL_SOURCES and "glirel" not in rp.MODEL_SOURCES
    assert rp.RELATION_MODEL_SOURCES == frozenset({"hmodule", "relation_model"})
    text = (ROOT / "src/kgspin_core/flow/spine_bindings.py").read_text()
    assert 'source="relation_model",' in text and 'source="glirel"' not in text


def test_reason_codes_and_view_names_are_renamed():
    values = {c.value for c in RejectionCode}
    assert {"relation_model_predict_failed", "relation_model_returned_empty"} <= values
    assert not {v for v in values if v.startswith("glirel_")}
    from kgspin_core.flow.native_bundle import NativeBundle
    assert hasattr(NativeBundle, "relation_model_labels") and not hasattr(NativeBundle, "glirel_labels")


def test_no_old_name_survives_in_src_outside_the_refusal_table():
    old = ("enrich_glirel", "glirel_enrichment", "_glirel_propose", "glirel_labels", "glirel_model_labels",
           "glirel_predict_failed", "glirel_returned_empty")
    hits = []
    for p in (ROOT / "src/kgspin_core").rglob("*.py"):
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if any(o in line for o in old) and "RENAMED_STEPS" not in line and p.name != "glirel_tool.py":
                hits.append(f"{p.relative_to(ROOT)}:{n}")
    assert not hits, hits
