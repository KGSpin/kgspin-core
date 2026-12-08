"""BUG-785 option 3 (ruling 2) — a cell named by its COMPILED path
resolves to the steps that read it.

The tuner's eligibility read names a family cell the way the compiled artifact does
(``evidence_weights.<T>.embedded_master.value``). The field-step map is keyed by the
YAML paths the views read (``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.evidence_weights``),
so the compiled name matched nothing and every family cell read ``steps=[]``.
``touched_steps`` now reads it through the generated ``COMPILED_TO_YAML`` rows.
Type names here are invented.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kgspin_core.replay.fields import FIELD_STEP_MAP, VALUE, Delta, touched_steps

_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def fmap():
    return json.loads((_ROOT / FIELD_STEP_MAP).read_text())


def _steps(path, fmap, segments=None):
    segs = tuple(segments or path.split("."))
    return sorted(touched_steps([Delta(path, VALUE, segs)], fmap))


@pytest.mark.parametrize("family", ["embedded_master", "gliner", "seat_prior"])
def test_a_compiled_cell_path_reads_like_its_yaml_path(fmap, family):
    compiled = _steps(f"evidence_weights.PROBE_TYPE.{family}.value", fmap)
    yaml = _steps(f"ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.evidence_weights.{family}.value", fmap)
    assert compiled and compiled == yaml


def test_the_embedded_master_cell_is_read_where_votes_are_calibrated(fmap):
    steps = _steps("evidence_weights.PROBE_TYPE.embedded_master.value", fmap)
    # ADR-106 Amendment 4: the one collapse reads it; `re_observe` is a ledgered no-op
    assert "observe_type" in set(steps)


def test_a_narrowed_cell_keeps_its_narrow_seam(fmap):
    # `role` is read at one more declared seam than an ordinary family cell
    role = set(_steps("evidence_weights.PROBE_TYPE.role.value", fmap))
    other = set(_steps("evidence_weights.PROBE_TYPE.embedded_master.value", fmap))
    assert other <= role


def test_yaml_and_unrelated_paths_are_unchanged():
    from kgspin_core.replay.fields import _compiled_to_yaml_segments as tr
    for path in ("ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.evidence_weights.gliner",
                 "relationships.<REL_NAME>.embedded_master", "embedded_master_factors.naked_bound",
                 "evidence_weights_basis", "evidence_weights.<DOMAIN_TYPE>.gliner"):
        assert tr(path.split(".")) == path.split(".")
    assert tr("ontology.effective_lists.PROBE_TYPE.stoplist".split(".")) == \
        ["ontology", "<SPACY_TYPE>", "<DOMAIN_TYPE>", "stoplist"]
