"""Unit tests for ``kgspin_core.state_dump`` (PRD-107)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kgspin_core.state_dump import (
    ExecutionEnvelope,
    dump_envelope,
    load_envelope,
    maybe_dump_envelope,
    write_envelope,
)


@pytest.fixture
def synth_envelope_inputs(tmp_path: Path) -> dict:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "bundle.yaml").write_text("entity_types:\n  PERSON: {}\n")
    pipeline_yaml = tmp_path / "pipeline.yaml"
    pipeline_yaml.write_text("extractor: discovery_deep\n")
    return {
        "chunk_text": "Alice works at Acme. Bob leads Acme.",
        "context_window": "[5000 chars of context here]",
        "prior_pipeline_state": {"sentence_index": 0},
        "base_kg": {"entities": [], "relationships": []},
        "bundle_snapshot": {
            "bundle_path": str(bundle_dir),
            "pipeline_path": str(pipeline_yaml),
            "backend_name": "gliner",
            "main_entity": "Acme",
            "source_document": "TestDoc",
        },
    }


def test_dump_envelope_returns_all_required_fields(synth_envelope_inputs: dict) -> None:
    env = dump_envelope(**synth_envelope_inputs)
    for k in [
        "chunk_text",
        "context_window",
        "main_entity",
        "source_document",
        "bundle_path",
        "pipeline_path",
        "backend_name",
        "base_kg",
        "prior_pipeline_state",
        "bundle_yaml_sha256",
        "schema_version",
    ]:
        assert k in env, f"missing field {k}"
    assert env["schema_version"] == 1


def test_dump_envelope_computes_bundle_yaml_sha256(synth_envelope_inputs: dict) -> None:
    env = dump_envelope(**synth_envelope_inputs)
    assert env["bundle_yaml_sha256"] is not None
    assert len(env["bundle_yaml_sha256"]) == 64  # sha256 hex digest


def test_write_load_envelope_round_trip(tmp_path: Path, synth_envelope_inputs: dict) -> None:
    env = dump_envelope(**synth_envelope_inputs)
    out = tmp_path / "env.json"
    write_envelope(env, out)
    loaded = load_envelope(out)
    assert loaded == env


def test_write_envelope_uses_deterministic_json(tmp_path: Path, synth_envelope_inputs: dict) -> None:
    env = dump_envelope(**synth_envelope_inputs)
    out_a = tmp_path / "a.json"
    out_b = tmp_path / "b.json"
    write_envelope(env, out_a)
    write_envelope(env, out_b)
    assert out_a.read_bytes() == out_b.read_bytes()


def test_execution_envelope_from_dict_round_trip(synth_envelope_inputs: dict) -> None:
    env_dict = dump_envelope(**synth_envelope_inputs)
    env = ExecutionEnvelope.from_dict(env_dict)
    assert env.chunk_text == synth_envelope_inputs["chunk_text"]
    assert env.to_dict() == env_dict


def test_execution_envelope_from_dict_ignores_extra_fields(synth_envelope_inputs: dict) -> None:
    env_dict = dump_envelope(**synth_envelope_inputs)
    env_dict["unknown_future_field"] = "ignore me"
    env = ExecutionEnvelope.from_dict(env_dict)
    assert env.chunk_text == synth_envelope_inputs["chunk_text"]


def test_execution_envelope_is_frozen(synth_envelope_inputs: dict) -> None:
    env = ExecutionEnvelope.from_dict(dump_envelope(**synth_envelope_inputs))
    with pytest.raises(Exception):
        env.chunk_text = "modified"  # type: ignore[misc]


def test_dump_envelope_without_bundle_yaml(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pipeline_yaml = tmp_path / "pipeline.yaml"
    pipeline_yaml.write_text("extractor: discovery_deep\n")
    env = dump_envelope(
        chunk_text="text",
        context_window="",
        prior_pipeline_state={},
        base_kg={"entities": [], "relationships": []},
        bundle_snapshot={
            "bundle_path": str(bundle_dir),
            "pipeline_path": str(pipeline_yaml),
            "backend_name": "gliner",
            "main_entity": "X",
            "source_document": "doc",
        },
    )
    assert env["bundle_yaml_sha256"] is None


def test_maybe_dump_envelope_no_op_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KGSPIN_LOIRPS_DUMP", raising=False)
    result = maybe_dump_envelope(
        chunk_text="hi",
        main_entity="X",
        source_document="doc",
        bundle_path="/nonexistent/bundle",
        pipeline_path="/nonexistent/pipe.yaml",
        backend_name="gliner",
    )
    assert result is None


def test_maybe_dump_envelope_writes_when_env_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synth_envelope_inputs: dict
) -> None:
    dump_dir = tmp_path / "dumps"
    monkeypatch.setenv("KGSPIN_LOIRPS_DUMP", str(dump_dir))
    snap = synth_envelope_inputs["bundle_snapshot"]
    out_path = maybe_dump_envelope(
        chunk_text="Alice works at Acme.",
        main_entity=snap["main_entity"],
        source_document=snap["source_document"],
        bundle_path=snap["bundle_path"],
        pipeline_path=snap["pipeline_path"],
        backend_name=snap["backend_name"],
        context_window="ctx",
    )
    assert out_path is not None
    assert out_path.exists()
    env = json.loads(out_path.read_text())
    assert env["chunk_text"] == "Alice works at Acme."
    assert env["source_document"] == "TestDoc"


def test_maybe_dump_envelope_filename_collision_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synth_envelope_inputs: dict
) -> None:
    dump_dir = tmp_path / "dumps"
    monkeypatch.setenv("KGSPIN_LOIRPS_DUMP", str(dump_dir))
    snap = synth_envelope_inputs["bundle_snapshot"]

    def _dump(text: str) -> Path | None:
        return maybe_dump_envelope(
            chunk_text=text,
            main_entity=snap["main_entity"],
            source_document=snap["source_document"],
            bundle_path=snap["bundle_path"],
            pipeline_path=snap["pipeline_path"],
            backend_name=snap["backend_name"],
        )

    p1 = _dump("chunk text A")
    p2 = _dump("chunk text B")
    assert p1 is not None and p2 is not None
    assert p1 != p2


def test_maybe_dump_envelope_sanitizes_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synth_envelope_inputs: dict
) -> None:
    dump_dir = tmp_path / "dumps"
    monkeypatch.setenv("KGSPIN_LOIRPS_DUMP", str(dump_dir))
    snap = synth_envelope_inputs["bundle_snapshot"]
    out_path = maybe_dump_envelope(
        chunk_text="text",
        main_entity=snap["main_entity"],
        source_document="../../etc/passwd",
        bundle_path=snap["bundle_path"],
        pipeline_path=snap["pipeline_path"],
        backend_name=snap["backend_name"],
    )
    assert out_path is not None
    assert out_path.parent == dump_dir
    assert "/" not in out_path.name
    assert out_path.resolve().parent == dump_dir.resolve()


def test_maybe_dump_envelope_raises_when_env_set_but_unwritable(
    monkeypatch: pytest.MonkeyPatch, synth_envelope_inputs: dict, tmp_path: Path
) -> None:
    """ADR-042 fail-fast: when KGSPIN_LOIRPS_DUMP is set, IO failures must raise.

    Silent no-op is only allowed when the env var is UNSET — see
    VP-Eng review of .
    """
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir")
    monkeypatch.setenv("KGSPIN_LOIRPS_DUMP", str(blocker / "subdir"))
    snap = synth_envelope_inputs["bundle_snapshot"]
    with pytest.raises((OSError, FileExistsError, NotADirectoryError)):
        maybe_dump_envelope(
            chunk_text="text",
            main_entity=snap["main_entity"],
            source_document=snap["source_document"],
            bundle_path=snap["bundle_path"],
            pipeline_path=snap["pipeline_path"],
            backend_name=snap["backend_name"],
        )
