"""LOIRPS synthetic-state core-dump format.

Promotion of the replay harness into
reusable infrastructure. An ``ExecutionEnvelope`` captures everything a
fresh-interpreter ``discovery_deep`` (or any other registered extractor)
needs to reproduce a chunk's extraction bit-identically at 4-dp
confidence — the guarantee the tier-2 validation experiment established.

The dump format is deterministic JSON (sorted keys, no pickle) so the
artifact can survive a kgspin-core release boundary as long as the
bundle and pipeline configs do — ``bundle_yaml_sha256`` is included as
the version anchor.

Public API
----------
- :class:`ExecutionEnvelope` — frozen dataclass describing one envelope.
- :func:`dump_envelope`      — build an envelope dict from raw fields.
- :func:`write_envelope`     — write an envelope dict to disk.
- :func:`load_envelope`      — read an envelope dict from disk.
  (``replay_envelope`` was deleted with the legacy dispatch table —
  see the note above ``maybe_dump_envelope``.)
- :func:`maybe_dump_envelope` — env-gated production hook; no-op unless
  ``KGSPIN_LOIRPS_DUMP`` points at a writable directory.

Out of scope (Phase B):
- Mounting envelopes inside any LOIRPS implementation.
- Compression / archival lifecycle.
- Cross-machine portability (the envelope references bundle/pipeline
  by path, not by inlined bytes).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
import hashlib
import json
import os


_SCHEMA_VERSION = 1
_DUMP_ENV_VAR = "KGSPIN_LOIRPS_DUMP"


@dataclass(frozen=True)
class ExecutionEnvelope:
    """Immutable record of one chunk's extraction execution context."""

    chunk_text: str
    context_window: str
    main_entity: str
    source_document: str
    bundle_path: str
    pipeline_path: str
    backend_name: str
    base_kg: Dict[str, Any] = field(default_factory=lambda: {"entities": [], "relationships": []})
    prior_pipeline_state: Dict[str, Any] = field(default_factory=dict)
    bundle_yaml_sha256: Optional[str] = None
    schema_version: int = _SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExecutionEnvelope":
        return cls(**{k: data[k] for k in data if k in cls.__dataclass_fields__})


def _sha256_bundle_yaml(bundle_path: Path) -> Optional[str]:
    if not str(bundle_path) or str(bundle_path) == ".":
        return None
    yaml_path = bundle_path / "bundle.yaml"
    if not yaml_path.exists():
        return None
    return hashlib.sha256(yaml_path.read_bytes()).hexdigest()


def dump_envelope(
    chunk_text: str,
    context_window: str,
    prior_pipeline_state: Dict[str, Any],
    base_kg: Dict[str, Any],
    bundle_snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """Build an envelope dict from the five conceptual fields of the format.

    ``bundle_snapshot`` carries the bundle/pipeline/backend identity:

    - ``bundle_path``    (str) — compiled bundle directory.
    - ``pipeline_path``  (str) — pipeline YAML.
    - ``backend_name``   (str) — backend selector (e.g. ``"gliner"``).
    - ``main_entity``    (str) — coref-map seed.
    - ``source_document`` (str) — provenance label.

    The bundle YAML sha256 is computed if ``bundle.yaml`` exists under
    ``bundle_path`` so the envelope carries a config-version anchor.
    """
    bundle_path = Path(bundle_snapshot["bundle_path"])
    envelope = ExecutionEnvelope(
        chunk_text=chunk_text,
        context_window=context_window,
        main_entity=bundle_snapshot["main_entity"],
        source_document=bundle_snapshot["source_document"],
        bundle_path=str(bundle_path),
        pipeline_path=str(bundle_snapshot["pipeline_path"]),
        backend_name=bundle_snapshot["backend_name"],
        base_kg=base_kg if base_kg is not None else {"entities": [], "relationships": []},
        prior_pipeline_state=prior_pipeline_state if prior_pipeline_state is not None else {},
        bundle_yaml_sha256=_sha256_bundle_yaml(bundle_path),
    )
    return envelope.to_dict()


def write_envelope(envelope: Dict[str, Any], path: Path) -> Path:
    """Write an envelope dict to ``path`` as deterministic JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(envelope, indent=2, sort_keys=True))
    return path


def load_envelope(path: Path) -> Dict[str, Any]:
    """Read an envelope JSON file from disk."""
    return json.loads(Path(path).read_text())



def maybe_dump_envelope(
    chunk_text: str,
    main_entity: str,
    source_document: str,
    *,
    bundle_path: str,
    pipeline_path: str,
    backend_name: str,
    context_window: str = "",
    base_kg: Optional[Dict[str, Any]] = None,
    prior_pipeline_state: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """Opt-in production hook: dump an envelope if ``KGSPIN_LOIRPS_DUMP`` is set.

    Returns the dump path on a write, ``None`` when the env var is unset.

    Fail-fast: when the env var IS set, the caller has
    issued a directive; IO errors during directory creation or file
    write propagate as ``OSError`` rather than silently no-op. Silent
    returns are ONLY permitted on the env-var-unset path.
    """
    dump_dir_str = os.environ.get(_DUMP_ENV_VAR)
    if not dump_dir_str:
        return None
    dump_dir = Path(dump_dir_str)
    dump_dir.mkdir(parents=True, exist_ok=True)
    envelope = dump_envelope(
        chunk_text=chunk_text,
        context_window=context_window,
        prior_pipeline_state=prior_pipeline_state or {},
        base_kg=base_kg or {"entities": [], "relationships": []},
        bundle_snapshot={
            "bundle_path": bundle_path,
            "pipeline_path": pipeline_path,
            "backend_name": backend_name,
            "main_entity": main_entity,
            "source_document": source_document,
        },
    )
    digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16]
    safe_doc = "".join(c if c.isalnum() or c in "._-" else "_" for c in source_document)[:64]
    out = dump_dir / f"{safe_doc}__{digest}.envelope.json"
    return write_envelope(envelope, out)
