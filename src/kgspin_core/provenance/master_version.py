"""The run's MASTER VERSION, taken in and checked, never invented.

The master version is the 64-hex snapshot id of a named master snapshot
(``kgspin_interface.master_snapshot``: ``MasterSnapshot`` / ``master_snapshot_id``).
Per R54/R60 the id includes the stoplist hash, so a baseline snapshot and a
stoplist-candidate snapshot carry different ids, and the id is the ONLY master key
fleet-wide. Core reads it from two places:

* the master pack document's top-level ``master_version`` (written by the tuning workflow,
  R68a), and
* an optional snapshot manifest (``--master-snapshot <manifest.json>``), which core
  verifies by recomputing its id with ``master_snapshot_id``.

Refusals (all exit 2 at the runner, before the first document):

* ``master_version_invalid`` — the value fails ``master_version_problem`` (``@current``
  or any ``@`` pointer, a non-hex or truncated digest, a banned sentinel);
* ``contract_violation`` / ``master_snapshot_id_mismatch`` — the manifest's stated id
  does not recompute (``master_snapshot_malformed`` when it does not validate at all);
* ``contract_violation`` / ``master_version_disagrees`` — pack and manifest name
  different snapshots.

Core never computes a master version from parts and never defaults one: a run with
neither source has none, and every carrier omits the field.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

__all__ = ["MASTER_VERSION_INVALID", "CONTRACT_VIOLATION", "SNAPSHOT_ID_MISMATCH",
           "VERSION_DISAGREES", "SNAPSHOT_MALFORMED", "MasterVersionRefused", "MasterSnapshotRef",
           "master_version_refusal", "load_master_snapshot", "resolve_master_version"]

MASTER_VERSION_INVALID = "master_version_invalid"
CONTRACT_VIOLATION = "contract_violation"
SNAPSHOT_ID_MISMATCH = "master_snapshot_id_mismatch"
VERSION_DISAGREES = "master_version_disagrees"
SNAPSHOT_MALFORMED = "master_snapshot_malformed"


class MasterVersionRefused(ValueError):
    """A master version core will not record. ``reason`` is the named refusal;
    ``detail`` the specific string under ``contract_violation``."""

    def __init__(self, reason: str, message: str, *, detail: Optional[str] = None) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}: {message}" if detail else f"{reason}: {message}")


@dataclass(frozen=True)
class MasterSnapshotRef:
    """What core keeps of a verified manifest: its id and the stoplist hash it covers."""

    path: str
    snapshot_id: str
    stoplist_hash: Optional[str]


def master_version_refusal(value: Any) -> Optional[str]:
    """The interface's single validator (``master_version_problem``): None when ``value``
    is a valid snapshot id, else the reason it is not."""
    from kgspin_interface.master_snapshot import master_version_problem
    return master_version_problem(value)


def _check(value: Any, where: str) -> str:
    problem = master_version_refusal(value)
    if problem is not None:
        raise MasterVersionRefused(MASTER_VERSION_INVALID, f"{where}: {value!r}: {problem}")
    return str(value)


def load_master_snapshot(path: Any) -> MasterSnapshotRef:
    """Read and verify a ``MasterSnapshot`` manifest; its id must recompute."""
    from kgspin_interface.master_snapshot import MasterSnapshot, master_snapshot_id
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MasterVersionRefused(CONTRACT_VIOLATION, f"--master-snapshot {p}: cannot be read "
                                   f"as JSON ({exc})", detail=SNAPSHOT_ID_MISMATCH) from None
    stated = raw.get("snapshot_id") if isinstance(raw, Mapping) else None
    if stated is not None:
        _check(stated, f"--master-snapshot {p} snapshot_id")
    from kgspin_interface.exceptions import UnknownFormatVersion
    refused = (ValueError, TypeError, UnknownFormatVersion)   # pydantic.ValidationError is a ValueError
    try:
        manifest = MasterSnapshot.model_validate(raw)
    except refused as exc:   # the id did not recompute, or the manifest's shape is wrong
        body = {k: v for k, v in raw.items() if k != "snapshot_id"} if isinstance(raw, Mapping) else {}
        try:
            recomputed = MasterSnapshot.seal(**body).snapshot_id
        except refused:      # the body itself does not validate: malformed, not an id mismatch
            recomputed = None
        if recomputed is not None:
            raise MasterVersionRefused(
                CONTRACT_VIOLATION, f"--master-snapshot {p}: states id {stated}, the manifest "
                f"recomputes to {recomputed}", detail=SNAPSHOT_ID_MISMATCH) from None
        raise MasterVersionRefused(
            CONTRACT_VIOLATION, f"--master-snapshot {p}: the manifest does not validate "
            f"({str(exc).splitlines()[0] if str(exc) else type(exc).__name__})",
            detail=SNAPSHOT_MALFORMED) from None
    computed = master_snapshot_id(manifest)
    stated = getattr(manifest, "snapshot_id", None) or stated
    if stated is not None and stated != computed:
        raise MasterVersionRefused(
            CONTRACT_VIOLATION, f"--master-snapshot {p}: states id {stated}, recomputes to "
            f"{computed}", detail=SNAPSHOT_ID_MISMATCH)
    _check(computed, f"--master-snapshot {p}")
    return MasterSnapshotRef(path=str(p.resolve()), snapshot_id=computed,
                             stoplist_hash=getattr(manifest, "stoplist_hash", None))


def resolve_master_version(pack_meta: Optional[Mapping[str, Any]],
                           snapshot: Optional[MasterSnapshotRef]) -> Optional[str]:
    """The run's master version: the pack's top-level ``master_version`` and/or the
    verified manifest's id. Both given and different: ``master_version_disagrees``."""
    pack_value = (pack_meta or {}).get("master_version")
    pack_mv = _check(pack_value, "master pack master_version") if pack_value is not None else None
    if snapshot is not None and pack_mv is not None and snapshot.snapshot_id != pack_mv:
        raise MasterVersionRefused(
            CONTRACT_VIOLATION, f"the master pack names snapshot {pack_mv}; --master-snapshot "
            f"{snapshot.path} is {snapshot.snapshot_id}", detail=VERSION_DISAGREES)
    return snapshot.snapshot_id if snapshot is not None else pack_mv
