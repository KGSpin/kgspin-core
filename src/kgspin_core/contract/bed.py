"""The lorem bed as kgspin-blueprint publishes it: bundle, flow, genre, master data, passages and ideal graphs.

Layout (``<blueprint>/references/beds/lorem/``)::

    README.md
    bundle/lorem.yaml                    the lorem bundle instance (for engine testing, not for use)
    bundle/lorem.compiled.json           its compiled form, the bytes the runner loads
    flow/lorem_deep.FLOW.yaml            the flow every passage runs on
    genre/lorem.GENRE.yaml               the passages' document form
    master-data.json                     the made-up master-data records the passages name
    manifest.json                        every bundle field -> the passages that exercise it (the compiler reads it)
    passages/<id>/passage.txt            the passage
    passages/<id>/passage.json           its id, the bundle fields it exercises, and its main entity if it has one
    passages/<id>/ideal.json             the graph it should produce (format ``kgspin-lorem-ideal/1``)

A passage id is the passage's folder name; the alignment contract's passage id is the bed path
``references/beds/lorem/passages/<id>``, which :attr:`Passage.bed_path` gives.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BED_REL = Path("references/beds/lorem")
IDEAL_FORMAT = "kgspin-lorem-ideal/1"
#: a flow file is ``<flow name>.FLOW.yaml``, a genre file ``<genre name>.GENRE.yaml``
FLOW_SUFFIX = ".FLOW.yaml"
GENRE_SUFFIX = ".GENRE.yaml"


class BedError(ValueError):
    """The bed is missing a file, or a file does not have the shape this module reads."""


def flow_name_of(path: Path | str) -> str:
    """The flow name a flow file's name carries (``lorem_deep.FLOW.yaml`` -> ``lorem_deep``)."""
    return Path(path).name.removesuffix(FLOW_SUFFIX)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Passage:
    id: str
    dir: Path
    text: str
    fields: Tuple[str, ...]
    ideal: Dict[str, Any]
    main_entity: Optional[str] = None
    #: EXPERIMENTAL: a lorem bundle variant this passage runs on (the overlay ``bundle/variants/<name>.yaml``), for a
    #: setting the shared bundle leaves off; ``None``: the lorem bundle
    bundle_variant: Optional[str] = None
    #: EXPERIMENTAL: the passage's document date (ISO 8601), handed to the extractor as ``--document-date``
    document_date: Optional[str] = None

    @property
    def bed_path(self) -> str:
        return f"{BED_REL.as_posix()}/passages/{self.id}"


@dataclass(frozen=True)
class LoremBed:
    blueprint_root: Path
    root: Path
    instance: Path
    compiled: Path
    flow: Path
    genre: Path
    master_data: Path
    manifest: Dict[str, Any]
    passages: Tuple[Passage, ...] = field(default_factory=tuple)

    @property
    def flow_name(self) -> str:
        return flow_name_of(self.flow)

    def passage(self, pid: str) -> Passage:
        for p in self.passages:
            if p.id == pid:
                return p
        raise KeyError(pid)

    def variant(self, name: str) -> Path:
        """The overlay file of a lorem bundle variant (EXPERIMENTAL): only the keys that differ from ``lorem.yaml``
        (:func:`merge_overlay`). The runner compiles the merged source into its work folder."""
        path = self.root / "bundle" / "variants" / f"{name}.yaml"
        if not path.is_file():
            raise BedError(f"no lorem bundle variant {name!r} ({path.relative_to(self.blueprint_root)})")
        return path

    def digests(self) -> Dict[str, str]:
        """sha256 of every input file the runner reads, by bed-relative path (the report's provenance)."""
        out = {}
        variants = sorted({self.variant(p.bundle_variant) for p in self.passages if p.bundle_variant})
        for p in (self.compiled, *variants, self.flow, self.genre, self.master_data):
            out[p.relative_to(self.root).as_posix()] = sha256_file(p)
        return out


def merge_overlay(base: Any, overlay: Any) -> Any:
    """A bed variant's source: ``overlay`` applied to ``base``. Maps merge key by key, recursively; any other value
    (a list included) replaces the base's value whole. ``base`` is not changed."""
    if isinstance(base, dict) and isinstance(overlay, dict):
        out = dict(base)
        for key, value in overlay.items():
            out[key] = merge_overlay(base[key], value) if key in base else value
        return out
    return overlay


def _one(root: Path, pattern: str) -> Path:
    hits = sorted(root.glob(pattern))
    if len(hits) != 1:
        raise BedError(f"{root}: expected exactly one {pattern}, found {[h.name for h in hits]}")
    return hits[0]


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BedError(f"{path}: {exc}") from exc


def load_passage(pdir: Path) -> Passage:
    pid = pdir.name
    text_path, meta_path, ideal_path = pdir / "passage.txt", pdir / "passage.json", pdir / "ideal.json"
    for p in (text_path, meta_path, ideal_path):
        if not p.is_file():
            raise BedError(f"passage {pid}: missing {p.name}")
    meta, ideal = _load_json(meta_path), _load_json(ideal_path)
    if meta.get("passage") != pid or ideal.get("passage") != pid:
        raise BedError(f"passage {pid}: passage.json / ideal.json name another passage")
    if ideal.get("format") != IDEAL_FORMAT:
        raise BedError(f"passage {pid}: ideal.json format {ideal.get('format')!r}, expected {IDEAL_FORMAT!r}")
    fields = meta.get("fields")
    if not isinstance(fields, list) or not all(isinstance(f, str) for f in fields):
        raise BedError(f"passage {pid}: passage.json `fields` is not a list of field ids")
    return Passage(id=pid, dir=pdir, text=text_path.read_text(encoding="utf-8"), fields=tuple(fields),
                   ideal=ideal, main_entity=meta.get("main_entity") or None,
                   bundle_variant=meta.get("bundle_variant") or None,
                   document_date=meta.get("document_date") or None)


def load_bed(blueprint_root: Path | str) -> LoremBed:
    """Read the lorem bed from a kgspin-blueprint checkout. Raises :class:`BedError` on any missing or malformed
    file: a missing test is a failure of its own, never a skipped one."""
    blueprint_root = Path(blueprint_root).resolve()
    root = blueprint_root / BED_REL
    if not root.is_dir():
        raise BedError(f"{blueprint_root}: no {BED_REL}/ (is this a kgspin-blueprint checkout at the pinned version?)")
    instance = _one(root / "bundle", "lorem.yaml")
    compiled = _one(root / "bundle", "lorem.compiled.json")
    flow = _one(root / "flow", f"*{FLOW_SUFFIX}")
    genre = _one(root / "genre", f"*{GENRE_SUFFIX}")
    master_data = root / "master-data.json"
    manifest_path = root / "manifest.json"
    for p in (master_data, manifest_path):
        if not p.is_file():
            raise BedError(f"missing {p.relative_to(blueprint_root)}")
    pdirs = sorted(p for p in (root / "passages").iterdir() if p.is_dir())
    if not pdirs:
        raise BedError(f"{root / 'passages'}: no passages")
    passages = tuple(load_passage(p) for p in pdirs)
    bed = LoremBed(blueprint_root=blueprint_root, root=root, instance=instance, compiled=compiled, flow=flow,
                   genre=genre, master_data=master_data, manifest=_load_json(manifest_path), passages=passages)
    for p in passages:
        if p.bundle_variant:
            bed.variant(p.bundle_variant)   # a passage naming a variant the bed does not ship is a bed error
    return bed


def manifest_passages(manifest: Dict[str, Any]) -> Dict[str, List[str]]:
    """field id -> passages, for the TAGGED entries of a bed manifest."""
    return {fid: list(e.get("passages") or []) for fid, e in (manifest.get("fields") or {}).items()
            if (e or {}).get("status") == "TAGGED"}
