"""The round's fixtures (rulings F7a.5): one compiled arm bundle per domain, vendored under
``tests/fixtures/round/<domain>/bundle.json`` (sha256 pinned in ``SOURCE.json``). A test that read a historical
compiled artifact reads its domain's arm instead; no test reads a path outside the repo.

ONE SHAPE . Those files are the historical record, in the retired pack shape, which core refuses.
:func:`round_bundle` and :func:`round_path` serve the SAME fixture in the declared shape, produced by the migration
of record in memory (``tests/_round_migration.py``); :func:`round_path` writes it once per process to a scratch file
for a test that needs a path. :func:`historical_round_path` / :func:`historical_round_bundle` give the committed
record (a test of the old-shape refusal reads it).

``twowiki`` is different: blueprint's public 2Wiki example, compiled by blueprint and already in the declared shape
(``scripts/dev/vendor_example_bundle.py``). It is served as vendored, after its pin is checked, with no migration. It is
the session-wide bundle (``tests/conftest.py``) and the default of :func:`bound_patterns`."""
from __future__ import annotations

import atexit
import copy
import json
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

ROUND = Path(__file__).resolve().parent / "fixtures" / "round"
#: the round's arms in the retired pack shape, served through the migration of record
DOMAINS = ("financial", "tech", "lorem")
#: bundles vendored already compiled in the declared shape (blueprint's public examples): no migration, the file is
#: the bundle; :func:`round_bundle` and :func:`round_path` serve them too
DECLARED = ("twowiki",)


def historical_round_path(domain: str) -> Path:
    """The committed arm bundle of ``domain`` (the pack shape: the historical record)."""
    if domain not in DOMAINS:
        raise KeyError(f"no round fixture for domain {domain!r}; one of {DOMAINS}")
    return ROUND / domain / "bundle.json"


@lru_cache(maxsize=None)
def _historical(domain: str) -> str:
    return historical_round_path(domain).read_text(encoding="utf-8")


def historical_round_bundle(domain: str) -> Dict[str, Any]:
    """A FRESH parsed copy of the committed (pack-shape) arm."""
    return copy.deepcopy(json.loads(_historical(domain)))


@lru_cache(maxsize=None)
def _parsed(domain: str) -> str:
    """The domain's arm in the declared shape, as JSON text (the migration of record, once per process), with its
    ORIGIN RECORDS dropped (``F__origins`` / ``F__removed`` beside the list fields, I20, and beside the kind lists,
    I52/I57). They are provenance only: the loader drops the kind-list ones before any reader and reads no list
    field's, so the loaded bundle is the same; without them a test edits a list (or a type's anchors) freely, as it
    did on the pack shape. No list value is touched. The records themselves are tested on the migration's own output
    (``tests/_round_migration.migrate``; ``tests/unit/test_list_layer_20261125.py``)."""
    import json as _json

    if domain in DECLARED:
        return _declared_text(domain)
    from tests._round_migration import migrated_text
    return _json.dumps(_without_origins(_json.loads(migrated_text(domain, _historical(domain)))), ensure_ascii=False)


def _declared_text(domain: str) -> str:
    """A declared-shape domain's vendored bundle, after its sha256 pin (``SOURCE.json`` beside it) is checked."""
    import hashlib

    path = ROUND / domain / "bundle.json"
    record = json.loads((ROUND / domain / "SOURCE.json").read_text(encoding="utf-8"))
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != record["sha256"]:
        raise RuntimeError(f"{path}: sha256 {got[:12]} is not the pinned {record['sha256'][:12]}; re-vendor it with "
                           f"scripts/dev/vendor_example_bundle.py --write")
    return json.dumps(_without_origins(json.loads(data)), ensure_ascii=False)


def _without_origins(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _without_origins(v) for k, v in node.items() if not str(k).endswith(("__origins", "__removed"))}
    if isinstance(node, list):
        return [_without_origins(v) for v in node]
    return node


def round_bundle(domain: str) -> Dict[str, Any]:
    """A FRESH parsed copy of the domain's arm in the declared shape (tests edit it freely)."""
    return copy.deepcopy(json.loads(_parsed(domain)))


@lru_cache(maxsize=None)
def _scratch() -> Path:
    d = Path(tempfile.mkdtemp(prefix="kgspin-round-migrated-"))
    atexit.register(shutil.rmtree, d, True)
    return d


@lru_cache(maxsize=None)
def round_path(domain: str) -> Path:
    """A path to the domain's arm in the declared shape (written once per process to a scratch directory)."""
    if domain not in DOMAINS + DECLARED:
        raise KeyError(f"no round fixture for domain {domain!r}; one of {DOMAINS + DECLARED}")
    out = _scratch() / domain / "bundle.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_parsed(domain), encoding="utf-8")
    return out


def redigest(data: Dict[str, Any]) -> Dict[str, Any]:
    """After a test EDITS a list of a migrated fixture: drop the list layer's origin records beside the list fields
    (``F__origins`` / ``F__removed``, I20), which described the lists as compiled and would no longer be parallel to
    an edited list. They are provenance only (the loader accepts a bundle without them); no list value changes here.
    (Was: recompute the pack shape's vocabulary digest; the declared shape carries none.)"""
    lists = data.get("list_fields")
    if isinstance(lists, dict):
        for key in [k for k in lists if str(k).endswith(("__origins", "__removed"))]:
            del lists[key]
    ner = data.get("ner_models")
    if isinstance(ner, dict):
        for key in [k for k in ner if str(k).endswith(("__origins", "__removed"))]:
            del ner[key]
    return data


def bound_patterns(domain: str = "twowiki"):
    """Bind the arm's pattern fields for a test that calls a pattern reader directly, outside an executor run
    (held rows, set 3): ``with bound_patterns(): is_proper_noun_shaped(...)``."""
    from kgspin_core.flow.native_bundle import NativeBundle
    from kgspin_core.surface.patterns import bound
    return bound(NativeBundle(round_bundle(domain)).lists)
