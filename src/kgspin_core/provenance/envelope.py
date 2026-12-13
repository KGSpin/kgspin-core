"""Normalized, gate-ready provenance envelope for extraction artifacts.

Introduced after a stale-baseline contamination incident.

Every extraction output artifact embeds a top-level ``_provenance`` block
carrying the **comparison triple** ``{code_sha, bundle_version,
pipeline_version}`` plus informational context. Downstream comparison
harnesses gate every A-vs-B comparison on matching triples
so a run produced under code/bundle/pipeline X is never silently compared
against a run produced under Y. Date timestamps are NOT used for gating —
they were the unreliable signal that let the contamination through.

SERIALIZATION IS PURE:
This block reads the comparison triple from values the orchestrator froze
ONCE at extraction start (``run_pipeline`` → ``_freeze_provenance_surface``
→ stamped onto :class:`~kgspin_core.models.lineage.Provenance`). It performs
NO git/subprocess/I/O — that was the VP-Eng layering BLOCKER: serialization
must be a pure struct → dict conversion. The three axes are read as:

- ``code_sha``        — ``provenance.code_sha`` (dirty-aware SHA frozen at
                        extraction start). Empty → honest ``"unknown"``.
- ``pipeline_version`` — the frozen ``pipeline_version_hash`` /
                        ``core_code_hash``. Empty → ``"unknown"``.
- ``bundle_version``   — ``<semver>@<frozen-bundle-hash>``, or
                        ``<semver>@unhashed`` when no frozen hash is present.

A Provenance that never went through the orchestrator freeze (direct
construction in tests / legacy callers, or an extractor that built its own
Provenance without dispatching through ``run_pipeline``) renders
``code_sha="unknown"`` / ``pipeline_version="unknown"`` / ``@unhashed`` —
honest markers the gate treats as un-verifiable rather than fabricated
content. Before this sprint these axes were derived live from the running
checkout inside ``to_dict()``; that live derivation has moved to extraction
start so serialization no longer shells out.
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

#: Schema marker so consumers can detect/version the envelope shape.
PROVENANCE_SCHEMA = "kgspin-provenance-v1"

#: The three axes the comparison gate keys on.
COMPARISON_TRIPLE = ("code_sha", "bundle_version", "pipeline_version")


@lru_cache(maxsize=1)
def source_digest() -> str:
    """sha256 over every ``.py`` under the running core tree's ``src/`` and ``scripts/``.

    The engine's identity where ``engine_sha`` cannot answer: a tree with no
    ``.git`` (a copied snapshot, an unpacked sdist, a worker image) reads
    ``engine_sha=unknown``, and two such trees with different code would then
    carry the same identity (found by a
    smoke on a snapshot tree). Stamped BESIDE ``engine_sha``, never instead of it.

    Canonical and path-independent: files in sorted repo-relative order, each
    hashed as ``<relpath> NUL <bytes> NUL``, so the same code anywhere on disk gives
    the same digest. A root that does not exist (``scripts/`` in an installed
    wheel) contributes nothing; the value then describes ``src/`` alone.
    """
    import hashlib
    from pathlib import Path

    package = Path(__file__).resolve().parents[1]          # .../src/kgspin_core
    root = package.parents[1]                             # the tree holding src/
    h = hashlib.sha256()
    for top in ("src", "scripts"):
        base = root / top
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py"), key=lambda p_: p_.relative_to(root).as_posix()):
            if "__pycache__" in path.parts:
                continue
            h.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


@lru_cache(maxsize=1)
def code_sha() -> str:
    """Return the running kgspin-core git commit SHA, dirty-aware.

    - clean tree  -> ``"<12-hex>"``
    - dirty tree  -> ``"<12-hex>-dirty"`` (a warning is logged once)
    - installed wheel -> ``"kgspin-core==<version>"`` (git is not asked)
    - no git / failure -> ``"unknown"``

    Called at extraction START by the orchestrator
    (the legacy ``_freeze_provenance_surface`` pass, DELETED 2026-09-07), NOT during
    serialization. This
    is the only git/subprocess touch on the provenance path; the result is
    stamped onto Provenance and ``build_provenance_block`` reads it from
    there.

    Cached for the process lifetime: a single extraction run does not
    change its own checkout mid-flight, and the warning fires at most once.
    """
    from kgspin_core.provenance.version_hashes import _kgspin_core_commit

    sha = _kgspin_core_commit()
    if sha == "unknown" or sha.startswith("kgspin-core=="):
        # an installed wheel has no working tree of its own to be dirty; a git status run from site-packages would
        # read whatever repository happens to enclose the venv
        return sha

    try:
        import kgspin_core

        pkg_dir = os.path.dirname(os.path.abspath(kgspin_core.__file__))
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=pkg_dir,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if status.returncode == 0 and status.stdout.strip():
            logger.warning(
                "kgspin-core working tree is dirty; stamping provenance "
                "code_sha=%s-dirty. Comparisons against this artifact will "
                "only match other artifacts from the identical dirty tree.",
                sha,
            )
            return f"{sha}-dirty"
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug("dirty-tree check failed: %s; assuming clean", exc)

    return sha


def _code_sha_axis(provenance: Any) -> str:
    """Code-sha axis: the dirty-aware SHA frozen at extraction start.

    Reads the stored ``provenance.code_sha`` only — NO git/subprocess.
    Empty (Provenance
    not stamped via the orchestrator freeze) renders the honest marker
    ``"unknown"``.
    """
    return getattr(provenance, "code_sha", "") or "unknown"


def _pipeline_version(provenance: Any) -> str:
    """Pipeline-version axis: the frozen hash; ``"unknown"`` if unstamped.

    Reads stored state only — the live ``pipeline_version_hash()`` fallback
    was removed when serialization became pure;
    that hash is now
    computed once at extraction start inside ``freeze_for_extraction``.
    """
    frozen = (
        getattr(provenance, "pipeline_version_hash", "")
        or getattr(provenance, "core_code_hash", "")
    )
    return frozen or "unknown"


def _bundle_version(provenance: Any) -> str:
    """Bundle-version axis: ``<semver>@<hash>`` or ``<semver>@unhashed``."""
    semver = getattr(provenance, "extraction_bundle_version", "") or "unknown"
    bhash = (
        getattr(provenance, "bundle_yaml_hash", "")
        or getattr(provenance, "bundle_version_hash", "")
    )
    return f"{semver}@{bhash}" if bhash else f"{semver}@unhashed"


def build_provenance_block(provenance: Any) -> dict:
    """Build the top-level ``_provenance`` block for an extraction artifact.

    ``provenance`` is duck-typed (any object exposing the
    :class:`~kgspin_core.models.lineage.Provenance` attributes) to avoid a
    models<->provenance import cycle.

    The three gate axes (``code_sha``, ``bundle_version``,
    ``pipeline_version``) are always present and non-empty for a real run
    (one dispatched through ``run_pipeline``, which freezes + stamps them).
    ``run_timestamp``/``host``/``worker_count`` are informational only and
    are NEVER consulted by the comparison gate.

    This function performs zero git/subprocess I/O — every axis is read from
    state the orchestrator froze at extraction start.
    """
    ts = getattr(provenance, "timestamp", None)
    run_timestamp = ts.isoformat() if hasattr(ts, "isoformat") else (ts or None)

    block = {
        "schema": PROVENANCE_SCHEMA,
        "code_sha": _code_sha_axis(provenance),
        "bundle_version": _bundle_version(provenance),
        "pipeline_version": _pipeline_version(provenance),
        # informational — NOT used for gating
        "run_timestamp": run_timestamp,
        "host": socket.gethostname(),
    }

    # The master axis, present only when the run read a named
    # master snapshot (omit-on-None, as ``ExtractionProvenance.master_version``), so a
    # run without one keeps the block it always had.
    mv = getattr(provenance, "master_version", None)
    if mv:
        block["master_version"] = str(mv)

    # worker_count is concurrency context for reproducibility forensics;
    # the orchestrator can surface it via this env hint. Omitted (rather
    # than guessed) when unknown.
    wc = os.environ.get("KGSPIN_WORKER_COUNT")
    if wc:
        block["worker_count"] = int(wc) if wc.isdigit() else wc

    return block
