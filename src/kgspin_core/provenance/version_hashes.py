"""Stable hash primitives for the triple-hash provenance contract.

All hashes use the same canonicalization rule:

- ``json.dumps(payload, sort_keys=True, separators=(",", ":"),
  ensure_ascii=True, allow_nan=False)``
- ``hashlib.sha256`` truncated to 16 hex chars.
- NaN / +Inf / -Inf raise :class:`HashCanonicalizationError`.

``pipeline_version_hash`` hashes the **reproducibility surface of the
running pipeline**: the kgspin-core commit + kgspin-interface schema
constants AND the resolved execution-graph identity (the pipeline
config).

The confounding-hole fix: ``pipeline_version_hash`` was
historically *strategy-blind* — it took no arguments and hashed only the
core/schema versions, so at one commit ``discovery_rapid`` and
``discovery_deep`` (and every other execution graph) collapsed to the
**same** ``pipeline_version``. The provenance triple
``{code_sha, bundle_version, pipeline_version}`` therefore could not tell
two different pipelines apart, and a cross-pipeline comparison (rapid vs
deep) would pass the comparison gate as "same pipeline → comparable" when
the execution graphs were completely different. Folding the resolved
pipeline config into the hash closes that hole: two distinct pipelines at
the same commit+bundle now produce **distinct** ``pipeline_version``;
the same strategy+config still produces the **same** (deterministic) hash.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

_HASH_LEN = 16


class HashCanonicalizationError(ValueError):
    """Raised when a hashed payload contains NaN/Inf or unserializable types.

    Loud failure beats silent non-determinism — see VP-Eng R1 condition #1.
    """


def _canonical_json(payload: Any) -> str:
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except ValueError as exc:
        raise HashCanonicalizationError(
            f"payload contains NaN/Inf or unserializable type: {exc}"
        ) from exc


def _stable_hash(payload: Any) -> str:
    return hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()[:_HASH_LEN]


def installed_engine_id() -> str | None:
    """``kgspin-core==<version>`` when this engine runs from an installed wheel, else ``None``.

    A source checkout has the ``src/`` layout: ``<root>/src/kgspin_core`` with ``<root>/pyproject.toml``. An installed
    wheel has ``site-packages/kgspin_core`` and no ``pyproject.toml`` two levels up. Only the installed case returns a
    value; a source tree (with or without git) returns ``None`` and keeps the git route.
    """
    import importlib.metadata

    import kgspin_core

    pkg_dir = Path(kgspin_core.__file__).resolve().parent
    if pkg_dir.parent.name == "src" and (pkg_dir.parent.parent / "pyproject.toml").is_file():
        return None
    try:
        version = importlib.metadata.version("kgspin-core")
    except importlib.metadata.PackageNotFoundError:
        return None
    return f"kgspin-core=={version}"


@lru_cache(maxsize=1)
def _kgspin_core_commit() -> str:
    """Return the running kgspin-core git commit SHA (short, 12 hex).

    Resolution order:
    1. ``KGSPIN_CORE_COMMIT_OVERRIDE`` env var (test / build-time bake-in).
    2. ``kgspin-core==<version>`` for an INSTALLED engine (a wheel in
       site-packages, no source checkout around the package): git is never
       asked there, because the package directory may sit inside some
       unrelated repository (a venv in the user's project) whose HEAD is not
       this engine. The installed version names the released code exactly.
    3. ``git rev-parse --short=12 HEAD`` from the package directory's repo.
    4. The literal string ``"unknown"`` — a source tree with no git (an
       export): the hash still computes, but customers see a marker that
       signals "this build did not stamp a commit". This is preferable to
       raising at import time.
    """
    override = os.environ.get("KGSPIN_CORE_COMMIT_OVERRIDE")
    if override:
        return override

    installed = installed_engine_id()
    if installed is not None:
        return installed

    try:
        # Run git from the package's source tree, not the caller's cwd.
        import kgspin_core
        pkg_dir = os.path.dirname(os.path.abspath(kgspin_core.__file__))
        result = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=pkg_dir,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if result.returncode == 0:
            sha = result.stdout.strip()
            if sha:
                return sha
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug(
            "kgspin-core commit lookup via git failed: %s; falling back",
            exc,
        )

    return "unknown"


#: Pipeline-config fields excluded from the execution-graph signature.
#:
#: ``description`` is free-form human prose with provably zero effect on the
#: execution graph — excluding it lets operators fix a doc typo without
#: invalidating every prior artifact's ``pipeline_version``. Everything else
#: in the resolved config is INCLUDED (see :func:`pipeline_config_signature`).
_PIPELINE_SIGNATURE_EXCLUDED_FIELDS = frozenset({"description"})


def pipeline_config_signature(pipeline_config: Any) -> dict:
    """Canonical execution-graph identity for a resolved pipeline config.

    The signature folds in everything that defines the pipeline's
    **execution graph** — the bits that make ``discovery_rapid`` a
    different pipeline from ``discovery_deep`` / ``fan_out_balanced`` / …:

    INCLUDED (every behavioral knob in the resolved config):
        - ``extractor`` — the discriminator that selects the concrete
          extractor class. This alone distinguishes the six zero-LLM
          pipelines + the two agentic ones.
        - ``schema_version``, ``name``, ``version`` — pipeline identity +
          contract version (a version bump signals "behavior may differ").
        - ``linguistic_schema`` — the linguistic-schema selector.
        - ``features`` — per-task domain-model toggles (change behavior).
        - ``preprocessors`` — the pre/post chain changes what text the
          extractor sees, so it is part of the execution graph.
        - ``diagnostics`` — included conservatively (free-form; folding it
          in only ever *refuses* a maybe-OK comparison, never the reverse).
        - every extractor-specific knob — ``prompt_template``,
          ``temperature``, ``max_tokens``, ``chunk_max_chars``,
          ``chunk_overlap``, ``retry_on_parse_error``, thresholds, etc.

    EXCLUDED:
        - ``description`` — pure human prose, zero execution-graph effect
          (see :data:`_PIPELINE_SIGNATURE_EXCLUDED_FIELDS`).

    Design rationale: this is a *confounding-hole* fix,
    so the bias is toward INCLUSION. A spurious distinction merely refuses
    a comparison that might have been fine (safe); a spurious collision
    re-opens the exact bug being closed (a cross-pipeline comparison
    silently passing the gate). ``description`` is the one field that is
    provably non-behavioral, so it is the only safe exclusion.

    ``None`` → ``{}``: a caller with no resolved config (legacy / direct
    construction) produces an empty signature, and
    :func:`pipeline_version_hash` then omits the signature key entirely so
    the hash matches the historical strategy-blind value (honest marker for
    "this run did not pin an execution graph").
    """
    if pipeline_config is None:
        return {}
    if hasattr(pipeline_config, "model_dump"):
        dumped = pipeline_config.model_dump(mode="json")
    elif isinstance(pipeline_config, Mapping):
        dumped = dict(pipeline_config)
    else:
        raise HashCanonicalizationError(
            "pipeline_config must be a pydantic model or mapping; got "
            f"{type(pipeline_config).__name__}"
        )
    for field in _PIPELINE_SIGNATURE_EXCLUDED_FIELDS:
        dumped.pop(field, None)
    return dumped


def pipeline_version_hash(pipeline_config: Any = None) -> str:
    """Hash of the running pipeline's reproducibility surface.

    Folds together:
        - ``kgspin_core_commit`` — the running kgspin-core commit.
        - ``installation_config_schema`` / ``bundle_schema_version`` —
          kgspin-interface schema constants.
        - ``pipeline_config_signature`` — the resolved execution-graph
          identity (see :func:`pipeline_config_signature`). Present only
          when ``pipeline_config`` is supplied.

    Excludes Python interpreter, OS, and transitive dependency versions.

    When ``pipeline_config is None`` the signature key is omitted and the
    result equals the historical strategy-blind hash — preserved so legacy
    / direct callers without a resolved config still produce a stable,
    honest value. Real extractions always thread the config (via
    :func:`~kgspin_core.provenance.triple_hash.freeze_for_extraction`), so
    they get the execution-graph-aware hash.
    """
    from kgspin_interface.version import (
        INSTALLATION_CONFIG_SCHEMA_V1,
        SCHEMA_V2,
    )
    payload = {
        "kgspin_core_commit": _kgspin_core_commit(),
        "installation_config_schema": INSTALLATION_CONFIG_SCHEMA_V1,
        "bundle_schema_version": SCHEMA_V2,
    }
    if pipeline_config is not None:
        payload["pipeline_config_signature"] = pipeline_config_signature(
            pipeline_config
        )
    return _stable_hash(payload)


def bundle_version_hash(bundle_dict: Mapping[str, Any]) -> str:
    """Hash the canonicalized compiled-bundle dict.

    Same rule every consumer (e.g. kgspin-blueprint) MUST use for the same
    compiled bundle; it is the cross-repo contract.
    """
    return _stable_hash(dict(bundle_dict))


def installation_version_hash(installation_dict: Mapping[str, Any]) -> str:
    """Hash the canonicalized installation-config dict."""
    return _stable_hash(dict(installation_dict))
