"""Frozen triple-hash for the lifetime of one extraction.

The orchestrator computes this **once** at extraction start (in the
parent process) and propagates it immutably to workers and output
writers. Workers do NOT re-fetch from admin — see the
worker-propagation rule.

Lifecycle invariant: even if admin's "active" InstallationConfig pointer
flips mid-extraction, the running extraction continues to use the hashes
captured at start. This is the reproducibility contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class TripleHash:
    """The three hashes that pin an extraction's reproducibility surface."""

    pipeline: str
    bundle: str
    installation: str

    def to_dict(self) -> dict:
        """Wire-shape used on extraction output metadata."""
        return {
            "pipeline_version_hash": self.pipeline,
            "bundle_version_hash": self.bundle,
            "installation_version_hash": self.installation,
        }


def freeze_for_extraction(
    bundle_dict: Mapping[str, Any],
    installation_dict: Mapping[str, Any],
    pipeline_config: Any = None,
) -> TripleHash:
    """Compute the triple-hash. Call ONCE at extraction start.

    The bundle / installation inputs are dicts (not pydantic models) so the
    canonicalization rule is unambiguous; the caller serializes its objects
    before passing them.

    ``pipeline_config`` is the resolved execution-graph config (the
    ``*ExtractorConfig`` from
    :func:`~kgspin_core.execution.pipeline_resolver_ref.load_pipeline_config_via_registry`).
    Threading it here is the confounding-hole fix:
    the ``pipeline`` axis now
    folds in the execution graph, so ``discovery_rapid`` and
    ``discovery_deep`` at the same commit+bundle no longer collide.
    ``None`` (legacy / direct callers) yields the historical strategy-blind
    pipeline hash — see :func:`pipeline_version_hash`.
    """
    from kgspin_core.provenance.version_hashes import (
        bundle_version_hash,
        installation_version_hash,
        pipeline_version_hash,
    )
    return TripleHash(
        pipeline=pipeline_version_hash(pipeline_config),
        bundle=bundle_version_hash(bundle_dict),
        installation=installation_version_hash(installation_dict),
    )
