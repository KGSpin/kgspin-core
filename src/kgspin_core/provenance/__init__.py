"""Triple-hash provenance for Phase 2 INSTALLATION.

Every extraction records ``(pipeline_version_hash, bundle_version_hash,
installation_version_hash)`` so customers can pin them and reproduce
extracts modulo declared model non-determinism.

Public surface:
- :class:`TripleHash` — frozen dataclass holding the three hashes.
- :func:`freeze_for_extraction` — compute the triple at extraction start.
- :func:`pipeline_version_hash`, :func:`bundle_version_hash`,
  :func:`installation_version_hash` — individual hash functions.
- :class:`HashCanonicalizationError` — raised on NaN/Inf in payloads.
"""

from kgspin_core.provenance.envelope import (
    COMPARISON_TRIPLE,
    PROVENANCE_SCHEMA,
    build_provenance_block,
    code_sha,
)
# The four-axis comparison gate and the idempotency key (published seams)
from kgspin_core.provenance.cache_key import idempotency_key
from kgspin_core.provenance.compare import COMPARISON_AXES, compare_provenance
# The master-diff detector (published seam)
from kgspin_core.provenance.master_diff import affected_documents
from kgspin_core.provenance.triple_hash import (
    TripleHash,
    freeze_for_extraction,
)
from kgspin_core.provenance.version_hashes import (
    HashCanonicalizationError,
    bundle_version_hash,
    installation_version_hash,
    pipeline_config_signature,
    pipeline_version_hash,
)

__all__ = [
    "affected_documents",
    "TripleHash",
    "freeze_for_extraction",
    "HashCanonicalizationError",
    "bundle_version_hash",
    "installation_version_hash",
    "pipeline_config_signature",
    "pipeline_version_hash",
    "PROVENANCE_SCHEMA",
    "COMPARISON_TRIPLE",
    "build_provenance_block",
    "code_sha",
    "COMPARISON_AXES",
    "compare_provenance",
    "idempotency_key",
]
