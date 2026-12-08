"""Step 6: Manifest verification for bundle loading.

Before accepting a bundle or adapter, verify the
ReproducibilityManifest hash matches the actual content on disk.
Uses kgspin_interface.hashing for canonical hash computation (per
morphology team feedback — shared function, same bytes everywhere).

Phase 1 scope: verify bundle_hash and master_data hashes.
plugin_signature is nullable in Phase 1.
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def verify_bundle_hash(
    bundle_dir: Path,
    expected_hash: str | None = None,
) -> tuple[bool, str, str]:
    """Verify a compiled bundle's hash matches its manifest.

    Args:
        bundle_dir: Path to compiled bundle directory.
        expected_hash: If provided, verify against this hash instead of
            reading from a manifest file.

    Returns:
        (is_valid, computed_hash, message)
    """
    bundle_json = bundle_dir / "bundle.json"
    if not bundle_json.exists():
        return False, "", f"bundle.json not found at {bundle_dir}"

    try:
        from kgspin_interface.hashing import sha256_hex
    except ImportError:
        # Fallback if kgspin-interface not installed
        import hashlib
        def sha256_hex(data):
            raw = json.dumps(data, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False).encode("utf-8")
            return hashlib.sha256(raw).hexdigest()

    with open(bundle_json) as f:
        bundle_data = json.load(f)

    computed = sha256_hex(bundle_data)

    if expected_hash:
        if computed == expected_hash:
            logger.info("[MANIFEST] Bundle hash verified: %s", computed[:16])
            return True, computed, "Hash matches expected value"
        else:
            logger.warning(
                "[MANIFEST] Bundle hash MISMATCH: computed=%s expected=%s",
                computed[:16], expected_hash[:16],
            )
            return False, computed, f"Hash mismatch: computed={computed[:16]}… expected={expected_hash[:16]}…"

    # No expected hash — just compute and return
    logger.info("[MANIFEST] Bundle hash computed: %s (no manifest to verify against)", computed[:16])
    return True, computed, "Hash computed (no expected hash to verify)"


def verify_master_data_hash(
    master_data_path: Path,
    expected_hash: str,
) -> tuple[bool, str, str]:
    """Verify a master data file's hash matches the manifest reference.

    Args:
        master_data_path: Path to the master data file (e.g., companies.json).
        expected_hash: Expected SHA-256 hex from the manifest.

    Returns:
        (is_valid, computed_hash, message)
    """
    if not master_data_path.exists():
        return False, "", f"Master data file not found: {master_data_path}"

    import hashlib
    content = master_data_path.read_bytes()
    computed = hashlib.sha256(content).hexdigest()

    if computed == expected_hash:
        logger.info("[MANIFEST] Master data hash verified: %s", computed[:16])
        return True, computed, "Hash matches"
    else:
        logger.warning(
            "[MANIFEST] Master data hash MISMATCH: computed=%s expected=%s",
            computed[:16], expected_hash[:16],
        )
        return False, computed, f"Hash mismatch: computed={computed[:16]}… expected={expected_hash[:16]}…"
