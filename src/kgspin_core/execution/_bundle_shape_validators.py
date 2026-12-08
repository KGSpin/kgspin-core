"""Load-boundary validators for the compiled-bundle **shape**.

This module is the surviving half of the
retired ``_anti_contamination.py``. That module carried two unrelated
validators:

* ``validate_anti_contamination`` — a hardcoded instance-token gazetteer
  that rejected bundles whose generic vocabulary lists mentioned specific
  companies, drugs or trials. That is domain knowledge compiled into the
  domain-agnostic engine.
  **DELETED** with *no replacement code guard*: core does
  not adjudicate which instance tokens belong in a bundle's vocabulary.
  Bundle content is the bundle author's concern.
* ``validate_coreference_cleanup`` — the
  post-cleanup **shape** validator, below. It contains no domain knowledge:
  it forbids a retired container key and requires case normalization.
  Structural, domain-neutral, and still load-bearing, so it moves here
  rather than dying with the gazetteer it happened to share a file with.

Nothing in this module may grow an instance-token list. Adding one
re-creates the deleted leak — the repo-wide gazetteer lint
(``tests/architecture/test_no_hardcoded_domain_gazetteers_20260810.py``)
scans this file like any other.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from kgspin_interface import SCHEMA_V2, ProtocolMismatchError


logger = logging.getLogger(__name__)


# Post-cleanup bundle shape validator.
# The default was
# flipped to ERROR mode. Set ``KGSPIN_BUNDLE_VALIDATOR_STRICT=0`` for
# emergency rollback. Tenet 4: loud failures over silent corruption.
#
# Two rules:
#   1. The bundle must NOT carry a top-level ``coreference`` key (any
#      value, any nested form). The block was retired; the ONLY field
#      is the flat top-level ``self_reference_tokens``.
#   2. Every entry in ``self_reference_tokens`` must be lowercase.
#      ``coref_map`` consumers all lowercase at lookup, so case-preserved
#      tokens silently never match — the Memo 11 root cause. The fix is
#      to forbid mixed-case at the load boundary.

_STRICT_ENV_FLAG = "KGSPIN_BUNDLE_VALIDATOR_STRICT"

_COREF_BLOCK_MSG_TEMPLATE = (
    "bundle '{path}' contains forbidden 'coreference' block (deleted in "
    "the bundle cleanup). Move "
    "`self_reference_tokens` to the top level and delete `coreference:` "
    "in the kgspin-blueprint canonical YAML, then recompile."
)

_NON_LOWERCASE_MSG_TEMPLATE = (
    "bundle '{path}' has non-lowercase self_reference_tokens entries: "
    "{offenders!r}. Lowercase-normalize at the source (kgspin-blueprint "
    "canonical YAML for this domain), then recompile — do not patch the "
    "compiled bundle.json directly."
)


def _validator_strict_mode() -> bool:
    """Return True if the validator should raise (ERROR mode), False if
    it should log a warning (WARN mode).

    The default is ERROR. WARN mode is an opt-OUT
    via ``KGSPIN_BUNDLE_VALIDATOR_STRICT=0`` (emergency rollback only).
    Read from the environment on every call so test code can flip it
    via ``monkeypatch.setenv``.
    """
    return os.environ.get(_STRICT_ENV_FLAG, "1").strip() != "0"


def _emit(message: str, artifact_path: str | None) -> None:
    """In ERROR mode (the default), raise ``ProtocolMismatchError``.
    In WARN mode (opt-out via ``KGSPIN_BUNDLE_VALIDATOR_STRICT=0``), log
    a structured warning at WARNING level and return (no raise).

    The headless-worker fleet often summarizes stack traces; structured
    warnings preserve the rule id + path + message in worker logs even
    when callers don't propagate the warning.
    """
    if _validator_strict_mode():
        raise ProtocolMismatchError(
            expected=SCHEMA_V2,
            got=f"<present, but {message}>",
            artifact_path=artifact_path,
        )
    logger.warning(
        "bundle_validator.coreference_cleanup WARN (rule=coref-cleanup, "
        "path=%s): %s — opt-out via %s=0; default is ERROR",
        artifact_path,
        message,
        _STRICT_ENV_FLAG,
    )


def validate_coreference_cleanup(
    meta: dict[str, Any], artifact_path: str | None = None,
) -> None:
    """Validate the post-cleanup bundle shape.

    Rule 1: no top-level ``coreference`` key (any value, any nested form).
    Rule 2: all ``self_reference_tokens`` entries are lowercase.

    Mode: ERROR (the default) raises ``ProtocolMismatchError``;
    WARN (opt-out via ``KGSPIN_BUNDLE_VALIDATOR_STRICT=0``) logs at
    WARNING and returns.

    Empty / missing ``self_reference_tokens`` is allowed — bundles
    without explicit tokens fall back to universal 1st-person-plural
    pronouns at runtime (``kg_orchestrator._build_coref_map``).

    Possessive forms (``"apple's"``) are fine: the lowercase check is
    ``string == string.lower()``, which is satisfied by lowercase
    apostrophe-plus-s patterns.
    """
    if "coreference" in meta:
        _emit(
            _COREF_BLOCK_MSG_TEMPLATE.format(path=artifact_path),
            artifact_path,
        )

    tokens = meta.get("self_reference_tokens")
    if tokens:
        offenders = [
            t for t in tokens
            if isinstance(t, str) and t != t.lower()
        ]
        if offenders:
            _emit(
                _NON_LOWERCASE_MSG_TEMPLATE.format(
                    path=artifact_path, offenders=offenders,
                ),
                artifact_path,
            )
