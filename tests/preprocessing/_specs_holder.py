"""Test helper: build a pipeline from a test's spec HOLDER through the one constructor.

The bundle
``preprocessors`` read and ``build_pipeline_from_bundle`` are removed; the chain is the
GENRE's (``build_pipeline_from_genre``) or specs a caller holds
(``build_pipeline_from_specs``). These tests keep their fixtures (a holder carrying
``preprocessors`` / ``domain`` / ``version``) and pass the specs explicitly — the
parity and fail-loud contracts under test are the constructor's, unchanged.
"""

from kgspin_core.preprocessing import build_pipeline_from_specs


def build_from_holder(holder, fetcher=None):
    label = f"{getattr(holder, 'domain', None) or 'unknown'}@{getattr(holder, 'version', None) or 'unknown'}"
    return build_pipeline_from_specs(holder.preprocessors, label=label, fetcher=fetcher)
