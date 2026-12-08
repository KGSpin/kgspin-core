"""Preprocessor pipeline.

Single source of truth for the preprocessor chain. Every caller
(``DocumentParser.parse``, the tuning harness's ``prepare_document``, the lorem
runner's plugin-bearing cell) constructs a ``PreprocessorPipeline`` from the
GENRE's declared chain via :func:`build_pipeline_from_genre` (or from specs
it holds via :func:`build_pipeline_from_specs`) and applies it via
``pipeline.run_on_bytes(...)`` / ``pipeline.run_on_path(...)``.

The parity invariant is enforced **by construction** — there is no
legitimate path that resolves preprocessor specs outside this module.

Public surface:

- :class:`PreprocessorPipeline` — the immutable resolved chain.
- :class:`PreprocessorSpecError` — raised at construction when a
  declared preprocessor entry cannot be coerced to a ``{name, version}``
  spec (replaces the legacy silent-drop).
- :class:`PreprocessorResolutionError` — raised at construction when
  any declared spec fails to resolve against admin's catalog.
- :class:`PreprocessorExecutionError` — raised at run time when a
  plugin's execution exceeds the configured timeout.
- :func:`build_pipeline_from_genre` / :func:`build_pipeline_from_specs` — the
  constructors (the bundle ``preprocessors`` read is REMOVED).
- :func:`build_preprocessor_context` — single :class:`PluginContext`
  factory for the preprocessing path; both entry points use this.
"""

from __future__ import annotations

from kgspin_core.preprocessing.context import build_preprocessor_context
from kgspin_core.preprocessing.pipeline import (
    PreprocessorExecutionError,
    PreprocessorPipeline,
    PreprocessorResolutionError,
    PreprocessorSpecError,
    build_pipeline_from_genre,
    build_pipeline_from_specs,
    coerce_preprocessor_specs,
)

__all__ = [
    "PreprocessorPipeline",
    "PreprocessorResolutionError",
    "PreprocessorSpecError",
    "PreprocessorExecutionError",
    "build_pipeline_from_genre",
    "build_pipeline_from_specs",
    "coerce_preprocessor_specs",
    "build_preprocessor_context",
]
