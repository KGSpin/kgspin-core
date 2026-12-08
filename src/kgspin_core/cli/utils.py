"""CLI utilities façade for loading patterns and managing bundles.

Wave E (2026-04-22) carved the ~1,031 LOC of loaders, normalizers,
validators, bundle IO, and context helpers into four focused modules:

* :mod:`kgspin_core.cli.pattern_loaders` — YAML/JSON loaders +
  multi-schema normalizers + palette helper.
* :mod:`kgspin_core.cli.type_validator` — type hierarchy validator
  and ambiguity linter.
* :mod:`kgspin_core.cli.context_loader` — document-level context
  file loader and ``GlobalContext`` factory.

This module is kept as a thin façade so existing callers (tests,
``cli.commands``, ``cli.__init__``, and the 11 downstream consumer
repos) continue to import from ``kgspin_core.cli.utils`` unchanged.

The ``bundle_io`` re-export block is
GONE — ``LoadedBundle`` / ``get_builtin_bundle`` / ``load_bundle`` /
``patterns_to_definitions`` / ``save_bundle``. All five were the read and write
sides of the v0.2.x compiled-bundle directory format, and
``patterns_to_definitions`` returned ``PatternDefinition`` objects from
``agents/pattern_compiler.py``. The format, its type and its compiler are
deleted; a façade cannot re-export a subject that no longer exists. The pattern
loaders, the type validator and the context loader are untouched — none of them
names a bundle.
"""

from __future__ import annotations

from .context_loader import create_global_context, load_context_file
from .pattern_loaders import (
    _AUTO_COLOR_PALETTE,
    _WELL_KNOWN_TYPE_COLORS,
    _auto_color_for_type,
    _is_subtype_schema,
    _is_v2_schema,
    _normalize_yaml_legacy,
    _normalize_yaml_subtypes,
    _normalize_yaml_v2,
    load_json_patterns,
    load_patterns_from_directory,
    load_patterns_from_file,
    load_yaml_patterns,
)
from .type_validator import lint_type_ambiguity, validate_type_hierarchy


__all__ = [
    # pattern loaders + schema normalizers + palette
    "_AUTO_COLOR_PALETTE",
    "_WELL_KNOWN_TYPE_COLORS",
    "_auto_color_for_type",
    "_is_subtype_schema",
    "_is_v2_schema",
    "_normalize_yaml_legacy",
    "_normalize_yaml_subtypes",
    "_normalize_yaml_v2",
    "load_json_patterns",
    "load_patterns_from_directory",
    "load_patterns_from_file",
    "load_yaml_patterns",
    # type validator
    "lint_type_ambiguity",
    "validate_type_hierarchy",
    # context loader
    "create_global_context",
    "load_context_file",
]
