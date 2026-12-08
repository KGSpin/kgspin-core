"""
CLI support module for kgspin-core.

Provides utilities for the kgen command-line interface.

``save_bundle`` and ``load_bundle`` are
no longer re-exported. They were the round trip for the v0.2.x
v0.2.x compiled-bundle directory format, which is deleted along with the type,
``cli/bundle_io.py`` and ``kgspin compile``. The v6.3 compiled artifact is read
through ``kgspin_core.flow.native_bundle.load_native_bundle`` and is written by
kgspin-blueprint, not by core.
"""

from .utils import (
    load_yaml_patterns,
    load_json_patterns,
    load_patterns_from_file,
    validate_type_hierarchy,
)

__all__ = [
    "load_yaml_patterns",
    "load_json_patterns",
    "load_patterns_from_file",
    "validate_type_hierarchy",
]
