"""Exit-code constants for the ``kgspin`` CLI.

Centralized: every
subcommand imports from this module instead of hard-coding integers.
Consistent across the CLI surface and scriptable from user shells.

Mapping:

    0  OK                 — success, nothing to fix
    1  PARTIAL_FAILURE    — main op succeeded but some sub-items failed
                            (e.g., bundle saved but N patterns failed to compile)
    2  INPUT_NOT_FOUND    — a required path argument does not exist on disk
    3  PARSE_ERROR        — the input file exists but could not be parsed
    4  VALIDATION_ERROR   — a required flag/arg is missing or invalid
    5  EMPTY_RESULT       — load/parse succeeded but produced nothing usable
    6  COMPILE_ERROR      — PatternCompilerAgent / downstream raised
    7  BACKEND_ERROR      — create_backend raised a config error (not ImportError)
    8  SAVE_ERROR         — save_bundle (or equivalent) raised

``ImportError`` from a missing optional extra is intentionally NOT mapped
to a numeric code — we let the interpreter's default error path surface
the install hint message verbatim so the user sees ``pip install
'kgspin-core[<extra>]'`` unedited.
"""
from __future__ import annotations

from enum import IntEnum


class ExitCode(IntEnum):
    OK = 0
    PARTIAL_FAILURE = 1
    INPUT_NOT_FOUND = 2
    PARSE_ERROR = 3
    VALIDATION_ERROR = 4
    EMPTY_RESULT = 5
    COMPILE_ERROR = 6
    BACKEND_ERROR = 7
    SAVE_ERROR = 8
