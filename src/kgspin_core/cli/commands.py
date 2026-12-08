"""
Subcommand implementations for the ``kgspin`` CLI.

Every function here has the signature ``cmd_<name>(args) -> int`` where
``args`` is the parsed ``argparse.Namespace`` produced by ``main.py``
and the return value is the process exit code (an ``ExitCode``
member from ``constants.py``).

All heavy imports (spacy, sentence-transformers, the full
``kgspin_core`` tree) are function-local so that ``kgspin --help``,
``kgspin --version``, and ``kgspin backends`` stay responsive.
Startup cost for those commands should be single-digit milliseconds.

Serialization note: ``kgspin extract`` calls ``ExtractionResult.to_dict()``
directly (which already exists in ``kgspin_core.models.lineage``) — we
do NOT write a CLI-local serializer. Single source of truth for the JSON schema
shared with the API and MCP front ends.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path

from .constants import ExitCode

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# compile — removed
#
# `cmd_compile` was the ONLY production entrypoint to core's bundle compiler.
# It loaded a patterns YAML, ran `PatternCompilerAgent.compile_bundle_sync`,
# applied `kgspin_core.compile.apply_yaml_post_process`, and wrote an
# compiled-bundle directory — the v0.2.x format. Every one of those
# four pieces is deleted this sprint. The v6.3 artifact core actually reads
# (`artifact_format: 2`) is produced by kgspin-blueprint's own
# `scripts/v63/compile_v63.py`, which never called into core.
#
# `_load_bundle_tuple` went with it: a deferred-import shim over
# `cli.utils.load_bundle`, which read the same deleted format.
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# extract — removed
#
# `cmd_extract` existed to construct `KnowledgeGraphExtractor` and call
# `run_pipeline` — the legacy dispatch funnel. Both are gone, so the
# subcommand went with them rather than being left as a shell that raises.
# A v6.3 replacement is a compiled-flow entrypoint, not a rewrite of this
# function, and it is NOT in this sprint's scope (see dev-report.md
# "Named consequences").
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# lint / inspect / list-bundles / list-relationships — removed
#
# All four read the v0.2.x compiled-bundle format, and there is no longer
# such a thing to read:
#
#   * `cmd_lint` converted patterns through `patterns_to_definitions`, which
#     returned `PatternDefinition` objects from the deleted
#     `agents/pattern_compiler.py`. The type-hierarchy and ambiguity linters it
#     called (`cli/type_validator.py`) are NOT deleted — they take the raw
#     patterns dict and are still importable — but the registry half of the
#     command had no supplier left.
#   * `cmd_inspect`, `cmd_list_bundles` and `cmd_list_relationships` all went
#     through `_load_bundle_tuple` -> `cli.utils.load_bundle` ->
#     the deleted dataclass's `load(directory)`, and printed `entity_parent_types` /
#     `relationship_constraints` / `max_chunk_size` — legacy dataclass fields
#     that the v6.3 artifact does not carry under any name.
#
# They are deleted rather than re-pointed at `NativeBundle`: re-pointing is a
# new v6.3 inspection surface with its own field selection, which is a product
# decision and not this sprint's scope. Reported in dev-report.md under
# "Named consequences".
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------


# Map each backend name to the top-level SDK module we should probe for.
# ``ollama`` uses the core ``requests`` dependency (a hard dependency),
# so it's always installed. ``gliner`` needs the ``gliner`` package.
_BACKEND_MODULE_MAP = {
    "anthropic": ("anthropic", "kgspin-core[anthropic]"),
    "gemini": ("google.genai", "kgspin-core[gemini]"),
    "ollama": (None, None),  # hard-dep (requests); always installed
    "nexa": ("openai", "kgspin-core[local]"),
    "openai": ("openai", "kgspin-core[openai]"),
    "mistral": ("mistralai", "kgspin-core[mistral]"),
    "gliner": ("gliner", None),  # standalone package, not a kgspin-core extra
}


# ``cmd_corpus`` + helpers retired 2026-04-17.
# The admin service's Resource Registry owns corpus listing / fetch / search
# via its Navigator UI + HTTP API. Core is a pure extraction engine
# ("Core is the Extraction Engine; Admin is the Registry
# Sovereign"). If you need CLI corpus introspection, use admin's
# `/resources?kind=corpus_document` endpoint directly, or run admin's
# own CLI.


def cmd_backends(args: argparse.Namespace) -> int:  # noqa: ARG001  # uniform-cmd-dispatch-signature
    from kgspin_core.agents.backends import get_registered_backends

    registered = get_registered_backends()

    # Column widths chosen so the table stays under 80 cols for typical terminals
    name_w = max(len("BACKEND"), max(len(n) for n in registered))
    status_w = len("missing  ")
    hint_w = 40

    header = f"{'BACKEND':<{name_w}}  {'STATUS':<{status_w}}  {'INSTALL HINT (if missing)':<{hint_w}}"
    print(header)
    print("-" * len(header))

    for name in registered:
        module_name, extra_hint = _BACKEND_MODULE_MAP.get(name, (None, None))
        if module_name is None:
            # Either an always-installed backend (ollama) or one with no
            # extras mapping (shouldn't happen for registered backends).
            status = "installed"
            hint = "-"
        else:
            try:
                spec = importlib.util.find_spec(module_name)
            except (ImportError, ValueError):
                spec = None
            if spec is not None:
                status = "installed"
                hint = "-"
            else:
                status = "missing"
                hint = (
                    f"pip install '{extra_hint}'"
                    if extra_hint
                    else f"pip install {module_name}"
                )

        print(f"{name:<{name_w}}  {status:<{status_w}}  {hint:<{hint_w}}")

    return ExitCode.OK


# ---------------------------------------------------------------------------
# validate-disjoint — the example∩eval=∅ enforcement gate (clean-seed part 4)
# ---------------------------------------------------------------------------


def cmd_validate_disjoint(args: argparse.Namespace) -> int:
    """Fail the build if a bundle's examples / rule-config tokens name any
    entity in the held-out eval set.

    The gate is domain-agnostic and entity-set-parameterized: it takes the
    eval set as input (``eval-entity-set.json``) and hardcodes no company.
    Exit ``VALIDATION_ERROR`` (4) on intersection, ``OK`` (0) when disjoint.
    """
    bundle_path: Path = args.bundle
    eval_set_path: Path = args.eval_entity_set

    if not bundle_path.exists():
        logger.error("bundle not found: %s", bundle_path)
        return ExitCode.INPUT_NOT_FOUND
    if not eval_set_path.exists():
        logger.error("eval-entity-set not found: %s", eval_set_path)
        return ExitCode.INPUT_NOT_FOUND

    compiled_path: Path = args.compiled_artifact
    if not compiled_path.exists():
        logger.error("compiled artifact not found: %s", compiled_path)
        return ExitCode.INPUT_NOT_FOUND

    from kgspin_core.execution.disjointness_gate import validate_examples_disjoint
    from kgspin_core.execution.eval_disjointness_normalize import legal_forms_from_compiled, pack_block_from_compiled

    try:
        # The legal forms come from the compiled artifact's corporate_legal_forms block; every load
        # refusal applies (old shape, missing / empty block, malformed entry), never an empty list. R12: the leading
        # determiners are its definite_determiners block, whole
        legal_forms = legal_forms_from_compiled(compiled_path)
        determiners = pack_block_from_compiled(compiled_path, "definite_determiners", reader="validate-disjoint")
    except Exception as e:  # PackShapeRefusal, JSON errors
        logger.error("compiled artifact refused: %s: %s", type(e).__name__, e)
        return ExitCode.PARSE_ERROR

    try:
        result = validate_examples_disjoint(bundle_path, eval_set_path, legal_forms=legal_forms,
                                            leading_determiners=determiners)
    except Exception as e:  # parse / schema failures
        logger.error(
            "disjointness check failed to run: %s: %s", type(e).__name__, e
        )
        return ExitCode.PARSE_ERROR

    if args.format == "json":
        payload = {
            "is_disjoint": result.is_disjoint,
            "stats": result.stats,
            "offenders": [
                {
                    "field_path": o.field_path,
                    "field_class": o.field_class,
                    "token": o.token,
                    "matched_eval_entity": o.matched_eval_entity,
                    "eval_entity_type": o.eval_entity_type,
                    "match_tier": o.match_tier,
                }
                for o in result.offenders
            ],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        s = result.stats
        if result.is_disjoint:
            print(
                f"PASS: bundle is disjoint from eval set "
                f"({s.get('eval_entities', 0)} eval entities / "
                f"{s.get('eval_aliases', 0)} aliases; "
                f"{s.get('example_fields_scanned', 0)} example + "
                f"{s.get('rule_fields_scanned', 0)} rule/config strings scanned)."
            )
        else:
            print(
                f"FAIL: {len(result.offenders)} eval-set intersection(s) found "
                f"(bundle must not name held-out eval entities):",
                file=sys.stderr,
            )
            for o in result.offenders:
                print(f"  {o}", file=sys.stderr)

    return ExitCode.OK if result.is_disjoint else ExitCode.VALIDATION_ERROR
