"""
kgspin — command-line interface for the kgspin-core library.

This module is the entry point for the ``kgspin`` console script. It
defines the top-level ``argparse`` parser, registers one subparser per
subcommand with rich help text and examples, and dispatches to the
corresponding function in :mod:`kgspin_core.cli.commands`.

The dispatch layer is intentionally lightweight: ``main.py`` imports
only stdlib modules so that ``kgspin --help`` and ``kgspin --version``
return instantly without paying the cost of importing the full
kgspin-core dependency tree (spacy, sentence-transformers, etc.). Every
subcommand implementation does its heavy imports function-locally.

Subcommands:

    kgspin backends             List registered LLM backends and install status
    kgspin validate-disjoint    Enforce bundle examples ∩ eval-entity-set = ∅
    kgspin config show          Print where kgspin reads settings from and writes to

Core retired ``compile``, ``lint``,
``inspect``, ``list-bundles`` and ``list-relationships`` — every one of them
compiled or read the v0.2.x compiled-bundle directory format, which is
deleted with its type and its compiler. (``extract`` went earlier, with the
legacy dispatch funnel.) Core no longer ships a bundle compiler: the v6.3
artifact it reads is produced by kgspin-blueprint.

Run ``kgspin <command> --help`` for per-command options and examples.
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional


# Keep module-level imports to stdlib only. Anything under ``kgspin_core``
# is imported function-locally inside each subcommand implementation so
# that ``kgspin --help`` stays snappy.


def _get_package_version() -> str:
    """Return the installed kgspin-core version string, or ``"unknown"``."""
    try:
        from importlib.metadata import version as _version

        return _version("kgspin-core")
    # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Top-level help text
# ---------------------------------------------------------------------------

_DESCRIPTION = """\
kgspin — command-line interface for the kgspin-core library.

A thin wrapper over the library's functions,
exposed as one-shot shell commands for dev-time tasks: probe which LLM
backends are installed in the current environment, and enforce the
example-vs-eval-set disjointness gate on a bundle.
"""

_EPILOG = """\
common flows
------------
  # See what LLM backends are installed in this venv
  kgspin backends

  # Fail the build if a bundle's examples name a held-out eval entity
  kgspin validate-disjoint bundle.yaml eval-entity-set.json

  # Where does kgspin write, and why?
  kgspin config show

global options
--------------
  --data-root DIR   The data folder for this command (beats KGSPIN_DATA_ROOT).
  --namespace NAME  This checkout's folder under the data root (beats KGSPIN_NAMESPACE).
  -v, --verbose     Enable DEBUG-level logging across every subcommand.
  -q, --quiet       Suppress INFO logs (errors still shown).
  --version         Print the installed kgspin-core version and exit.

exit codes
----------
  0   ok
  1   partial failure (main op succeeded, some sub-items failed)
  2   input file/dir not found
  3   parse error
  4   validation error (missing or invalid flag)
  5   empty result
  6   compile error
  7   backend config error
  8   save error

(The exit-code table is the full ``ExitCode`` enum in ``cli/constants.py``,
which is a shared contract with other front ends; the codes no
surviving subcommand can return are still reserved rather than renumbered.)

See ``kgspin <command> --help`` for per-command options and examples.
"""


# ---------------------------------------------------------------------------
# Subcommand parser registration
# ---------------------------------------------------------------------------


# _add_compile_parser / _add_lint_parser / _add_inspect_parser /
# _add_list_bundles_parser / _add_list_relationships_parser DELETED by
# the compile-path cutover, with the five `commands.cmd_*` they
# registered. `compile` produced the v0.2.x compiled-bundle format; the other
# four read it. The format, its type, `cli/bundle_io.py` and
# `agents/pattern_compiler.py` are all deleted — see the notes in
# `cli/commands.py`. `kgspin` keeps `backends` and `validate-disjoint`, the two
# subcommands that never named a compiled bundle.


def _add_config_parser(sub: "argparse._SubParsersAction") -> None:
    p = sub.add_parser(
        "config",
        help="Show where kgspin reads settings from and writes to.",
        description=(
            "Print the data root and namespace, where each came from, every location derived from them, the "
            "per-path variables in effect, the locations that do not follow the data root, and the model-library "
            "cache variables. Read-only: it creates nothing."
        ),
        epilog="examples:\n  kgspin config show\n  kgspin config show --json\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    csub = p.add_subparsers(dest="config_command", metavar="ACTION", required=True)
    show = csub.add_parser("show", help="Print the resolved locations.")
    show.add_argument("--json", action="store_true", help="Print one JSON object.")


def _add_backends_parser(sub: "argparse._SubParsersAction") -> None:
    sub.add_parser(
        "backends",
        help="List registered LLM backends and install status.",
        description=(
            "Print every backend registered with ``create_backend``, along "
            "with whether its required SDK is importable in the current "
            "environment. Missing SDKs are shown with the ``pip install`` "
            "command needed to enable them."
        ),
        epilog=(
            "examples:\n"
            "  kgspin backends\n"
            "\n"
            "Output columns: NAME, STATUS, INSTALL HINT (for missing only)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def _add_validate_disjoint_parser(sub: "argparse._SubParsersAction") -> None:
    p = sub.add_parser(
        "validate-disjoint",
        help="Enforce that bundle examples/rules are disjoint from an eval set.",
        description=(
            "The example∩eval=∅ gate (clean-seed program part 4). Loads a "
            "bundle (source YAML or compiled JSON) and an eval-entity-set.json, "
            "then fails the build if any EXAMPLE field (pos/neg examples, "
            "semantic prose, prompts) or RULE/CONFIG token (keywords, "
            "stoplists, blocklists) names an entity in the eval set — including "
            "alias / subsidiary / surface-variant forms. The gate is "
            "domain-agnostic and hardcodes no company; the eval set is the "
            "input. Entity-matching is shared with the extraction seed-lock "
            "path, so the gate sees entities the way extraction does."
        ),
        epilog=(
            "examples:\n"
            "  kgspin validate-disjoint financial.yaml eval-entity-set.json --compiled-artifact bundle.json\n"
            "  kgspin validate-disjoint bundle.yaml eval.json --compiled-artifact bundle.json --format json\n"
            "\n"
            "Exit codes: 0 disjoint (clean), 4 intersection found (leak), "
            "2 missing file, 3 parse failure or a refused compiled artifact."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "bundle",
        type=_path_arg,
        metavar="BUNDLE",
        help="Path to the bundle (.yaml/.yml source or compiled .json).",
    )
    p.add_argument(
        "eval_entity_set",
        type=_path_arg,
        metavar="EVAL_SET",
        help="Path to eval-entity-set.json (held-out evaluation entities).",
    )
    p.add_argument(
        "--compiled-artifact",
        type=_path_arg,
        required=True,
        metavar="BUNDLE_JSON",
        help="The COMPILED artifact (list_fields, schema >= 6.3.47) whose corporate_legal_forms field the "
             "normaliser strips trailing legal designations with. Required: the authored bundle "
             "carries no compiled lists, and the gate never falls back to a literal or an empty list.",
    )
    p.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text). 'json' emits the full offender list.",
    )


class _QueryKeyValueAction(argparse.Action):
    """argparse action for ``--query KEY=VALUE`` flags.

    Repeated ``--query`` flags are merged
    into a single dict. Missing ``=`` raises a clean argparse error.
    Later keys overwrite earlier ones on collision.
    """

    def __call__(self, parser, namespace, values, option_string=None):  # noqa: ARG002
        if "=" not in values:
            parser.error(
                f"argument --query: expected KEY=VALUE format, got {values!r}. "
                f"Example: --query form_type=10-K --query year=2024"
            )
        key, _, value = values.partition("=")
        key = key.strip()
        if not key:
            parser.error(
                f"argument --query: empty key in {values!r}. "
                f"Example: --query form_type=10-K"
            )
        existing = getattr(namespace, self.dest, None)
        if existing is None:
            existing = {}
        existing[key] = value
        setattr(namespace, self.dest, existing)


# ``kgspin corpus`` subcommand retired 2026-04-17.
# The admin service's Resource Registry owns corpus listing / fetch / search
# now. Core is a pure extraction engine; it does not ship a CLI
# surface for admin-owned state. Operators use admin's Navigator UI
# or the admin HTTP API directly.
#
# If sibling-repo scripts relied on the subcommand, migrate to
# ``ResourceRegistryClient.list(ResourceKind.CORPUS_DOCUMENT)`` +
# ``read_pointer(resource.pointer)``.


# ---------------------------------------------------------------------------
# Type converters used by argparse
# ---------------------------------------------------------------------------


def _path_arg(s: str):
    """argparse type converter that returns a ``pathlib.Path`` without
    requiring the module to be imported at module load time.
    """
    from pathlib import Path

    return Path(s)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kgspin",
        description=_DESCRIPTION,
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"kgspin-core {_get_package_version()}",
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    verbosity.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress INFO logs (errors still shown).",
    )
    parser.add_argument(
        "--data-root",
        metavar="DIR",
        default=None,
        help="The data folder for this command (beats KGSPIN_DATA_ROOT and the config files).",
    )
    parser.add_argument(
        "--namespace",
        metavar="NAME",
        default=None,
        help="This checkout's folder under the data root (beats KGSPIN_NAMESPACE).",
    )

    sub = parser.add_subparsers(
        dest="command",
        metavar="COMMAND",
        required=True,
    )
    _add_backends_parser(sub)
    _add_validate_disjoint_parser(sub)
    _add_config_parser(sub)
    # _add_corpus_parser retired — see module note above.

    return parser


def _configure_logging(verbose: bool, quiet: bool) -> None:
    if verbose:
        level = logging.DEBUG
    elif quiet:
        level = logging.WARNING
    else:
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(message)s",
        stream=sys.stderr,
    )


def _bootstrap_config() -> int | None:
    """Run the config bootstrap for every non-help CLI invocation.

    Returns a non-zero exit code on first-run / validation failure so
    ``main`` can propagate it; returns ``None`` on success. Side effect:
    when successful, legacy structural env vars are populated from
    ``config.yaml`` so existing env-reading call sites keep working
    during the alpha compatibility window.
    """
    import yaml
    from pydantic import ValidationError

    from kgspin_core.config import (
        ConfigBootstrapError,
        apply_settings_to_env,
        load_settings,
    )

    try:
        settings = load_settings()
    except ConfigBootstrapError as exc:
        print(exc.message, file=sys.stderr)
        return 1
    except ValidationError as exc:
        print(
            "config.yaml failed validation. Fix the following field(s) and re-run:",
            file=sys.stderr,
        )
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", ()))
            print(f"  - {loc}: {err.get('msg')}", file=sys.stderr)
        return 1
    except (ValueError, OSError, yaml.YAMLError) as exc:
        print(f"config.yaml cannot be used: {exc}", file=sys.stderr)
        return 1

    apply_settings_to_env(settings)
    return None


def _resolve_data_root(args: argparse.Namespace):
    """Resolve the data root, report it on stderr, pass it to child processes and point the model libraries' caches
    under it when it was set explicitly. Runs before any model library is imported. Returns the resolution, or an
    exit code when the data root cannot be used."""
    import os

    from kgspin_core import data_root

    try:
        res = data_root.resolve(args.data_root, args.namespace)
        if args.command != "config":   # `config show` writes nothing; every other command creates the root 0700
            data_root.prepare(res)
    except data_root.DataRootError as exc:
        print(f"kgspin: {exc}", file=sys.stderr)
        return 4
    data_root.export_env(os.environ, res)
    data_root.apply_library_cache_env(res=res)
    print(data_root.log_line(res), file=sys.stderr)
    return res


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    _configure_logging(args.verbose, args.quiet)

    res = _resolve_data_root(args)
    if isinstance(res, int):
        return res
    if args.command == "config":
        # read-only: no first-run config.yaml copy
        from .config_show import cmd_config_show
        return cmd_config_show(args, res)

    # First-run bootstrap: copy template → config.yaml if missing,
    # load settings, bridge them to the legacy structural env vars the
    # rest of the codebase still reads. Runs after argparse so
    # ``kgspin --help`` / ``kgspin --version`` (handled by argparse via
    # SystemExit) don't trigger bootstrap.
    bootstrap_rc = _bootstrap_config()
    if bootstrap_rc is not None:
        return bootstrap_rc

    # Defer the commands import so ``kgspin --help`` and ``kgspin --version``
    # don't trigger spacy / sentence-transformers imports.
    from . import commands

    dispatch = {
        # "compile" / "lint" / "inspect" / "list-bundles" /
        # "list-relationships" retired by the compile-path cutover
        # with the v0.2.x compiled-bundle format they compiled and read.
        "backends": commands.cmd_backends,
        "validate-disjoint": commands.cmd_validate_disjoint,
        # "corpus" retired — admin owns the Resource Registry.
    }

    handler = dispatch.get(args.command)
    if handler is None:
        parser.error(f"unknown command: {args.command!r}")
        return 2  # argparse.error already raises SystemExit, this is belt-and-suspenders

    try:
        return int(handler(args))
    except KeyboardInterrupt:
        sys.stderr.write("\naborted\n")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
