"""``kgspin config show [--json]``: where kgspin reads settings from and writes to, and why.

Read-only: it resolves every location and prints it; it creates no folder and no ``config.yaml``, and imports no
model library.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

#: per-path variables that override one location each (they always win over the data root)
PATH_OVERRIDES = (
    "KGSPIN_PLUGIN_CACHE_DIR",
    "KGSPIN_CANDIDATE_TRACE_PATH",
    "KGSPIN_FANOUT_DIAGNOSTIC_PATH",
    "KGSPIN_CACHE_ROOT_DEFAULT",
    "KGSPIN_ONNX_CACHE",
    "KGSPIN_EXTRACT_SLOT_DIR",
    "KGSPIN_CORE_CONFIG",
)


def _entry(path: Any, override: str | None = None, note: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"path": str(path)}
    if override and os.environ.get(override):
        out["set_by"] = override
    if note:
        out["note"] = note
    return out


def build_record(res=None) -> dict[str, Any]:
    """The full ``config show`` record: the resolution, every path, the exceptions and the library caches."""
    from kgspin_core import data_root
    from kgspin_core.config import resolve_config_path
    from kgspin_core.execution import _candidate_trace, _diagnostic_logger
    from kgspin_core.plugin_fetcher import _default_cache_dir
    from kgspin_core.storage import cache_roots
    from kgspin_core.tools import extract_slots
    from kgspin_core.tools.gliner_tool import ONNX_CACHE_ENV

    r = res or data_root.resolve()
    record = data_root.describe(r)

    plugins = os.environ.get("KGSPIN_PLUGIN_CACHE_DIR") or _default_cache_dir()
    cand = os.environ.get("KGSPIN_CANDIDATE_TRACE_PATH") or _candidate_trace._default_path()
    fan = os.environ.get("KGSPIN_FANOUT_DIAGNOSTIC_PATH") or _diagnostic_logger._default_path()
    onnx = Path(os.environ[ONNX_CACHE_ENV]).expanduser() if os.environ.get(ONNX_CACHE_ENV) \
        else data_root.shared_dir("models", r) / "onnx"
    named = cache_roots.default_root().rstrip("/") + "/<name>"
    runner_out = data_root.own_dir("outputs", r) if r.explicit else "./kgspin-out"
    record["paths"] = {
        "plugin_cache": _entry(plugins, "KGSPIN_PLUGIN_CACHE_DIR"),
        "named_caches": _entry(named, "KGSPIN_CACHE_ROOT_DEFAULT",
                               "KGSPIN_CACHE_ROOT_<NAME> moves one cache"),
        "onnx_exports": _entry(onnx, ONNX_CACHE_ENV),
        "candidate_trace": _entry(cand, "KGSPIN_CANDIDATE_TRACE_PATH"),
        "fanout_diagnostic_trace": _entry(fan, "KGSPIN_FANOUT_DIAGNOSTIC_PATH"),
        "runner_outputs": _entry(runner_out, None,
                                 None if r.explicit else "in the working folder; set a data root to move it"),
        "old_cache_read": _entry(data_root.legacy_cache_root(), None,
                                 "read only: items cached here before are used until the new place has them"),
    }
    overrides = {v: os.environ[v] for v in PATH_OVERRIDES if os.environ.get(v)}
    overrides.update({k: v for k, v in os.environ.items()
                      if k.startswith(cache_roots.ENV_PREFIX) and k != cache_roots.ENV_DEFAULT and v})
    record["overrides_in_effect"] = dict(sorted(overrides.items()))
    record["exceptions"] = {
        "extract_slot_pool": _entry(extract_slots._dir_path(), extract_slots.ENV_DIR,
                                    "one pool per machine: does not follow the data root"),
        "quickstart_outputs": _entry("./kgspin-quickstart-out", None, "in the working folder; --out moves it"),
        "config_file": _entry(resolve_config_path(), "KGSPIN_CORE_CONFIG"),
    }
    record["library_caches"] = data_root.library_cache_report(res=r)
    record["warnings"] = list(r.warnings)
    return record


def _print_text(record: dict[str, Any]) -> None:
    w = sys.stdout.write
    for key in ("data_root", "data_root_source", "namespace", "namespace_source", "local_file",
                "data_root_explicit", "temp_fallback"):
        w(f"{key}: {record[key]}\n")
    w("config_files_read: " + (", ".join(record["config_files_read"]) or "none") + "\n")
    for section in ("paths", "exceptions"):
        w(f"{section}:\n")
        for name, e in record[section].items():
            extra = [f"set by {e['set_by']}"] if "set_by" in e else []
            if "note" in e:
                extra.append(e["note"])
            w(f"  {name}: {e['path']}" + (f"  ({'; '.join(extra)})" if extra else "") + "\n")
    w("overrides_in_effect:" + ("\n" if record["overrides_in_effect"] else " none\n"))
    for k, v in record["overrides_in_effect"].items():
        w(f"  {k}={v}\n")
    w("library_caches:\n")
    for var, e in record["library_caches"].items():
        if e["value"] is None:
            w(f"  {var}: not set (the library's own default)\n")
        elif e["value"] == "n/a":
            w(f"  {var}: {e['set_by']}\n")
        else:
            w(f"  {var}: {e['value']}  (set by {e['set_by']})\n")
    for msg in record["warnings"]:
        w(f"warning: {msg}\n")


def cmd_config_show(args, res=None) -> int:
    record = build_record(res)
    if getattr(args, "json", False):
        sys.stdout.write(json.dumps(record, indent=2) + "\n")
    else:
        _print_text(record)
    return 0
