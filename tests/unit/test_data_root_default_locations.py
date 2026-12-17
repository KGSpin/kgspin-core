"""Every location kgspin-core picks on its own follows the data root; every per-path variable still wins; items
cached at the old place are still read; the locations that do not follow the root stay where they were."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import stat
from pathlib import Path

import pytest

from kgspin_core import data_root as dr

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "scripts" / "spec" / "run_extract.py"
PLUGIN = '__version__ = "1.0.0"\nVALUE = "{}"\n'


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.lstat().st_mode)


@pytest.fixture()
def world(tmp_path, monkeypatch, no_library_cache_env):
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    for v in ("KGSPIN_PLUGIN_CACHE_DIR", "KGSPIN_CANDIDATE_TRACE_PATH", "KGSPIN_FANOUT_DIAGNOSTIC_PATH",
              "KGSPIN_CACHE_ROOT_DEFAULT", "KGSPIN_ONNX_CACHE", "KGSPIN_EXTRACT_SLOT_DIR", "KGSPIN_CORE_CONFIG",
              "KGSPIN_ADMIN_URL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.chdir(work)
    dr.reset_cache()
    return {"home": home, "work": work, "tmp": tmp_path, "root": tmp_path / "root"}


@pytest.fixture()
def rooted(world, monkeypatch):
    monkeypatch.setenv(dr.ENV_ROOT, str(world["root"]))
    return world


def _nothing_in_home_cache_or_cwd(w) -> None:
    assert not (w["home"] / ".cache").exists()
    assert list(w["work"].iterdir()) == []


class _FakeAdmin:
    """Stands in for the admin service: answers one plugin fetch."""

    def __init__(self, monkeypatch, version="1.0.0", value="fetched"):
        from kgspin_core import plugin_fetcher

        self.calls = 0
        body = json.dumps({"name": "p", "version": version, "code": PLUGIN.format(value)}).encode()

        class _Resp:
            def __enter__(s):
                return s

            def __exit__(s, *a):
                return False

            def read(s):
                return body

        def _urlopen(url, timeout=None):
            self.calls += 1
            return _Resp()

        monkeypatch.setattr(plugin_fetcher.urllib.request, "urlopen", _urlopen)


def _fetcher():
    from kgspin_core.plugin_fetcher import AdminPluginFetcher
    return AdminPluginFetcher(admin_url="http://admin.invalid")


# ── A2 plugins ───────────────────────────────────────────────────────────────

def test_a_fetched_plugin_lands_under_the_root_owner_only(rooted, monkeypatch):
    _FakeAdmin(monkeypatch)
    path = _fetcher().fetch("p", "1.0.0")
    cache = rooted["root"] / "shared" / "cache" / "plugins"
    assert path == cache / "p" / "1.0.0" / "plugin.py" and path.is_file()
    assert _mode(cache) == 0o700 and _mode(cache / "p" / "1.0.0") == 0o700
    _nothing_in_home_cache_or_cwd(rooted)


def test_the_plugin_cache_variable_still_wins(rooted, monkeypatch):
    monkeypatch.setenv("KGSPIN_PLUGIN_CACHE_DIR", str(rooted["tmp"] / "mine"))
    _FakeAdmin(monkeypatch)
    assert _fetcher().fetch("p", "1.0.0") == rooted["tmp"] / "mine" / "p" / "1.0.0" / "plugin.py"
    assert not rooted["root"].exists()


def test_the_plugin_cache_under_an_explicit_root_is_still_checked(rooted, monkeypatch):
    from kgspin_core.private_dirs import UnsafeFolder
    cache = rooted["root"] / "shared" / "cache" / "plugins"
    cache.parent.mkdir(parents=True)
    real = rooted["tmp"] / "elsewhere"
    real.mkdir()
    cache.symlink_to(real)
    _FakeAdmin(monkeypatch)
    with pytest.raises(UnsafeFolder, match="link"):
        _fetcher().fetch("p", "1.0.0")


def _old_plugin(home: Path, value="old") -> Path:
    leaf = home / ".cache" / "kgspin" / "plugins" / "p" / "1.0.0"
    for d in (home / ".cache", home / ".cache" / "kgspin", home / ".cache" / "kgspin" / "plugins",
              leaf.parent, leaf):
        d.mkdir(exist_ok=True)
        d.chmod(0o700)
    f = leaf / "plugin.py"
    f.write_text(PLUGIN.format(value))
    f.chmod(0o644)
    return f


def test_a_plugin_cached_at_the_old_place_is_read_without_a_fetch(world, monkeypatch):
    old = _old_plugin(world["home"])
    admin = _FakeAdmin(monkeypatch)
    assert _fetcher().fetch("p", "1.0.0") == old
    assert admin.calls == 0


def test_an_unsafe_old_plugin_is_skipped_and_fetched_again(world, monkeypatch):
    old = _old_plugin(world["home"])
    old.parent.chmod(0o755)          # the old leaf folder is open to others
    admin = _FakeAdmin(monkeypatch)
    path = _fetcher().fetch("p", "1.0.0")
    assert path == world["home"] / "kgspin-data" / "shared" / "cache" / "plugins" / "p" / "1.0.0" / "plugin.py"
    assert admin.calls == 1


def test_a_linked_old_plugin_is_skipped(world, monkeypatch):
    old = _old_plugin(world["home"])
    real = world["tmp"] / "real.py"
    real.write_text(PLUGIN.format("planted"))
    old.unlink()
    old.symlink_to(real)
    admin = _FakeAdmin(monkeypatch)
    assert _fetcher().fetch("p", "1.0.0") != old and admin.calls == 1


def test_the_new_plugin_wins_over_the_old_one(world, monkeypatch):
    _old_plugin(world["home"])
    new = world["home"] / "kgspin-data" / "shared" / "cache" / "plugins" / "p" / "1.0.0" / "plugin.py"
    new.parent.mkdir(parents=True)
    new.write_text(PLUGIN.format("new"))
    assert _fetcher().fetch("p", "1.0.0") == new


def test_a_wrong_version_at_the_old_place_is_fetched_again(world, monkeypatch):
    old = _old_plugin(world["home"])
    old.write_text('__version__ = "0.9"\n')
    admin = _FakeAdmin(monkeypatch)
    assert _fetcher().fetch("p", "1.0.0") != old and admin.calls == 1


def test_a_plugin_cache_variable_turns_the_old_place_off(world, monkeypatch):
    _old_plugin(world["home"])
    monkeypatch.setenv("KGSPIN_PLUGIN_CACHE_DIR", str(world["tmp"] / "mine"))
    admin = _FakeAdmin(monkeypatch)
    assert _fetcher().fetch("p", "1.0.0") == world["tmp"] / "mine" / "p" / "1.0.0" / "plugin.py"
    assert admin.calls == 1


def test_config_yaml_plugins_cache_dir_still_wins(world, monkeypatch):
    from kgspin_core.config import apply_settings_to_env, load_settings
    cfg = world["tmp"] / "c.yaml"
    cfg.write_text(f"plugins:\n  cache_dir: {world['tmp'] / 'from-config'}\n")
    monkeypatch.delenv("KGSPIN_PLUGIN_CACHE_DIR", raising=False)
    saved = dict(os.environ)
    try:
        apply_settings_to_env(load_settings(config_path=cfg))
        assert _fetcher().cache_dir == world["tmp"] / "from-config"
    finally:
        os.environ.clear()
        os.environ.update(saved)


# ── A3 / A4 traces ───────────────────────────────────────────────────────────

TRACES = [
    ("kgspin_core.execution._diagnostic_logger", "KGSPIN_FANOUT_DIAGNOSTIC", "kgspin-fanout-diagnostic-trace.jsonl"),
    ("kgspin_core.execution._candidate_trace", "KGSPIN_CANDIDATE_TRACE", "kgspin-candidate-trace.jsonl"),
]


def _write_trace_line(mod, monkeypatch):
    monkeypatch.setattr(mod, "_handle", None)
    monkeypatch.setattr(mod, "_enabled_cache", None)
    h = mod._open_handle()
    try:
        h.write("{}\n")
    finally:
        h.close()
        monkeypatch.setattr(mod, "_handle", None)


@pytest.mark.parametrize("module, flag, name", TRACES)
def test_a_trace_lands_under_the_root_in_the_namespace_owner_only(rooted, monkeypatch, module, flag, name):
    monkeypatch.setenv(dr.ENV_NAMESPACE, "feat-x")
    mod = importlib.import_module(module)
    monkeypatch.setenv(flag, "1")
    monkeypatch.delenv(mod._ENV_PATH, raising=False)
    _write_trace_line(mod, monkeypatch)
    target = rooted["root"] / "kgspin-core" / "feat-x" / "logs" / "traces" / name
    assert target.is_file() and _mode(target) == 0o600 and _mode(target.parent) == 0o700
    _nothing_in_home_cache_or_cwd(rooted)


@pytest.mark.parametrize("module, flag, name", TRACES)
def test_the_trace_path_variable_still_wins(rooted, monkeypatch, module, flag, name):
    mod = importlib.import_module(module)
    monkeypatch.setenv(flag, "1")
    target = rooted["tmp"] / "my-trace.jsonl"
    monkeypatch.setenv(mod._ENV_PATH, str(target))
    _write_trace_line(mod, monkeypatch)
    assert target.is_file() and not rooted["root"].exists()


# ── A5 named caches ──────────────────────────────────────────────────────────

def test_named_caches_follow_the_root_and_the_variables_still_win(rooted, monkeypatch):
    from kgspin_core.storage import cache_roots
    assert cache_roots.cache_root("webbodies") == (rooted["root"] / "shared/cache/webbodies").as_uri()
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_DEFAULT", "s3://b/p")
    assert cache_roots.cache_root("webbodies") == "s3://b/p/webbodies"
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_WEBBODIES", "s3://b/bodies")
    assert cache_roots.cache_root("webbodies") == "s3://b/bodies"
    _nothing_in_home_cache_or_cwd(rooted)


# ── A6 ONNX exports ──────────────────────────────────────────────────────────

def test_onnx_exports_follow_the_root(rooted):
    from kgspin_core.tools.gliner_tool import onnx_export_dir
    assert onnx_export_dir("org/model") == rooted["root"] / "shared/models/onnx/org--model"
    _nothing_in_home_cache_or_cwd(rooted)


def test_the_onnx_variable_still_wins(rooted, monkeypatch):
    from kgspin_core.tools.gliner_tool import onnx_export_dir
    monkeypatch.setenv("KGSPIN_ONNX_CACHE", str(rooted["tmp"] / "onnx"))
    assert onnx_export_dir("org/model") == rooted["tmp"] / "onnx" / "org--model"


def test_an_onnx_export_made_at_the_old_place_is_still_read(world):
    from kgspin_core.tools.gliner_tool import onnx_export_dir
    old = world["home"] / ".cache/kgspin/onnx/org--model"
    old.mkdir(parents=True)
    new = world["home"] / "kgspin-data/shared/models/onnx/org--model"
    new.mkdir(parents=True)                       # an empty new folder does not hide the old export
    assert onnx_export_dir("org/model") == new    # no export anywhere yet: export into the new place
    (old / "model_quantized.onnx").write_bytes(b"x")
    assert onnx_export_dir("org/model") == old
    (new / "model_quantized.onnx").write_bytes(b"y")
    assert onnx_export_dir("org/model") == new


# ── A7 the extract-slot pool does not follow the root ───────────────────────

def test_the_slot_pool_stays_put_with_a_data_root(rooted, monkeypatch):
    from kgspin_core.tools import extract_slots
    assert extract_slots._dir_path() == rooted["home"] / ".cache" / "kgspin-extract-slots"
    monkeypatch.setenv("KGSPIN_EXTRACT_SLOT_DIR", str(rooted["tmp"] / "slots"))
    assert extract_slots.slot_dir() == rooted["tmp"] / "slots"
    assert extract_slots.max_concurrent() <= extract_slots.RULE_MAX == 2
    assert not rooted["root"].exists()


# ── A8 config.yaml ───────────────────────────────────────────────────────────

def test_with_no_config_anywhere_the_template_is_copied_into_the_working_folder_as_before(world, capsys):
    from kgspin_core.config import load_settings, resolve_config_path
    assert resolve_config_path() == world["work"] / "config.yaml"
    load_settings()
    assert (world["work"] / "config.yaml").is_file()
    assert sorted(p.name for p in world["home"].iterdir()) == []


def test_config_lookup_order(world, monkeypatch, tmp_path):
    import subprocess

    from kgspin_core.config import resolve_config_path
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    monkeypatch.chdir(repo / "sub")
    user = world["home"] / ".config" / "kgspin" / "core.yaml"
    user.parent.mkdir(parents=True)
    user.write_text("{}\n")
    assert resolve_config_path() == user
    top = repo / "config.yaml"
    top.write_text("{}\n")
    top.chmod(0o644)
    assert resolve_config_path() == top
    here = repo / "sub" / "config.yaml"
    here.write_text("{}\n")
    assert resolve_config_path() == here
    monkeypatch.setenv("KGSPIN_CORE_CONFIG", str(tmp_path / "named.yaml"))
    assert resolve_config_path() == tmp_path / "named.yaml"
    assert resolve_config_path(tmp_path / "explicit.yaml") == tmp_path / "explicit.yaml"


def test_a_committed_config_yaml_at_the_worktree_top_is_skipped(world, monkeypatch, tmp_path):
    import subprocess

    from kgspin_core.config import resolve_config_path
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    top = repo / "config.yaml"
    top.write_text("plugins:\n  cache_dir: /somewhere\n")
    top.chmod(0o644)
    subprocess.run(["git", "add", "config.yaml"], cwd=repo, check=True)
    monkeypatch.chdir(repo / "sub")
    assert resolve_config_path() == repo / "sub" / "config.yaml"


# ── A9 runner, A10 quickstart ────────────────────────────────────────────────

def _runner():
    spec = importlib.util.spec_from_file_location("_t_runner_out", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parsed_out(rx, monkeypatch, argv):
    seen = {}
    monkeypatch.setattr(rx, "_main", lambda args: seen.setdefault("args", args) and 0)
    rx.main(argv)
    return seen["args"]


def test_the_runner_writes_to_the_working_folder_with_no_data_root(world, monkeypatch, capsys):
    args = _parsed_out(_runner(), monkeypatch, ["--native", "b.json"])
    assert args.out == Path("kgspin-out")
    err = capsys.readouterr().err
    assert "kgspin data-root: " in err and "(default)" in err and "kgspin outputs: kgspin-out" in err


def test_the_runner_writes_under_an_explicit_root(rooted, monkeypatch):
    monkeypatch.setenv(dr.ENV_NAMESPACE, "feat-x")
    args = _parsed_out(_runner(), monkeypatch, ["--native", "b.json"])
    assert args.out == rooted["root"] / "kgspin-core" / "feat-x" / "outputs"
    assert args.data_root_record["data_root"] == str(rooted["root"])


def test_the_runner_out_flag_still_wins(rooted, monkeypatch):
    args = _parsed_out(_runner(), monkeypatch, ["--native", "b.json", "--out", "mine"])
    assert args.out == Path("mine")


def test_the_runner_refuses_an_unusable_root(world, monkeypatch, capsys):
    monkeypatch.setenv(dr.ENV_ROOT, "relative")
    assert _runner().main(["--native", "b.json"]) == 2
    assert "REFUSING TO START" in capsys.readouterr().err


def test_the_quickstart_writes_to_the_working_folder_and_hands_the_root_to_the_runner(rooted, monkeypatch):
    import subprocess
    import sys

    sys.path.insert(0, str(REPO / "packaging" / "kgspin" / "src"))
    try:
        quickstart = importlib.import_module("kgspin.quickstart")
    finally:
        sys.path.pop(0)
    seen = {}
    real_run = subprocess.run

    def _run(cmd, cwd=None, env=None, check=False, **kw):
        if cmd[0] == "git":        # the data-root resolution asks git for the worktree top
            return real_run(cmd, cwd=cwd, env=env, check=check, **kw)
        seen.update(cmd=cmd, cwd=cwd, env=env)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(quickstart.subprocess, "run", _run)
    monkeypatch.setattr(quickstart, "spacy_model_installed", lambda: quickstart.SPACY_MODEL_VERSION)
    monkeypatch.setattr(quickstart, "runner_path", lambda: RUNNER)   # a source checkout has no installed copy
    assert quickstart.main([]) == 0
    assert Path(seen["cwd"]) == rooted["work"] / "kgspin-quickstart-out"
    assert seen["env"][dr.ENV_ROOT] == str(rooted["root"]) and seen["env"][dr.ENV_SOURCE] == "explicit"
    assert seen["env"]["HF_HOME"] == str(rooted["root"] / "shared/models/hf")
    assert "HF_HOME" not in os.environ or os.environ["HF_HOME"] != seen["env"]["HF_HOME"]


@pytest.fixture()
def developer_cache_env(tmp_path, monkeypatch):
    """A developer's shell that exports the model-library cache variables (set before ``world`` runs)."""
    for k in ("HF_HOME", "SENTENCE_TRANSFORMERS_HOME", "TORCH_HOME", "FASTEMBED_CACHE_PATH"):
        monkeypatch.setenv(k, str(tmp_path / "developer-cache" / k.lower()))


def test_the_quickstart_test_holds_with_the_model_cache_variables_exported(developer_cache_env, rooted, monkeypatch):
    test_the_quickstart_writes_to_the_working_folder_and_hands_the_root_to_the_runner(rooted, monkeypatch)
