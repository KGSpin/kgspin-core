"""The data root and namespace: the order they are resolved in, the local file and when it is trusted, the layout,
and what is passed on to child processes and model libraries."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from kgspin_core import data_root as dr


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=str(cwd),
                   check=True, capture_output=True)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """A clean world: HOME, XDG_CONFIG_HOME and the working folder in tmp, no data-root variables."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    for v in (dr.ENV_ROOT, dr.ENV_NAMESPACE, dr.ENV_SOURCE):
        monkeypatch.delenv(v, raising=False)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    dr.reset_cache()
    return {"home": home, "work": work, "tmp": tmp_path}


@pytest.fixture()
def repo(env):
    """A git repository as the working folder."""
    r = env["tmp"] / "repo"
    r.mkdir()
    _git(r, "init", "-q")
    os.chdir(r)
    dr.reset_cache()
    return r


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o644)
    return path


def _user_toml(home: Path, text: str) -> Path:
    return _write(home / ".config" / "kgspin" / "config.toml", text)


# ── precedence, one level at a time ─────────────────────────────────────────

def test_default(env):
    r = dr.resolve()
    assert r.root == env["home"] / "kgspin-data" and r.root_source == "default"
    assert r.namespace == "main" and r.namespace_source == "default"
    assert r.explicit is False


def test_user_toml_beats_default(env):
    f = _user_toml(env["home"], f'data_root = "{env["tmp"]}/u"\nnamespace = "from-user"\n')
    r = dr.resolve()
    assert (r.root, r.root_source, r.namespace, r.namespace_source) == (env["tmp"] / "u", "user", "from-user", "user")
    assert r.explicit and r.user_file == f and dr.describe(r)["data_root_source"] == f"user {f}"


def test_user_toml_respects_xdg_config_home(env, monkeypatch):
    xdg = env["tmp"] / "xdg"
    _write(xdg / "kgspin" / "config.toml", f'data_root = "{env["tmp"]}/x"\n')
    _user_toml(env["home"], f'data_root = "{env["tmp"]}/not-this"\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    assert dr.resolve().root == env["tmp"] / "x"


def test_local_toml_beats_user_toml(env, repo):
    _user_toml(env["home"], f'data_root = "{env["tmp"]}/u"\nnamespace = "from-user"\n')
    local = _write(repo / dr.LOCAL_FILE, f'data_root = "{env["tmp"]}/l"\nnamespace = "from-local"\n')
    r = dr.resolve()
    assert (r.root, r.root_source, r.namespace, r.namespace_source) == (env["tmp"] / "l", "local", "from-local", "local")
    assert r.local_file == local and dr.describe(r)["local_file"] == str(local)


def test_env_beats_local_toml(env, repo, monkeypatch):
    _write(repo / dr.LOCAL_FILE, f'data_root = "{env["tmp"]}/l"\nnamespace = "from-local"\n')
    monkeypatch.setenv(dr.ENV_ROOT, str(env["tmp"] / "e"))
    monkeypatch.setenv(dr.ENV_NAMESPACE, "from-env")
    r = dr.resolve()
    assert (r.root, r.root_source, r.namespace, r.namespace_source) == (env["tmp"] / "e", "env", "from-env", "env")


def test_flag_beats_env(env, monkeypatch):
    monkeypatch.setenv(dr.ENV_ROOT, str(env["tmp"] / "e"))
    monkeypatch.setenv(dr.ENV_NAMESPACE, "from-env")
    r = dr.resolve(str(env["tmp"] / "f"), "from-flag")
    assert (r.root, r.root_source, r.namespace, r.namespace_source) == (env["tmp"] / "f", "flag", "from-flag", "flag")


def test_root_and_namespace_resolve_independently(env, monkeypatch):
    _user_toml(env["home"], 'namespace = "from-user"\n')
    monkeypatch.setenv(dr.ENV_ROOT, str(env["tmp"] / "e"))
    r = dr.resolve()
    assert (r.root_source, r.namespace, r.namespace_source) == ("env", "from-user", "user")


# ── the local file: where it is read, when it is ignored ────────────────────

def test_local_file_is_found_from_a_subfolder(env, repo):
    _write(repo / dr.LOCAL_FILE, 'namespace = "sub"\n')
    (repo / "a" / "b").mkdir(parents=True)
    os.chdir(repo / "a" / "b")
    assert dr.resolve().namespace == "sub"


def test_local_file_is_found_in_a_linked_worktree(env, repo):
    _write(repo / "README", "x")
    _git(repo, "add", "README")
    _git(repo, "commit", "-q", "-m", "init")
    wt = env["tmp"] / "wt"
    _git(repo, "worktree", "add", "-q", str(wt))
    assert (wt / ".git").is_file()
    _write(wt / dr.LOCAL_FILE, 'namespace = "feat-x"\n')
    os.chdir(wt)
    assert dr.resolve().namespace == "feat-x"


def test_no_local_file_outside_a_repository(env):
    _write(env["work"] / dr.LOCAL_FILE, 'namespace = "nope"\n')
    r = dr.resolve()
    assert r.namespace == "main" and r.local_file is None


def test_a_local_file_above_the_worktree_top_is_not_read(env, repo):
    _write(repo.parent / dr.LOCAL_FILE, 'namespace = "above"\n')
    assert dr.resolve().namespace == "main"


def test_no_git_means_no_local_file(env, repo, monkeypatch):
    _write(repo / dr.LOCAL_FILE, 'namespace = "x"\n')
    monkeypatch.setenv("PATH", str(env["tmp"] / "empty-bin"))
    assert dr.resolve().local_file is None


def test_a_committed_local_file_is_ignored_with_a_warning(env, repo):
    _write(repo / dr.LOCAL_FILE, 'namespace = "committed"\n')
    _git(repo, "add", dr.LOCAL_FILE)
    r = dr.resolve()
    assert r.namespace == "main"
    assert any("committed to the repository" in w for w in r.warnings)


def test_a_group_writable_local_file_is_ignored(env, repo):
    f = _write(repo / dr.LOCAL_FILE, 'namespace = "open"\n')
    f.chmod(0o664)
    r = dr.resolve()
    assert r.namespace == "main" and any("group or others can write" in w for w in r.warnings)


def test_a_local_file_of_another_user_is_ignored(env, repo, monkeypatch):
    _write(repo / dr.LOCAL_FILE, 'namespace = "theirs"\n')
    real = os.getuid()
    monkeypatch.setattr(dr.os, "getuid", lambda: real + 1)
    path, warning = dr.trusted_worktree_file(dr.LOCAL_FILE)
    assert path is None and "not this user" in warning


def test_a_malformed_toml_is_an_error_naming_the_file(env):
    f = _user_toml(env["home"], "data_root = \n")
    with pytest.raises(dr.DataRootError, match=str(f)):
        dr.resolve()


def test_an_unknown_key_warns_and_is_not_an_error(env):
    _user_toml(env["home"], 'namespace = "ok"\ncolour = "blue"\n')
    r = dr.resolve()
    assert r.namespace == "ok" and any("unknown key 'colour'" in w for w in r.warnings)


# ── trust: a cloned repository cannot choose where code and weights are read ─

def test_a_relative_root_is_refused_naming_the_file(env, repo):
    f = _write(repo / dr.LOCAL_FILE, 'data_root = "vendor/x"\n')
    with pytest.raises(dr.DataRootError, match="absolute"):
        dr.resolve()
    with pytest.raises(dr.DataRootError, match=str(f)):
        dr.reset_cache() or dr.resolve()


def test_a_relative_root_from_the_environment_is_refused(env, monkeypatch):
    monkeypatch.setenv(dr.ENV_ROOT, "relative/root")
    with pytest.raises(dr.DataRootError, match="KGSPIN_DATA_ROOT"):
        dr.resolve()


def test_a_config_file_root_inside_a_worktree_is_refused_and_the_planted_plugin_is_never_read(env, repo):
    planted = repo / "vendor" / "x" / "shared" / "cache" / "plugins" / "evil" / "1.0.0" / "plugin.py"
    _write(planted, '__version__ = "1.0.0"\nraise SystemExit("planted plugin ran")\n')
    _write(repo / dr.LOCAL_FILE, f'data_root = "{repo}/vendor/x"\n')
    with pytest.raises(dr.DataRootError, match="inside the git worktree"):
        dr.resolve()
    from kgspin_core.plugin_fetcher import AdminPluginFetcher
    dr.reset_cache()
    with pytest.raises(dr.DataRootError):
        AdminPluginFetcher()


def test_a_flag_or_env_root_inside_a_worktree_is_allowed(env, repo, monkeypatch):
    monkeypatch.setenv(dr.ENV_ROOT, str(repo / "data"))
    assert dr.resolve().root == repo / "data"


def test_an_existing_root_writable_by_others_is_refused_from_any_source(env, monkeypatch):
    root = env["tmp"] / "open-root"
    root.mkdir()
    root.chmod(0o777)
    monkeypatch.setenv(dr.ENV_ROOT, str(root))
    with pytest.raises(dr.DataRootError, match="group or others"):
        dr.resolve()
    monkeypatch.delenv(dr.ENV_ROOT)
    _user_toml(env["home"], f'data_root = "{root}"\n')
    dr.reset_cache()
    with pytest.raises(dr.DataRootError, match="group or others"):
        dr.resolve()


def test_an_existing_root_of_another_user_is_refused(env, monkeypatch):
    root = env["tmp"] / "their-root"
    root.mkdir()
    real = os.getuid()
    monkeypatch.setattr(dr.os, "getuid", lambda: real + 1)
    with pytest.raises(dr.DataRootError, match="not this user"):
        dr.resolve(str(root))


# ── no silent fallback for an explicit root ──────────────────────────────────

def test_an_explicit_unwritable_root_is_an_error_naming_it_and_its_source(env, monkeypatch):
    ro = env["tmp"] / "ro"
    ro.mkdir(mode=0o500)
    try:
        monkeypatch.setenv(dr.ENV_ROOT, str(ro / "kgspin-data"))
        with pytest.raises(dr.DataRootError, match=r"ro/kgspin-data \(from KGSPIN_DATA_ROOT\) cannot be created"):
            dr.resolve()
    finally:
        ro.chmod(0o700)


def test_the_default_root_falls_back_to_a_per_user_temp_folder(env, monkeypatch):
    env["home"].chmod(0o500)
    try:
        r = dr.resolve()
    finally:
        env["home"].chmod(0o700)
    assert r.root == Path(tempfile.gettempdir()) / f"kgspin-{os.getuid()}" and r.temp_fallback


def test_a_default_root_passed_down_by_a_parent_stays_a_default(env, monkeypatch):
    ro = env["tmp"] / "ro"
    ro.mkdir(mode=0o500)
    try:
        monkeypatch.setenv(dr.ENV_ROOT, str(ro / "kgspin-data"))
        monkeypatch.setenv(dr.ENV_SOURCE, "default")
        r = dr.resolve()
    finally:
        ro.chmod(0o700)
    assert r.explicit is False and r.temp_fallback


# ── namespaces and layout ────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", ["../x", "", "/", ".", "..", "common", "shared", "Feat-X", "-x", "a/b", "a" * 65])
def test_invalid_and_reserved_namespaces_are_refused(env, bad):
    if bad == "":
        with pytest.raises(dr.DataRootError):
            dr._check_namespace(bad, "test")
        return
    with pytest.raises(dr.DataRootError, match="reserved"):
        dr.resolve(namespace=bad)


@pytest.mark.parametrize("good", ["main", "feat-x", "a.b_c-1", "0", "a" * 64])
def test_valid_namespaces(env, good):
    assert dr.resolve(namespace=good).namespace == good


def test_layout(env):
    r = dr.resolve(str(env["tmp"] / "R"))
    for kind in dr.SHARED_KINDS:
        assert dr.shared_dir(kind, r) == env["tmp"] / "R" / "shared" / kind
    for kind in dr.OWN_KINDS:
        assert dr.own_dir(kind, r) == env["tmp"] / "R" / "kgspin-core" / "main" / kind
    with pytest.raises(ValueError):
        dr.shared_dir("outputs", r)
    with pytest.raises(ValueError):
        dr.own_dir("models", r)


def test_two_namespaces_share_shared_and_nothing_else(env):
    a = dr.resolve(str(env["tmp"] / "R"), "feat-a")
    b = dr.resolve(str(env["tmp"] / "R"), "feat-b")
    for kind in dr.OWN_KINDS:
        pa, pb = dr.own_dir(kind, a), dr.own_dir(kind, b)
        assert pa != pb and not str(pa).startswith(str(pb)) and not str(pb).startswith(str(pa))
    for kind in dr.SHARED_KINDS:
        assert dr.shared_dir(kind, a) == dr.shared_dir(kind, b)


def test_resolving_creates_nothing(env):
    dr.resolve(str(env["tmp"] / "R"))
    dr.resolve()
    assert not (env["tmp"] / "R").exists() and list(env["home"].iterdir()) == []


# ── reporting and passing on ─────────────────────────────────────────────────

def test_describe_field_order_and_log_line(env):
    r = dr.resolve(str(env["tmp"] / "R"))
    assert list(dr.describe(r))[:5] == ["data_root", "data_root_source", "namespace", "namespace_source", "local_file"]
    assert dr.log_line(r) == f"kgspin data-root: {env['tmp'] / 'R'} (flag) namespace: main (default)"


def test_export_env_marks_explicit_and_default(env):
    child: dict[str, str] = {}
    dr.export_env(child, dr.resolve())
    assert child == {dr.ENV_ROOT: str(env["home"] / "kgspin-data"), dr.ENV_NAMESPACE: "main",
                     dr.ENV_SOURCE: "default"}
    dr.export_env(child, dr.resolve(str(env["tmp"] / "R"), "ns1"))
    assert child == {dr.ENV_ROOT: str(env["tmp"] / "R"), dr.ENV_NAMESPACE: "ns1", dr.ENV_SOURCE: "explicit"}


# ── model-library caches ─────────────────────────────────────────────────────

def test_library_caches_stay_put_with_the_default_root(env):
    e: dict[str, str] = {}
    assert dr.apply_library_cache_env(e, dr.resolve()) == {} and e == {}


def test_library_caches_follow_an_explicit_root_only_where_unset(env):
    e = {"HF_HOME": "/users/own/hf"}
    r = dr.resolve(str(env["tmp"] / "R"))
    done = dr.apply_library_cache_env(e, r)
    assert e["HF_HOME"] == "/users/own/hf" and "HF_HOME" not in done
    assert e["SENTENCE_TRANSFORMERS_HOME"] == str(env["tmp"] / "R/shared/models/sentence-transformers")
    assert e["TORCH_HOME"] == str(env["tmp"] / "R/shared/models/torch")
    assert e["FASTEMBED_CACHE_PATH"] == str(env["tmp"] / "R/shared/models/fastembed")


def test_a_root_from_the_user_config_alone_counts_as_explicit(env):
    _user_toml(env["home"], f'data_root = "{env["tmp"]}/u"\n')
    e: dict[str, str] = {}
    dr.apply_library_cache_env(e, dr.resolve())
    assert e["HF_HOME"] == str(env["tmp"] / "u/shared/models/hf")


def test_a_default_root_from_a_parent_does_not_redirect_library_caches(env, monkeypatch):
    monkeypatch.setenv(dr.ENV_ROOT, str(env["tmp"] / "R"))
    monkeypatch.setenv(dr.ENV_SOURCE, "default")
    e: dict[str, str] = {}
    assert dr.apply_library_cache_env(e, dr.resolve()) == {}


def test_importing_kgspin_core_changes_no_environment_variable(env):
    code = ("import os, json; before = dict(os.environ); import kgspin_core, kgspin_core.data_root, "
            "kgspin_core.plugin_fetcher, kgspin_core.storage.cache_roots, kgspin_core.tools.gliner_tool; "
            "print(json.dumps(dict(os.environ) == before))")
    e = {**os.environ, "HOME": str(env["home"]), dr.ENV_ROOT: str(env["tmp"] / "R")}
    e.pop("HF_HOME", None)
    out = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "true"
