"""One data folder for everything kgspin writes by default.

Every location kgspin-core picks on its own (caches, model exports, traces, run outputs when a data folder is set)
hangs off one folder, the *data root*, laid out as::

    <root>/
      shared/                     safe for every checkout and branch to share
        models/                   model caches (hf, sentence-transformers, torch, fastembed, onnx)
        cache/                    content-addressed caches (plugins, named caches)
        corpus/                   fetched source documents
      kgspin-core/<namespace>/    one checkout's own writes
        outputs/  runs/  state/  logs/

Where the root and the namespace come from, strongest first:

1. a command-line flag (``kgspin --data-root DIR --namespace NAME``);
2. the environment: ``KGSPIN_DATA_ROOT``, ``KGSPIN_NAMESPACE``;
3. ``.kgspin.local.toml`` at the top of the git worktree the command runs in (never committed);
4. the user config ``$XDG_CONFIG_HOME/kgspin/config.toml`` (default ``~/.config/kgspin/config.toml``);
5. the built-in default: ``~/kgspin-data``, namespace ``main``.

Both TOML files take two top-level keys, ``data_root`` and ``namespace``. Every per-path variable that existed
before (``KGSPIN_PLUGIN_CACHE_DIR``, ``KGSPIN_CACHE_ROOT_*``, ``KGSPIN_ONNX_CACHE``, the trace paths, ...) still wins
over the root for its own path.

Safety rules, because the root decides where executed plugin code and model weights are read from:

- the local file is read only at the top of the current git worktree, and is ignored (with a warning) when git
  tracks it, another user owns it, or group or others can write it;
- ``data_root`` must be absolute (``~`` is expanded); an existing root must belong to this user and must not be
  writable by group or others; a root named in a TOML file must not lie inside a git worktree;
- a root that was set explicitly and cannot be written (including a link to a disk that is not mounted) is an error
  that names it and where it came from; only the built-in default falls back to a per-user temp folder;
- every folder kgspin creates at or under the root is mode 0700, whatever the umask (:func:`make_dir`,
  :func:`prepare`), so a root kgspin created itself always passes the owner-only check on the next run.

Nothing here touches the disk at import. Resolution reads the two TOML files and asks git for the worktree top.
"""
from __future__ import annotations

import logging
import os
import re
import stat
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional

logger = logging.getLogger(__name__)

__all__ = [
    "DataRootError", "Resolution", "resolve", "reset_cache",
    "shared_dir", "own_dir", "make_dir", "prepare", "describe", "log_line", "export_env",
    "legacy_cache_root", "legacy_read", "apply_library_cache_env", "library_cache_report",
    "worktree_top", "trusted_worktree_file",
    "ENV_ROOT", "ENV_NAMESPACE", "ENV_SOURCE", "LOCAL_FILE", "DEFAULT_NAMESPACE", "REPO_DIR",
    "LIBRARY_CACHE_VARS",
]

ENV_ROOT = "KGSPIN_DATA_ROOT"
ENV_NAMESPACE = "KGSPIN_NAMESPACE"
#: set by a process that resolved the root, for its children: ``explicit`` or ``default``
ENV_SOURCE = "KGSPIN_DATA_ROOT_SOURCE"
LOCAL_FILE = ".kgspin.local.toml"
USER_FILE = "config.toml"
DEFAULT_ROOT_NAME = "kgspin-data"
DEFAULT_NAMESPACE = "main"
#: this package's own folder under the root
REPO_DIR = "kgspin-core"
SHARED_KINDS = ("models", "cache", "corpus")
OWN_KINDS = ("outputs", "runs", "state", "logs")
KEYS = ("data_root", "namespace")

_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_RESERVED_NAMESPACES = frozenset({".", "..", "common", "shared"})

#: library cache variable -> its folder under ``<root>/shared/models``
LIBRARY_CACHE_VARS: dict[str, str] = {
    "HF_HOME": "hf",
    "SENTENCE_TRANSFORMERS_HOME": "sentence-transformers",
    "TORCH_HOME": "torch",
    "FASTEMBED_CACHE_PATH": "fastembed",
}


class DataRootError(ValueError):
    """The data root or namespace cannot be used; the message names the value and where it came from."""


@dataclass(frozen=True)
class Resolution:
    """The resolved data root and namespace, each with the place it came from."""

    root: Path
    root_source: str            # flag | env | local | user | default
    namespace: str
    namespace_source: str       # flag | env | local | user | default
    #: True when a person chose the root (flag, environment, a config file); False for the built-in default,
    #: including a default handed down by a parent process
    explicit: bool
    local_file: Optional[Path] = None
    user_file: Optional[Path] = None
    config_files_read: tuple[Path, ...] = ()
    #: the built-in default could not be written, so the per-user temp folder is used instead
    temp_fallback: bool = False
    warnings: tuple[str, ...] = field(default=())

    def source_label(self, which: str) -> str:
        src = self.root_source if which == "root" else self.namespace_source
        if src == "local" and self.local_file is not None:
            return f"local {self.local_file}"
        if src == "user" and self.user_file is not None:
            return f"user {self.user_file}"
        return src


# ── git worktree and file trust ──────────────────────────────────────────────

def worktree_top(cwd: Optional[Path] = None) -> Optional[Path]:
    """The top folder of the git worktree ``cwd`` is in, or None (no git, or not in a worktree)."""
    try:
        r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(cwd or Path.cwd()),
                           capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    top = r.stdout.strip()
    return Path(top) if r.returncode == 0 and top else None


def _git_tracks(top: Path, name: str) -> bool:
    try:
        r = subprocess.run(["git", "ls-files", "--error-unmatch", "--", name], cwd=str(top),
                           capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def trusted_worktree_file(name: str, cwd: Optional[Path] = None) -> tuple[Optional[Path], Optional[str]]:
    """``(path, None)`` for ``<worktree top>/<name>`` when it exists and may be trusted; ``(None, warning)`` when it
    exists but is ignored; ``(None, None)`` when there is no such file (or no worktree).

    Ignored: a file git tracks (anyone who can push to the repository wrote it), a link, a file another user owns,
    or one that group or others can write."""
    top = worktree_top(cwd)
    if top is None:
        return None, None
    path = top / name
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, f"ignoring {path}: cannot read it ({exc})"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None, f"ignoring {path}: not a plain file (a link or a folder)"
    if st.st_uid != os.getuid():
        return None, f"ignoring {path}: owned by uid {st.st_uid}, not this user"
    if stat.S_IMODE(st.st_mode) & 0o022:
        return None, f"ignoring {path}: group or others can write it"
    if _git_tracks(top, name):
        return None, f"ignoring {path}: it is committed to the repository; this file is for local settings only"
    return path, None


def _inside_git_worktree(path: Path) -> Optional[Path]:
    """The first folder at or above ``path`` that holds a ``.git`` entry, or None."""
    p = path
    while True:
        if (p / ".git").exists():
            return p
        if p.parent == p:
            return None
        p = p.parent


# ── reading the TOML files ───────────────────────────────────────────────────

def _read_toml(path: Path) -> tuple[dict[str, str], list[str]]:
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise DataRootError(f"{path} is not valid TOML: {exc}") from exc
    found: dict[str, str] = {}
    warns: list[str] = []
    for key, value in data.items():
        if key not in KEYS:
            warns.append(f"{path}: unknown key {key!r} ignored (known keys: {', '.join(KEYS)})")
            continue
        if not isinstance(value, str):
            raise DataRootError(f"{path}: {key} must be a string, got {type(value).__name__}")
        found[key] = value
    return found, warns


def _user_config_path(environ: Mapping[str, str]) -> Path:
    xdg = environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".config"
    return base / "kgspin" / USER_FILE


# ── validation ───────────────────────────────────────────────────────────────

def _check_namespace(value: str, where: str) -> str:
    if value in _RESERVED_NAMESPACES or not _NAMESPACE_RE.match(value):
        raise DataRootError(
            f"namespace {value!r} (from {where}) is not allowed: use 1-64 characters from a-z, 0-9, '.', '_' and "
            f"'-', starting with a letter or digit; '.', '..', 'common' and 'shared' are reserved")
    return value


def _nearest_existing(path: Path) -> Path:
    p = path
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def _dangling_link(path: Path) -> Optional[Path]:
    """The first link at or above ``path`` whose target does not exist (a disk that is not mounted), or None."""
    p = path
    while True:
        if p.is_symlink() and not p.exists():
            return p
        if p.exists() or p.parent == p:
            return None
        p = p.parent


def _unmounted(root: Path, where: str) -> str:
    link = _dangling_link(root)
    target = os.readlink(link) if link is not None else "?"
    return (f"data root {root} (from {where}) goes through the link {link} -> {target}, which does not exist; it may "
            f"be on a disk that is not mounted")


def _check_root(raw: str, where: str, *, from_file: bool) -> Path:
    root = Path(os.path.expanduser(raw))
    if not root.is_absolute():
        raise DataRootError(f"data root {raw!r} (from {where}) must be an absolute path")
    root = Path(os.path.normpath(root))
    if from_file:
        repo = _inside_git_worktree(root)
        if repo is not None:
            raise DataRootError(
                f"data root {root} (from {where}) lies inside the git worktree {repo}; a data root named in a config "
                f"file must be outside every repository")
    if root.exists():
        st = root.stat()
        if not stat.S_ISDIR(st.st_mode):
            raise DataRootError(f"data root {root} (from {where}) is not a folder")
        if st.st_uid != os.getuid():
            raise DataRootError(f"data root {root} (from {where}) is owned by uid {st.st_uid}, not this user")
        if stat.S_IMODE(st.st_mode) & 0o022:
            raise DataRootError(f"data root {root} (from {where}) can be written by group or others; if it is "
                                f"yours, close it with: chmod 700 {root}")
    return root


def _writable(root: Path) -> bool:
    if _dangling_link(root) is not None:
        return False
    probe = _nearest_existing(root)
    return probe.is_dir() and os.access(probe, os.W_OK | os.X_OK)


def _temp_root() -> Path:
    return Path(tempfile.gettempdir()) / f"kgspin-{os.getuid()}"


# ── resolution ───────────────────────────────────────────────────────────────

_cache: dict[tuple, Resolution] = {}
_warned: set[str] = set()


def reset_cache() -> None:
    """Forget cached resolutions (tests that change files or the environment in place)."""
    _cache.clear()


def resolve(data_root: Optional[str] = None, namespace: Optional[str] = None, *,
            environ: Optional[Mapping[str, str]] = None, cwd: Optional[Path] = None) -> Resolution:
    """Resolve the data root and namespace by the documented order. Raises :class:`DataRootError`."""
    env = os.environ if environ is None else environ
    here = Path(cwd) if cwd is not None else Path.cwd()
    key = (data_root, namespace, str(here), env.get(ENV_ROOT), env.get(ENV_NAMESPACE), env.get(ENV_SOURCE),
           env.get("HOME"), env.get("XDG_CONFIG_HOME"))
    hit = _cache.get(key)
    if hit is not None:
        return hit
    res = _resolve(data_root, namespace, env, here)
    _cache[key] = res
    for w in res.warnings:
        if w not in _warned:
            _warned.add(w)
            logger.warning(w)
    return res


def _resolve(flag_root: Optional[str], flag_ns: Optional[str], env: Mapping[str, str], cwd: Path) -> Resolution:
    warns: list[str] = []
    read: list[Path] = []

    local_path, local_warn = trusted_worktree_file(LOCAL_FILE, cwd)
    if local_warn:
        warns.append(local_warn)
    local: dict[str, str] = {}
    if local_path is not None:
        local, w = _read_toml(local_path)
        warns.extend(w)
        read.append(local_path)

    user_path = _user_config_path(env)
    user: dict[str, str] = {}
    if user_path.is_file():
        user, w = _read_toml(user_path)
        warns.extend(w)
        read.append(user_path)

    def pick(flag: Optional[str], env_name: str, key: str) -> tuple[Optional[str], str, str]:
        if flag:
            return flag, "flag", "the command line"
        if env.get(env_name, "").strip():
            return env[env_name].strip(), "env", env_name
        if key in local:
            return local[key], "local", str(local_path)
        if key in user:
            return user[key], "user", str(user_path)
        return None, "default", "the built-in default"

    raw_root, root_src, root_where = pick(flag_root, ENV_ROOT, "data_root")
    raw_ns, ns_src, ns_where = pick(flag_ns, ENV_NAMESPACE, "namespace")

    ns = _check_namespace(raw_ns, ns_where) if raw_ns is not None else DEFAULT_NAMESPACE

    explicit = root_src != "default"
    if root_src == "env" and env.get(ENV_SOURCE, "").strip() == "default":
        explicit = False   # a parent process passed its built-in default down; it stays a default
    temp_fallback = False
    if raw_root is None:
        root = Path(os.path.normpath(Path.home() / DEFAULT_ROOT_NAME))
        if _dangling_link(root) is not None:
            warns.append(f"{_unmounted(root, root_where)}; using {_temp_root()} instead")
            root, temp_fallback = _temp_root(), True
        elif root.exists():
            try:
                root = _check_root(str(root), root_where, from_file=False)
            except DataRootError as exc:
                warns.append(f"{exc}; using {_temp_root()} instead")
                root, temp_fallback = _temp_root(), True
        if not temp_fallback and not _writable(root):
            warns.append(f"cannot write {root}; using {_temp_root()} instead")
            root, temp_fallback = _temp_root(), True
    else:
        root = _check_root(raw_root, root_where, from_file=root_src in ("local", "user"))
        if explicit and _dangling_link(root) is not None:
            raise DataRootError(f"{_unmounted(root, root_where)}. Mount it, or point {ENV_ROOT} somewhere else; "
                                f"nothing was written")
        if not _writable(root):
            if explicit:
                raise DataRootError(
                    f"data root {root} (from {root_where}) cannot be created or written; it may be on a disk that "
                    f"is not mounted. Fix it or point {ENV_ROOT} somewhere else; nothing was written")
            warns.append(f"cannot write {root}; using {_temp_root()} instead")
            root, temp_fallback = _temp_root(), True

    return Resolution(root=root, root_source=root_src, namespace=ns, namespace_source=ns_src,
                      explicit=explicit, local_file=local_path, user_file=user_path if user else None,
                      config_files_read=tuple(read), temp_fallback=temp_fallback, warnings=tuple(warns))


# ── layout ───────────────────────────────────────────────────────────────────

def shared_dir(kind: str, res: Optional[Resolution] = None) -> Path:
    """``<root>/shared/<kind>`` for ``models``, ``cache`` or ``corpus``. Creates nothing."""
    if kind not in SHARED_KINDS:
        raise ValueError(f"shared kind must be one of {SHARED_KINDS}, got {kind!r}")
    return (res or resolve()).root / "shared" / kind


def own_dir(kind: str, res: Optional[Resolution] = None) -> Path:
    """``<root>/kgspin-core/<namespace>/<kind>`` for ``outputs``, ``runs``, ``state`` or ``logs``. Creates nothing."""
    if kind not in OWN_KINDS:
        raise ValueError(f"own kind must be one of {OWN_KINDS}, got {kind!r}")
    r = res or resolve()
    return r.root / REPO_DIR / r.namespace / kind


# ── creating folders ─────────────────────────────────────────────────────────

def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def make_dir(path: Path, res: Optional[Resolution] = None) -> Path:
    """Create ``path`` and its missing parents (like ``mkdir -p``) and return it.

    Every folder this call creates at or under the data root is mode 0700 whatever the umask, so a root kgspin
    created never fails the owner-only check on the next run. Folders that already exist are left as they are, and
    folders outside the data root are created as ``mkdir`` creates them."""
    path = Path(os.path.normpath(Path(path).absolute()))
    root: Optional[Path] = None
    try:
        r = res or resolve()
        root = r.root
    except DataRootError:
        root = None
    else:
        if r.temp_fallback and _within(path, r.root):
            # the shared temp folder is checked for every writer (library use included), not only by prepare()
            from kgspin_core.private_dirs import UnsafeFolder, ensure_private_dir
            try:
                ensure_private_dir(r.root)
            except UnsafeFolder as exc:
                raise DataRootError(f"cannot use the fallback data root: {exc}. Set {ENV_ROOT} to a folder of "
                                    f"your own") from exc
    if path.is_dir():
        return path
    missing: list[Path] = []
    p = path
    while not p.exists():
        missing.append(p)
        if p.parent == p:
            break
        p = p.parent
    for d in reversed(missing):
        private = root is not None and _within(d, root)
        try:
            d.mkdir(mode=0o700 if private else 0o777)
        except FileExistsError:
            continue
        if private:
            os.chmod(d, 0o700)   # mkdir's mode is masked by the umask; 0700 must hold whatever the umask is
    return path


def prepare(res: Optional[Resolution] = None) -> Resolution:
    """Create the data root, ``shared/<kind>`` and ``kgspin-core/<namespace>`` (all mode 0700) before anything else
    writes under them; entry points call it right after :func:`resolve`. Raises :class:`DataRootError` when the
    root cannot be made safe (the temp fallback folder exists and another user owns it, or it is a link)."""
    r = res or resolve()
    if r.temp_fallback:
        from kgspin_core.private_dirs import UnsafeFolder, ensure_private_dir
        try:
            ensure_private_dir(r.root)
        except UnsafeFolder as exc:
            raise DataRootError(f"cannot use the fallback data root: {exc}. Set {ENV_ROOT} to a folder of your "
                                f"own") from exc
    try:
        make_dir(r.root, r)
        for kind in SHARED_KINDS:
            make_dir(shared_dir(kind, r), r)
        make_dir(r.root / REPO_DIR / r.namespace, r)
    except OSError as exc:
        raise DataRootError(f"data root {r.root} ({r.source_label('root')}) cannot be created: {exc}") from exc
    return r


# ── reporting and passing on ─────────────────────────────────────────────────

def describe(res: Optional[Resolution] = None) -> dict[str, Any]:
    """The resolution as a record, in the order ``kgspin config show`` prints it."""
    r = res or resolve()
    return {
        "data_root": str(r.root),
        "data_root_source": r.source_label("root"),
        "namespace": r.namespace,
        "namespace_source": r.source_label("namespace"),
        "local_file": str(r.local_file) if r.local_file else None,
        "data_root_explicit": r.explicit,
        "config_files_read": [str(p) for p in r.config_files_read],
        "temp_fallback": r.temp_fallback,
    }


def log_line(res: Optional[Resolution] = None) -> str:
    """The one line every command and run prints to stderr."""
    r = res or resolve()
    return (f"kgspin data-root: {r.root} ({r.source_label('root')}) "
            f"namespace: {r.namespace} ({r.source_label('namespace')})")


def export_env(environ: MutableMapping[str, str], res: Optional[Resolution] = None) -> None:
    """Write the resolved root and namespace into ``environ`` for child processes and libraries they load.

    Entry points call this; importing kgspin-core never does."""
    r = res or resolve()
    environ[ENV_ROOT] = str(r.root)
    environ[ENV_NAMESPACE] = r.namespace
    environ[ENV_SOURCE] = "explicit" if r.explicit else "default"


# ── the old cache location, read until users have moved ──────────────────────

def legacy_cache_root() -> Path:
    """Where kgspin kept its caches before the data root: ``~/.cache/kgspin``. Read only, never written."""
    return Path(os.path.normpath(Path.home() / ".cache" / "kgspin"))


def legacy_read(new: Path, old: Path) -> Path:
    """``new`` when it exists; else ``old`` when it exists (an item cached before the data root); else ``new``.

    Decided per item (one file or one export), never per folder, so a new empty folder never hides old data.
    Writes always go to ``new``."""
    if new.exists() or not old.exists():
        return new
    msg = f"reading {old} from the old cache location (new location: {new}); copy it there to stop this message"
    if msg not in _warned:
        _warned.add(msg)
        logger.info(msg)
    return old


# ── library model caches (entry points only) ─────────────────────────────────

#: the variables this process set, so ``config show`` can say who set each
_set_by_kgspin: set[str] = set()


def apply_library_cache_env(environ: Optional[MutableMapping[str, str]] = None,
                            res: Optional[Resolution] = None) -> dict[str, str]:
    """Point the model libraries' caches at ``<root>/shared/models/<lib>``, only when the root was set explicitly
    and only for a variable the user has not set. Returns the variables it set.

    Call it first thing in an entry point, before any model library is imported (they read these once, at
    import). Never called at library import: a program that imports kgspin-core keeps its own environment."""
    env = os.environ if environ is None else environ
    r = res or resolve()
    if not r.explicit:
        return {}
    models = shared_dir("models", r)
    done: dict[str, str] = {}
    for var, sub in LIBRARY_CACHE_VARS.items():
        if env.get(var):
            continue
        env[var] = str(models / sub)
        done[var] = env[var]
        if environ is None:
            _set_by_kgspin.add(var)
    return done


def library_cache_report(environ: Optional[Mapping[str, str]] = None,
                         res: Optional[Resolution] = None) -> dict[str, dict[str, Any]]:
    """Each library cache variable: its value and who set it (``kgspin``, ``user`` or ``library default``)."""
    env = os.environ if environ is None else environ
    r = res or resolve()
    out: dict[str, dict[str, Any]] = {}
    for var, sub in LIBRARY_CACHE_VARS.items():
        value = env.get(var)
        if value:
            out[var] = {"value": value, "set_by": "kgspin" if var in _set_by_kgspin else "user"}
        elif r.explicit:
            out[var] = {"value": str(shared_dir("models", r) / sub), "set_by": "kgspin (at the next command)"}
        else:
            out[var] = {"value": None, "set_by": "library default"}
    out["spacy"] = {"value": "n/a", "set_by": "n/a (spaCy pipelines are installed packages)"}
    return out
