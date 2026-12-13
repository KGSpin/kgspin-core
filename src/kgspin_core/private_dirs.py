"""Per-user folders with owner-only permissions, created on first use and never at import.

A file that holds document text (a debug trace) or code that will be executed (a cached plugin) must not sit at a
fixed name in the shared temp folder. On a shared machine another user can create that name first and read what is
written there, or plant what is read back. So:

- the default place is the user's own cache, ``~/.cache/kgspin/<name>``;
- when the home folder cannot be written (a container user with no home), it is a folder NAMED FOR THE USER in the
  temp folder, ``<tmp>/kgspin-<uid>/<name>``, never a shared fixed name;
- a folder this module creates is mode 0700; an existing one is used only when this user owns it (it is then set
  to 0700), and :class:`UnsafeFolder` is raised, naming the folder, when another user owns it or it is a link;
- a file it creates is mode 0600.

Nothing here touches the disk until a caller asks for a folder or opens a file.
"""
from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from typing import IO

__all__ = ["UnsafeFolder", "default_root", "ensure_private_dir", "open_private_append"]


class UnsafeFolder(PermissionError):
    """A folder that another user owns or can read or write; nothing is written to it or read from it."""


def default_root() -> Path:
    """The user's kgspin folder: ``~/.cache/kgspin`` when the home folder can be written, else ``<tmp>/kgspin-<uid>``.

    Pure: it checks permissions, it creates nothing."""
    home = Path.home()
    cache = home / ".cache"
    probe = cache if cache.exists() else home
    if probe.is_dir() and os.access(probe, os.W_OK | os.X_OK):
        return cache / "kgspin"
    return Path(tempfile.gettempdir()) / f"kgspin-{os.getuid()}"


def _make_owner_only(path: Path) -> None:
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise UnsafeFolder(f"{path} is not a plain folder (a link or a file); refusing to read or write it")
    if st.st_uid != os.getuid():
        raise UnsafeFolder(f"{path} is owned by uid {st.st_uid}, not this user (uid {os.getuid()}); "
                           f"refusing to read or write it")
    if stat.S_IMODE(st.st_mode) & 0o077:
        os.chmod(path, 0o700)   # this user's own folder, opened to others: closed before anything is written


def ensure_private_dir(path: Path) -> Path:
    """Create ``path`` (and missing parents) with mode 0700, or make an existing one this user's alone.

    Parents this call creates are 0700 too. An existing folder this user owns is set to 0700. Raises
    :class:`UnsafeFolder` for a folder another user owns, or for a link or a file at that name."""
    path = Path(path)
    missing = []
    p = path
    while not p.exists():
        missing.append(p)
        if p.parent == p:
            break
        p = p.parent
    for d in reversed(missing):
        try:
            d.mkdir(mode=0o700)
        except FileExistsError:
            pass
        else:
            os.chmod(d, 0o700)   # mkdir's mode is masked by the umask; the folder must be 0700 whatever it is
    _make_owner_only(path)
    return path


def open_private_append(path: Path) -> IO[str]:
    """Open ``path`` for appending text, line-buffered; created with mode 0600 when it does not exist.

    The folder holding it is made with :func:`ensure_private_dir` when absent; a folder that already exists is the
    caller's choice and is not checked."""
    path = Path(path)
    if not path.parent.exists():
        ensure_private_dir(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    return os.fdopen(fd, "a", buffering=1, encoding="utf-8")
