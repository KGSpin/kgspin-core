"""The extract-slot ancestry walk works where no ``ps`` is installed (minimal Linux images): it reads /proc there,
and a missing ``ps`` elsewhere is "cannot tell", never a crash."""
import os
import time
from types import SimpleNamespace

from kgspin_core.tools import extract_slots as es


def _no_ps(*_a, **_k):
    raise FileNotFoundError(2, "No such file or directory", "ps")


def test_parent_of_is_this_process_parent():
    assert es._parent_of(os.getpid()) == os.getppid()


def test_no_ps_is_not_a_crash(monkeypatch):
    monkeypatch.setattr(es.subprocess, "run", _no_ps)
    parent = es._parent_of(os.getpid())
    assert parent is None or parent == os.getppid()


class _NoProcPath(type(es.Path())):
    """A Path that sees no /proc, so the `ps` branch runs on Linux as it does on macOS."""

    def exists(self, *a, **k):
        return False if str(self).startswith("/proc") else super().exists(*a, **k)


def _ps_branch(monkeypatch):
    monkeypatch.setattr(es, "Path", _NoProcPath)
    monkeypatch.setattr(es, "sys", SimpleNamespace(platform="linux"))


def test_parent_of_without_proc_and_without_ps_is_cannot_tell(monkeypatch):
    _ps_branch(monkeypatch)
    monkeypatch.setattr(es.subprocess, "run", _no_ps)
    assert es._parent_of(os.getpid()) is None


def test_proc_start_without_proc_and_without_ps_is_cannot_tell(monkeypatch):
    _ps_branch(monkeypatch)
    monkeypatch.setattr(es.subprocess, "run", _no_ps)
    assert es._proc_start(os.getpid()) is None


def test_the_ps_branch_still_reads_ps_output(monkeypatch):
    _ps_branch(monkeypatch)
    answers = {"ppid=": " 4242\n", "lstart=": "Mon Dec 14 10:00:00 2026\n"}
    monkeypatch.setattr(es.subprocess, "run",
                        lambda cmd, **k: SimpleNamespace(returncode=0, stdout=answers[cmd[2]]))
    assert es._parent_of(os.getpid()) == 4242
    assert es._proc_start(os.getpid()) == time.mktime(time.strptime("Mon Dec 14 10:00:00 2026",
                                                                    "%a %b %d %H:%M:%S %Y"))
