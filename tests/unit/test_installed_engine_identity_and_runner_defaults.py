"""An engine installed from a wheel: its identity and the shipped runner's defaults.

* Identity. With no source checkout around the package, the engine stamps ``kgspin-core==<version>`` as its commit
  (``engine_sha`` in every ledger header, ``code_sha`` in provenance) and never asks git, because the package folder
  may sit inside an unrelated repository (a venv in the user's project). A source checkout keeps the git route, and
  ``KGSPIN_CORE_COMMIT_OVERRIDE`` still wins over both.
* Runner defaults. ``--out`` defaults to ``./kgspin-out`` and a ``--path`` run is labelled (and its outputs named) after
  the input file, in a source checkout and in the copy shipped as ``kgspin_core/_scripts/run_v63_extract.py`` alike.
  A ``--doc`` run whose pinned test documents are not in the tree is refused with the option to pass instead.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

import kgspin_core
from kgspin_core.provenance import envelope, version_hashes as vh

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "scripts" / "spec" / "run_v63_extract.py"


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.delenv("KGSPIN_CORE_COMMIT_OVERRIDE", raising=False)
    vh._kgspin_core_commit.cache_clear()
    envelope.code_sha.cache_clear()
    yield
    vh._kgspin_core_commit.cache_clear()
    envelope.code_sha.cache_clear()


@pytest.fixture
def installed(monkeypatch, tmp_path, fresh):  # noqa: ARG001 (fresh: ordering only)
    """kgspin_core appears to load from <tmp>/lib/site-packages/kgspin_core, version 0.3.1; git must not be run."""
    pkg = tmp_path / "lib" / "site-packages" / "kgspin_core"
    pkg.mkdir(parents=True)
    monkeypatch.setattr(kgspin_core, "__file__", str(pkg / "__init__.py"))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.3.1" if name == "kgspin-core" else "0")

    def no_git(*a, **_kw):
        raise AssertionError(f"git was asked for an installed engine: {a}")
    monkeypatch.setattr(subprocess, "run", no_git)
    return pkg


@pytest.mark.usefixtures("fresh")
def test_the_source_checkout_is_not_an_installed_engine():
    assert (REPO / "src" / "kgspin_core" / "__init__.py").resolve() == Path(kgspin_core.__file__).resolve()
    assert vh.installed_engine_id() is None


@pytest.mark.usefixtures("installed")
def test_an_installed_engine_stamps_its_version_without_git():
    assert vh.installed_engine_id() == "kgspin-core==0.3.1"
    assert vh._kgspin_core_commit() == "kgspin-core==0.3.1"
    assert envelope.code_sha() == "kgspin-core==0.3.1"  # no "-dirty" from an enclosing repository


@pytest.mark.usefixtures("installed")
def test_the_override_still_wins_for_an_installed_engine(monkeypatch):
    monkeypatch.setenv("KGSPIN_CORE_COMMIT_OVERRIDE", "abc123")
    assert vh._kgspin_core_commit() == "abc123"


@pytest.mark.usefixtures("fresh")
def test_a_package_with_no_distribution_metadata_falls_back(monkeypatch, tmp_path):
    pkg = tmp_path / "loose" / "kgspin_core"
    pkg.mkdir(parents=True)
    monkeypatch.setattr(kgspin_core, "__file__", str(pkg / "__init__.py"))

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert vh.installed_engine_id() is None


def _load_runner(path: Path):
    spec = importlib.util.spec_from_file_location("_t_installed_runner", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_runner_in_the_source_tree_writes_to_the_working_directory():
    rx = _load_runner(RUNNER)
    assert rx.IN_SOURCE_TREE is True
    assert rx.DEFAULT_OUT == Path("kgspin-out")


def _parsed(rx, monkeypatch, argv):
    seen = {}
    monkeypatch.setattr(rx, "_main", lambda args: seen.setdefault("args", args) and 0)
    rx.main(argv)
    return seen["args"]


def test_a_path_run_is_labelled_after_its_file(monkeypatch, tmp_path):
    rx = _load_runner(RUNNER)
    args = _parsed(rx, monkeypatch, ["--path", str(tmp_path / "ada-lovelace.txt"), "--native", "b.json"])
    assert args.doc == "ada-lovelace"
    assert args.out == Path("kgspin-out")


def test_an_explicit_doc_label_still_wins(monkeypatch, tmp_path):
    rx = _load_runner(RUNNER)
    args = _parsed(rx, monkeypatch, ["--path", str(tmp_path / "a.txt"), "--doc", "X", "--native", "b.json"])
    assert args.doc == "X"
    assert _parsed(rx, monkeypatch, ["--native", "b.json"]).doc == rx.DEFAULT_DOC


@pytest.fixture
def wheel_runner(tmp_path):
    """The runner at its wheel path, kgspin_core/_scripts/run_v63_extract.py, inside a bare site-packages."""
    dest = tmp_path / "site-packages" / "kgspin_core" / "_scripts" / "run_v63_extract.py"
    dest.parent.mkdir(parents=True)
    shutil.copyfile(RUNNER, dest)
    return _load_runner(dest)


def test_the_installed_runner_defaults_to_the_working_directory(wheel_runner):
    assert wheel_runner.IN_SOURCE_TREE is False
    assert wheel_runner.DEFAULT_OUT == Path("kgspin-out")


def test_the_installed_runner_refuses_a_pinned_test_document_with_the_option_to_pass(wheel_runner):
    with pytest.raises(SystemExit, match="--path"):
        wheel_runner.load_doc("NVDA")
