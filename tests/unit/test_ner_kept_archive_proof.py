"""A model installed by an installer that records no hash (uv writes ``archive_info: {}``) is verified against a
kept copy of the pinned archive in the data folder: the copy is hashed against the pin at every load, and every
installed file is compared with the archive's copy of it. Model-free and offline: the "model" is a small package
zipped here, and the download is a stub.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import shlex
import types
import zipfile
from pathlib import Path

import pytest
import requests

from kgspin_core.execution import ner_models as nm

URL = "https://example.invalid/fake_model-1.0.0-py3-none-any.whl"
FILES = {
    "fake_model/__init__.py": b"# package\n",
    "fake_model/meta.json": b'{"lang": "en", "name": "fake", "version": "1.0.0"}',
    "fake_model/en_fake-1.0.0/config.cfg": b"[nlp]\nlang = en\n",
    "fake_model/en_fake-1.0.0/vocab/strings.json": b'["a", "b"]',
}


def _wheel_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in FILES.items():
            zf.writestr(name, data)
        zf.writestr("fake_model-1.0.0.dist-info/RECORD", b"")
    return buf.getvalue()


WHEEL = _wheel_bytes()
PIN = hashlib.sha256(WHEEL).hexdigest()


def _entry(pin: str = PIN):
    return nm.NerModelEntry(name="fake_model", version="1.0.0", artifact_sha256=pin, artifact_url=URL,
                            language="en", roles=("syntax", "ner"), load_overrides={},
                            overrides_sha256=nm.canonical_overrides_sha256({}), license="MIT",
                            attribution_notice="", label_set=(), label_map={})


class _Dist:
    def __init__(self, direct):
        self._direct = direct

    def read_text(self, name):
        assert name == "direct_url.json"
        return json.dumps(self._direct)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """An installed copy of the archive's files under a site folder, a uv-style record, no lock, a data root."""
    site = tmp_path / "site"
    for name, data in FILES.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_bytes(data)
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    monkeypatch.setenv("KGSPIN_DATA_ROOT", str(root))
    monkeypatch.setattr(importlib.metadata, "distribution",
                        lambda _n: _Dist({"url": URL, "archive_info": {}}))
    monkeypatch.setattr(nm, "_engine_lock", lambda: None)
    spec = types.SimpleNamespace(submodule_search_locations=[str(site / "fake_model")])
    monkeypatch.setattr(nm.importlib.util, "find_spec", lambda _n: spec)
    return types.SimpleNamespace(site=site, root=root)


def _keep_archive(data: bytes = WHEEL) -> Path:
    dest = nm.archive_path(_entry())
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def test_the_kept_archive_lives_under_the_data_roots_shared_models(env):
    assert nm.archive_path(_entry()) == (env.root / "shared" / "models" / "archives" / PIN
                                         / "fake_model-1.0.0-py3-none-any.whl")


@pytest.mark.usefixtures("env")
def test_without_a_kept_archive_the_refusal_names_three_fixes_that_work():
    with pytest.raises(nm.NerModelRefusal) as ei:
        nm._verify_archive(_entry())
    msg = str(ei.value)
    assert ei.value.reason_code == nm.ARTIFACT_HASH_MISMATCH
    assert "--allow-model-download" in msg
    assert f'(umask 077; curl -fL --create-dirs -o {shlex.quote(str(nm.archive_path(_entry())))} {URL})' in msg
    assert f'pip install --force-reinstall --no-deps {shlex.quote(f"{URL}#sha256={PIN}")}' in msg


def test_the_commands_the_refusal_prints_quote_the_url_for_the_shell():
    hostile = 'https://example.invalid/x.whl"; touch pwned; "$(id)'
    entry = nm.NerModelEntry(**{**_entry().__dict__, "artifact_url": hostile})
    archive = Path("/data root/archives") / PIN / "x.whl"
    cmd = nm.fetch_command(entry, archive)
    assert shlex.split(cmd.removeprefix("(umask 077; ").removesuffix(")")) == [
        "curl", "-fL", "--create-dirs", "-o", str(archive), hostile]
    msg = nm.no_proof_message(entry, archive)
    assert shlex.quote(f"{hostile}#sha256={PIN}") in msg


def test_every_install_or_fetch_command_the_module_prints_quotes_its_url_with_shlex():
    """Read from the source: every f-string that prints a `pip install` or `curl` command passes the artifact URL
    only through `shlex.quote`. There are three such commands (the curl fetch, the pip install and the uv reinstall)."""
    import ast
    import inspect

    commands = 0
    for node in ast.walk(ast.parse(inspect.getsource(nm))):
        if not isinstance(node, ast.JoinedStr):
            continue
        text = "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
        if "pip install" not in text and "curl " not in text:
            continue
        commands += 1
        url_args = [v.value for v in node.values
                    if isinstance(v, ast.FormattedValue) and "artifact_url" in ast.unparse(v.value)]
        assert url_args, ast.unparse(node)
        for arg in url_args:
            assert (isinstance(arg, ast.Call) and ast.unparse(arg.func) == "shlex.quote"), ast.unparse(node)
    assert commands == 3


@pytest.mark.parametrize("url", ["https://example.invalid/x/..", "https://example.invalid/x/.",
                                 "https://example.invalid/x/", "https://example.invalid/a\\..\\b.whl"])
def test_an_artifact_url_that_does_not_end_in_a_file_name_is_refused(url):
    entry = nm.NerModelEntry(**{**_entry().__dict__, "artifact_url": url})
    with pytest.raises(nm.NerModelRefusal) as ei:
        nm.archive_path(entry)
    assert ei.value.reason_code == nm.MALFORMED_BLOCK


@pytest.mark.parametrize("bad", ["../../..", "A" * 64, "a" * 63, "a" * 64 + "/x", ""])
def test_a_bundle_artifact_sha256_that_is_not_a_sha256_is_refused(bad):
    raw = {"name": "fake_model", "version": "1.0.0", "artifact_sha256": bad, "artifact_url": URL, "language": "en",
           "roles": ["syntax"], "load_overrides": {}, "overrides_sha256": nm.canonical_overrides_sha256({}),
           "license": "MIT", "attribution_notice": "x"}
    with pytest.raises(nm.NerModelRefusal) as ei:
        nm.NerModelEntry.from_mapping(raw)
    assert ei.value.reason_code == nm.MALFORMED_BLOCK
    assert nm.NerModelEntry.from_mapping({**raw, "artifact_sha256": PIN}).artifact_sha256 == PIN


@pytest.mark.usefixtures("env")
def test_a_kept_archive_and_identical_installed_files_verify():
    _keep_archive()
    nm._verify_archive(_entry())


def test_pycache_beside_the_installed_files_is_ignored(env):
    _keep_archive()
    (env.site / "fake_model" / "__pycache__").mkdir()
    (env.site / "fake_model" / "__pycache__" / "__init__.cpython-312.pyc").write_bytes(b"x")
    nm._verify_archive(_entry())


def test_an_edited_installed_file_is_refused(env):
    _keep_archive()
    (env.site / "fake_model/en_fake-1.0.0/config.cfg").write_bytes(b"[nlp]\nlang = xx\n")
    with pytest.raises(nm.NerModelRefusal, match=r"config.cfg differs.*reinstall"):
        nm._verify_archive(_entry())


def test_a_missing_installed_file_is_refused(env):
    _keep_archive()
    (env.site / "fake_model/en_fake-1.0.0/vocab/strings.json").unlink()
    with pytest.raises(nm.NerModelRefusal, match="strings.json is missing"):
        nm._verify_archive(_entry())


def test_an_added_installed_file_is_refused(env):
    _keep_archive()
    (env.site / "fake_model/en_fake-1.0.0/extra.py").write_bytes(b"import os\n")
    with pytest.raises(nm.NerModelRefusal, match="extra.py is not in the archive"):
        nm._verify_archive(_entry())


@pytest.mark.usefixtures("env")
def test_a_kept_archive_that_is_not_the_pinned_one_is_refused():
    _keep_archive(WHEEL + b"tampered")
    with pytest.raises(nm.NerModelRefusal, match=r"kept archive .* hashes to .*delete it and fetch it again"):
        nm._verify_archive(_entry())


@pytest.mark.usefixtures("env")
def test_an_installer_recorded_hash_still_verifies_without_the_archive(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "distribution",
                        lambda _n: _Dist({"url": URL, "archive_info": {"hashes": {"sha256": PIN}}}))
    nm._verify_archive(_entry())


@pytest.mark.usefixtures("env")
def test_the_lock_is_still_read_before_the_kept_archive(monkeypatch, tmp_path):
    lock = tmp_path / "uv.lock"
    lock.write_text(f'[[package]]\nname = "fake-model"\nsource = {{ url = "{URL}" }}\n'
                    f'wheels = [{{ url = "{URL}", hash = "sha256:{PIN}" }}]\n', encoding="utf-8")
    monkeypatch.setattr(nm, "_engine_lock", lambda: lock)
    nm._verify_archive(_entry())  # no kept archive needed


@pytest.mark.usefixtures("env")
def test_needs_archive_only_for_an_unrecorded_install_without_a_copy(monkeypatch):
    assert nm.needs_archive(_entry()) is True
    _keep_archive()
    assert nm.needs_archive(_entry()) is False
    nm.archive_path(_entry()).unlink()
    monkeypatch.setattr(importlib.metadata, "distribution",
                        lambda _n: _Dist({"url": URL, "archive_info": {"hash": f"sha256={PIN}"}}))
    assert nm.needs_archive(_entry()) is False


class _Resp:
    def __init__(self, data=b"", exc=None):
        self._data, self._exc = data, exc

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def raise_for_status(self):
        if self._exc:
            raise self._exc

    def iter_content(self, n):
        for i in range(0, len(self._data), n):
            yield self._data[i:i + n]


@pytest.mark.usefixtures("env")
def test_fetch_keeps_a_matching_download_in_an_owner_only_folder(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *_a, **_k: _Resp(WHEEL))
    dest = nm.fetch_archive(_entry())
    assert dest == nm.archive_path(_entry()) and dest.read_bytes() == WHEEL
    assert (dest.parent.stat().st_mode & 0o777) == 0o700
    nm._verify_archive(_entry())


@pytest.mark.usefixtures("env")
def test_fetch_refuses_and_keeps_nothing_when_the_download_does_not_match(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *_a, **_k: _Resp(WHEEL + b"x"))
    with pytest.raises(nm.NerModelRefusal, match="nothing was kept"):
        nm.fetch_archive(_entry())
    folder = nm.archive_path(_entry()).parent
    assert list(folder.iterdir()) == []


@pytest.mark.usefixtures("env")
def test_a_network_error_is_a_refusal_with_the_manual_command(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *_a, **_k: _Resp(exc=requests.ConnectionError("offline")))
    with pytest.raises(nm.NerModelRefusal, match=r"fetch it yourself: \(umask 077; curl -fL") as ei:
        nm.fetch_archive(_entry())
    assert ei.value.reason_code == nm.LOAD_ERROR
    assert list(nm.archive_path(_entry()).parent.iterdir()) == []


@pytest.mark.usefixtures("env")
def test_fetch_refuses_a_url_that_is_not_https(monkeypatch):
    e = _entry()
    object.__setattr__(e, "artifact_url", "http://example.invalid/x.whl")
    monkeypatch.setattr(requests, "get", lambda *_a, **_k: pytest.fail("must not download"))
    with pytest.raises(nm.NerModelRefusal, match="not https"):
        nm.fetch_archive(e)

