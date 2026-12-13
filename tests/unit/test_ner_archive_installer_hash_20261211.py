"""en_core_web_sm verified by the installer-recorded hash.

An engine installed from a wheel has no uv.lock beside it. A model installed by pip from its pinned URL with
#sha256=<pin> carries that hash in direct_url.json (PEP 610 archive_info.hashes), which then verifies it; a recorded
hash that differs from the pin is refused; with neither a recorded hash nor a lock the refusal names the fix.
"""
from __future__ import annotations

import importlib.metadata
import json

import pytest

from kgspin_core.execution import ner_models as nm

URL = "https://example.invalid/en_core_web_sm-3.8.0-py3-none-any.whl"
PIN = "a" * 64


def _entry():
    return nm.NerModelEntry(name="en_core_web_sm", version="3.8.0", artifact_sha256=PIN, artifact_url=URL,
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
def installed(monkeypatch):
    def install(direct, lock=None):
        monkeypatch.setattr(importlib.metadata, "distribution", lambda _n: _Dist(direct))
        monkeypatch.setattr(nm, "_engine_lock", lambda: lock)
    return install


def test_the_installer_recorded_pin_verifies_without_a_lock(installed):
    installed({"url": URL, "archive_info": {"hashes": {"sha256": PIN}}})
    nm._verify_archive(_entry())


def test_a_recorded_hash_that_differs_from_the_pin_is_refused(installed):
    installed({"url": URL, "archive_info": {"hashes": {"sha256": "b" * 64}}})
    with pytest.raises(nm.NerModelRefusal, match="installer recorded sha256"):
        nm._verify_archive(_entry())


def test_no_recorded_hash_and_no_lock_is_refused_with_the_fix(installed):
    installed({"url": URL, "archive_info": {}})
    with pytest.raises(nm.NerModelRefusal, match="#sha256="):
        nm._verify_archive(_entry())


def test_the_url_check_still_comes_first(installed):
    installed({"url": "https://elsewhere.invalid/x.whl", "archive_info": {"hashes": {"sha256": PIN}}})
    with pytest.raises(nm.NerModelRefusal, match="installed from"):
        nm._verify_archive(_entry())
