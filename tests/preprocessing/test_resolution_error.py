"""Task 4 contract tests for :class:`PreprocessorResolutionError`.

Acceptance items (a)–(e) from the plan:

(a) Bundle declaring two unknown preprocessors raises an error naming
    both.
(b) Error message contains the admin-catalog URL the operator should
    consult.
(c) Subclass relationship: ``isinstance(err, PluginContractViolation)``.
(d) Error message contains the bundle path/version that declared the
    unresolvable specs.
(e) Error message includes the operator-actionable next-step string.
"""

from __future__ import annotations

import pytest

from kgspin_core.plugin_fetcher import AdminPluginFetcher
from kgspin_core.plugin_resolver import PluginContractViolation, PluginSpec
from kgspin_core.preprocessing import (
    PreprocessorResolutionError,
)
from tests.preprocessing._specs_holder import build_from_holder

from .conftest import FakeBundle


# (a) ---------------------------------------------------------------


def test_two_unknown_preprocessors_named_in_error(cache):
    bundle = FakeBundle(
        domain="financial",
        version="0.2.0",
        preprocessors=[
            PluginSpec(name="ghost_one", version="1.0.0"),
            PluginSpec(name="ghost_two", version="2.3.4"),
        ],
    )
    with pytest.raises(PreprocessorResolutionError) as exc_info:
        build_from_holder(bundle, cache.fetcher())
    err = exc_info.value
    msg = str(err)
    assert "ghost_one@1.0.0" in msg
    assert "ghost_two@2.3.4" in msg
    assert {(s.name, s.version) for s in err.missing_specs} == {
        ("ghost_one", "1.0.0"),
        ("ghost_two", "2.3.4"),
    }


# (b) ---------------------------------------------------------------


def test_error_message_contains_catalog_url(cache):
    bundle = FakeBundle(
        preprocessors=[PluginSpec(name="missing", version="1.0.0")],
    )
    fetcher = AdminPluginFetcher(
        admin_url="http://127.0.0.1:8750",
        cache_dir=cache.root,
    )
    with pytest.raises(PreprocessorResolutionError) as exc_info:
        build_from_holder(bundle, fetcher)
    msg = str(exc_info.value)
    assert "http://127.0.0.1:8750/plugins" in msg
    assert exc_info.value.catalog_url == "http://127.0.0.1:8750/plugins"


def test_error_message_when_no_admin_url(cache, monkeypatch):
    # AdminPluginFetcher reads KGSPIN_ADMIN_URL from env when the
    # ``admin_url`` ctor kwarg is None — clear it for this test so we
    # can exercise the no-URL message branch deterministically.
    monkeypatch.delenv("KGSPIN_ADMIN_URL", raising=False)
    bundle = FakeBundle(
        preprocessors=[PluginSpec(name="missing", version="1.0.0")],
    )
    with pytest.raises(PreprocessorResolutionError) as exc_info:
        build_from_holder(bundle, cache.fetcher())
    msg = str(exc_info.value)
    assert "KGSPIN_ADMIN_URL" in msg


# (c) ---------------------------------------------------------------


def test_resolution_error_is_plugin_contract_violation(cache):
    bundle = FakeBundle(
        preprocessors=[PluginSpec(name="missing", version="1.0.0")],
    )
    with pytest.raises(PluginContractViolation):
        # Existing handlers catching PluginContractViolation must still
        # catch the new resolution error subclass.
        build_from_holder(bundle, cache.fetcher())


# (d) ---------------------------------------------------------------


def test_error_message_contains_bundle_label(cache):
    bundle = FakeBundle(
        domain="financial",
        version="0.2.0",
        preprocessors=[PluginSpec(name="missing", version="1.0.0")],
    )
    with pytest.raises(PreprocessorResolutionError) as exc_info:
        build_from_holder(bundle, cache.fetcher())
    err = exc_info.value
    assert err.bundle_label == "financial@0.2.0"
    assert "financial@0.2.0" in str(err)


# (e) ---------------------------------------------------------------


def test_error_message_includes_next_step(cache):
    bundle = FakeBundle(
        preprocessors=[PluginSpec(name="missing", version="1.0.0")],
    )
    with pytest.raises(PreprocessorResolutionError) as exc_info:
        build_from_holder(bundle, cache.fetcher())
    msg = str(exc_info.value)
    # Operator should see actionable next-step language naming both
    # remediations: edit the bundle, or register the plugin with admin.
    assert "Update the bundle" in msg or "update the bundle" in msg
    assert "register" in msg
