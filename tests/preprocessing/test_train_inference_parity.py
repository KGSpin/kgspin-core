"""Task 5 parity invariant + static guards.

The four contract tests ADR-038 §4 names + the BLOCKER-closure
``test_plugincontext_constructor_only_in_factory`` repo-grep test:

- ``test_pipeline_is_deterministic`` — same bytes + same context ->
  same output, twice.
- ``test_train_path_and_inference_path_use_same_chain`` — given a
  bundle, the resolved plugin tuple is the same across paths.
- ``test_no_legacy_resolver_callsites`` — ``resolve_preprocessors``
  and ``BasePreprocessor`` are not imported anywhere in ``src/`` or
  ``tests/``.
- ``test_plugincontext_constructor_only_in_factory`` — no module other
  than the preprocessing context factory constructs ``PluginContext``
  for a ``DocumentPlugin`` invocation.
"""

from __future__ import annotations

import re
from pathlib import Path

from kgspin_core.preprocessing import (
    build_preprocessor_context,
)
from tests.preprocessing._specs_holder import build_from_holder

from .conftest import FakeBundle


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _iter_python_files(*roots: str):
    for root in roots:
        for path in (_REPO_ROOT / root).rglob("*.py"):
            yield path


# ---------------------------------------------------------------
# 1. Pipeline is deterministic
# ---------------------------------------------------------------


def test_pipeline_is_deterministic(cache, upper_plugin, reverse_plugin):
    bundle = FakeBundle(preprocessors=[upper_plugin, reverse_plugin])
    pipeline = build_from_holder(bundle, cache.fetcher())
    payload = b"some deterministic input bytes"
    ctx = build_preprocessor_context(
        artifact=bundle, main_entity="X", source_document="s",
        document_metadata={"mime_type": "text/html", "source_url": "http://x"},
    )
    out1 = pipeline.run_on_bytes(payload, ctx)
    out2 = pipeline.run_on_bytes(payload, ctx)
    assert out1 == out2


# ---------------------------------------------------------------
# 2. Train-path and inference-path use the same chain
# ---------------------------------------------------------------


def test_train_path_and_inference_path_use_same_chain(cache, upper_plugin, reverse_plugin):
    """Given a bundle, the resolved plugin tuple is the same across
    paths because both paths go through ``build_pipeline_from_bundle``.
    A divergence here would mean a caller bypassed the only legitimate
    constructor — the highest-leverage parity violation."""
    bundle = FakeBundle(preprocessors=[upper_plugin, reverse_plugin])

    # Both paths build via the same constructor; assert tuple equality
    # on the resolved (name, version, schema_version) triples — the
    # observable identity of the chain.
    train_pipeline = build_from_holder(bundle, cache.fetcher())
    infer_pipeline = build_from_holder(bundle, cache.fetcher())

    from kgspin_interface import SCHEMA_V2
    train_ids = [(p.name, p.version, p.schema_version) for p in train_pipeline.plugins]
    infer_ids = [(p.name, p.version, p.schema_version) for p in infer_pipeline.plugins]
    assert train_ids == infer_ids
    assert train_ids == [
        ("upper", "1.0.0", SCHEMA_V2),
        ("reverse", "1.0.0", SCHEMA_V2),
    ]


# ---------------------------------------------------------------
# 3. No legacy-resolver callsites
# ---------------------------------------------------------------


_LEGACY_PATTERNS = [
    re.compile(r"\bresolve_preprocessors\b"),
    re.compile(r"\bBasePreprocessor\b"),
]
# Files that legitimately mention these tokens (this test file, the ADR
# that names them, the cross-repo memo, the dev-report). Ignore those.
_ALLOWED_TOKENS_IN = {
    "tests/preprocessing/test_train_inference_parity.py",
}


def test_no_legacy_resolver_callsites():
    """``resolve_preprocessors`` and ``BasePreprocessor`` must not be
    imported or referenced anywhere in ``src/`` or ``tests/``. The
    static guard against re-introduction of the divergent surface
    (ADR-038 §4)."""
    offenders: list[str] = []
    for path in _iter_python_files("src", "tests"):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if rel in _ALLOWED_TOKENS_IN:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for pat in _LEGACY_PATTERNS:
            if pat.search(text):
                offenders.append(f"{rel}: matches {pat.pattern}")
    assert not offenders, (
        "Legacy preprocessor resolver/base-class re-introduced "
        f"(ADR-038 §4 violation):\n  " + "\n  ".join(offenders)
    )


# ---------------------------------------------------------------
# 4. PluginContext constructor only in the factory (BLOCKER closure)
# ---------------------------------------------------------------


_PLUGIN_CTX_CONSTRUCTOR = re.compile(r"\bPluginContext\s*\(")
# The factory itself, the hub_dispatch helper that the factory delegates
# to, and the test fixtures that build contexts for direct DocumentPlugin
# invocation in unit tests are the legitimate construction sites.
_LEGITIMATE_CONSTRUCTOR_SITES = {
    "src/kgspin_core/preprocessing/context.py",
    "src/kgspin_core/hub_dispatch.py",
}
# Tests that build PluginContext directly for hub-dispatch fixtures or
# plugin-contract checks; permitted because they test code paths that
# do not touch the preprocessor pipeline.
_LEGITIMATE_CONSTRUCTOR_TEST_SITES = {
    "tests/_hub_fixtures.py",
}


def test_plugincontext_constructor_only_in_factory():
    """No production module other than the preprocessing context
    factory (and its underlying ``hub_dispatch.build_plugin_context``
    helper) constructs ``PluginContext``. Closes the VP Eng BLOCKER on
    context divergence between training-time and inference-time paths
    (plan, Task 3 sub-task 3a)."""
    offenders: list[str] = []
    for path in _iter_python_files("src"):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if rel in _LEGITIMATE_CONSTRUCTOR_SITES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        # Skip files that don't import or define PluginContext at all.
        if "PluginContext" not in text:
            continue
        if _PLUGIN_CTX_CONSTRUCTOR.search(text):
            offenders.append(rel)
    assert not offenders, (
        "PluginContext constructor used outside the preprocessing context "
        f"factory (ADR-038 §4 BLOCKER closure):\n  " + "\n  ".join(offenders)
    )

    # And in tests — only the sanctioned hub-fixture file may build one.
    test_offenders: list[str] = []
    for path in _iter_python_files("tests"):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if rel in _LEGITIMATE_CONSTRUCTOR_TEST_SITES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if "PluginContext" not in text:
            continue
        if _PLUGIN_CTX_CONSTRUCTOR.search(text):
            test_offenders.append(rel)
    assert not test_offenders, (
        "PluginContext constructor used outside the sanctioned "
        f"test-fixture file:\n  " + "\n  ".join(test_offenders)
    )
