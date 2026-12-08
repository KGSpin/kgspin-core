"""Task 2 contract tests for :class:`PreprocessorPipeline`.

Covers acceptance items (a)–(g) from the plan:

(a) Empty preprocessor list yields a pipeline that returns input
    unchanged.
(b) Unresolvable spec raises ``PreprocessorResolutionError`` listing
    the missing name.
(c) Order is bundle list order.
(d) ``run_on_path`` is bytes-equivalent to ``run_on_bytes`` reading
    the same file.
(e) Idempotence — running the same pipeline twice on the same input
    yields identical output.
(f) Timeout enforced — a plugin that sleeps past the timeout raises
    ``PreprocessorExecutionError``.
(g) Construction emits the expected INFO log with the resolved chain.
"""

from __future__ import annotations

import logging

import pytest

from kgspin_core.preprocessing import (
    PreprocessorExecutionError,
    PreprocessorResolutionError,
    build_preprocessor_context,
)
from kgspin_core.plugin_resolver import PluginSpec
from tests.preprocessing._specs_holder import build_from_holder

from .conftest import FakeBundle


def _ctx(bundle: FakeBundle):
    return build_preprocessor_context(
        artifact=bundle,
        main_entity="ACME",
        source_document="fixture.html",
        document_metadata={"mime_type": "text/html", "source_url": "http://x"},
    )


# (a) ---------------------------------------------------------------


def test_empty_preprocessor_list_returns_input_unchanged(cache):
    bundle = FakeBundle(preprocessors=[])
    pipeline = build_from_holder(bundle, cache.fetcher())
    assert pipeline.plugins == ()
    out = pipeline.run_on_bytes(b"hello world", _ctx(bundle))
    assert out == "hello world"


# (b) ---------------------------------------------------------------


def test_unresolvable_spec_raises_resolution_error(cache):
    bundle = FakeBundle(
        preprocessors=[PluginSpec(name="does_not_exist", version="1.0.0")],
    )
    with pytest.raises(PreprocessorResolutionError) as exc_info:
        build_from_holder(bundle, cache.fetcher())
    msg = str(exc_info.value)
    assert "does_not_exist@1.0.0" in msg
    assert exc_info.value.missing_specs == [
        PluginSpec(name="does_not_exist", version="1.0.0"),
    ]


# (c) ---------------------------------------------------------------


def test_order_is_bundle_list_order(cache, upper_plugin, reverse_plugin):
    bundle_upper_first = FakeBundle(preprocessors=[upper_plugin, reverse_plugin])
    bundle_reverse_first = FakeBundle(preprocessors=[reverse_plugin, upper_plugin])

    p1 = build_from_holder(bundle_upper_first, cache.fetcher())
    p2 = build_from_holder(bundle_reverse_first, cache.fetcher())

    inp = b"hello"
    # upper -> "HELLO" -> reverse -> "OLLEH"
    assert p1.run_on_bytes(inp, _ctx(bundle_upper_first)) == "OLLEH"
    # reverse -> "olleh" -> upper -> "OLLEH"
    # both produce "OLLEH"; differentiate with a non-symmetric input.
    inp2 = b"hello world"
    # upper_first: "HELLO WORLD" -> "DLROW OLLEH"
    assert p1.run_on_bytes(inp2, _ctx(bundle_upper_first)) == "DLROW OLLEH"
    # reverse_first: "dlrow olleh" -> "DLROW OLLEH"
    assert p2.run_on_bytes(inp2, _ctx(bundle_reverse_first)) == "DLROW OLLEH"

    # The plugin tuples are in the bundle-declared order:
    assert [p.name for p in p1.plugins] == ["upper", "reverse"]
    assert [p.name for p in p2.plugins] == ["reverse", "upper"]


# (d) ---------------------------------------------------------------


def test_run_on_path_equivalent_to_run_on_bytes(cache, upper_plugin, tmp_path):
    bundle = FakeBundle(preprocessors=[upper_plugin])
    pipeline = build_from_holder(bundle, cache.fetcher())

    src = tmp_path / "doc.html"
    payload = b"hello\xe2\x80\x94 world"  # includes non-ASCII bytes
    src.write_bytes(payload)

    via_path = pipeline.run_on_path(src, _ctx(bundle))
    via_bytes = pipeline.run_on_bytes(payload, _ctx(bundle))
    assert via_path == via_bytes


# (e) ---------------------------------------------------------------


def test_idempotence_two_runs_same_output(cache, upper_plugin, reverse_plugin):
    bundle = FakeBundle(preprocessors=[upper_plugin, reverse_plugin])
    pipeline = build_from_holder(bundle, cache.fetcher())
    payload = b"deterministic input"
    out1 = pipeline.run_on_bytes(payload, _ctx(bundle))
    out2 = pipeline.run_on_bytes(payload, _ctx(bundle))
    assert out1 == out2


# (f) ---------------------------------------------------------------


def test_timeout_raises_execution_error(cache, slow_plugin):
    bundle = FakeBundle(preprocessors=[slow_plugin])
    pipeline = build_from_holder(bundle, cache.fetcher())
    with pytest.raises(PreprocessorExecutionError) as exc_info:
        # 0.25s deadline; the slow plugin sleeps 2s.
        pipeline.run_on_bytes(b"payload", _ctx(bundle), timeout_seconds=0.25)
    err = exc_info.value
    assert err.timeout_seconds == pytest.approx(0.25)
    assert err.elapsed_seconds <= 1.5  # bounded by deadline + slack
    assert err.offending_plugin and err.offending_plugin.startswith("slow@")


# (g) ---------------------------------------------------------------


def test_construction_emits_expected_info_log(cache, upper_plugin, reverse_plugin, caplog):
    bundle = FakeBundle(preprocessors=[upper_plugin, reverse_plugin])
    with caplog.at_level(logging.INFO, logger="kgspin_core.preprocessing.pipeline"):
        build_from_holder(bundle, cache.fetcher())
    msgs = [r.getMessage() for r in caplog.records]
    chain_msgs = [m for m in msgs if "preprocessor_chain_resolved" in m]
    assert chain_msgs, f"expected resolved-chain log line, got {msgs!r}"
    chain_msg = chain_msgs[0]
    assert "upper@1.0.0" in chain_msg
    assert "reverse@1.0.0" in chain_msg
    # Order matters in the breadcrumb — the operator wants to see
    # dispatch order, not alphabetical.
    assert chain_msg.index("upper@1.0.0") < chain_msg.index("reverse@1.0.0")
