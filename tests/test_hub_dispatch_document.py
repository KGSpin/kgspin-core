"""DocumentPlugin hub dispatch tests.

Covers:
- Empty plugin list → passthrough decode.
- Bundle-declared list order.
- DocumentPlugin receives ORIGINAL raw bytes (VP Eng MAJOR Condition 3
  rev2 — SHA-256 assertion against unmodified file bytes).
- ERROR-level log + failure counter on plugin exception.
"""

from __future__ import annotations

import hashlib
import logging

import pytest

from kgspin_core.plugin_metrics import (
    plugin_failure_count,
    reset_plugin_failures,
)
from kgspin_core.hub_dispatch import apply_document_preprocess_hooks

from _hub_fixtures import (
    ExplodingDocumentPlugin,
    HashRecordingDocumentPlugin,
    UppercaserPlugin,
    make_plugin_context,
    wrap,
)


@pytest.fixture(autouse=True)
def _reset_failures():
    reset_plugin_failures()
    HashRecordingDocumentPlugin.seen_hashes.clear()
    yield
    reset_plugin_failures()
    HashRecordingDocumentPlugin.seen_hashes.clear()


def test_no_plugins_decodes_raw_as_utf8() -> None:
    raw = "hello world".encode("utf-8")
    result = apply_document_preprocess_hooks([], raw, make_plugin_context())
    assert result == "hello world"


def test_single_plugin_transforms_bytes_to_text() -> None:
    raw = "hello".encode("utf-8")
    plugins = [wrap(UppercaserPlugin())]
    result = apply_document_preprocess_hooks(plugins, raw, make_plugin_context())
    assert result == "HELLO"


def test_document_chain_carries_output_between_plugins() -> None:
    """The chain re-encodes between plugins so each sees the previous
    plugin's output. REQ-001 guard: both plugins MUST subclass
    ``DocumentPlugin`` or they're skipped with an ERROR log."""
    from kgspin_interface.plugin import DocumentPlugin

    class SuffixAppender(DocumentPlugin):
        name = "suffix"
        version = "1.0.0"

        def preprocess_document(self, raw_content: bytes, context) -> str:
            return raw_content.decode("utf-8") + "-appended"

    plugins = [wrap(UppercaserPlugin()), wrap(SuffixAppender())]
    result = apply_document_preprocess_hooks(
        plugins, b"hello", make_plugin_context(),
    )
    # First uppercases "hello" → "HELLO"; second appends → "HELLO-appended"
    assert result == "HELLO-appended"


def test_document_plugin_receives_raw_bytes_before_any_core_preprocessing(tmp_path) -> None:
    """VP Eng MAJOR Condition 3 rev2 — plugin MUST see
    unmodified file bytes. Assert via SHA-256 of file-as-read against
    SHA-256 of what the plugin saw."""
    file_path = tmp_path / "doc.html"
    file_bytes = b"<html><body>Hello &amp; goodbye</body></html>"
    file_path.write_bytes(file_bytes)

    expected_hash = hashlib.sha256(file_bytes).hexdigest()

    plugins = [wrap(HashRecordingDocumentPlugin())]
    apply_document_preprocess_hooks(
        plugins, file_path.read_bytes(), make_plugin_context(),
    )

    assert HashRecordingDocumentPlugin.seen_hashes == [expected_hash], (
        "DocumentPlugin MUST receive original raw bytes; if core's "
        "generic preprocessors touched the bytes first, the hash "
        "would differ. The dispatch contract requires pre-core-transformation "
        "dispatch."
    )


def test_document_plugin_exception_logs_error_and_increments_metric(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """VP Eng BLOCKER Condition 1 rev2 — WARNING is not
    enough; permissive failure MUST log at ERROR level with plugin
    name + version + hook + traceback."""
    plugins = [wrap(ExplodingDocumentPlugin())]
    with caplog.at_level(logging.ERROR, logger="kgspin_core.hub_dispatch"):
        result = apply_document_preprocess_hooks(
            plugins, b"hello", make_plugin_context(),
        )
    # Permissive: fall back to UTF-8 decode of input
    assert result == "hello"
    # ERROR log emitted with required fields
    matching = [r for r in caplog.records if r.levelname == "ERROR"]
    assert matching, "expected at least one ERROR log"
    message = matching[0].getMessage()
    assert "exploding_doc" in message
    assert "1.0.0" in message
    assert "preprocess_document" in message
    assert "RuntimeError" in message
    # Traceback included
    assert matching[0].exc_info is not None
    # Failure counter incremented
    assert plugin_failure_count("exploding_doc", "preprocess_document") == 1


def test_document_plugin_returning_non_str_is_counted_as_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Defensive — a plugin that returns bytes/int/None instead of str
    is a contract violation; core ERRORs + counts + falls through."""
    from kgspin_interface.plugin import DocumentPlugin

    class BadReturnPlugin(DocumentPlugin):
        name = "bad_return"
        version = "1.0.0"

        def preprocess_document(self, raw_content, context):
            return 42  # type: ignore[return-value]  # intentional: not str

    plugins = [wrap(BadReturnPlugin())]
    with caplog.at_level(logging.ERROR, logger="kgspin_core.hub_dispatch"):
        result = apply_document_preprocess_hooks(
            plugins, b"hello", make_plugin_context(),
        )
    assert result == "hello"
    assert plugin_failure_count("bad_return", "preprocess_document") == 1


def test_preprocessing_error_from_the_interface_stops_the_document() -> None:
    """A plugin that raises ``kgspin_interface.PreprocessingError`` is not skipped: the error reaches the caller."""
    from kgspin_interface.plugin import DocumentPlugin, PreprocessingError

    class Refuser(DocumentPlugin):
        name = "refuser"
        version = "1.0.0"

        def preprocess_document(self, raw_content: bytes, context) -> str:  # noqa: ARG002
            raise PreprocessingError("cannot strip markup", context={"stage": "parse"})

    with pytest.raises(PreprocessingError) as exc_info:
        apply_document_preprocess_hooks([wrap(Refuser())], b"<p>x", make_plugin_context())
    assert exc_info.value.context == {"stage": "parse"}
    assert plugin_failure_count("refuser", "preprocess_document") == 0
