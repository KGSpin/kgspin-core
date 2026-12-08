"""Task 3 + Task 5 parity tests for the preprocessing entry points.

Asserts that the file entry point
(``DocumentParser.parse(file_path, pipeline=..., context=...)``, which runs
``pipeline.run_on_path``) and the bytes entry point
(``pipeline.run_on_bytes``, the path the tuner's ``prepare_document`` and the
lorem runner's plugin-bearing cell take):

(i) produce **byte-identical** preprocessor output for the same source
    document and the same bundle, and
(ii) hand the plugin a ``PluginContext`` whose fields are equal modulo
    ``chunk_id`` (the only field that is legitimately
    extraction-instance-specific).

These together are the core of the parity invariant ADR-038 §4 names.

BUG-414 (2026-09-15): the inference entry point these tests used to drive,
``KnowledgeGraphExtractor._dispatch_document_hooks``, was deleted with the
legacy extractor path (e7a4f06), and the recorder read the pre-cutover
``bundle_version`` / ``bundle_domain`` fields. Both tests are re-pointed at the
surviving entry points and record the post-cutover fields (``flow``).
"""

from __future__ import annotations

import hashlib
import textwrap

from kgspin_core.execution.document_parser import DocumentParser
from kgspin_core.preprocessing import (
    build_preprocessor_context,
)
from tests.preprocessing._specs_holder import build_from_holder

from .conftest import FakeBundle


def _hash_recording_plugin(cache, name="hash_recorder", version="1.0.0"):
    """Plugin that records SHA-256 of its input bytes, and the context it was
    handed, to a side file so the test can compare what each entry point
    handed it."""
    log_path = cache.root / f".{name}.log"
    body = textwrap.dedent(
        f"""\
        import hashlib
        from pathlib import Path
        h = hashlib.sha256(raw_content).hexdigest()
        log = Path({str(log_path)!r})
        log.parent.mkdir(parents=True, exist_ok=True)
        f = context.flow
        with log.open('a') as fh:
            fh.write(','.join([h, f.domain, f.domain_version, f.digest, context.compiled_artifact.compile_provenance.digest, context.main_entity, context.source_document, context.chunk_id or '']) + '\\n')
        return raw_content.decode('utf-8', errors='replace')
        """
    )
    cache.write(name, version, body)
    from kgspin_core.plugin_resolver import PluginSpec
    return PluginSpec(name=name, version=version), log_path


def _read_log(path):
    if not path.exists():
        return []
    return [line.split(",") for line in path.read_text().splitlines() if line]


# (i) ---------------------------------------------------------------


def test_byte_identical_output_across_entry_points(cache, upper_plugin, tmp_path):
    """Both entry points must produce byte-identical preprocessor output
    for the same source document + bundle."""
    bundle = FakeBundle(preprocessors=[upper_plugin])
    pipeline = build_from_holder(bundle, cache.fetcher())

    src = tmp_path / "doc.html"
    payload = b"hello world"
    src.write_bytes(payload)

    context = build_preprocessor_context(
        artifact=bundle,
        main_entity="ACME",
        source_document=str(src),
        document_metadata={"mime_type": "text/html", "source_url": "http://x"},
    )

    # File path: DocumentParser.parse delegates to pipeline.run_on_path under
    # the hood. We compare the post-pipeline text rather than the post-docling
    # parsed doc — the parity invariant lives at the preprocessor boundary.
    train_text = pipeline.run_on_path(src, context)

    # Bytes path: same chain, same context, run on bytes.
    infer_text = pipeline.run_on_bytes(payload, context)

    assert train_text == infer_text
    assert train_text == "HELLO WORLD"


def test_document_parser_entry_uses_pipeline(cache, tmp_path):
    """``DocumentParser.parse`` must route through ``PreprocessorPipeline``
    and hand the plugin the identical raw bytes the bytes path hands it."""
    spec, log = _hash_recording_plugin(cache)
    bundle = FakeBundle(preprocessors=[spec])
    pipeline = build_from_holder(bundle, cache.fetcher())
    metadata = {"mime_type": "text/plain", "source_url": "http://x"}

    payload = b"hello world"
    src = tmp_path / "fixture.txt"
    src.write_bytes(payload)

    parse_ctx = build_preprocessor_context(
        artifact=bundle, main_entity="ACME", source_document="fixture.txt",
        document_metadata=metadata,
    )
    DocumentParser().parse(src, pipeline=pipeline, context=parse_ctx)

    bytes_ctx = build_preprocessor_context(
        artifact=bundle, main_entity="ACME", source_document="fixture.txt",
        document_metadata=metadata,
    )
    assert pipeline.run_on_bytes(payload, bytes_ctx) == "hello world"

    # Same hash twice means both paths handed the plugin the identical bytes.
    rows = _read_log(log)
    assert len(rows) == 2, f"expected 2 plugin invocations, got {rows!r}"
    assert rows[0][0] == rows[1][0] == hashlib.sha256(payload).hexdigest()


# (ii) ---------------------------------------------------------------


def test_pluginscontext_field_equality_across_entry_points(cache, tmp_path):
    """Both entry points hand the plugin a ``PluginContext`` whose fields
    (modulo ``chunk_id``) are equal — the closure of the VP Eng BLOCKER
    on context divergence — and whose flow identity is the artifact's."""
    spec, log = _hash_recording_plugin(
        cache, name="ctx_recorder", version="1.0.0",
    )
    bundle = FakeBundle(
        domain="financial", version="0.2.0", preprocessors=[spec],
    )
    payload = b"abc"
    metadata = {"mime_type": "text/plain", "source_url": "http://x"}
    src = tmp_path / "src.txt"
    src.write_bytes(payload)

    pipeline = build_from_holder(bundle, cache.fetcher())
    DocumentParser().parse(
        src, pipeline=pipeline,
        context=build_preprocessor_context(
            artifact=bundle, main_entity="ACME", source_document="src",
            document_metadata=metadata,
        ),
    )
    pipeline.run_on_bytes(
        payload,
        build_preprocessor_context(
            artifact=bundle, main_entity="ACME", source_document="src",
            document_metadata=metadata, chunk_id="chunk-0",
        ),
    )

    rows = _read_log(log)
    assert len(rows) == 2
    parse_row, bytes_row = rows
    # rows are: hash, flow.domain, flow.domain_version, flow.digest,
    # artifact.compile_provenance.digest, main_entity, source_document, chunk_id
    assert parse_row[:7] == bytes_row[:7], (
        f"PluginContext field divergence between entry points: "
        f"parse={parse_row!r} bytes={bytes_row!r}"
    )
    assert parse_row[1:3] == ["financial", "0.2.0"]
    assert parse_row[3] == parse_row[4] == bundle.compile_provenance.digest
    assert (parse_row[7], bytes_row[7]) == ("", "chunk-0")
