"""BUG-224 — preprocessor spec coercion: valid shapes load, invalid fail loud.

The financial quality run was blocked because the production financial
bundle's declared preprocessors resolved to an **empty** chain: core's
``_coerce_preprocessor_specs`` accepted only ``PluginSpec`` or a dict with
both ``name`` and ``version`` keys, and ``logger.warning``-and-skipped
everything else. The bundle the tuner seeds from declares the version-less
legacy ``{name, phase, file_types}`` shape, so every entry was silently
dropped → empty chain → invalid tuning signal (ADR-038 §3).

These tests lock the fix:

- the three production-relevant shapes (PluginSpec, dict carried by core's
  ``ExtractionBundle``, parsed ``kgspin_interface`` ``Preprocessor``) all
  coerce and load into a **non-empty** chain;
- a declared entry that cannot be coerced to ``{name, version}`` raises
  ``PreprocessorSpecError`` (fail loud) and names the offending entry —
  no silent drop;
- all bad entries aggregate into a single error;
- end-to-end: a sample HTML document is actually transformed by a
  financial-shaped, versioned, non-empty chain.
"""

from __future__ import annotations

import pytest

from kgspin_core.preprocessing import (
    PreprocessorSpecError,
    build_preprocessor_context,
)
from kgspin_core.plugin_resolver import PluginSpec
from tests.preprocessing._specs_holder import build_from_holder

from .conftest import FakeBundle


def _ctx(bundle: FakeBundle):
    return build_preprocessor_context(
        artifact=bundle,
        main_entity="ACME",
        source_document="aapl-10k.html",
        document_metadata={"mime_type": "text/html", "source_url": "http://x"},
    )


# --- valid shapes coerce + load into a non-empty chain ------------------


def test_versioned_dict_with_extra_keys_loads(cache):
    """The production blueprint shape — ``{name, version, phase,
    file_types}`` (financial-v0.2.yaml:899). Extra keys are metadata core
    ignores; name + version coerce to a spec that resolves."""
    cache.write("html_to_text", "1.0.0", body='return raw_content.decode("utf-8").upper()')
    bundle = FakeBundle(preprocessors=[
        {
            "name": "html_to_text",
            "version": "1.0.0",
            "phase": "pre",
            "file_types": [".html", ".htm"],
        },
    ])
    pipeline = build_from_holder(bundle, cache.fetcher())
    assert [p.name for p in pipeline.plugins] == ["html_to_text"]
    assert pipeline.run_on_bytes(b"hello", _ctx(bundle)) == "HELLO"


def test_interface_preprocessor_object_loads(cache):
    """Production parity: the parsed ``kgspin_interface.bundle.Preprocessor``
    pydantic model (the type carried on a parsed ``Bundle``) coerces by
    name/version. Previously dropped (neither PluginSpec nor dict)."""
    from kgspin_interface.bundle import Preprocessor

    cache.write("ixbrl_strip", "1.0.0", body='return raw_content.decode("utf-8").replace("X", "")')
    bundle = FakeBundle(preprocessors=[
        Preprocessor(name="ixbrl_strip", version="1.0.0", phase="pre",
                     file_types=(".html", ".htm")),
    ])
    pipeline = build_from_holder(bundle, cache.fetcher())
    assert [p.name for p in pipeline.plugins] == ["ixbrl_strip"]
    assert pipeline.run_on_bytes(b"XhelloX", _ctx(bundle)) == "hello"


def test_plugin_spec_still_loads(cache):
    """Already-coerced PluginSpec path is unchanged."""
    cache.write("upper", "1.0.0", body='return raw_content.decode("utf-8").upper()')
    bundle = FakeBundle(preprocessors=[PluginSpec(name="upper", version="1.0.0")])
    pipeline = build_from_holder(bundle, cache.fetcher())
    assert [p.name for p in pipeline.plugins] == ["upper"]


def test_mixed_valid_shapes_load_in_declaration_order(cache):
    """A bundle mixing all three shapes loads every entry, in order."""
    from kgspin_interface.bundle import Preprocessor

    cache.write("a", "1.0.0", body='return raw_content.decode("utf-8") + "A"')
    cache.write("b", "1.0.0", body='return raw_content.decode("utf-8") + "B"')
    cache.write("c", "1.0.0", body='return raw_content.decode("utf-8") + "C"')
    bundle = FakeBundle(preprocessors=[
        PluginSpec(name="a", version="1.0.0"),
        {"name": "b", "version": "1.0.0", "phase": "pre"},
        Preprocessor(name="c", version="1.0.0"),
    ])
    pipeline = build_from_holder(bundle, cache.fetcher())
    assert [p.name for p in pipeline.plugins] == ["a", "b", "c"]
    assert pipeline.run_on_bytes(b"", _ctx(bundle)) == "ABC"


# --- invalid shapes fail loud (no silent drop) --------------------------


def test_version_less_legacy_dict_raises_not_silently_dropped():
    """The exact BUG-224 trigger: the version-less legacy
    ``{name, phase, file_types}`` shape the tuner's seed bundle declares.
    Previously silently dropped → empty chain; now fails loud."""
    bundle = FakeBundle(preprocessors=[
        {"name": "ixbrl_strip", "phase": "pre", "file_types": [".html"]},
    ])
    with pytest.raises(PreprocessorSpecError) as exc_info:
        build_from_holder(bundle)
    msg = str(exc_info.value)
    assert "ixbrl_strip" in msg
    assert "version" in msg.lower()
    assert len(exc_info.value.invalid_entries) == 1


def test_interface_preprocessor_with_blank_version_raises():
    """Legacy interface ``Preprocessor`` (version defaults to '' for
    legacy bundles) cannot resolve a pinned source → fail loud."""
    from kgspin_interface.bundle import Preprocessor

    bundle = FakeBundle(preprocessors=[Preprocessor(name="html_to_text", phase="pre")])
    with pytest.raises(PreprocessorSpecError) as exc_info:
        build_from_holder(bundle)
    assert "html_to_text" in str(exc_info.value)


def test_entry_missing_name_raises():
    bundle = FakeBundle(preprocessors=[{"version": "1.0.0", "phase": "pre"}])
    with pytest.raises(PreprocessorSpecError) as exc_info:
        build_from_holder(bundle)
    assert "name" in str(exc_info.value).lower()


def test_scalar_entry_raises():
    """A bare string (not a spec/dict/object) must not be silently dropped."""
    bundle = FakeBundle(preprocessors=["ixbrl_strip"])
    with pytest.raises(PreprocessorSpecError):
        build_from_holder(bundle)


def test_all_invalid_entries_aggregate_into_one_error():
    """Aggregation: every bad entry is reported, not first-bad-wins."""
    bundle = FakeBundle(preprocessors=[
        {"name": "ixbrl_strip", "phase": "pre"},          # no version
        {"name": "html_to_text", "phase": "pre"},         # no version
        {"version": "1.0.0"},                             # no name
    ])
    with pytest.raises(PreprocessorSpecError) as exc_info:
        build_from_holder(bundle)
    err = exc_info.value
    assert len(err.invalid_entries) == 3
    msg = str(err)
    assert "ixbrl_strip" in msg and "html_to_text" in msg


def test_empty_list_is_still_a_legitimate_empty_chain(cache):
    """A bundle that declares NO preprocessors is a legitimate
    zero-length chain — distinct from silent-drop (ADR-038 §"What does
    NOT fail")."""
    bundle = FakeBundle(preprocessors=[])
    pipeline = build_from_holder(bundle, cache.fetcher())
    assert pipeline.plugins == ()


# --- end-to-end: production-shaped financial chain transforms a doc -----


def test_financial_shaped_chain_is_non_empty_and_transforms_sample(cache):
    """BUG-224 acceptance: the production financial preprocessor chain
    shape (4 versioned entries, ``{name, version, phase, file_types}``,
    matching financial-v0.2.yaml:899) loads into a NON-EMPTY chain and
    actually transforms a sample HTML document.

    Fixture plugins stand in for the admin-hosted financial plugins
    (ixbrl_strip / xbrl_taxonomy_strip / html_to_text / html_entity_decode)
    so the test runs without standing up admin; the point under test is
    that the declared production shape resolves to a running, non-empty
    chain — not the plugins' real cleaning logic."""
    cache.write("ixbrl_strip", "1.0.0",
                body='return raw_content.decode("utf-8").replace("<ix>", "")')
    cache.write("xbrl_taxonomy_strip", "1.0.0",
                body='return raw_content.decode("utf-8").replace("<xbrl>", "")')
    cache.write("html_to_text", "1.0.0",
                body='return raw_content.decode("utf-8").replace("<p>", "").replace("</p>", "")')
    cache.write("html_entity_decode", "1.0.0",
                body='return raw_content.decode("utf-8").replace("&amp;", "&")')

    # Mirrors financial-v0.2.yaml:899 verbatim in shape.
    bundle = FakeBundle(preprocessors=[
        {"name": "ixbrl_strip", "version": "1.0.0", "phase": "pre",
         "file_types": [".html", ".htm"]},
        {"name": "xbrl_taxonomy_strip", "version": "1.0.0", "phase": "pre",
         "file_types": [".html", ".htm"]},
        {"name": "html_to_text", "version": "1.0.0", "phase": "pre",
         "file_types": [".html", ".htm"]},
        {"name": "html_entity_decode", "version": "1.0.0", "phase": "post",
         "file_types": [".html", ".htm"]},
    ])
    pipeline = build_from_holder(bundle, cache.fetcher())

    # Non-empty: all four production entries resolved.
    assert [p.name for p in pipeline.plugins] == [
        "ixbrl_strip", "xbrl_taxonomy_strip", "html_to_text", "html_entity_decode",
    ]

    raw = b"<ix><xbrl><p>Apple &amp; Co</p>"
    out = pipeline.run_on_bytes(raw, _ctx(bundle))
    # Each stage fired in declaration order; raw iXBRL/XBRL/HTML stripped,
    # entity decoded — the chain genuinely transformed the document.
    assert out == "Apple & Co"
    assert out != raw.decode("utf-8")
