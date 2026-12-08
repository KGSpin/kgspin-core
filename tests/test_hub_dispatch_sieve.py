"""SievePlugin hub dispatch tests.

Covers:
- Empty plugin list → passthrough.
- `True` from every plugin keeps the triple.
- `False` from ANY plugin drops the triple (any-false-drops).
- Permissive-on-failure: a plugin that raises does NOT drop the
  triple (its vote defaults to "keep"); other plugins' votes still
  apply.
- ERROR-level log + counter on exception.
"""

from __future__ import annotations

import logging

import pytest

from kgspin_core.plugin_metrics import (
    plugin_failure_count,
    reset_plugin_failures,
)
from kgspin_core.hub_dispatch import apply_sieve_hooks

from _hub_fixtures import (
    DropAllSieve,
    ExplodingSieve,
    KeepAllSieve,
    PredicateSieve,
    make_plugin_context,
    wrap,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_plugin_failures()
    yield
    reset_plugin_failures()


def _triples() -> list[tuple[str, str, str]]:
    return [
        ("Apple", "acquired", "Beats"),
        ("Microsoft", "acquired", "GitHub"),
        ("Meta", "owns", "Instagram"),
    ]


def test_no_plugins_passes_triples_through() -> None:
    triples = _triples()
    result = apply_sieve_hooks([], triples, make_plugin_context())
    assert result == triples


def test_keep_all_sieve_retains_every_triple() -> None:
    triples = _triples()
    result = apply_sieve_hooks(
        [wrap(KeepAllSieve())], triples, make_plugin_context(),
    )
    assert result == triples


def test_drop_all_sieve_removes_every_triple() -> None:
    triples = _triples()
    result = apply_sieve_hooks(
        [wrap(DropAllSieve())], triples, make_plugin_context(),
    )
    assert result == []


def test_any_false_drops_across_chain() -> None:
    """If ANY plugin returns False, the triple is dropped — even when
    other plugins voted True. ADR-030 §2.5."""
    triples = _triples()
    result = apply_sieve_hooks(
        [wrap(KeepAllSieve()), wrap(DropAllSieve()), wrap(KeepAllSieve())],
        triples,
        make_plugin_context(),
    )
    assert result == []


def test_predicate_sieve_drops_specific_predicates() -> None:
    banlist = PredicateSieve.banlist
    banlist.clear()
    banlist.add("owns")
    try:
        result = apply_sieve_hooks(
            [wrap(PredicateSieve())], _triples(), make_plugin_context(),
        )
        assert [t[1] for t in result] == ["acquired", "acquired"]
    finally:
        banlist.clear()


def test_sieve_plugin_exception_logs_error_keeps_triple(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Permissive-on-failure (ADR-030 §2.5, VP Eng BLOCKER rev2): a
    plugin that raises doesn't drop the triple (its vote defaults to
    keep). ERROR log + counter fire."""
    triples = _triples()
    with caplog.at_level(logging.ERROR, logger="kgspin_core.hub_dispatch"):
        result = apply_sieve_hooks(
            [wrap(ExplodingSieve())], triples, make_plugin_context(),
        )
    # Every triple kept despite the plugin raising on every one
    assert result == triples
    assert plugin_failure_count("exploding_sieve", "filter_triple") == 3
    assert any(
        "exploding_sieve" in r.getMessage() for r in caplog.records
        if r.levelname == "ERROR"
    )


def test_permissive_failure_does_not_override_other_plugins_drops() -> None:
    """If an exploding plugin's sibling votes False, the triple still
    drops — permissive-on-failure only affects THE OFFENDING plugin's
    vote; it doesn't save the triple from a legitimate drop by another
    plugin."""
    triples = _triples()
    result = apply_sieve_hooks(
        [wrap(ExplodingSieve()), wrap(DropAllSieve())],
        triples,
        make_plugin_context(),
    )
    assert result == []


def test_sieve_triples_as_object_with_predicate_attr() -> None:
    """Registry must unpack triples whether they're 3-tuples or
    objects with .subject/.predicate/.object attributes."""

    class Triple:
        def __init__(self, s, p, o):
            self.subject = s
            self.predicate = p
            self.object = o

    triples = [Triple("A", "rel", "B"), Triple("C", "rel", "D")]
    result = apply_sieve_hooks(
        [wrap(KeepAllSieve())], triples, make_plugin_context(),
    )
    assert result == triples
