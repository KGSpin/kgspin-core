"""ADR-079 T2 — cache-root registry: resolution precedence and byte-identity.

The load-bearing test in this file is
``test_unset_default_is_byte_identical_to_plugin_fetcher``: with no
``KGSPIN_CACHE_ROOT_*`` set, the registry must resolve to exactly the path
core's existing cache already uses. If that ever drifts, adopting the registry
somewhere would silently relocate a cache — and a "relocated" cache is an empty
one.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kgspin_core.storage import cache_roots
from kgspin_core.storage import object_store as store
from kgspin_core.storage.errors import ObjectStoreError

# ---------------------------------------------------------------------------
# Precedence
# ---------------------------------------------------------------------------


def test_unset_resolves_to_the_builtin_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    assert cache_roots.cache_root("webbodies") == (
        tmp_path / ".cache/kgspin/webbodies"
    ).as_uri()


def test_default_env_moves_every_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_DEFAULT", "s3://bucket/prefix")

    assert cache_roots.cache_root("webbodies") == "s3://bucket/prefix/webbodies"
    assert cache_roots.cache_root("plugins") == "s3://bucket/prefix/plugins"


def test_per_cache_override_beats_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The precedence that matters operationally: move ONE cache to object
    storage while every other cache stays exactly where it is."""
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_DEFAULT", "file:///var/cache/kgspin")
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_WEBBODIES", "s3://bucket/bodies")

    assert cache_roots.cache_root("webbodies") == "s3://bucket/bodies"
    assert cache_roots.cache_root("plugins") == "file:///var/cache/kgspin/plugins"


def test_override_wins_with_no_default_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_WEBBODIES", "s3://bucket/bodies")

    assert cache_roots.cache_root("webbodies") == "s3://bucket/bodies"


def test_trailing_slashes_are_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_DEFAULT", "s3://bucket/prefix/")
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_WEBBODIES", "s3://bucket/bodies/")

    assert cache_roots.cache_root("plugins") == "s3://bucket/prefix/plugins"
    assert cache_roots.cache_root("webbodies") == "s3://bucket/bodies"


def test_empty_env_value_is_treated_as_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``export KGSPIN_CACHE_ROOT_WEBBODIES=`` is a shell footgun; treat the
    empty string as "not configured" rather than as a root at ``/``."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_WEBBODIES", "")

    assert cache_roots.cache_root("webbodies") == (
        tmp_path / ".cache/kgspin/webbodies"
    ).as_uri()


# ---------------------------------------------------------------------------
# Byte-identity with today's behavior
# ---------------------------------------------------------------------------


def test_unset_default_is_byte_identical_to_plugin_fetcher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With nothing set, the registry resolves core's ONE existing home-rooted
    cache to the exact path that cache already uses.

    ``plugin_fetcher._default_cache_dir()`` is the incumbent behavior. If this
    assertion ever fails, some future sprint's "just point plugins at the
    registry" would move the plugin cache and every cached plugin would
    silently vanish.
    """
    monkeypatch.setenv("HOME", str(tmp_path))

    from kgspin_core import plugin_fetcher

    incumbent = plugin_fetcher._default_cache_dir()
    via_registry = store.local_path(cache_roots.cache_root("plugins"))

    assert via_registry == incumbent
    assert str(via_registry) == str(tmp_path / ".cache/kgspin/plugins")


def test_this_sprint_migrates_nothing(tmp_path: Path) -> None:
    """The registry is additive. ``plugin_fetcher`` — the only cache on the
    default extraction path — must NOT have been rewired to it this sprint.

    This is the structural reason the 11-doc golden gate is untouched: no code
    that the default pipeline runs reads a cache root through the registry yet.
    """
    import inspect

    from kgspin_core import plugin_fetcher

    source = inspect.getsource(plugin_fetcher)

    assert "cache_roots" not in source
    assert "storage" not in source


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_unroutable_root_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typo'd scheme must blow up at resolution, naming the env var — not
    three layers down, and never by being read as a relative local directory."""
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_WEBBODIES", "s4://bucket/typo")

    with pytest.raises(ObjectStoreError, match="KGSPIN_CACHE_ROOT_WEBBODIES"):
        cache_roots.cache_root("webbodies")


def test_bad_default_root_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_DEFAULT", "gs://bucket/x")

    with pytest.raises(ObjectStoreError, match="KGSPIN_CACHE_ROOT_DEFAULT"):
        cache_roots.default_root()


@pytest.mark.parametrize("name", ["has space", "has/slash", "", "dots.are.out"])
def test_invalid_cache_names_rejected(name: str) -> None:
    """A logical name has to survive the round trip into an env-var name."""
    with pytest.raises(ObjectStoreError):
        cache_roots.cache_root(name)


# ---------------------------------------------------------------------------
# Naming + composition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("webbodies", "KGSPIN_CACHE_ROOT_WEBBODIES"),
        ("grow-live", "KGSPIN_CACHE_ROOT_GROW_LIVE"),
        ("some_cache", "KGSPIN_CACHE_ROOT_SOME_CACHE"),
    ],
)
def test_env_var_naming(name: str, expected: str) -> None:
    assert cache_roots.env_var_for(name) == expected


def test_hyphenated_name_resolves_through_its_normalized_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_GROW_LIVE", "s3://bucket/grow")

    assert cache_roots.cache_root("grow-live") == "s3://bucket/grow"


def test_resolve_joins_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_WEBBODIES", "s3://bucket/bodies")

    assert (
        cache_roots.resolve("webbodies", "2026-07-12", "doc.html")
        == "s3://bucket/bodies/2026-07-12/doc.html"
    )


def test_a_resolved_root_round_trips_through_the_object_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End-to-end: name → root → bytes on disk, with no caller knowledge of
    where the root came from."""
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_WEBBODIES", store.to_uri(tmp_path / "bodies"))

    uri = cache_roots.resolve("webbodies", "doc-1.html")
    store.put_bytes(uri, b"<html/>")

    assert store.get_bytes(uri) == b"<html/>"
    assert (tmp_path / "bodies" / "doc-1.html").read_bytes() == b"<html/>"
