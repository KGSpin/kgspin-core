"""Cache-root registry: resolution precedence, the data-root default and the old-location read.

The load-bearing test in this file is
``test_unset_default_is_byte_identical_to_plugin_fetcher``: with no
``KGSPIN_CACHE_ROOT_*`` set, the registry resolves ``plugins`` to exactly the
folder the plugin fetcher uses. If that ever drifts, one of the two would
silently move a cache, and a moved cache is an empty one.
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

    assert cache_roots.cache_root("webbodies") == store.to_uri(
        tmp_path / "kgspin-data/shared/cache/webbodies", resolve=False
    )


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

    assert cache_roots.cache_root("webbodies") == store.to_uri(
        tmp_path / "kgspin-data/shared/cache/webbodies", resolve=False
    )


# ---------------------------------------------------------------------------
# Byte-identity with today's behavior
# ---------------------------------------------------------------------------


def test_unset_default_is_byte_identical_to_plugin_fetcher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With nothing set, the registry resolves ``plugins`` to the exact folder
    the plugin fetcher uses by default, under the data root."""
    monkeypatch.setenv("HOME", str(tmp_path))

    from kgspin_core import plugin_fetcher

    incumbent = plugin_fetcher._default_cache_dir()
    via_registry = store.local_path(cache_roots.cache_root("plugins"))

    assert via_registry == incumbent
    assert str(via_registry) == str(tmp_path / "kgspin-data/shared/cache/plugins")


def test_the_plugin_fetcher_does_not_read_through_the_registry(tmp_path: Path) -> None:
    """The plugin fetcher keeps its own code path (and its owner-only checks);
    it shares only the default location with the registry."""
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


# ---------------------------------------------------------------------------
# The data root and the old location
# ---------------------------------------------------------------------------


def test_the_default_follows_the_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("KGSPIN_DATA_ROOT", str(tmp_path / "root"))
    assert cache_roots.cache_root("webbodies") == store.to_uri(
        tmp_path / "root/shared/cache/webbodies", resolve=False
    )


def test_an_item_cached_at_the_old_place_is_still_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    old = tmp_path / ".cache/kgspin/webbodies/doc-1.html"
    old.parent.mkdir(parents=True)
    old.write_text("old")
    new_uri = cache_roots.resolve("webbodies", "doc-1.html")
    # the new cache folder exists but is empty: it must not hide the old item
    store.local_path(new_uri).parent.mkdir(parents=True)
    assert store.local_path(cache_roots.resolve_read("webbodies", "doc-1.html")) == old
    # writes go to the new place; once the item is there, the new one wins
    store.put_bytes(new_uri, b"new")
    assert cache_roots.resolve_read("webbodies", "doc-1.html") == new_uri
    # an item at neither place reads (and is then written) at the new place
    assert cache_roots.resolve_read("webbodies", "doc-2.html") == cache_roots.resolve("webbodies", "doc-2.html")


def test_an_override_turns_the_old_place_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".cache/kgspin/webbodies").mkdir(parents=True)
    (tmp_path / ".cache/kgspin/webbodies/doc-1.html").write_text("old")
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_WEBBODIES", store.to_uri(tmp_path / "elsewhere"))
    assert cache_roots.legacy_root("webbodies") is None
    assert cache_roots.resolve_read("webbodies", "doc-1.html") == store.to_uri(
        tmp_path / "elsewhere/doc-1.html"
    )


def test_a_data_root_with_a_space_and_a_hash_is_named_verbatim(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path / "my data #1"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KGSPIN_DATA_ROOT", str(root))
    uri = cache_roots.cache_root("webbodies")
    assert uri == store.to_uri(root / "shared/cache/webbodies", resolve=False)
    assert "my data #1" in uri
    assert store.local_path(uri) == root / "shared/cache/webbodies"


def test_a_data_root_behind_a_symlink_keeps_the_link_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KGSPIN_DATA_ROOT", str(link / "root"))
    uri = cache_roots.cache_root("webbodies")
    assert str(link / "root") in uri
    assert str(target) not in uri
    assert store.local_path(uri) == link / "root/shared/cache/webbodies"
