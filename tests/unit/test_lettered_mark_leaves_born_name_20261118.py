"""(integration i8): a declared `role: delimiter` + `surface: strip` LETTERED mark leaves the born
name, whether or not the identity already drops it.

BUG-875 (piece 2) made `_normalize` drop the pack's lettered marks, so "Halden Kit(r)" and "Halden Kit" share an
identity and the old test (does the mark change the identity?) stopped cutting it: the born surface kept "(r)". The
CEO's BUG-875 ruling says the declared marks are stripped from the candidate surface; main cut them. A GLYPH the
identity already drops stays as written (blueprint E1555/E1556), as on main."""
from __future__ import annotations

from kgspin_core.flow import spine_bindings as sb

STRIP = {"role": "delimiter", "surface": "strip"}


def test_a_lettered_mark_leaves_the_born_name_even_when_the_identity_drops_it(monkeypatch):
    # the identity drops the mark either way (as a bound pack's `brand_symbols` makes it do)
    monkeypatch.setattr(sb, "_normalize", lambda s: s.replace("(r)", "").replace(" ", "").lower())
    assert sb._normalize("Halden Kit(r)") == sb._normalize("Halden Kit")
    assert sb._mark_leaves_born_name(STRIP, "(r)", "Halden Kit(r)", "Halden Kit")
    assert sb._mark_leaves_born_name(STRIP, "(TM)", "Brisa Engine (TM)", "Brisa Engine")


def test_a_glyph_the_identity_drops_stays_as_written(monkeypatch):
    monkeypatch.setattr(sb, "_normalize", lambda s: s.replace("®", "").lower())
    assert not sb._mark_leaves_born_name(STRIP, "®", "Zynq®", "Zynq")


def test_a_mark_that_changes_the_identity_leaves_it(monkeypatch):
    monkeypatch.setattr(sb, "_normalize", lambda s: s.lower())
    assert sb._mark_leaves_born_name(STRIP, "®", "Zynq®", "Zynq")


def test_only_a_delimiter_strip_entry_cuts():
    assert not sb._mark_leaves_born_name({"role": "delimiter", "surface": "keep"}, "(r)", "Halden Kit(r)", "Halden Kit")
    assert not sb._mark_leaves_born_name({"surface": "strip"}, "Inc", "Glasp Inc", "Glasp")
