"""The name behind a capitalised post is a candidate past every connective between them. Every name is invented."""
from __future__ import annotations

import pytest

from kgspin_core.flow import spine_bindings as sb
from tests.flow.test_fan_out_reads_seats_as_discovery import _reads, _surfaces, run


@pytest.mark.parametrize("between", ("of", "of the", "for the"))
def test_the_name_behind_a_post_is_a_candidate(monkeypatch, between):
    _reads(monkeypatch)
    text = f"Pellwater Limited reported results.\n\nMarrick is Deputy Governor {between} Halden Works.\n\n"
    a, b = _surfaces(run("f", text))["Halden Works"].attributes["span"]
    assert text[a:b] == "Halden Works"


@pytest.mark.parametrize("ends_on", ("of", "of the"))
def test_a_surface_that_ends_on_a_connective_holds_no_name_behind_it(monkeypatch, ends_on):
    """A run ends on a name today, so the surface is made by hand: its end is no reason to fail."""
    _reads(monkeypatch)
    read = sb._proper_runs
    monkeypatch.setattr(sb, "_born_surface", lambda written: written)
    monkeypatch.setattr(sb, "_proper_runs", lambda text, *a: [
        sb._ProperRun(r.start(), r.end() + 1 + len(ends_on), f"{r.group(0)} {ends_on}")
        if r.group(0) == "Deputy Governor" else r for r in read(text, *a)])
    text = f"Pellwater Limited reported results.\n\nMarrick is Deputy Governor {ends_on}, he said.\n\n"
    got = set(_surfaces(run("f", text)))
    assert f"Deputy Governor {ends_on}" in got and not {"of", "the", ""} & got
