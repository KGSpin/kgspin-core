"""DocumentParser without docling: a repeated heading title is placed at its own occurrence, and the preprocessed
temp file is removed also when parsing raises."""
from pathlib import Path

import pytest

from kgspin_core.execution import document_parser as dp


def test_a_repeated_heading_title_starts_its_own_section(tmp_path):
    html = ("<h1>Alpha</h1><p>Alpha body.</p><h2>Overview</h2><p>First overview.</p>"
            "<h1>Beta</h1><p>Beta body.</p><h2>Overview</h2><p>Second overview.</p>")
    f = tmp_path / "doc.html"
    f.write_text(html, encoding="utf-8")
    doc = dp.DocumentParser()._parse_fallback(f)
    overviews = [s for s in doc.sections if s.title == "Overview"]
    assert len(overviews) == 2
    assert overviews[0].start_char < overviews[1].start_char
    assert "Second overview" in overviews[1].text and "First overview" not in overviews[1].text


class _Pipeline:
    plugins = ["one"]

    def run_on_path(self, path, context):
        return "preprocessed text"


def test_the_temp_file_is_removed_when_parsing_raises(monkeypatch, tmp_path):
    made = []
    real = dp.tempfile.NamedTemporaryFile

    def _tmp(*a, **k):
        k["dir"] = str(tmp_path)
        fh = real(*a, **k)
        made.append(Path(fh.name))
        return fh

    def _boom(self, path):
        raise RuntimeError("parse failed")

    monkeypatch.setattr(dp.tempfile, "NamedTemporaryFile", _tmp)
    monkeypatch.setattr(dp.DocumentParser, "_parse_fallback", _boom)
    src = tmp_path / "in.txt"
    src.write_text("raw", encoding="utf-8")
    with pytest.raises(RuntimeError):
        dp.DocumentParser().parse(src, pipeline=_Pipeline(), context=object())
    assert made and not made[0].exists()
