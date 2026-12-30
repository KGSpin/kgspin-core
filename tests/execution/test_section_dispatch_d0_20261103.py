"""Section-class dispatch (structural lane).

A fixture genre (declared HERE, under tests/) classes a 10-K-shaped lorem document. Every heading and
label is fixture data: core's dispatch reads only the route vocabulary and the genre's own patterns
(AC18), and nothing in src/ names a heading.
"""

from __future__ import annotations

import copy
import re
from types import SimpleNamespace

import pytest

from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.execution._section_dispatch import (
    SectionDispatchError, classify_lines, plan_of)
from tests._step import compiled_step
from kgspin_core.flow.executor import ExecutionError
from kgspin_core.flow.list_fields import ListFieldsView
from kgspin_core.flow.spine_bindings import _stamp_sections
from kgspin_core.flow.state import FlowState

DOC = ("Item 1. Business\n"
       "Velmora Quill designs halo lamps for Orvik Meridian.\n"
       "Item 1A. Risk Factors\n"
       "Velmora Quill may lose Tessaly Brassvane as a customer.\n"
       "Item 7. Management's Discussion\n"
       "Revenue rose because Orvik Meridian expanded. Exhibit 99 is incorporated by reference.\n"
       "Item 8. Financial Statements\n"
       "Revenue 1,009 Halo Drift 220.\n"
       "Item 15. Exhibits\n"
       "21\n"
       "Subsidiaries of the Registrant Velmora Quill list\n"
       "Lumen Tessaly Holdings is a subsidiary of Velmora Quill.\n"
       "77\n"
       "Annual Report of Velmora Quill holders\n"
       "Velmora Quill thanks Orvik Meridian for the quarter.\n"
       "99\n"
       "Management Discussion of Velmora Quill results\n"
       "Velmora Quill grew with Tessaly Brassvane.\n")

SUB = {"heading_pattern": r"^(?P<label>\d{1,3})$",
       "next_line_pattern": r"^(?=[A-Za-z0-9])(?:.*?\b[A-Za-z][A-Za-z'’-]+\b){3}",
       "class_by_label": {"21": "boilerplate", "99": "boilerplate"},
       "default_class": "prose",
       "incorporated_by_reference": [
           {"referring_section": "mdna", "patterns": [r"Exhibit (?P<label>\d{1,3}) is incorporated"]}]}

GENRE = {
    "layout_signals": {
        "business": {"shape": "prose", "heading_patterns": [r"^Item 1\. "]},
        "risk": {"shape": "prose", "heading_patterns": [r"^Item 1A\. "], "section_class": "boilerplate"},
        "mdna": {"shape": "prose", "heading_patterns": [r"^Item 7\. "], "section_class": "prose"},
        "financials": {"shape": "prose", "heading_patterns": [r"^Item 8\. "], "section_class": "table"},
        "exhibits": {"shape": "prose", "heading_patterns": [r"^Item 15\. "], "sub_regions": SUB},
    },
    "section_classes": {"prose": {"route": "default"}, "table": {"route": "table"},
                        "boilerplate": {"route": "skip"}},
}


def _sentences():
    out = []
    for m in re.finditer(r"[^\n]+", DOC):
        t = m.group(0)
        out.append({"text": t, "start": m.start(), "end": m.end(), "index": len(out),
                    "section_id": "default"})
    return out


def _stamp(genre):
    st, sentences = FlowState(), _sentences()
    ctx = SimpleNamespace(services={"genre": genre, "bundle": SimpleNamespace(sections={}, lists=ListFieldsView.of({}))})
    step = compiled_step(0, CAPABILITIES["preprocess_layout"], (), {})
    import kgspin_core.flow.spine_bindings as sb
    keep = sb._bundle
    sb._bundle = lambda c: c.services["bundle"]
    try:
        _stamp_sections(st, step, ctx, DOC, sentences)
    finally:
        sb._bundle = keep
    return st, sentences


def _dispatch(st):
    return [e for e in st.signals.events if e.mechanism == "section_dispatch"]


def _by_line(sentences, needle):
    return next(s for s in sentences if needle in DOC[s["start"]:s["end"]])


def test_a_skip_section_is_blanked_same_length_kept_for_sectioning_and_ledgered_once():
    st, sents = _stamp(GENRE)
    risk = _by_line(sents, "may lose")
    assert risk["text"].strip() == "" and len(risk["text"]) == risk["end"] - risk["start"]
    assert risk["section_name"] == "risk"                       # kept for sectioning
    skipped = [e for e in _dispatch(st) if e.inputs.get("reason_code") == "region_skipped"]
    sections = [(e.inputs["section"], e.inputs["sub_region_label"]) for e in skipped]
    assert sections.count(("risk", "")) == 1
    assert all(e.outcome == "applied" and e.object_id is None for e in skipped)
    # prose outside the reclassed regions is untouched
    assert _by_line(sents, "designs halo")["text"] == "Velmora Quill designs halo lamps for Orvik Meridian."


def test_a_table_section_runs_as_prose_tagged_with_a_no_table_flow_event():
    st, sents = _stamp(GENRE)
    fin = _by_line(sents, "Revenue 1,009")
    assert fin["text"] == "Revenue 1,009 Halo Drift 220." and fin["section_route"] == "table"
    (ev,) = [e for e in _dispatch(st) if e.inputs.get("reason_code") == "no_table_flow"]
    assert ev.outcome == "no_op" and ev.inputs["section"] == "financials"


def test_sub_regions_class_by_label_default_and_incorporation_precedence():
    st, sents = _stamp(GENRE)
    # 21: class_by_label boilerplate -> skip
    assert _by_line(sents, "Lumen Tessaly Holdings")["text"].strip() == ""
    # 77: unlisted -> default_class prose -> read
    assert "thanks Orvik" in _by_line(sents, "thanks Orvik")["text"]
    # 99: listed boilerplate, but incorporated by the mdna section -> its class (prose) wins
    assert "grew with" in _by_line(sents, "grew with")["text"]
    labels = {e.inputs["sub_region_label"] for e in _dispatch(st)
              if e.inputs.get("reason_code") == "region_skipped"}
    assert labels == {"", "21"}


def test_a_bare_number_never_opens_a_sub_region():
    lines = DOC.split("\n")
    plan = plan_of(GENRE)
    sections, heads = [], []
    current = ""
    for line in lines:
        for name, spec in GENRE["layout_signals"].items():
            if any(re.search(p, line) for p in spec["heading_patterns"]):
                current = name
        sections.append(current)
        heads.append(any(re.search(p, line) for s in GENRE["layout_signals"].values()
                         for p in s["heading_patterns"]))
    doc = DOC.replace("21\nSubsidiaries of the Registrant Velmora Quill list", "21\nx")
    out = classify_lines(doc, plan, sections, heads)
    assert not any(lc.opened and lc.label == "21" for lc in out)


def test_no_declaration_is_byte_identical():
    bare = copy.deepcopy(GENRE)
    bare.pop("section_classes")
    for spec in bare["layout_signals"].values():
        spec.pop("section_class", None)
        spec.pop("sub_regions", None)
    st, sents = _stamp(bare)
    assert not _dispatch(st)
    assert [s["text"] for s in sents] == [s["text"] for s in _sentences()]
    assert all("section_route" not in s for s in sents)
    assert plan_of(bare) is None


def test_an_unknown_route_is_refused():
    bad = copy.deepcopy(GENRE)
    bad["section_classes"]["table"] = {"route": "a_flow_name"}
    with pytest.raises(SectionDispatchError):
        plan_of(bad)
    with pytest.raises(ExecutionError):
        _stamp(bad)


def test_the_summary_names_chars_per_route():
    st, _ = _stamp(GENRE)
    (summary,) = [e for e in _dispatch(st) if e.inputs.get("reason_code") == "section_dispatch_summary"]
    per = summary.inputs["per_route"]
    assert per["skip"]["regions"] == 2 and per["table"]["regions"] == 1 and per["skip"]["chars"] > 0
