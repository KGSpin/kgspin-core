"""Row D's S2 (name case) reads the alias's first STANDALONE, non-sentence-initial mention .

ruling (ledger), closing BUG-843: S2 reads the alias's
first occurrence in the document that is not inside a longer candidate mention and not sentence-initial:
capitalised there +1; lower case 0; none 0; ALL-CAPS 0. An occurrence in a line that is title-cased
throughout, or in a sentence the layout marks as a heading or table row, does not count.

Lorem passages E567 / E568 / E570 (blueprint bed, l2 null-prior audit) and invented guards.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.flow import spine_bindings as sb


class _State:
    def __init__(self, objects, text, sentences=()):
        self.objects, self.text, self.sentences, self.events = objects, text, list(sentences), []

    def get(self, _name):
        return list(self.objects)

    def emit(self, ev):
        self.events.append(ev)
        return ev

    def put(self, _name, value):
        return value

    def has(self, name):
        return name == "layout_document"

    def one(self, _name):
        return {"text": self.text, "sentences": self.sentences}


def _obj(oid, surface, start, *more):
    from kgspin_core.algebra import MarkerArray, TypedObject
    spans = [[start, start + len(surface)]] + [[m, m + len(surface)] for m in more]
    return TypedObject(object_id=oid, markers=MarkerArray(),
                       attributes={"surface": surface, "span": spans[0], "all_spans": spans})


def _s2(objects, text, alias, sentences=()):
    ctx = sb._NullPriorContext(_State(objects, text, sentences), {})
    (obj,) = [o for o in objects if o.attributes["surface"] == alias]
    return ctx._case(obj)


E567 = "Shares of lantern rose four percent on Tuesday, traders in Tarsk said."
E568 = "Lantern Vexal Systems filed its annual report in March. Analysts said Lantern had cut costs."
E570 = "She hung a brass lantern by the door of the shop."


def test_e568_said_lantern_is_plus_one_although_the_candidate_records_the_head_span():
    # the engine records `Lantern`'s span as the head inside the full name (BUG-843's export), which is
    # sentence-initial; the standalone mention `said Lantern` is the one S2 reads
    full = _obj("default:lantern vexal systems", "Lantern Vexal Systems", 0)
    alias = _obj("default:lantern", "Lantern", 0)
    assert _s2([full, alias], E568, "Lantern") == 1


@pytest.mark.parametrize("text", [E567, E570], ids=["E567", "E570"])
def test_e567_e570_lower_case_is_zero_not_minus_one(text):
    alias = _obj("default:lantern", "lantern", text.index("lantern"))
    assert _s2([alias], text, "lantern") == 0


def test_a_title_case_heading_line_does_not_count():
    text = "Annual Results Of Lantern\nThe report was filed in March."
    alias = _obj("default:lantern", "Lantern", text.index("Lantern"))
    assert _s2([alias], text, "Lantern") == 0


def test_a_layout_marked_table_row_does_not_count():
    text = "Revenue rose. Segment totals for Lantern were flat."
    at = text.index("Segment")
    sentences = [{"start": 0, "end": 13}, {"start": at, "end": len(text), "layout_row": "officer_table"}]
    alias = _obj("default:lantern", "Lantern", text.index("Lantern"))
    assert _s2([alias], text, "Lantern", sentences) == 0


def test_all_caps_and_no_mention_are_zero():
    text = "Analysts said LANTERN had cut costs."
    alias = _obj("default:lantern", "LANTERN", text.index("LANTERN"))
    assert _s2([alias], text, "LANTERN") == 0
    text2 = "Lantern Vexal Systems filed."
    full = _obj("default:lantern vexal systems", "Lantern Vexal Systems", 0)
    alias2 = _obj("default:lantern", "Lantern", 0)
    assert _s2([full, alias2], text2, "Lantern") == 0          # only inside the longer mention


def test_the_first_qualifying_mention_decides():
    text = "The lamp is a lantern. Analysts said Lantern had cut costs."
    alias = _obj("default:lantern", "lantern", text.index("lantern"))
    assert _s2([alias], text, "lantern") == 0                  # lower case first: 0, never a later +1
