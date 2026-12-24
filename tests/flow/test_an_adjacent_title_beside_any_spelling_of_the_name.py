"""A title beside a name is evidence about it however that mention is spelled: "ORVIK CORPORATION, warden" is written of
the candidate "Orvik Corporation". The candidate keeps one spelling; the others were skipped."""
import pytest

from tests.fixtures.unread_levers.synthetic import build_artifact
from tests.flow.test_fan_out_reads_seats_as_discovery import run


@pytest.mark.parametrize("bare, titled", [
    ("Orvik Corporation", "Orvik Corporation"), ("Orvik Corporation", "ORVIK CORPORATION"),
    ("ORVIK CORPORATION", "Orvik Corporation"), ("Orvik\u2019s Works", "Orvik's Works")])
def test_the_title_is_read_at_every_mention(bare, titled):
    art = build_artifact()
    art["ontology"]["effective_lists"]["COMPANY"]["anchors"] = [
        {"tokens": ["warden"], "match": "word_boundary", "position": "adjacent"}]
    st = run("f", f"Pellwater Limited reported results.\n\nBanks use {bare} daily. Banks use {titled}, warden of it.\n\n",
             artifact=art)
    asserted = {o.attributes["surface"] for o in st.get("entity_candidate")
                if any(m.source_id == "anchor:COMPANY:warden" for m in o.markers)}
    assert asserted and not asserted & {"Banks", "Pellwater Limited"}


def test_a_span_over_other_words_is_no_mention():
    from kgspin_core.flow.spine_bindings import _own_mentions
    text = "ORVIK WORKS grew. Brisk grew."
    assert _own_mentions(text, {"surface": "Orvik Works", "all_spans": [(0, 11), (18, 23)]}) == [(0, 11)]
