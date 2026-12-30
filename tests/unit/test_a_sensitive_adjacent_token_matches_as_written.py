"""An anchor declared ``case: sensitive`` compares as written wherever its token is looked for: beside the name, on
the line under it, and in its table row."""
import pytest

from kgspin_core.execution.anchor_match import match_adjacent, match_adjacent_layout, match_adjacent_row

NAME = "Dana Quill"


def _beside(title, token, **k):
    text = f"{NAME}, {title} of it."
    return match_adjacent(text, [(0, len(NAME))], token, surface=NAME, **k).matched


def _under(title, token, **k):
    text = f"{NAME}\n{title}\n"
    return match_adjacent_layout(text, NAME, token, regions=[(0, len(text))], **k).matched


def _in_row(title, token, **k):
    text = f"{NAME}\n61\n{title}\n"
    return match_adjacent_row(text, NAME, token, rows=[(0, len(text))], **k).matched


@pytest.mark.parametrize("look", (_beside, _under, _in_row))
def test_a_sensitive_token_matches_only_as_written(look):
    assert look("WARDEN", "WARDEN", requested_case="sensitive")
    assert not look("warden", "WARDEN", requested_case="sensitive")
    assert look("warden", "WARDEN") and look("WARDEN", "warden")          # undeclared: case is ignored


@pytest.mark.parametrize("written, asserted", (("WARDEN", True), ("warden", False)))
def test_the_declaration_reaches_the_match(written, asserted):
    from tests.fixtures.unread_levers.synthetic import build_artifact
    from tests.flow.test_fan_out_reads_seats_as_discovery import run
    art = build_artifact()
    art["ontology"]["effective_lists"]["COMPANY"]["anchors"] = [
        {"tokens": ["WARDEN"], "position": "adjacent"}]
    art["entry_matching"]["type_anchors"]["case"] = "sensitive"
    st = run("f", f"Pellwater Limited reported results.\n\nBanks use Orvik Corporation, {written} of it.\n\n",
             artifact=art)
    (obj,) = [o for o in st.get("entity_candidate") if o.attributes["surface"] == "Orvik Corporation"]
    assert (any(m.source_id == "anchor:COMPANY:warden" for m in obj.markers)) is asserted
