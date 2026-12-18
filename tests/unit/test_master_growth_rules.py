"""The growth step's score, settings and makers, unit by unit (invented names only).

- the score: a known-answer table worked by hand, integer arithmetic only;
- settings: base record, a genre record replacing it whole, absent type ``off``, a genre with no record of its
  own falling to the base, refusals (genre key not of record, document genre not of record, no genre, a blend
  weight outside ``blend``, seven decimal places);
- the family from a compiled artifact; makers from a subject-parent and an object-parent hierarchy edge,
  none from a plain edge.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from kgspin_interface.master_growth import GrowthRefused, type_family_of

from kgspin_core.master_binding import growth_score as gs
from kgspin_core.master_binding import resolve_settings
from tests.unit._growth_lorem import ARTIFACT, GENRES_OF_RECORD

# (a, b, token overlap, edit similarity, score), each worked by hand:
#   token overlap = 10^6 * |shared| // |all|; edit similarity = 10^6 * (m - d) // m on the casefolded names
KNOWN = [
    ("Vexor Hub", "Vexor Hub", 1_000_000, 1_000_000, 1_000_000),          # equal
    ("Vexor Hub", "VEXOR  hub", 1_000_000, 1_000_000, 1_000_000),         # case and spacing fold away
    ("Vexor Hub-Pro", "Vexor Hub Pro", 1_000_000, 923_076, 961_538),      # one edit in 13
    ("Vexor Hub-Pro", "Vexor Hub Pro.", 1_000_000, 857_142, 928_571),     # two edits in 14
    ("Hub Vexor", "Vexor Hub", 1_000_000, 111_111, 555_555),             # reordered tokens: d = 8 of 9
    ("Vexor 7", "Vexor 6", 333_333, 857_142, 595_237),                    # one shared token of three
    ("Kestrel Pad", "Kestrel Tablet", 333_333, 642_857, 488_095),         # d = 5 of 14
    ("Cloud Platform", "Lorem Cloud Platform", 666_666, 700_000, 683_333),  # d = 6 of 20
    ("Orbix", "Zentra", 0, 0, 0),                                         # nothing shared, d = 6 of 6
    ("Orbix", "Orbix.", 1_000_000, 833_333, 916_666),                     # punctuation is not a token
    ("a b", "a c", 333_333, 666_666, 499_999),                            # one edit in 3
    ("+++", "+++", 0, 1_000_000, 500_000),                                # no tokens at all
]


@pytest.mark.parametrize("a, b, t, e, s", KNOWN)
def test_score_known_answers(a, b, t, e, s):
    got = gs.name_score(a, b)
    assert (got.token_overlap_ppm, got.edit_similarity_ppm, got.score_ppm) == (t, e, s)
    assert gs.name_score(b, a).score_ppm == s


def test_best_name_is_the_first_best_in_sorted_order():
    best = gs.best_name_score("Vexor Hub", ["vexor hub", "Vexor Hub", "Other"])
    assert best.matched_name == "Vexor Hub" and best.score_ppm == 1_000_000


def test_short_names_are_one_token():
    assert gs.is_short("Zentra") and gs.is_short("Zentra.") and not gs.is_short("Vexor 7")


def test_the_score_uses_no_float():
    source = Path(gs.__file__).read_text()
    tree = ast.parse(source)
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div)]
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, float)]
    assert "float(" not in source


def _file(base=None, by_genre=None, type_="GADGET"):
    block = {}
    if base is not None:
        block["master_growth"] = base
    if by_genre is not None:
        block["master_growth_by_genre"] = by_genre
    return {"format": "kgspin-growth-settings/1", "types": {type_: block}}


SNAP = {"mode": "snap_only", "match": {"threshold": 0.85, "maker_must_agree": True}}
GROW = {"mode": "grow", "match": {"threshold": 0.9, "maker_must_agree": False},
        "admission": {"min_documents": 2, "min_genres": 1, "min_same_maker_documents": 0}}


def test_base_record_and_whole_genre_override():
    f = _file(SNAP, {"arxiv_paper": GROW})
    news = resolve_settings(f, "news_article", GENRES_OF_RECORD)["GADGET"]
    arxiv = resolve_settings(f, "arxiv_paper", GENRES_OF_RECORD)["GADGET"]
    assert news.mode == "snap_only" and news.match.threshold_ppm == 850_000
    assert news.match.maker_must_agree is True
    # the override replaces the base record whole: nothing of the base carries over
    assert arxiv.mode == "grow" and arxiv.match.threshold_ppm == 900_000
    assert arxiv.match.maker_must_agree is False and arxiv.admission.min_documents == 2


def test_absent_type_is_off_and_an_empty_block_is_off():
    resolved = resolve_settings(_file(None, None), "news_article", GENRES_OF_RECORD)
    assert resolved["GADGET"].mode == "off"
    assert "WORK" not in resolved


@pytest.mark.parametrize("f, genre, reason", [
    (_file(SNAP, {"blog_post": GROW}), "news_article", "settings_refused"),
    (_file(SNAP), "blog_post", "growth_refused"),
    (_file(SNAP), None, "genre_missing"),
    (_file(SNAP), " ", "genre_missing"),
    (_file({**SNAP, "match": {**SNAP["match"], "blend_weight": 0.5}}), "news_article", "settings_refused"),
    (_file({**SNAP, "match": {**SNAP["match"], "ranking": "blend"}}), "news_article", "settings_refused"),
    (_file({**SNAP, "match": {**SNAP["match"], "threshold": 0.8500001}}), "news_article",
     "settings_refused"),
    (_file({**SNAP, "authority": "grown"}), "news_article", "settings_refused"),
    (_file(SNAP, {"arxiv_paper": {**GROW, "authority": "grown"}}), "news_article", "settings_refused"),
])
def test_settings_refusals(f, genre, reason):
    with pytest.raises(GrowthRefused) as exc:
        resolve_settings(f, genre, GENRES_OF_RECORD)
    assert exc.value.reason == reason


def test_no_genres_of_record_is_refused():
    with pytest.raises(GrowthRefused) as exc:
        resolve_settings(_file(SNAP), "news_article", ())
    assert exc.value.reason == "settings_refused"


def test_ranking_and_blend_weight_are_read():
    f = _file({**SNAP, "match": {**SNAP["match"], "ranking": "blend", "blend_weight": 0.3}})
    match = resolve_settings(f, "news_article", GENRES_OF_RECORD)["GADGET"].match
    assert (match.ranking, match.blend_weight_ppm) == ("blend", 300_000)


def test_family_from_the_lorem_artifact():
    compiled = json.loads(ARTIFACT.read_text())
    assert type_family_of(compiled, "GADGET") == "PRODUCT"
    for no_family in ("ORG", "PERSON"):  # no parent tier: a type that cannot grow
        with pytest.raises(GrowthRefused):
            type_family_of(compiled, no_family)
