"""A contradictor lowers the readings whose names it joins or whose joining words it hangs on, and no other.

What joins two names is read from the parse. Every name is invented; no model is loaded but the parser.
"""

from __future__ import annotations

import pytest

from kgspin_core.flow import _contradictors as CD
from kgspin_core.flow import _reading_worth as RW
from kgspin_core.flow import _rel_producers as RP
from tests.flow.test_a_contrast_denies_only_what_it_introduces import (  # noqa: F401 - fixtures
    CORVANE, HARVELL, ORVIK, PELLAM, judged, parser, stage)
from tests.flow.test_shadow_verdicts_record_and_decide_nothing import artifact

SUITE, ENGINE = "Quellor Suite", "Marrow Engine"
WORDS = ("argues", "noise", "neighbour", "garden gate", "assets", "certain assets")


def speaks(parser, text, names, words=()):  # noqa: F811
    def at(s):
        return text.index(s), text.index(s) + len(s)
    found = CD.against(parser(text), text, WORDS, [at(n) for n in names], [at(w) for w in words])
    return found and found.token


@pytest.mark.parametrize("text, names, words, token", [
    # it joins the names, or hangs on a word that does
    (f"{CORVANE} acquired certain assets of {HARVELL}.", (CORVANE, HARVELL), ("acquired",), "assets"),
    (f"{CORVANE} acquired certain assets and liabilities of {HARVELL}.", (CORVANE, HARVELL), ("acquired",), "assets"),
    (f"{CORVANE} acquired {HARVELL}, though only certain assets changed hands.", (CORVANE, HARVELL), (), "assets"),
    ("Our garden gate repairs include Velmar Lanterns.", ("Our", "Velmar Lanterns"), ("include",), "garden gate"),
    (f"The {SUITE} suffers noise from the products of {PELLAM} and {HARVELL}.", (HARVELL, SUITE), ("products",),
     "noise"),
    # it speaks of a name
    (f"{PELLAM}, a neighbour, sells the {ENGINE}.", (PELLAM, ENGINE), ("sells",), None),
    (f"Our neighbour {PELLAM} sells the {ENGINE}.", (PELLAM, ENGINE), ("sells",), None),
    (f"Our neighbour {PELLAM} sells the {ENGINE}.", ("Our", ENGINE), ("sells",), "neighbour"),
    (f"{ORVIK} sells the {SUITE}, which has no neighbour.", (ORVIK, SUITE), ("sells",), None),
    # it stands above what the reading reads
    (f"{PELLAM} reports noise by our products, including the {SUITE}.", (PELLAM, SUITE), ("products",),
     "noise"),
    (f"{PELLAM} reports noise by our products, including the {SUITE}.", ("our", SUITE), ("products",), None),
    # a joined statement speaks for itself, before the reading's own and after it
    (f"{ORVIK} sells the {SUITE} and argues with {PELLAM}.", (ORVIK, SUITE), ("sells",), None),
    (f"{ORVIK} sells the {SUITE} and argues with {PELLAM}.", (PELLAM, SUITE), ("sells",), "argues"),
    (f"{PELLAM} is a neighbour and sells the {ENGINE}.", (PELLAM, ENGINE), ("sells",), None),
    (f"{CORVANE} acquired {HARVELL} and certain assets of {PELLAM}.", (CORVANE, HARVELL), ("acquired",), None),
    (f"{CORVANE} acquired {HARVELL} and certain assets of {PELLAM}.", (CORVANE, PELLAM), ("acquired",), "assets"),
])
def test_a_contradictor_counts_where_it_joins_the_reading(parser, text, names, words, token):  # noqa: F811
    assert speaks(parser, text, names, words) == token


def test_one_word_that_joins_the_names_without_it_is_enough(parser):  # noqa: F811
    text = f"Our product, the {SUITE}, argues with the {ENGINE} that {PELLAM} sells."
    pair = (PELLAM, ENGINE)
    assert speaks(parser, text, pair, ("product",)) == "argues"
    assert speaks(parser, text, pair, ("product", "sells")) is None


def test_a_contradictor_inside_a_name_is_part_of_the_name(parser):  # noqa: F811
    assert speaks(parser, f"{ORVIK} sells the Noise Suite.", (ORVIK, "Noise Suite")) is None


def test_with_nothing_to_read_one_in_the_text_counts(parser):  # noqa: F811
    text = f"{PELLAM}, a neighbour, sells the {ENGINE}."
    assert CD.against(None, text, WORDS, [(0, len(PELLAM))], []).token == "neighbour"      # no parse
    assert speaks(parser, text, (ENGINE,)) == "neighbour"                                   # one part joins nothing
    assert CD.against(None, "It sells engines.", WORDS, [], []) is None


@pytest.mark.parametrize("producer, word", [
    (RP.PRODUCER_MODEL_PROPOSAL, ""), (RP.PRODUCER_ANCHOR, "acquired"), (RP.PRODUCER_CUE_CLAIM, "acquired")])
@pytest.mark.parametrize("parses, bystander", [(True, 0.9), (False, 0.4)])
def test_it_lowers_every_producers_reading_alike(stage, producer, word, parses, bystander):  # noqa: F811
    st = stage(f"{CORVANE} acquired {HARVELL} and certain assets of {PELLAM}.", artifact(
        contradictors=[{"tokens": ["certain assets"]}], seat_choice={"weights": {"contradictor": {"value": 0.5}}}))
    for buyer_of, worth in ((HARVELL, bystander), (PELLAM, 0.4)):
        pair = (CORVANE, buyer_of)
        _, (j,) = judged(st, st.edge(*pair, st.formed(*pair, word=word, producer=producer)), parses=parses)
        assert (j.worth, RW.CONTRADICTOR in j.against) == (worth, worth < 0.9)
