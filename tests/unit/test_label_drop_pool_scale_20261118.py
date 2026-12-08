"""item 4: the dropped-label vote on each pooling path, pinned as it is.

Code-placement review 2026-11-18 (NOTE, observation.py): the ``span_pooled_bounded`` path subtracts a weight from a
bounded probability. Checked here, not changed:

* ``family_collapsed`` (the default; every flow of record): the pool is a SUM of each family's strongest calibrated
  mass, and the AGAINST vote subtracts its weight from that sum: the same units, the same quantity the quorum's
  agreeing mass loses (``agreeing_votes``). The vote costs exactly its weight on both.
* ``span_pooled_bounded``: every FOR vote enters as harmonic-damped log-odds, capped, then sigmoid; the AGAINST vote is
  subtracted AFTER the sigmoid, in mass units, from a probability. The quorum is the same as on the sum path; the
  pooled ORDER is not: one declared weight bites harder here. No flow declares this aggregation today.

These tests pin both so that a change to either is a decision, not a drift.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from kgspin_core.algebra import observation as obs

AGAINST = next(iter(obs.AGAINST_FAMILIES))


def _e(t, fam, m):
    return SimpleNamespace(type_name=t, family=fam, calibrated=m, marker=SimpleNamespace(detail={}))


COUNTED = [_e("COMPANY", "spacy", 0.7), _e("COMPANY", "gliner", 0.6), _e("COMMERCIAL_OFFERING", "gliner", 0.5),
           _e("COMPANY", AGAINST, 0.75)]


def test_sum_path_the_vote_costs_exactly_its_weight():
    pooled = obs._pool(COUNTED, "family_collapsed")
    assert pooled["COMPANY"] == pytest.approx(0.7 + 0.6 - 0.75)
    assert pooled["COMMERCIAL_OFFERING"] == pytest.approx(0.5)
    assert max(pooled, key=pooled.get) == "COMPANY"


def test_log_odds_path_subtracts_the_weight_from_the_probability():
    pooled = obs._pool(COUNTED, "span_pooled_bounded")
    lo = math.log(0.7 / 0.3) + math.log(0.6 / 0.4) / 2
    assert pooled["COMPANY"] == pytest.approx(1 / (1 + math.exp(-lo)) - 0.75)      # 0.7413 - 0.75 < 0
    assert pooled["COMMERCIAL_OFFERING"] == pytest.approx(0.5)
    # the same evidence and the same row: the sum path keeps COMPANY in the lead, this path drops it
    assert pooled["COMPANY"] <= 0.0


def test_the_quorum_reads_the_vote_the_same_on_both_paths():
    mass, votes = obs.agreeing_votes(COUNTED, "COMPANY")
    assert mass == {"spacy": 0.7, "gliner": 0.6, AGAINST: -0.75} and votes[AGAINST] == 1
    assert sum(mass.values()) == pytest.approx(0.55)
