"""``relationships.<REL>.seat_prior_seeding_floor`` is a SUMMED agreeing mass: the families that agree on the seat's
type add up, so the floor can exceed 1. The loader takes any finite number >= 0 and refuses a boolean, a non-number,
a negative or a non-finite value."""
from __future__ import annotations

import math

import pytest

from kgspin_core.flow.native_bundle import MalformedArtifact
from tests._native_bundle_double import native_bundle


def _floor(**seats):
    rel = {"subject_types": ["COMPANY"], "object_types": ["COMPANY"], "anchors": ["merged"],
           "signal_strength": 0.3, "seat_prior_seeding_floor": seats}
    return native_bundle(ontology={"COMPANY": {"evidence_weights": {"seat_prior": 0.5}}},
                         tiers={"ORG": ["COMPANY"]}, relationships={"merged_with": rel}
                         ).relationships["merged_with"].seat_prior_seeding_floor


@pytest.mark.parametrize("value", [0, 0.0, 0.4, 1.0, 1.75, 3])
def test_any_finite_mass_at_or_above_zero_loads(value):
    assert _floor(object=value) == {"object": float(value)}


@pytest.mark.parametrize("value", [-0.1, math.inf, math.nan, True, "1.2"])
def test_malformed_floors_are_refused(value):
    with pytest.raises(MalformedArtifact, match="seat_prior_seeding_floor.subject"):
        _floor(subject=value)
