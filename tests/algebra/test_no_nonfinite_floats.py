"""The producer never emits a non-finite float.

A verdict with no competitor used to carry dominance = +inf into the ledger
(``rho``) and into the ``dominance_test`` event (``value``). +inf is not JSON;
the demo's cache replay broke on it and had to guard in its adapter. The rule is
at the PRODUCER: the uncontested case is ``null`` with a reason, the numeric
semantics stay numeric wherever a runner-up exists, and the run harness writes
every record with ``allow_nan=False`` so a regression fails at the write.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from kgspin_core.algebra import EvidenceMarker, MarkerArray, TypedObject
from kgspin_core.algebra.observation import Verdict


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_a_full_jnj_output_and_ledger_carry_no_nonfinite_float
# --------------------------------------------------------------------------



def _walk(node, path="$"):
    if isinstance(node, float):
        if not math.isfinite(node):
            yield path, node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            yield from _walk(v, f"{path}[{i}]")


def _verdict(dominance, distribution):
    return Verdict(state="typed", type_name="COMPANY", reason="consensus",
                   dominance=dominance, dominance_test="ratio",
                   active_families=("spacy", "gliner"),
                   distribution=distribution, universe=distribution, locked=False)


def test_an_uncontested_verdict_ledgers_null_with_a_reason():
    led = _verdict(float("inf"), (("COMPANY", 1.0),)).to_ledger()
    assert led["rho"] is None and led["rho_reason"] == "uncontested"
    json.dumps(led, allow_nan=False)  # would raise on any non-finite float
    contested = _verdict(2.5, (("COMPANY", 1.0), ("PERSON", 0.4))).to_ledger()
    assert contested["rho"] == 2.5 and contested["rho_reason"] is None


def test_the_dominance_event_carries_null_plus_reason_when_uncontested():
    from kgspin_core.algebra import Calibrator
    from kgspin_core.algebra.observation import observe
    from kgspin_core.capabilities.contracts import validate_observation_policy

    policy = validate_observation_policy(
        {"quorum_min_families": 1, "dominance": {"test": "ratio", "threshold": 1.25},
         "abstention": ["UNKNOWN", "AMBIGUOUS"], "protection": [], "k_truncation": 5},
        where="test")
    obj = TypedObject(object_id="x", markers=MarkerArray(), attributes={"surface": "Acme"})
    obj.markers.append(EvidenceMarker(source_id="spacy", family="spacy", type_name="COMPANY",
                                      raw_score=1.0))
    verdict = observe(obj.markers, policy, Calibrator({"COMPANY": {"spacy": 0.8}}), object_id="x")
    assert verdict.typed and verdict.to_ledger()["rho"] is None
    ev = next(e for e in verdict.events if e.mechanism == "dominance_test")
    assert ev.inputs["value"] is None and ev.inputs["value_reason"] == "uncontested"
    assert "uncontested" in ev.reason
    assert not list(_walk(ev.to_ledger()))


