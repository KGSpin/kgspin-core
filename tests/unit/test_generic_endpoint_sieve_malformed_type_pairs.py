"""A ``refuse_type_pairs`` list whose entries all fail to parse arms no cell; it never widens to every pair."""
from types import SimpleNamespace

import pytest

from kgspin_core.execution import _generic_endpoint_sieve as sieve


def _policy(monkeypatch, pairs):
    block = {"enabled": True, "generic_noun_lexicon": ["platform"], "policy": {"refuse_type_pairs": pairs}}
    monkeypatch.setattr(sieve, "_precision_block", lambda bundle, predicate, name: block)
    bundle = SimpleNamespace(lists=SimpleNamespace(require=lambda *a, **k: ()))
    return sieve.policy_from_bundle(bundle, "uses")


def test_all_entries_malformed_arms_nothing(monkeypatch):
    policy = _policy(monkeypatch, ["PRODUCT PRODUCT", ["PRODUCT"]])
    assert not policy.arms("PRODUCT", "PRODUCT")
    assert not policy.arms("COMPANY", "PRODUCT")


@pytest.mark.parametrize("pairs, armed, unarmed", [
    (["PRODUCT->PRODUCT", "bad entry"], ("PRODUCT", "PRODUCT"), ("COMPANY", "PRODUCT")),
    ([], ("COMPANY", "PRODUCT"), None),
    (None, ("COMPANY", "PRODUCT"), None),
])
def test_valid_and_absent_lists_are_unchanged(monkeypatch, pairs, armed, unarmed):
    policy = _policy(monkeypatch, pairs)
    assert policy.arms(*armed)
    if unarmed:
        assert not policy.arms(*unarmed)
