"""FLEET-ADR-108 R55 (T6b) — the ADR-082 idempotency key with the master axis, and the
replay cut key's master fold.

(a) ``master_version=None`` is byte-equal to a reference ``build_idempotency_key`` on three
    fixed vectors (computed by the reference implementation and copied here as literals).
    FROZEN: a change needs review.
(b) a baseline snapshot id and a stoplist-candidate snapshot id give different keys.
(c) ``replay.cache.cut_key`` differs across master versions only for cuts taken after the
    first master reader has run.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.provenance import idempotency_key
from kgspin_core.replay import cache as C


def _t(code, bundle, pipeline):
    return SimpleNamespace(code_sha=code, bundle_version=bundle, pipeline_version=pipeline)


#: (doc_id, triple, content_digest, demo-app build_idempotency_key) — literals, frozen
DEMO_VECTORS = [
    ("edgar:ZQ", _t("a1b2c3d4e5f6", "tech-v6.3.29@bbbbbbbbbbbb", "discovery_deep@6.3.6"), "",
     "dab5d2b48c94cb56180b974ba9c246ca"),
    ("scenario:doc-1", _t("0123456789ab", "lorem-v6.3.8@unhashed", "fan_out_deep@6.3.6"), "c" * 64,
     "aec9bf31b9139854ddfc6b3209e223d8"),
    ("d", _t("ffffffffffff-dirty", "x@y", "p"), "digest-1",
     "a20e1e9eb1fa7a57f34241cd7ff1e7b4"),
]


@pytest.mark.parametrize("doc,triple,content,expected", DEMO_VECTORS)
def test_none_is_byte_equal_to_demo_key(doc, triple, content, expected):
    assert idempotency_key(doc, triple, content_digest=content) == expected
    assert idempotency_key(doc, triple, content_digest=content, master_version=None) == expected


def test_baseline_and_candidate_masters_give_different_keys():
    doc, triple, content, base_key = DEMO_VECTORS[0]
    baseline, candidate = "1" * 64, "2" * 64
    k_base = idempotency_key(doc, triple, content_digest=content, master_version=baseline)
    k_cand = idempotency_key(doc, triple, content_digest=content, master_version=candidate)
    assert len({k_base, k_cand, base_key}) == 3
    assert len(k_base) == 32


STEPS = ["preprocess_layout", "chunk_text", "detect_entities", "clean_candidates",
         "observe_type", "identity_snap", "admit"]


def _key(cut_index, master):
    fmap = {"fields": {}, "source_narrowings": {}}
    return C.cut_key(engine_src_digest="e", doc_digest="d", compiled={}, flow_steps=STEPS,
                     cut_index=cut_index, fmap=fmap, master=master)


def test_cut_key_folds_master_only_after_the_first_reader():
    reader = C.master_reader_index(STEPS)
    assert STEPS[reader] == "detect_entities"
    a = {"version": "1" * 64, "stoplist_sha256": None}
    b = {"version": "2" * 64, "stoplist_sha256": "f" * 64}
    for cut in range(len(STEPS)):
        differs = _key(cut, a) != _key(cut, b)
        assert differs == (cut > reader), cut
        if cut <= reader:
            # no master read before the cut: the key is the key without the fold
            assert _key(cut, a) == _key(cut, None)


def test_cut_key_without_master_is_unchanged():
    assert "master" not in _key(len(STEPS) - 1, None)
