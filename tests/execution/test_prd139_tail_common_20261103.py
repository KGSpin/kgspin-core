"""PRD-139 amendment 1 — the tail-common factor (c43), pure rule only.

The OBJECT REMAINDER of a fired run (its tokens after the mastered head) is read with the same
ordinary-word lexicon check ``alias.common`` is computed with: whole token run, lowercased, each token
lemma-matched, an entry of the pinned lexicon. An entry still forms the claim; its vote is multiplied
by ``embedded_master_factors.tail_common_penalty`` (TOP LEVEL, BOOTSTRAP_ONLY, bootstrap 0.5). Absent
key = factor 1.0 and the claim record byte-identical to the two-factor rule.

The lexicon here is a tiny WordNet-format fixture built in test code (``gpu``, ``card``, the
collocation ``graphics_card``); invented names only. The real lexicon of record is exercised by the
parity test against the adapter (``test_ordinary_lexicon_parity_20261103.py``).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from kgspin_core.execution._embedded_master import (
    TAIL_LEXICON_UNAVAILABLE, DeclarationDefect, Factors, SeatPlan, parse_factors, plan_claims,
    raw_signal, scan_document, tail_remainder,
)
from kgspin_core.execution._master_alias_index import MasterAliasIndex
from kgspin_core.execution._ordinary_lexicon import LexiconRefused, OrdinaryLexicon
from kgspin_core.flow.spine_bindings import _normalize

_SEAT = SeatPlan(predicate="offers", seat="subj", mastered_type="COMPANY",
                 other_types=("COMMERCIAL_OFFERING",))
_RECS = {"velmora": {"id": "M-V", "type": "COMPANY", "surface": "Velmora", "common": False}}
BOOT2 = Factors(0.5, 0.5)
BOOT3 = Factors(0.5, 0.5, 0.5)


def make_lexicon(root: Path, nouns=("gpu", "card", "graphics_card", "server"), noun_exc=()) -> Path:
    """A WordNet-format lexicon dir: manifest + per-POS gzip lemma lists + exception files."""
    root.mkdir(parents=True, exist_ok=True)
    bodies = {
        "noun.lemmas.gz": gzip.compress("".join(f"{w}\n" for w in sorted(nouns)).encode(), mtime=0),
        "verb.lemmas.gz": gzip.compress(b"ship\n", mtime=0),
        "adj.lemmas.gz": gzip.compress(b"fast\n", mtime=0),
        "noun.exc": "".join(f"{a} {b}\n" for a, b in noun_exc).encode(),
        "verb.exc": b"",
        "adj.exc": b"",
    }
    for name, body in bodies.items():
        (root / name).write_bytes(body)
    manifest = {"name": "fixture-lexicon", "version": "0.1", "upstream_sha256": "ab" * 32,
                "files": {n: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
                          for n, b in bodies.items()},
                "lemma_files": {p: f"{p}.lemmas.gz" for p in ("noun", "verb", "adj")},
                "exception_files": {p: f"{p}.exc" for p in ("noun", "verb", "adj")},
                "lemma_counts": {"noun": len(nouns), "verb": 1, "adj": 1}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


@pytest.fixture
def lex(tmp_path):
    return OrdinaryLexicon.load(make_lexicon(tmp_path / "lex"))


def _plan(text, factors=BOOT3, lexicon=None, recs=_RECS):
    scan = scan_document(text, MasterAliasIndex(recs, _normalize))
    return plan_claims(scan, [_SEAT], factors, (), None, lexicon=lexicon)


# ------------------------------------------------------------------ the lexicon check


def test_a_remainder_in_the_lexicon_forms_the_claim_and_is_penalized(lex):
    (claim,) = _plan("The Velmora GPUs ship today.", lexicon=lex).claims
    rec = claim.record()
    assert rec["host"] == "Velmora GPUs"
    assert rec["tail_remainder"] == "GPUs" and rec["tail_in_lexicon"] is True
    assert rec["tail_lemma"] == "gpu" and rec["tail_pos"] == "noun"
    assert rec["tail_lexicon_pin"] == "fixture-lexicon-0.1@sha256:" + "ab" * 32
    assert rec["tail_common_penalty"] == 0.5
    assert claim.strength == 0.25            # not naked 0.5 x not common 1.0 x tail 0.5


def test_a_remainder_not_in_the_lexicon_takes_no_penalty(lex):
    (claim,) = _plan("The Velmora A100 ships today.", lexicon=lex).claims
    rec = claim.record()
    assert rec["tail_remainder"] == "A100" and rec["tail_in_lexicon"] is False
    assert rec["tail_lemma"] is None and rec["tail_reason"] == "identifier: contains a digit"
    assert claim.strength == 0.5


@pytest.mark.parametrize("text,remainder,in_lex,lemma", [
    # a multi-token remainder is an entry only as a WHOLE collocation, each token lemma-matched
    ("The Velmora Graphics Cards ship today.", "Graphics Cards", True, "graphics_card"),
    # two entries side by side are not one entry
    ("The Velmora Card Servers ship today.", "Card Servers", False, None),
    # a name-shaped word that is no entry
    ("The Velmora Quorvex Cards ship today.", "Quorvex Cards", False, None),
    # any digit anywhere makes the remainder an identifier
    ("The Velmora Card 7 Pro ships today.", "Card 7 Pro", False, None),
])
def test_multi_token_remainders(lex, text, remainder, in_lex, lemma):
    (claim,) = _plan(text, lexicon=lex).claims
    rec = claim.record()
    assert (rec["tail_remainder"], rec["tail_in_lexicon"], rec["tail_lemma"]) == (remainder, in_lex, lemma)
    assert claim.strength == (0.25 if in_lex else 0.5)


def test_the_remainder_is_the_run_after_the_head_with_edge_punctuation_trimmed(lex):
    (claim,) = _plan("We sell Velmora GPUs, and more.", lexicon=lex).claims
    assert tail_remainder(claim.fire.run) == "GPUs"
    assert claim.record()["tail_in_lexicon"] is True


# ------------------------------------------------------------------ absent key: byte-identical


@pytest.mark.parametrize("text", ["The Velmora GPUs ship today.", "The Velmora A100 ships today.",
                                  "Velmora said so. The Velmora Graphics Cards ship."])
def test_absent_key_is_byte_identical_to_the_two_factor_rule(lex, text):
    two = _plan(text, factors=BOOT2)                     # no lexicon, no third factor
    also = _plan(text, factors=BOOT2, lexicon=lex)       # a lexicon given is not read
    assert [json.dumps(c.record(), sort_keys=True) for c in two.claims] == \
           [json.dumps(c.record(), sort_keys=True) for c in also.claims]
    assert all(not any(k.startswith("tail_") for k in c.record()) for c in two.claims)
    assert [c.strength for c in two.claims] == [c.strength for c in also.claims]
    assert two.refused == also.refused


def test_raw_signal_without_the_tail_arguments_is_unchanged():
    for naked in (True, False):
        for common in (True, False, None):
            assert raw_signal(naked, common, naked_factor=0.5, common_penalty=0.5) == \
                   raw_signal(naked, common, naked_factor=0.5, common_penalty=0.5,
                              tail_common=True, tail_penalty=None)


# ------------------------------------------------------------------ edges


def test_declared_with_no_lexicon_records_it_and_applies_no_penalty():
    (claim,) = _plan("The Velmora GPUs ship today.", lexicon=None).claims
    rec = claim.record()
    assert rec["tail_in_lexicon"] is None and rec["tail_reason"] == TAIL_LEXICON_UNAVAILABLE
    assert rec["tail_lexicon_pin"] is None and claim.strength == 0.5


def test_a_tail_penalty_of_zero_on_an_entry_is_zero_signal(lex):
    plan = _plan("The Velmora GPUs ship today.", factors=Factors(0.5, 0.5, 0.0), lexicon=lex)
    assert not plan.claims and plan.refused_by_reason() == {"zero_signal": 1}
    (claim,) = _plan("The Velmora A100 ships today.", factors=Factors(0.5, 0.5, 0.0),
                     lexicon=lex).claims                  # not an entry: unaffected
    assert claim.strength == 0.5


def test_naked_common_and_tail_multiply(lex):
    recs = {"velmora": dict(_RECS["velmora"], common=True)}
    (claim,) = _plan("The Velmora GPUs ship today.", factors=Factors(0.5, 0.25, 0.5),
                     lexicon=lex, recs=recs).claims
    assert claim.strength == 0.0625          # 0.5 x 0.25 x 0.5


def _f(v):
    return {"value": v, "lineage": "bootstrap"}


def test_the_factor_is_top_level_optional_and_genre_overridable():
    two = parse_factors({"naked_bound": _f(0.5), "common_alias_penalty": _f(0.5)})
    assert two.domain.tail_common_penalty is None
    three = parse_factors({"naked_bound": _f(0.5), "common_alias_penalty": _f(0.5),
                           "tail_common_penalty": _f(0.5),
                           "by_genre": {"g1": {"tail_common_penalty": _f(1.0)}}})
    assert three.domain.tail_common_penalty == 0.5
    assert three.effective("g1").tail_common_penalty == 1.0
    assert three.effective("other").tail_common_penalty == 0.5
    assert parse_factors({"naked_bound": _f(0.5), "common_alias_penalty": _f(0.5),
                          "by_genre": {"g1": {"tail_common_penalty": _f(0.0)}}}
                         ).effective("g1").tail_common_penalty == 0.0


@pytest.mark.parametrize("bad", [_f(1.5), _f(-0.1), {"value": 0.5}, 0.5])
def test_a_malformed_tail_factor_is_refused(bad):
    with pytest.raises(DeclarationDefect, match="tail_common_penalty"):
        parse_factors({"naked_bound": _f(0.5), "common_alias_penalty": _f(0.5),
                       "tail_common_penalty": bad})


def test_a_lexicon_whose_bytes_do_not_match_its_manifest_is_refused(tmp_path):
    root = make_lexicon(tmp_path / "bad")
    (root / "noun.exc").write_bytes(b"tampered x\n")
    with pytest.raises(LexiconRefused, match="sha256 mismatch"):
        OrdinaryLexicon.load(root)


# ------------------------------------------------------------------ the extract runner's handshake


def _runner():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "run_v63_extract_tail", Path(__file__).resolve().parents[2] / "scripts" / "spec" / "run_v63_extract.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_extract_runner_binds_the_lexicon_only_when_the_artifact_declares_the_factor(tmp_path):
    from types import SimpleNamespace
    m = _runner()
    root = make_lexicon(tmp_path / "lex")
    two = SimpleNamespace(embedded_master_factors=parse_factors(
        {"naked_bound": _f(0.5), "common_alias_penalty": _f(0.5)}))
    three = SimpleNamespace(embedded_master_factors=parse_factors(
        {"naked_bound": _f(0.5), "common_alias_penalty": _f(0.5), "tail_common_penalty": _f(0.5)}))
    genre_only = SimpleNamespace(embedded_master_factors=parse_factors(
        {"naked_bound": _f(0.5), "common_alias_penalty": _f(0.5),
         "by_genre": {"g": {"tail_common_penalty": _f(1.0)}}}))
    assert m._ordinary_lexicon_service(SimpleNamespace(ordinary_lexicon=root), two) == ({}, None)
    assert m._ordinary_lexicon_service(SimpleNamespace(ordinary_lexicon=None), SimpleNamespace(
        embedded_master_factors=None)) == ({}, None)
    services, refusal = m._ordinary_lexicon_service(SimpleNamespace(ordinary_lexicon=root), three)
    assert refusal is None and services["ordinary_lexicon"].pin().startswith("fixture-lexicon-0.1@")
    for bundle in (three, genre_only):
        _, refusal = m._ordinary_lexicon_service(SimpleNamespace(ordinary_lexicon=None), bundle)
        assert refusal.startswith("REFUSED: tail_lexicon_unavailable")
    (root / "noun.exc").write_bytes(b"x y\n")
    from kgspin_core.execution import _ordinary_lexicon as OL
    OL._LOADED.clear()
    _, refusal = m._ordinary_lexicon_service(SimpleNamespace(ordinary_lexicon=root), three)
    assert refusal.startswith("REFUSED: ordinary_lexicon_refused: sha256 mismatch")
