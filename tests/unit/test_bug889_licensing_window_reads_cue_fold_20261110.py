"""BUG-889: the licensing clause window reads the predicate's ``cue_fold``, as the anchor scan does.

Blueprint's E1582 probe (lorem_cue, ``relationships.competes_with.cue_fold``): under ``[lemma]`` the anchor scan
matched "competed with" to the anchor "competes with" and a candidate formed, then the licensing window refused it
``no_licensing_cue``. The window matched cues by exact lower-cased text only. It now matches them through the same
dispatch functions the anchor scan uses (``compile_anchor_keywords`` / ``anchor_matches_v2``), so a hit found
through the fold is licensed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.execution import _licensing_clause_window as W
from kgspin_core.surface import dispatch
from kgspin_core.surface.folds import FoldSet

#: E1582's passage, verbatim (blueprint, authored/E1582/passage.txt)
E1582 = "Talbrin Corporation competed with Orvel Corporation in the scanner market."
SUBJ, OBJ, PRED, CUES = "Talbrin Corporation", "Orvel Corporation", "competes_with", ("competes with",)
PACK = {"corporate_suffixes": ["Corporation"], "list_delimiters": ["and"]}
POLICY = W.LicensingWindowPolicy(enabled=True, inversion_markers=("never",))


def _services(cue_folds):
    rels = {p: SimpleNamespace(cue_fold=FoldSet.parse(f).kinds) for p, f in cue_folds.items()}
    return {"bundle": SimpleNamespace(identity=SimpleNamespace(linguistic_pack=SimpleNamespace(vocabulary=PACK)),
                                      relationships=rels)}


_V2 = SimpleNamespace(surface="v2", surface_identity_fold=("exact",))


def _admit(sentence, cue_fold, predicate=PRED):
    folds = {PRED: cue_fold} if cue_fold is not None else {}
    with dispatch.bind(_V2, _services(folds)):
        return W.admit_relationship(sentence=sentence, subject_text=SUBJ, object_text=OBJ, cues=CUES,
                                    policy=POLICY, predicate=predicate)


@pytest.mark.parametrize("level, cue_fold", [("ABSENT", None), ("=[lower]", ["lower"])])
def test_bug889_e1582_exact_and_lower_do_not_license_an_inflected_cue(level, cue_fold):
    verdict = _admit(E1582, cue_fold)
    assert not verdict.admitted and verdict.reason == W.NO_LICENSING_CUE_REASON, level


def test_bug889_e1582_lemma_licenses_the_cue_the_fold_found():
    pytest.importorskip("spacy")
    verdict = _admit(E1582, ["lemma"])
    assert verdict.admitted and verdict.matched_cue == "competes with"


def test_bug889_a_folded_cue_under_inversion_is_still_refused_inverted():
    pytest.importorskip("spacy")
    text = "Talbrin Corporation never competed with Orvel Corporation in the scanner market."
    verdict = _admit(text, ["lemma"])
    assert not verdict.admitted and verdict.reason == W.INVERTED_CUE_REASON and verdict.matched_cue == "never"


def test_bug889_guard_another_predicates_fold_licenses_nothing_here():
    pytest.importorskip("spacy")
    with dispatch.bind(_V2, _services({"acquired": ["lemma"]})):
        verdict = W.admit_relationship(sentence=E1582, subject_text=SUBJ, object_text=OBJ, cues=CUES,
                                       policy=POLICY, predicate=PRED)
    assert verdict.reason == W.NO_LICENSING_CUE_REASON


def test_bug889_guard_no_predicate_or_surface_v1_keeps_the_exact_match():
    assert _admit(E1582, ["lemma"], predicate=None).reason == W.NO_LICENSING_CUE_REASON
    verdict = W.admit_relationship(sentence=E1582, subject_text=SUBJ, object_text=OBJ, cues=CUES, policy=POLICY,
                                   predicate=PRED)                       # no run bound = surface v1
    assert verdict.reason == W.NO_LICENSING_CUE_REASON


def test_bug889_guard_an_exact_fold_never_consults_the_matcher(monkeypatch):
    """Output-neutral on every bundle of record (none declares a non-exact cue_fold): an exact fold returns before
    any compile, so the admission is the exact lower-cased match it always was."""
    def boom(*_a, **_k):
        raise AssertionError("the matcher ran under an exact fold")
    monkeypatch.setattr(dispatch, "compile_anchor_keywords", boom)
    text = "Talbrin Corporation competes with Orvel Corporation in the scanner market."
    for cue_fold in (None, ["exact"]):
        verdict = _admit(text, cue_fold)
        assert verdict.admitted and verdict.matched_cue == "competes with"
