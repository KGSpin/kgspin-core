"""ADR-117 §1 / ruling (a): the v2 seam removes a v1 sentence cut after a pack suffix only when the
next token is a pack suffix that closes the name (the stacked designation). Pack blocks are declared by each test."""
from __future__ import annotations

from kgspin_core.surface.cuts import cut_census, cuts_to_remove, suffix_forms
from tests._adr110 import legal_block

# RE-PINNED (ADR-110 R3-R6): the retired suffix blocks become one corporate_legal_forms block
FORMS = ("Inc", "Corp", "Ltd", "Co", "LLC", "LLP")
PACK = {"corporate_legal_forms": legal_block(*FORMS)}


def _cut(text, before):
    """The v1 cut that starts the sentence beginning with ``before``."""
    return text.index(before)


def test_a_stacked_designation_cut_is_removed():
    text = "Supplied by Qilu Pharmaceutical Co. Ltd.; and others."
    assert cuts_to_remove(text, [_cut(text, "Ltd.;")], PACK) == [_cut(text, "Ltd.;")]


def test_a_true_sentence_end_after_a_suffix_stays():
    text = "He was a director of Varrow Corp. Pursuant to the agreement, he resigned. Nile Inc. Since 2015 he led it."
    cuts = [_cut(text, "Pursuant"), _cut(text, "Nile"), _cut(text, "Since")]
    assert cuts_to_remove(text, cuts, PACK) == []


def test_a_second_suffix_that_opens_a_clause_does_not_close_the_name():
    pack = {"corporate_legal_forms": legal_block(*FORMS, "Incorporated")}
    text = "Exhibit of Viemed Inc. Incorporated by reference to the filing."
    assert cuts_to_remove(text, [_cut(text, "Incorporated")], pack) == []


def test_the_rule_reads_only_the_declared_blocks():
    text = "Virtu Financial Singapore Pte. Ltd. Additional liquidity was provided."
    cut = _cut(text, "Ltd. Additional")
    assert cuts_to_remove(text, [cut], PACK) == [], "Pte is not a declared suffix here"
    pack = {"corporate_legal_forms": legal_block(*FORMS, "Pte", "Ltd")}
    assert cuts_to_remove(text, [cut], pack) == [cut]
    assert cuts_to_remove(text, [cut], {}) == []
    assert {"pte", "ltd"} <= suffix_forms(pack).keys()  # RE-PINNED (ADR-110 R5): the forms are a LegalForms matcher


def test_census_counts_cuts_after_suffix_and_removed():
    text = "Alpha Co. Ltd. Beta Corp. Then it rained. Gamma."
    cuts = [_cut(text, "Ltd."), _cut(text, "Beta"), _cut(text, "Then"), _cut(text, "Gamma")]
    # "Ltd." follows "Co.", "Beta" follows "Ltd.", "Then" follows "Corp."; only the first is stacked
    assert cut_census(text, cuts, PACK) == {"cuts": 4, "after_suffix": 3, "removed": 1}


def test_merge_joins_only_the_removed_cuts_and_keeps_the_layout_exact():
    from kgspin_core.surface.cuts import merge_removed_cuts
    text = "Supplied by Qilu Pharmaceutical Co. Ltd.; and others. Varrow Corp. Pursuant to it, we paid."
    cuts = [0, text.index("Ltd."), text.index("Varrow"), text.index("Pursuant")]
    ends = cuts[1:] + [len(text)]
    sents = [{"text": text[a:b].strip(), "start": a, "end": a + len(text[a:b].strip()), "index": i}
             for i, (a, b) in enumerate(zip(cuts, ends))]
    out, removed = merge_removed_cuts(text, sents, PACK)
    assert removed == [text.index("Ltd.")]
    assert [s["text"] for s in out] == ["Supplied by Qilu Pharmaceutical Co. Ltd.; and others.", "Varrow Corp.",
                                        "Pursuant to it, we paid."]
    assert all(text[s["start"]:s["end"]] == s["text"] for s in out) and [s["index"] for s in out] == [0, 1, 2]
    synthetic = [dict(sents[0]), {**sents[1], "synthetic": "signature_block"}]
    assert merge_removed_cuts(text, synthetic, PACK)[1] == [], "an engine-written clause is never joined"
