# `tests/fixtures/bug624_wholly_owned/` — BUG-624 bed

Behaviour oracle for
`tests/flow/test_bug624_wholly_owned_subsidiary_20261024.py`; never a precision denominator.

| file | what | provenance |
|---|---|---|
| `bundle.json` | blueprint `references/bundles/compiled/financial-v6.3.5/bundle.json` (sha256 `2c1155b011bbb2b2…`) with ONE predicate armed: `is_subsidiary_of` anchors = `wholly owned subsidiary` / `wholly owned subsidiaries` (the cue the BUG-624 filing's bundle declares), every other predicate's anchors removed, and `evidence_weights.*.seat_prior` = 0.5 bootstrap — the `test_dependency_first_seating_20261002` `_armed` recipe | derived here, fictional texts in the test |

The texts are fictional (Halcyon Dynamics Inc., Quorvex Corp., Dana Voss). The real case is the
Brownie's Marine 10-K `edgar:0001493152-26-016204` (bug file).


**Deleted at the old-fixture cleanup.** `bundle.json` was a format-2 artifact the loader refuses; the tests apply the edits above to the round's financial arm in code. This README stays as the record of those edits.
