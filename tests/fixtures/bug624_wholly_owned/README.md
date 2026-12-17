# `tests/fixtures/bug624_wholly_owned/` — test bed

Behaviour oracle; never a precision denominator.

| file | what | provenance |
|---|---|---|
| `bundle.json` | a kgspin-blueprint financial compiled bundle, schema 6.3.5 (sha256 `2c1155b011bbb2b2…`), with ONE predicate armed: `is_subsidiary_of` anchors = `wholly owned subsidiary` / `wholly owned subsidiaries` (the cue the filing's bundle declares), every other predicate's anchors removed, and `evidence_weights.*.seat_prior` = 0.5 bootstrap — the `test_dependency_first_seating_20261002` `_armed` recipe | derived here, fictional texts in the test |

The texts are fictional (Halcyon Dynamics Inc., Quorvex Corp., Dana Voss). The real case is the
Brownie's Marine 10-K `edgar:0001493152-26-016204` (bug file).


**Deleted at the old-fixture cleanup.** `bundle.json` was a format-2 artifact the loader refuses; the tests apply the edits above to the round's financial arm in code. This README stays as the record of those edits.
