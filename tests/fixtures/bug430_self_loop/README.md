# `tests/fixtures/bug430_self_loop/` — BUG-430 bed

`bundle.json` is blueprint
`references/bundles/compiled/financial-v6.3.5/bundle.json` (sha256 `2c1155b011bbb2b2…`) with ONE
predicate armed — `competes_with` anchors = `competes with` and `self_loop: allow` — every other
predicate's anchors removed, `evidence_weights.*.seat_prior` = 0.5 bootstrap. The tests flip
`self_loop` to `refuse` in memory for the controls. Texts are fictional.


**Deleted at the old-fixture cleanup.** `bundle.json` was a format-2 artifact the loader refuses; the tests apply the edits above to the round's financial arm in code. This README stays as the record of those edits.
