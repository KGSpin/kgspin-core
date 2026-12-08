# `tests/fixtures/bug707_chunk_local_span/` — BUG-707 bed

`bare_registrant_mention_unseated.txt` is a lorem passage verbatim (210 chars; invented names only). The test runs it on the vendored `discovery_rapid` flow over
`../bug624_wholly_owned/bundle.json` with spaCy the only detector: the splitter cuts the name
`Varrow Finance Pte. Ltd.` at `Pte.` and `Ltd.`, so every chunk occurrence straddles a sentence join.
At 7f08dd55c its span was the chunk-start placeholder `[0, 24]` (`SpinCo is the registrant`).
