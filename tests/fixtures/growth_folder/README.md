# Growth over a folder (lorem)

Three invented documents for `python -m kgspin_core.growth_folder`, the program that runs master growth over
a folder of extracts with the in-memory reference source (`kgspin_core.master_sources`).

- `extract-01.json` (news): Lorem makes the "Kestrel Pad". No master has that name, and the settings ask for
  two documents before a new master is made, so the name is held as evidence.
- `extract-02.json` (filing): the same name and maker. With the held document this makes two: a new master is
  created.
- `extract-03.json` (news): "KESTREL PAD" binds to that master by its name, with no write.

Run it against the binder program's lorem snapshot and artifact:

```
python -m kgspin_core.growth_folder \
  --manifest tests/fixtures/growth_folder/manifest.json \
  --snapshot tests/fixtures/binder_program/snapshots/lorem/7777777777777777777777777777777777777777777777777777777777777777 \
  --artifact tests/fixtures/binder_program/artifact-lorem.json \
  --growth-settings tests/fixtures/growth_folder/growth-settings.json \
  --genre-of-record arxiv_paper --genre-of-record news_article --genre-of-record sec_filing \
  --out /path/to/a/new/folder
```

It writes `bindings.json`, `decisions.json`, `growth.json`, `log.json` (the store's hash-chained growth log),
`masters.json` and `summary.json`; two runs give the same bytes.
