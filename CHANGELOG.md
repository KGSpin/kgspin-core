# Changelog

## 0.3.1: unreleased

Fixes since 0.3.0. No version bump or tag yet.

- **Model download gate.** The runner's check for models missing from the local cache now lists the models a run
  will really load: the relation model and revision as the bundle resolves them, and the backbone that GLiNER
  fetches its config and tokenizer from. Before, it listed only the engine defaults, so other models were
  downloaded without `--allow-model-download`. The list comes from the library
  (`kgspin_core.tools.model_loading.models_for_run`).
- **Offline loading.** A model that is already cached loads from the cache only (`local_files_only`), and the cache
  check reads a model pinned to a revision at that revision. Before, a cached model still asked the hub for its
  latest version on every run.
- **Model repository code.** A model whose config asks to run code from its repository is refused unless the caller
  opts in (`KGSPIN_ALLOW_MODEL_REMOTE_CODE`).
- **Private folders.** The plugin cache and the two debug traces (candidate trace, fan-out diagnostic trace) no
  longer use fixed names in the shared temp folder. Their defaults are in the user's own folder
  (`~/.cache/kgspin/...`, or `<tmp>/kgspin-<uid>/...` when the home folder cannot be written), created 0700 on
  first use, with files 0600; nothing is created at import (`kgspin_core.private_dirs`).
- **Agentic runs with a broken provider.** An agentic run whose LLM provider client cannot be built now refuses
  (`ProviderUnbuildable`) instead of finishing with an empty graph.
- **Seat-scoped type votes.** A type vote cast for one seat now carries that seat and is read only there. Before,
  it was filed without its seat and no seat verdict read it.
- **Filing-tag sieve.** The CamelCase sieve refuses a surface only when the document writes it as an XBRL concept
  (a taxonomy prefix or URI fragment). Before, it refused any three-part CamelCase surface, including brand names
  in prose.
- **Lower-case count.** Web and e-mail addresses no longer count as lower-case uses of a word in the
  structural-token gate.
- **Agentic self-reference.** The agentic self-reference step binds the filer's defined short name, as the
  deterministic flows do.

## 0.3.0: first public release

The first public release of kgspin-core, a knowledge-graph extraction engine for Python, deterministic by default. It
includes:

- the extraction engine: eight flows (`fan_out_*`, `discovery_*`, `agentic_*`), compiled-bundle loading, and the
  decision ledger;
- the extraction runner, `scripts/spec/run_v63_extract.py`;
- the `kgspin` command (`backends`, `validate-disjoint`);
- the unit tests that run on synthetic data.

Install from source at the `v0.3.0` tag; see `README.md`. Known limitations are in `KNOWN_LIMITATIONS.md`.
