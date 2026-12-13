# Changelog

## Unreleased

### One data folder, configurable

- **A visible `~/kgspin-data` replaces the hidden `~/.cache/kgspin`.** The plugin cache, the named caches, the ONNX
  exports and the debug traces now live under one data folder (layout: `shared/{models,cache,corpus}` and
  `kgspin-core/<namespace>/{outputs,runs,state,logs}`). Nothing is moved or deleted: caches made before are still
  read, item by item, until the new place has them, so nothing is fetched or exported again.
- **Models are not re-downloaded.** With the built-in folder, the model libraries keep their own caches. Only when you
  choose a data folder do `HF_HOME`, `SENTENCE_TRANSFORMERS_HOME`, `TORCH_HOME` and `FASTEMBED_CACHE_PATH` default to
  `<data folder>/shared/models/...`, and never when you have set them yourself.
- **Set it once:** `--data-root DIR` on `kgspin`, `KGSPIN_DATA_ROOT`, a `.kgspin.local.toml` at the top of a git
  checkout (never committed), or `~/.config/kgspin/config.toml`, strongest first. `KGSPIN_NAMESPACE` (default
  `main`) separates the outputs of two checkouts that share one data folder.
- **`kgspin config show [--json]`** prints the data folder, the namespace, where each came from, and every path
  derived from them; every `kgspin` command and extraction run prints the same in one line on stderr.
- **Unchanged:** the quickstart writes to `./kgspin-quickstart-out` and the runner to `./kgspin-out` (the runner
  writes under the data folder only when you set one); the extract-slot pool stays at `~/.cache/kgspin-extract-slots`;
  every per-path variable (`KGSPIN_PLUGIN_CACHE_DIR`, `KGSPIN_CACHE_ROOT_*`, `KGSPIN_ONNX_CACHE`, the trace paths,
  `KGSPIN_EXTRACT_SLOT_DIR`, `KGSPIN_CORE_CONFIG`) still wins; the first run still copies `config.yaml` into the
  working folder when none is found. `config.yaml` is now also read from the top of the git checkout and from
  `~/.config/kgspin/core.yaml`.
- **Safety:** a data folder must be an absolute path owned by you and not writable by others; one named in a config
  file must lie outside every git repository, and a `.kgspin.local.toml` or `config.yaml` that git tracks, or that
  others can write, is ignored with a warning, so a cloned repository cannot choose where plugin code or model
  weights are read from. A data folder you set that cannot be written (an unmounted disk) is an error, never a quiet
  switch to a temp folder. To keep the old places, set `KGSPIN_CACHE_ROOT_DEFAULT=file://$HOME/.cache/kgspin`,
  `KGSPIN_PLUGIN_CACHE_DIR=$HOME/.cache/kgspin/plugins` and `KGSPIN_ONNX_CACHE=$HOME/.cache/kgspin/onnx`. See
  `docs/data-locations.md`.

## 0.3.1: 2026-12-12

The first release on PyPI: `pip install kgspin` installs the engine, kgspin-blueprint and a runnable example, and
`kgspin-quickstart --allow-model-download` runs it. Also the fixes made since 0.3.0.

### Installing from PyPI

- **Published on PyPI** as `kgspin-core`, together with a new package, `kgspin` (versioned with core and pinned to
  `kgspin-core==0.3.1`). `kgspin` also installs `kgspin-blueprint==0.2.0` (the bundle schema, language packs,
  genres, flows, example bundles, linter and compiler), and its `loom` extra installs `kgspin-loom==0.1.1`.
  `kgspin` adds the `kgspin-quickstart` command and a small example: the 2WikiMultiHopQA
  bundle, the news-article genre and the `discovery_deep` flow from kgspin-blueprint v0.1.0, and four Wikipedia
  passages from kgspin-examples v0.1.0. `data/MANIFEST.json` records each file's source tag and sha256.
- **The spaCy pipeline is no longer a package dependency.** PyPI does not accept a dependency given as a URL.
  `uv sync` installs `en_core_web_sm` 3.8.0 from the new `spacy-model` dependency group (same URL, same hash in
  `uv.lock`); with pip, `kgspin-quickstart --allow-model-download` or the README's one-line command installs it from
  its pinned URL with the sha256 checked.
- **The pipeline is verified in an installed engine too.** The engine checked the spaCy archive against `uv.lock`
  only, which a wheel install does not have, so every bundle that declares `en_core_web_sm` was refused. It now also
  accepts the hash the installer recorded for the archive (PEP 610 `direct_url.json`) when it equals the pin; a
  recorded hash that differs is refused, and with neither proof the refusal names the fix.
- **The config template ships in the wheel.** `kgspin backends` and `kgspin validate-disjoint` failed in a wheel
  install because `config.template.yaml` was not in it.
- **An installed engine stamps its version.** With no source checkout around the package, `engine_sha` (ledger
  header) and `code_sha` (provenance) read `kgspin-core==<version>` instead of `unknown`, and git is not asked: a
  venv inside an unrelated repository no longer stamps that repository's commit.
- **The extraction runner ships in the wheel** as `kgspin_core/_scripts/run_v63_extract.py`, byte-identical to
  `scripts/spec/run_v63_extract.py`.
- **Runner defaults.** `--out` defaults to `./kgspin-out` (it named an internal folder), and a `--path` run names its
  outputs after the input file instead of the default label `nvda`. `--doc` with no pinned test documents in the
  tree is refused with the option to pass instead, as is a flow name with no `--flow-dir` in an installed engine.
- **Sibling packages from their public repositories.** `[tool.uv.sources]` names kgspin-interface (v0.59.0) and
  kgspin-errors (v0.1.0) by git tag instead of `../` paths, so `uv lock` and `uv sync` work from a clone with no
  sibling checkouts, and a project that installs core from git can lock it.
- **Packaging.** No direct references in the published metadata (the build now fails on one), and the sdist is an
  explicit allowlist.
- **Release workflow.** A `v*` tag builds both distributions from the tagged commit, checks them with twine,
  uploads to TestPyPI, and then, after a maintainer approves the `pypi` environment, to PyPI, by trusted publishing
  (no API token).

### Fixes since 0.3.0

- **An agentic run with no usable provider is refused before it starts.** For every provider (the default,
  `openrouter`, `anthropic`, `gemini`, and names the agentic steps do not build, such as `openai` or `local`), a
  missing key or client package now ends the run with exit 2 and one line naming the environment variable or the
  install extra; nothing is written. Before, most of these finished with exit 0 and an empty graph, anthropic
  ledgered a failed call per chunk, and gemini printed a traceback. A provider that rejects the credentials during
  the run now refuses the run instead of finishing it empty.
- **`kgspin backends` answers on its first run.** It used to create `config.yaml`, exit 1 and ask for a re-run although
  the template has nothing to fill in; it now creates the file, says so in one line, and lists the backends.
- **Help text and run messages no longer cite internal ticket ids.**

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
