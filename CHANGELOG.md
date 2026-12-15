# Changelog

## Unreleased

### Fixes

- **The registrant check compares whole words.** A candidate was refused as the registrant when its letters ran
  inside the registrant's name ("Micro" for "Microsoft Corp", "OS" for a name ending in "os"); the registrant's short
  name ("Apple" for "Apple Inc.") is still the registrant. Word edges are read as for evidence surface offsets.
- **The reading-order fallback seats the nearest candidates.** With identical seat types, the registrant not a side
  and no parse, an edge is bound on reading order; it took the lightest candidate before the anchor and the heaviest
  after it, because the pool was sorted by mass. It now takes the last candidate before the anchor and the first at
  or after it, by position; candidates at one position are taken heaviest first on both sides, then by object id,
  so the seats do not depend on the order the candidates arrive in.
- **A colon later in the sentence no longer hides a list.** A colon after a list cue that heads no list (fewer than
  two members after it) made the cue's own comma list disappear; the comma list is now read.
- **A recorded name nested inside the previous list member is not a second member** ("Johnson" inside "Johnson and
  Johnson"), on comma lists as it already was on claimed ones.
- **Object enumeration walks past a nested candidate.** A shorter candidate starting where a longer one starts
  ("Dolor" in "Dolor Sit Amet") ended the list; the longest one at a position is now read first.
- **Evidence surface offsets match whole words** ("Intel" is no longer placed inside "Intelligent"); a surface written
  only inside a longer word is not located. A word edge is tested only where the surface begins or ends with a
  letter or digit ("Disney+" is still found in "Disney+Hulu", "(Acme)" in "x(Acme)"); a neighbour in a script
  written without spaces (Japanese, Chinese, Thai and the like) or an underscore never refuses a match, so "トヨタ"
  is still found in "トヨタ自動車". A longer form is a longer word: "Director" is not found in "Directors".
- **A malformed `refuse_type_pairs` list arms no cell.** When none of its entries parsed, the generic-endpoint sieve
  was armed on every type pair; entries that do parse still arm their cells, and an absent or empty list still arms
  every pair.
- **A declared contradictor lowers the edge's confidence.** The lowered value was used only for the floor
  comparison; the edge kept its old confidence.
- **A cue declared with alternatives (`a|b`) stands at the earliest one written**, not at the first one declared.
- **A licensing inversion cue matches whole words** ("not" no longer fires inside "Notably"), as the schema states;
  word edges as for evidence surface offsets.
- **A biography-table row matches its token as a whole word**, as the recorded `word_boundary` match says
  ("director" is no longer found in "Directorship", nor in "Directors"); word edges as for evidence surface offsets.
- **A possessor written with two spaces between its words is placed at its first word**, not one character late.
- **A syntax-model refusal during seat choice stops the run** instead of being absorbed as a failed parse; other
  parse failures are still one missing signal.
- **An empty genre file is refused at load** instead of loading as a genre with no sections.
- **Gemini with `max_retries: 0` makes the call once**; it used to make no call and return nothing, which read as an
  empty reply.
- **Replay: the surface pre-filter steps aside for structured list entries.** A changed `ref`, lemma or legal-form
  entry could return the old graph because its strings were not written in the document; the pre-filter now applies
  only when every changed entry is a plain surface.
- **`--provider default` runs the deployment default.** It passed the pre-check and was then refused as an unknown
  provider. A run asking for `default` or `env` is reported as the deployment default, not as a run request.
- **`ANTHROPIC_AUTH_TOKEN` counts as an Anthropic key in the pre-check**, as the backend already accepted it, and
  the "no LLM key" messages name it.
- **The quickstart output folder it creates is readable by you alone** (0700) whatever the umask, like the data
  folder; an existing folder keeps its mode. On a filesystem that refuses the mode change the quickstart prints a
  one-line notice and runs on.
- **The temp fallback data root is checked by every writer**, not only by `prepare()`: library code that creates a
  folder under it refuses a fallback folder that is a link or another user's.
- **Extract slots work without `ps`** (minimal Linux images): the parent process is read from `/proc`, and a missing
  `ps` elsewhere is "cannot tell", not a crash.
- **A genre identifier shape that is not a mapping is refused by name** instead of raising `AttributeError`.
- **Trace paths in `KGSPIN_CANDIDATE_TRACE_PATH`, `KGSPIN_CANDIDATE_TRACE_TARGETS` and
  `KGSPIN_FANOUT_DIAGNOSTIC_PATH` expand `~`.**
- **`DocumentParser` without docling:** a repeated heading title starts its own section, and the preprocessed temp
  file is removed also when parsing raises.

### Tests

- **Engine-contract tests** (`kgspin_core.contract`, `tests/contract/`). `python -m kgspin_core.contract coverage`
  checks, statically, that every behavioural schema field has a lorem passage, a read site in core and a call path
  from a lorem-flow step to it, or is on the accepted list with a class and a reason; it fails on an empty
  list-reader table. `python -m kgspin_core.contract lorem --allow-model-download` extracts kgspin-blueprint's lorem
  passages and prints each graph's difference from its baseline and its score against the passage's ideal graph.
  Both read kgspin-blueprint at the commit `tests/contract/blueprint.pin` names; CI runs them in the
  `engine-contract` job. See `tests/contract/README.md`.
- The sibling pins move to kgspin-errors 0.1.1 and kgspin-interface 0.59.1.

## 0.3.2: 2026-12-14

### Fixes

- **The data folder works under a shared-group umask.** On systems where new folders are group-writable by default
  (umask 002: Debian, Ubuntu, Fedora, RHEL), the first run created `~/kgspin-data` group-writable and the next run
  refused it, or moved to a temp folder. kgspin now creates the data folder and every folder in it readable by you
  alone (0700), whatever the umask, so the first and second runs use the same folder. A data folder made by 0.3.1
  under such a umask is still refused, with the fix in the message: `chmod 700 ~/kgspin-data`.
- **The extract-slot folder is owner-only too.** `~/.cache/kgspin-extract-slots` (and `~/.cache` when kgspin creates
  it) was created group-writable under umask 002. It stays outside the data folder, because it limits extractions
  across every process whatever data folder each was given, but kgspin now creates it 0700. A pool folder that
  already exists is left as it is.
- **A data folder on a disk that is not mounted** (a link to `/Volumes/...` that leads nowhere) is now an error that
  says so, or, for the built-in `~/kgspin-data`, a warning and the temp folder; before, the first write failed with a
  bare `FileNotFoundError`.
- **An unrelated `config.yaml` no longer breaks every command.** A `config.yaml` in the working folder or at the top
  of the checkout that is plainly not kgspin's (none of its top-level keys is a kgspin setting, or it is not a YAML
  mapping) is skipped with a warning, and the template's defaults apply. A broken YAML file named with
  `KGSPIN_CORE_CONFIG` is a one-line message, not a traceback. A `config.yaml` that git tracks is now skipped also
  when you run from the top of that checkout, as the docs said.
- **An agentic run in which every LLM call fails stops with an error** (exit non-zero, one line naming the provider,
  the model and the last error) instead of writing an empty graph. This covers a wrong model id, no credits, rate
  limits and a dead endpoint, not only bad credentials. A run where some calls worked is unchanged.
- **Ollama:** a timeout, a refused connection or an HTTP error is now an error, not an empty reply.
- **`relation_model.backend: glirel` is refused when the bundle loads**, with the fix (use `relex`, the default).
  The GLiREL backend was removed earlier; the name used to load and then propose nothing at run time. Run messages
  that said "GLiREL" when the relation model ran now say "the relation model".
- **A spaCy pipeline installed with uv is no longer refused at first use.** uv checks the archive hash at install but
  records none, and the engine's fallback (the `uv.lock` of a source checkout) does not exist in an installed engine,
  so `uv pip install kgspin` followed by `kgspin-quickstart --allow-model-download` stopped with
  `artifact_hash_mismatch`. The engine now keeps a copy of the pinned archive in the data folder
  (`shared/models/archives/`), hashes it against the pin at every load, and checks every installed file of the
  pipeline against it; `--allow-model-download` fetches the copy, and the refusal prints a `curl` command that does.
  The check is not weaker: an edited, missing or added model file is refused, and so is a copy that is not the
  pinned archive. pip installs are verified as before, from the hash pip records.
- **The spaCy pipeline check accepts installs made by pip older than 23.0**, which record the archive hash only
  under the older `archive_info.hash` key.
- **Crashes in error paths:** a `NameError` when the spaCy parser is unavailable in the co-member check; a `TypeError`
  when two resolved mentions of the main entity have the same span; `from ... import *` on two modules whose
  `__all__` named functions that no longer exist; a `TypeError` in `assert_declared_detectors_placed` whenever it had
  something to report.
- **A file that is not a compiled bundle** (a JSON list, an unrelated JSON file, the bundle's source YAML) gets the
  engine's refusal naming the file and the fix, not a Python traceback.
- **`PipelineResolver` has no built-in registry address**: pass `admin_url` or set `KGSPIN_ADMIN_URL`.

### Documentation

- Windows is not supported yet (the engine uses `os.getuid`, `fcntl` and `resource`); the README said it should work.
- The source-checkout extraction command uses kgspin-blueprint's flows (`--flow-dir`), the flows `pip install kgspin`
  installs; the copies under `tests/fixtures/flows/v63/` are older test fixtures.
- The development setup installs the test tools (`uv sync --extra dev`), so the README's test command works.
- Where the runner writes, and that `--data-root` is a `kgspin` flag only (use `KGSPIN_DATA_ROOT` for the runner and
  the quickstart).
- The 0.3.1 entry below now lists the data-folder change it shipped and no longer mentions TestPyPI. NOTICE and
  SECURITY.md match the code (the spaCy pipeline is not a package dependency; the default relation model is pinned).

### CI

- A job runs the architecture guards (`tests/architecture`), including the check that nothing writes outside the
  data folder. Every action is pinned by commit, and the sibling packages are checked out at the tags `uv.lock` pins.
- The same job builds the wheel, installs it (not editable) into fresh environments with uv and with pip, and loads
  the pinned spaCy pipeline through the engine's loader. uv comes from the setup action pinned by commit, at a fixed
  version, with its archive's sha256 checked.

## 0.3.1: 2026-12-13

The first release on PyPI: `pip install kgspin` installs the engine, kgspin-blueprint and a runnable example, and
`kgspin-quickstart --allow-model-download` runs it. Also one data folder for everything kgspin writes, and the
fixes made since 0.3.0.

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
  and, after a maintainer approves the `pypi` environment, uploads them to PyPI by trusted publishing (no API token).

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
