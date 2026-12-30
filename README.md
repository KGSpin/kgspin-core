# kgspin-core

**A knowledge-graph extraction engine for Python, deterministic by default.**

For knowledge graphs you need to count, audit or rebuild: the same document gives the same graph, and every edge traces to its sentence.

You give it a document, a *compiled bundle* (the schema of your domain: entity types, relationship types, evidence
weights, vocabulary) and a *flow* (an ordered list of extraction steps). It returns the entities and relationships it
admitted, plus a ledger that records every decision it made and the evidence behind it.

Run the same document through the same flow, bundle, genre and engine commit and you get the same graph again. The
ledger header records all of these, so you can identify a run and replay it.

- **The flow decides how deterministic a run is.** Six of the eight shipped flows (`fan_out_*`, `discovery_*`) use
  local models and bundle evidence only: reproducible, CPU-friendly, no API key. The two `agentic_*` flows call an LLM
  of your choice. They need an API key, cost money per run and vary from run to run.
- **Every edge is traceable.** Each admitted relationship points back to the text span it came from, and each refused
  candidate is in the ledger with a reason code.
- **It refuses rather than guesses.** An old bundle format, a missing main entity, or a model that is not in the
  local cache stops the run with a message that says what is missing.
- **It holds no domain content.** Every domain word comes from the bundle. Bundles are authored and compiled in
  [kgspin-blueprint](https://github.com/kgspin/kgspin-blueprint), which ships example bundles to start from.

Status: alpha. The API and the bundle format can still change between tagged commits.

## Install

You need Python 3.11 or newer.

**Platforms:** macOS and Linux. Tested on macOS (Apple silicon). On Linux, the install and quickstart are checked on Ubuntu in CI, and parts of the pipeline have run on cloud Linux machines. Windows is not supported yet: the engine uses parts of Python that exist only on POSIX systems (`os.getuid`, `fcntl`, `resource`). WSL is a Linux system and should work, but is untested.

```bash
python -m venv .venv && . .venv/bin/activate
pip install kgspin
kgspin-quickstart --allow-model-download
```

`pip install kgspin` installs this engine (`kgspin-core`) with the packages it depends on,
[kgspin-blueprint](https://github.com/kgspin/kgspin-blueprint) (the bundle schema, language packs, genres, flows,
example bundles, linter and compiler) and a bundled example. `pip install "kgspin[loom]"` adds
[kgspin-loom](https://github.com/kgspin/kgspin-loom), which joins per-document graphs into one graph.

`kgspin-quickstart` runs the `discovery_deep` flow on four Wikipedia passages with the 2WikiMultiHopQA example
bundle: CPU only, no LLM, no API key. It writes one graph (`<passage>-output.json`) and one decision ledger
(`<passage>-ledger.jsonl`) per passage to `./kgspin-quickstart-out`, and prints a summary (shortened here):

```text
  gary-sinyor                    4 entities    2 relationships
      Gary Sinyor -[born_in]-> Manchester
      Arts Theatre -[based_in]-> London
  philip-pendleton-barbour       3 entities    2 relationships
      Philip Pendleton Barbour -[member_of]-> United States House of Representatives
  sextus-barbour                 5 entities    3 relationships
      Sextus Barbour -[has_nationality]-> American
      Philip Pendleton Barbour -[member_of]-> Barbour political family
  stiff-upper-lips               9 entities    8 relationships
      Stiff Upper Lips -[directed_by]-> Gary Sinyor
      Sean Pertwee -[starred_in]-> Stiff Upper Lips
      Georgina Cates -[starred_in]-> Stiff Upper Lips
  total: 21 entities, 15 relationships; graphs and ledgers in ./kgspin-quickstart-out
```

- **First run:** `--allow-model-download` installs the pinned spaCy English pipeline (`en_core_web_sm` 3.8.0, from
  its GitHub release, sha256-checked) and downloads the entity, relation and embedding models from Hugging Face:
  about 3.4 GB, once. Later runs read them from the local cache and take well under a minute.
- **Memory:** a run needs about 5 GB of RAM.
- **Linux, CPU only:** install the CPU build of PyTorch first, or pip pulls CUDA wheels:
  `pip install "torch>=2.11,<2.16" --index-url https://download.pytorch.org/whl/cpu` (the range kgspin-core supports;
  see `KNOWN_LIMITATIONS.md`).
- **Your own text:** `kgspin-quickstart --passages DIR` runs a folder of `.txt` files instead.
- **LLM providers (agentic flows only):** install them as extras, for example `pip install "kgspin[anthropic]"`.

### The engine alone

Start with `pip install kgspin`. Use `pip install kgspin-core` alone only when you have a reason to, for example:
- you bring your own compiled bundles, genres and flows and do not want kgspin-blueprint installed, or
- you embed the engine in a slim service and install only what it runs.

With kgspin-core alone you do not get:
- `kgspin-quickstart` and its bundled example.
- kgspin-blueprint: the bundle schema and its archive, the language packs, genres, flows and example bundles, and
  the `kgspin-blueprint` linter and compiler. You supply every bundle, genre and flow file yourself, compiled
  elsewhere.
- the `kgspin[loom]` extra, which pins a kgspin-loom tested with this release. Install `kgspin-loom` yourself if
  you need it.

Neither package lists the spaCy pipeline as a dependency, because PyPI does not accept a dependency given as a URL.
`kgspin-quickstart --allow-model-download` installs it for you; with kgspin-core alone, install it from its pinned
release, hash-checked:

```bash
pip install "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl#sha256=1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
```

The engine verifies that pipeline before it uses it: in a source checkout, against `uv.lock`; in an installed engine,
against the hash pip recorded for it. uv records no hash, so for a pipeline installed with `uv pip install` the engine
checks every installed file against a kept, hash-checked copy of the archive in the data folder.
`--allow-model-download` fetches that copy, and the refusal message prints the one `curl` command that fetches it
otherwise (see [docs/data-locations.md](docs/data-locations.md), "Models").

## Develop (from source)

To work on the engine itself, install from the public repositories. You need Python 3.11 or newer,
[uv](https://docs.astral.sh/uv/) and git.

kgspin-core depends on one sibling package, kgspin-interface. `uv sync` installs it from its public repository
(`[tool.uv.sources]`, pinned by commit in `uv.lock`), so no sibling checkout is needed:

```bash
mkdir kgspin && cd kgspin
git clone https://github.com/kgspin/kgspin-core.git
git clone https://github.com/kgspin/kgspin-blueprint.git   # example bundles, genres
cd kgspin-core
uv sync --extra dev        # --extra dev adds pytest, ruff, mypy and vulture
uv pip install -e packaging/kgspin --no-deps   # the kgspin package (kgspin-quickstart); its tests need it
.venv/bin/kgspin --version
```

`uv sync` removes what `uv.lock` does not list, so run the `uv pip install` line again after each `uv sync`.

This clones the default branch of both repositories; once a tagged release is available, checking out that tag in
both is recommended.

To change a sibling package at the same time, clone it beside kgspin-core and install it editable into the venv
(`uv pip install -e ../kgspin-interface`).

`uv sync` also installs the spaCy English pipeline `en_core_web_sm` 3.8.0 from the `spacy-model` dependency group
(its GitHub release wheel, pinned by hash in `uv.lock`).

On Linux, PyTorch pulls NVIDIA CUDA wheels by default. For a CPU-only machine, install torch from the CPU index first
(`pip install "torch>=2.11,<2.16" --index-url https://download.pytorch.org/whl/cpu`).

## Extract one document from a source checkout (CPU, no API key)

This runs kgspin-blueprint's example bundle, the 2WikiMultiHopQA bundle (`examples/twowiki.compiled.json`
in kgspin-blueprint), on a Wikipedia-style passage saved as text in `passage.txt`:

```bash
.venv/bin/python scripts/spec/run_extract.py \
  --path passage.txt \
  --no-protagonist \
  --native ../kgspin-blueprint/examples/twowiki.compiled.json \
  --genre  ../kgspin-blueprint/references/genres/news_article.GENRE.yaml \
  --flow   discovery_deep \
  --flow-dir ../kgspin-blueprint/references/flows \
  --out    ./kgspin-out \
  --allow-model-download
```

On a 580-character 2WikiMultiHopQA passage (one CPU, models already downloaded) it printed:

```text
passage: 580 chars, 14.6s, 16 candidates, 2 admitted, 2 rels, 289 events -> ./kgspin-out
```

The first run downloads the entity model and the relation model (see "Models" below). The output files are named
after the input file (`--doc LABEL` names them otherwise).

The run writes `<name>-output.json` (the graph) and `<name>-ledger.jsonl` (every decision) to `--out`. With
`--extract-document` it also writes `<name>-extract.json`: the graph with its text, evidence and decisions as
kgspin-interface's `ExtractDocument`, the shape a store or any other program takes in. `--document-date` and
`--document-genre` say when the document was published and what sort of writing it is, in your words; what you do not say
is left out. For many documents, each with its own, use `--docs LIST.json`. A document
with a subject of its own (a filing's registrant, say) is run with `--main-entity "<name>"` instead of
`--no-protagonist`; a run with neither is refused. For a folder of `.txt` files use `--scenario-dir DIR`. `--help` lists
every flag. `--out` defaults to `./kgspin-out` (or, when you set a data folder, to
`<data folder>/kgspin-core/<namespace>/outputs`; see "Where kgspin writes").

The flows are kgspin-blueprint's, in `references/flows/` (`--flow-dir` above): `fan_out_{rapid,balanced,deep}`,
`discovery_{rapid,balanced,deep}`, `agentic_{flash,analyst}`. These are the flows `pip install kgspin` installs and the
quickstart runs. `--flow-dir` is required: a run without it stops before any model loads, and the runner reads flows
from no other folder. The copies in `tests/fixtures/flows/` are older test fixtures the test suite compiles
against; the runner does not read them.

## Models: downloaded at run time, from third parties

kgspin-core ships **no model weights**. The first time a flow needs a model, it is downloaded from its publisher
(Hugging Face, or GitHub for the spaCy wheel) to your machine. This is a trust boundary: the weights come from a third
party, under that party's licence, and kgspin-core does **not** check downloaded Hugging Face weights against a hash.
Pin and vet the models you use. The runner refuses to start when a model is not already in the local cache, unless
you pass `--allow-model-download`.

Every flow names its models as `name@revision`: the parser under `dependencies.syntax_model`, the entity models under
`models` on the steps that run them, the relation model under `model`. The engine has no model of its own to fall back
on: a step that uses a model and names none is refused when the flow loads, naming the step. To run another model, edit
the flow. Each output lists the models that answered, with the revision that was loaded, under `provenance.models_ran`;
if the bundle carries a record of the models it was tuned with, a difference is printed and recorded, and the run goes on.

The flows in kgspin-blueprint name these:

| model | used for | licence |
|---|---|---|
| `urchade/gliner_medium-v2.1` (GLiNER), revision `40ec4193` | entity candidates | Apache-2.0 |
| `knowledgator/gliner-relex-large-v1.0` (relex), revision `4aedc922` | relationship candidates, in `discovery_deep` and `fan_out_deep` | Apache-2.0 |
| spaCy `en_core_web_sm` 3.8.0 | tokenisation, parsing, base NER | MIT |

The optional entailment filter (`nli_model` on a relation step) and the embedder run only for a flow or a caller that
names their model; no shipped flow does.

`NOTICE` lists each model's source endpoint and licence.

### Relationship extraction: the relation model

Relationship candidates in `discovery_deep` and `fan_out_deep` come from the relation model those flows name:
`knowledgator/gliner-relex-large-v1.0` (a GLiNER relation-extraction checkpoint, Apache-2.0), at revision
`4aedc9226a5ac9e2f6b5ea3e91c1ee577c88a290`. A bundle's `relation_model` block sets its thresholds and label counts, never
the checkpoint. Check the licence of any checkpoint you name yourself.

## LLM providers (agentic flows only)

The `agentic_*` flows call an LLM through one of three providers, named per run with the runner's `--provider`:

| `--provider` | install extra | key (environment variable) |
|---|---|---|
| `openrouter` | `openai` | `OPENROUTER_API_KEY` |
| `gemini` | `gemini` | `GEMINI_API_KEY` or `GOOGLE_GENAI_API_KEY` |
| `anthropic` | `anthropic` | `ANTHROPIC_API_KEY` |

Name the model with `--model`. Both are required: a run that names no provider or no model is refused before it starts;
a key that is set chooses nothing. For OpenRouter, `--upstream <provider slug>` pins one upstream with fallbacks off;
without it the run is recorded as not reproducible. The output records the model asked for and, where the provider
reports it, the one that answered. Keys are read from environment variables only. A
run whose provider has no key, has no client package, or is not one of these three is
refused before it starts (exit 2), with one line naming the variable or the extra to install. `KGSPIN_AGENTIC_TIMEOUT_S` and `KGSPIN_AGENTIC_MAX_RETRIES` bound each call. Your use of a
provider is under that provider's terms, and the document text you extract is sent to it.

Both agentic flows run on any compiled bundle, the shipped twowiki example included: entities are typed by the
model's own claim, and the bundle's per-type confidence floors compare with the model's stated confidence.
`agentic_flash` also shows the model the bundle's declared examples; a bundle that declares none gets no examples
section, and the run's ledger says so.

With `--main-entity`, both flows seat the declared subject (their `resolve_self_reference` step), and the output's
`protagonist` block names the node:
- **The subject node:** the model's candidate for the declared name or an alias. When the model wrote only a fuller form
  ("Dr. Ada Example", "Example Widgets Group LLC"), that form is the subject; when the text also writes the declared
  name alone, the subject is born there, and the fuller form binds to it where its type's `document_name_matching` lists
  `cut_form`.
- **Self-references:** the bundle's self-reference words ("we", "the Company") resolve onto it.
- **Evidence checks:** an edge whose quote writes the subject as one of those words, or by its declared name, is
  verified against that sentence.

## Data protection

This software processes whatever text you give it, which may include personal data. It sends no data to this
project's authors; if you configure a mode that calls an external model provider, the text you process is sent to that
provider under your account and its terms. If you deploy it, you are responsible for complying with the
data-protection and privacy law that applies where you run it and to the data you process (for example the GDPR),
including the lawful basis for processing, retention, and the rights of the people named in your documents. Model
weights are downloaded from third-party endpoints at run time; see `SECURITY.md`.

## Where kgspin writes

kgspin keeps everything it writes on its own in one data folder, `~/kgspin-data` unless you choose another:

```text
~/kgspin-data/
  shared/       models/  cache/  corpus/          (caches, ONNX exports, fetched plugins)
  kgspin-core/main/   outputs/  runs/  state/  logs/
```

Set it with `KGSPIN_DATA_ROOT` (one shell, and every program started from it), `data_root = "/abs/path"` in
`~/.config/kgspin/config.toml` (every command), or, for one `kgspin` command only, `kgspin --data-root DIR ...` (the
extraction runner and `kgspin-quickstart` have no such flag: use the variable). `kgspin config show` prints the folder,
where that setting came from, and every path derived from it. kgspin creates the folder and its sub-folders readable
by you alone (mode 0700). Run outputs: `kgspin-quickstart` writes to `./kgspin-quickstart-out`; the extraction runner
writes to `./kgspin-out`, or, when you set a data folder, to `<data folder>/kgspin-core/<namespace>/outputs` (`--out`
overrides both). The variables that name one path (`KGSPIN_PLUGIN_CACHE_DIR`, `KGSPIN_ONNX_CACHE`, ...) still win, and caches made
before this folder existed (`~/.cache/kgspin`) are still read. Choosing a data folder also moves the model
downloads: every `kgspin` command, the extraction runner and `kgspin-quickstart` then set `HF_HOME`,
`SENTENCE_TRANSFORMERS_HOME`, `TORCH_HOME` and `FASTEMBED_CACHE_PATH` to `<data folder>/shared/models/...` (each
only when you have not set it yourself), so models already in `~/.cache/huggingface` are downloaded again unless you
set `HF_HOME` to keep them. The details, including how to keep the old places and
how to move existing data yourself, are in [docs/data-locations.md](docs/data-locations.md).

## Configuration

kgspin-core has no settings file of its own: a run is set by its flags, its bundle and environment variables; only
the data folder and namespace (above) can also come from a file. Model substrate: `KGSPIN_INFERENCE_BACKEND` = `torch-cpu` (default), `torch-mps` or
`onnx-int8`. At most `KGSPIN_EXTRACT_MAX_CONCURRENT` (default 2) extractions run at once per machine.

## Command-line interface

```
kgspin --version
kgspin backends                          # which LLM SDKs are importable here
kgspin config show [--json]              # where kgspin reads settings from and writes to
```

Extraction runs through `scripts/spec/run_extract.py` (in a wheel install, the same file ships as
`kgspin_core/_scripts/run_extract.py`, which `kgspin-quickstart` calls); there is no `kgspin extract` command and
no extraction function exported by the installed package.

Binding extracted names to master records runs after extraction, in the binder program
(`python -m kgspin_core.master_binding`). It can also grow the master list from what documents say: see
[docs/master-growth.md](docs/master-growth.md). Core does not master entities itself: any master-data service
plugs in through one hook, a candidate source, from Python or with `--source <module>:<factory>`; see
[docs/master-data-hook.md](docs/master-data-hook.md).

On the `experimental` branch a relationship can also carry the dates, tense, versions, amounts and titles its
sentence states, and a run can keep a record of labelled mentions: see
[docs/relationship-fields.md](docs/relationship-fields.md).

## Tests

After the "Develop" setup above (`uv sync --extra dev`, then `uv pip install -e packaging/kgspin --no-deps`):

```bash
.venv/bin/python -m pytest tests/unit -q
```

## Wiring check

`python -m kgspin_core.wiring_check coverage` checks, statically, that every schema field the engine reads either has a
test passage whose graph is another one when that field alone is changed, or is on the accepted list
(`tests/wiring_check/field-coverage-known-gaps.json`) with a class and a reason, or is named as known debt
(`tests/wiring_check/field-debt.json`, a list that may only shrink); and that the engine asks a bundle for no key the
schema does not declare. `python -m kgspin_core.wiring_check responses` measures which graphs move.
`python -m kgspin_core.wiring_check lorem --allow-model-download` (the flag lets it fetch the models it needs from
Hugging Face) extracts each of the test passages of kgspin-blueprint's lorem bed (a made-up domain, for engine testing, not for use) and compares the
graph with the baseline recorded in `tests/wiring_check/baseline/` and with the passage's ideal graph. CI runs both
against the blueprint commit `tests/wiring_check/blueprint.pin` names. See `tests/wiring_check/README.md`.

## Known limitations

See `KNOWN_LIMITATIONS.md`. In short: the spaCy pipeline is a separate install step outside `pip install kgspin`;
downloaded Hugging Face weights are not hash-checked; some
configuration keys and reason codes carry finance-flavoured names.

## Contributing and contact

See `CONTRIBUTING.md`. General questions: info@kgspin.pro.

## Reporting a security issue

Please do not open a public issue. Follow `SECURITY.md`, or write to security@kgspin.pro.

## Licence

Copyright 2026 Pireno, LLC. Licensed under the Apache License, Version 2.0; see `LICENSE`. Third-party notices are in
`NOTICE`. Model weights are not part of this distribution and are under their own licences (above).
