# kgspin-core

**A knowledge-graph extraction engine for Python, deterministic by default.** You give it a document, a *compiled
bundle* (the schema of your domain: entity types, relationship types, evidence weights, vocabulary) and a *flow* (an
ordered list of extraction steps). It returns the entities and relationships it admitted, plus a ledger that records
every decision it made and the evidence behind it.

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

## Install (from source)

There is no PyPI release. Install from the public repositories at a tagged commit. You need Python 3.11 or newer,
[uv](https://docs.astral.sh/uv/) and git.

kgspin-core depends on two sibling packages, kgspin-errors and kgspin-interface. Clone them side by side, each at its release
tag, then install core:

```bash
mkdir kgspin && cd kgspin
git clone https://github.com/kgspin/kgspin-errors.git    && git -C kgspin-errors    checkout v0.1.0
git clone https://github.com/kgspin/kgspin-interface.git && git -C kgspin-interface checkout v0.59.0
git clone https://github.com/kgspin/kgspin-core.git      && git -C kgspin-core      checkout v0.3.0
git clone https://github.com/kgspin/kgspin-blueprint.git && git -C kgspin-blueprint checkout v0.1.0   # example bundles, genres
cd kgspin-core
uv sync
.venv/bin/kgspin --version
```

`uv sync` also installs the spaCy English pipeline `en_core_web_sm` 3.8.0 from its GitHub release wheel (pinned by
hash in `uv.lock`).

On Linux, PyTorch pulls NVIDIA CUDA wheels by default. For a CPU-only machine, install torch from the CPU index first
(`--index-url https://download.pytorch.org/whl/cpu`).

## Quickstart: extract one document (CPU, no API key)

This runs kgspin-blueprint's example bundle, the 2WikiMultiHopQA bundle (`examples/twowiki.v6.3.48.compiled.json`
in kgspin-blueprint), on a Wikipedia-style passage saved as text:

```bash
.venv/bin/python scripts/spec/run_v63_extract.py \
  --path <a passage, as text> \
  --no-protagonist \
  --native ../kgspin-blueprint/examples/twowiki.v6.3.48.compiled.json \
  --genre  ../kgspin-blueprint/references/genres/news_article.GENRE-v6.3.yaml \
  --flow   discovery_deep \
  --out    ./kgspin-out \
  --allow-model-download
```

On a 580-character 2WikiMultiHopQA passage (one CPU, models already downloaded) it printed:

```text
NVDA: 580 chars, 14.6s, 16 candidates, 2 admitted, 2 rels, 289 events -> ./kgspin-out
```

The first run downloads the entity model and the relation model (see "Models" below). The output files are named
after the runner's default document label (`nvda-…`), not after the input file; see `KNOWN_LIMITATIONS.md`.

The run writes `<name>-output.json` (the graph) and `<name>-ledger.jsonl` (every decision) to `--out`. A document
with a subject of its own (a filing's registrant, say) is run with `--main-entity "<name>"` instead of
`--no-protagonist`; a run with neither is refused. For a folder of `.txt` files use `--scenario-dir DIR`. `--help` lists
every flag. Always pass `--path` and `--out`: the runner's own defaults point at files that are not in this
repository.

The flows are in `tests/fixtures/flows/v63/`: `fan_out_{rapid,balanced,deep}`, `discovery_{rapid,balanced,deep}`,
`agentic_{flash,analyst}`.

## Models: downloaded at run time, from third parties

kgspin-core ships **no model weights**. The first time a flow needs a model, it is downloaded from its publisher
(Hugging Face, or GitHub for the spaCy wheel) to your machine. This is a trust boundary: the weights come from a third
party, under that party's licence, and kgspin-core does **not** check downloaded Hugging Face weights against a hash.
Pin and vet the models you use. The runner refuses to start when a model is not already in the local cache, unless
you pass `--allow-model-download`.

| model | used for | licence |
|---|---|---|
| `urchade/gliner_medium-v2.1` (GLiNER) | entity candidates | Apache-2.0 |
| `knowledgator/gliner-relex-large-v1.0` (relex), revision `4aedc922` | relationship candidates, in `discovery_deep` and `fan_out_deep` | Apache-2.0 |
| `sentence-transformers/all-MiniLM-L6-v2` | embeddings | Apache-2.0 (its training data has its own terms) |
| `cross-encoder/nli-deberta-v3-small` | optional entailment filter | Apache-2.0 |
| spaCy `en_core_web_sm` 3.8.0 | tokenisation, parsing, base NER | MIT |

`NOTICE` lists each model's source endpoint and licence.

### Relationship extraction: the relation model

Relationship candidates in `discovery_deep` and `fan_out_deep` come from a relation model. The default is
`knowledgator/gliner-relex-large-v1.0` (a GLiNER relation-extraction checkpoint, Apache-2.0), loaded at the pinned
revision `4aedc9226a5ac9e2f6b5ea3e91c1ee577c88a290`. A bundle can choose the checkpoint, its revision and its
thresholds in its `relation_model` block; with no block the engine default applies, and the run's relation-model event
records which values came from the bundle and which from the default. Check the licence of any checkpoint you select yourself.

## LLM providers (agentic flows only)

The `agentic_*` flows call an LLM through one of three providers, chosen per run with the runner's `--provider`:

| `--provider` | install extra | key (environment variable) |
|---|---|---|
| `openrouter` | `openai` | `OPENROUTER_API_KEY` |
| `gemini` | `gemini` | `GEMINI_API_KEY` or `GOOGLE_GENAI_API_KEY` |
| `anthropic` | `anthropic` | `ANTHROPIC_API_KEY` |

Name the model with `--model`; without it the provider's built-in default is used, so pass it. For OpenRouter,
`--upstream <provider slug>` pins one upstream with fallbacks off; without it the run is recorded as not reproducible.
With no `--provider`, the first key found in the order above is used. Keys are read from environment variables only,
never from `config.yaml`. `KGSPIN_AGENTIC_TIMEOUT_S` and `KGSPIN_AGENTIC_MAX_RETRIES` bound each call. Your use of a
provider is under that provider's terms, and the document text you extract is sent to it.

Both agentic flows run on any compiled bundle, the shipped twowiki examples included: entities are typed by the
model's own claim, and the bundle's per-type confidence floors compare with the model's stated confidence.
`agentic_flash` also shows the model the bundle's declared examples; a bundle that declares none gets no examples
section, and the run's ledger says so.

With `--main-entity`, both flows seat the declared subject (their `resolve_self_reference` step), and the output's
`protagonist` block names the node:
- **The subject node:** the model's candidate for the declared name or an alias. When the model wrote only a fuller form
  ("Dr. Ada Example", "Example Widgets Group LLC"), that form is the subject; when the text also writes the declared
  name alone, the subject is born there and the fuller form binds to it.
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

## Configuration

Structural settings live in `config.yaml`, created from `config.template.yaml` on the first `kgspin` run (override the
path with `KGSPIN_CORE_CONFIG`). Model substrate: `KGSPIN_INFERENCE_BACKEND` = `torch-cpu` (default), `torch-mps` or
`onnx-int8`. At most `KGSPIN_EXTRACT_MAX_CONCURRENT` (default 2) extractions run at once per machine.

## Command-line interface

```
kgspin --version
kgspin backends                          # which LLM SDKs are importable here
kgspin validate-disjoint BUNDLE EVAL_SET --compiled-artifact BUNDLE_JSON
                                         # fail if a bundle names an entity from a held-out evaluation set
```

Extraction runs from a source checkout through `scripts/spec/run_v63_extract.py`; there is no `kgspin extract`
command and no extraction function exported by the installed package.

## Tests

```bash
.venv/bin/python -m pytest tests/unit -q
```

## Known limitations

See `KNOWN_LIMITATIONS.md`. In short: install from source only; downloaded model weights are not hash-checked; some
configuration keys and reason codes carry finance-flavoured names.

## Contributing and contact

See `CONTRIBUTING.md`. General questions: info@kgspin.pro.

## Reporting a security issue

Please do not open a public issue. Follow `SECURITY.md`, or write to security@kgspin.pro.

## Licence

Copyright 2026 Pireno, LLC. Licensed under the Apache License, Version 2.0; see `LICENSE`. Third-party notices are in
`NOTICE`. Model weights are not part of this distribution and are under their own licences (above).
