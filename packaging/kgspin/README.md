# kgspin

KGSpin is a knowledge-graph extraction engine for Python, deterministic by default: the same document, bundle and
flow give the same graph, and every decision is written to a ledger.

This package is the way in. It adds one command, `kgspin-quickstart`, which runs the engine on a small bundled
example. It installs:

| package | what it is |
|---|---|
| [kgspin-core](https://github.com/kgspin/kgspin-core) 0.3.3 | the engine, with [kgspin-interface](https://github.com/kgspin/kgspin-interface) and [kgspin-errors](https://github.com/kgspin/kgspin-errors) |
| [kgspin-blueprint](https://github.com/kgspin/kgspin-blueprint) 0.2.2 | the bundle schema with its field documentation, the language packs, genres, flows and example bundles, and the `kgspin-blueprint` command (paths, lint, compile) |
| the bundled example | one compiled bundle, one genre, one flow and four Wikipedia passages, the inputs of `kgspin-quickstart` |

`pip install "kgspin[loom]"` also installs [kgspin-loom](https://github.com/kgspin/kgspin-loom) 0.1.1, which joins
the per-document graphs into one graph by shared canonical entities.

Every pin is exact, so one `kgspin` version always installs the same set.

Status: alpha. The API and the bundle format can still change between releases.

## Install and run

You need Python 3.11 or newer.

**Platforms:** macOS and Linux. Tested on macOS (Apple silicon). On Linux, the install and quickstart are checked on Ubuntu in CI, and parts of the pipeline have run on cloud Linux machines. Windows is not supported yet: the engine uses parts of Python that exist only on POSIX systems (`os.getuid`, `fcntl`, `resource`). WSL is a Linux system and should work, but is untested.

```bash
python -m venv .venv && . .venv/bin/activate
pip install kgspin
kgspin-quickstart --allow-model-download
```

`kgspin-quickstart` runs the `discovery_deep` flow over four Wikipedia passages with the 2WikiMultiHopQA example
bundle. It runs on CPU, with no LLM and no API key. It writes one graph (`<passage>-output.json`) and one decision
ledger (`<passage>-ledger.jsonl`) per passage to `./kgspin-quickstart-out`, then prints a summary with a few
relationships from each passage (shortened here):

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
  its GitHub release, sha256-checked) and lets the engine download the entity, relation and embedding models from
  Hugging Face. That is about 3.4 GB, once.
- **Memory:** a run needs about 5 GB of RAM.
- **Later runs:** `kgspin-quickstart` alone reads the models from the local cache.
- **Your own text:** `kgspin-quickstart --passages DIR` runs a folder of `.txt` files instead.
- **Linux:** PyTorch pulls NVIDIA CUDA wheels by default. On a CPU-only machine, install the CPU build first:
  `pip install "torch>=2.11,<2.16" --index-url https://download.pytorch.org/whl/cpu` (kgspin-core supports PyTorch
  2.11 to 2.15).

## Models

No model weights are in this package. They are third-party weights, downloaded from their publishers under their own
licences; kgspin-core's README ("Models") lists them, and downloaded Hugging Face weights are not hash-checked.

## Licence

The code is Apache-2.0. The bundled passages are Wikipedia text under CC BY-SA 4.0. See `NOTICE`.
