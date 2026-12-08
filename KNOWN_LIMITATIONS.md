# kgspin-core: known limitations

These are known and documented, not fixed, in this release.

## Installation and packaging

- **Install from source only.** There is no PyPI release. `pyproject.toml` declares the spaCy English pipeline as a
  direct-URL dependency, which PyPI does not accept.
- **Sibling packages.** kgspin-errors and kgspin-interface are installed from their own repositories by git URL at a
  tagged release (kgspin-errors `v0.1.0`, kgspin-interface `v0.59.0`).
- **Unused or heavy hard dependencies.** `rapidfuzz` and `beautifulsoup4` are installed but not used by the
  engine's own code. GLiNER, sentence-transformers, transformers and PyTorch are
  hard dependencies even for runs that do not load them. On Linux, PyTorch pulls NVIDIA CUDA wheels unless you install
  it from the CPU index.

## Models

- **Downloaded weights are not hash-checked, and most are not pinned to a revision.** GLiNER, MiniLM and the NLI
  cross-encoder are fetched from Hugging Face by name, with no pinned revision and no hash check. The default relation
  model is pinned to a revision but not hash-checked. Only the spaCy pipeline is pinned by hash. Pre-download
  reviewed snapshots and run offline if you need a fixed model.
- **Byte-identical output needs the same CPU model.** The graph is reproducible: the same document, flow,
  bundle, genre and engine commit give the same admitted entities and relationships. For the flows that run neural
  models (`discovery_deep`, `fan_out_deep` and `fan_out_balanced`, which run GLiNER or the relation model), a different CPU model can change the last
  digits of a confidence, and with them the ledger's event ids and digests; byte-identical output across machines
  needs the same CPU model.
- **Model weights come from third parties.** Downloading them is a trust boundary you own.

## Plugins

- **Plugin code is fetched over plain HTTP and executed unsigned.** A bundle that declares plugins makes the engine
  load and execute their Python code from the local plugin cache or the admin server at `KGSPIN_ADMIN_URL`, with no TLS
  enforcement and no signature check. See `SECURITY.md`.

## Vocabulary and domain assumptions

- **Finance-flavoured names in keys, reason codes and API fields.** Some configuration keys, ledger values and fields
  carry names from the first domain the engine was built on, for example `registrant`, `company_cue_words`,
  `corporate_legal_forms`, `licensing_cue`, `typed_offerings_in_span`, `offering_never_aliased` and
  `company_canonical_id`. They work for any domain; only the names are specific.
- **Filing-specific literals.** Three literals in `src` follow US securities-filing conventions: the conformed-signature
  marker and the "By:" pattern in `execution/signature_blocks.py`, the fallback referent "the Company" in the same file,
  and an inline-XBRL CamelCase pattern in `execution/_candidate_sieves.py`.
- **Organisation as the default main entity.** A few defaults assume the document's subject is an organisation
  (`ORGANIZATION` in `execution/h_module.py`, `cli/context_loader.py`, the GLiNER backend).
- **English word lists in code.** Some English word lists (stop words, month names, honorific and coreference words)
  are in `src` rather than in a language pack, so non-English use needs code changes.
- **Comments and docstrings** still explain the engine in terms of its first domain in places (worked examples with
  filings and companies).

## Tests and tooling

- **Partial test suite.** This repository carries the tests that run on synthetic data only. Tests that need real
  documents, tuned domain bundles or evaluation data are not included, so some modules have no direct test here.
- **No conformance certificate tooling.** The engine's conformance certificate is produced with data that is not in
  this repository, so it cannot be re-made from this tree.
- **One extraction runner.** Extraction runs through `scripts/spec/run_v63_extract.py`; there is no `kgspin extract`
  command and no extraction function exported by the installed package. Some of the runner's defaults (`--out`,
  `--doc`) point at paths that are not in this repository: pass `--path` and `--out` explicitly.
- **The flows in `tests/fixtures/flows/v63/` are an earlier version.** They are public copies of the v6.3 flows
  from before the `self_reference_key` setting was added to `register_doc_aliases`, and the test suite compiles
  against them. To run extraction, use kgspin-blueprint's `references/flows/`, the flows the 2Wiki benchmark ran
  and the ones the demo in kgspin-examples (`deterministic-extract-demo/`) uses.
- **Internal ticket identifiers.** Test file names carry internal ticket and date identifiers
  (`test_bug977_…_20261127.py`), and comments, docstrings and some messages cite internal tickets and design
  records (`BUG-412`, `ADR-106`, `FLEET-ADR-108`). They refer to an issue tracker and design records that are not
  published; they are kept so the history of a rule stays traceable, and no file is renamed for them.
- **Output file names default to `nvda-*`.** Given only `--path`, the runner names its outputs after its default
  document label (`nvda-output.json`, `nvda-ledger.jsonl`), not after the input file. Use a separate `--out`
  directory per document, or `--scenario-dir` for a folder.
- **One large module.** `src/kgspin_core/flow/spine_bindings.py` holds most flow steps in a single file, with several
  functions over a thousand lines.

## Agentic flows

- **Experimental.** `agentic_flash` and `agentic_analyst` call an LLM and type entities by the model's own claim; they
  are experimental, and their output depends on the provider, model and upstream you configure.
- **`agentic_flash` shows examples only when the bundle declares them.** The twowiki example bundles shipped in
  kgspin-blueprint declare none, so on them the prompt has no examples section (the run's ledger says so), and the
  model sees the type and relationship definitions only.
- **The declared subject is seated by its declared names and their fuller forms only.**
  - A fuller form binds only when every added word is capitalised or declared decoration ("Example Widgets sensors" is
    another node).
  - When the model wrote the declared name itself, its fuller forms stay nodes of their own: the model told them
    apart.
  - The subject's node takes the surface the text writes, which may be a declared alias such as a surname.
- **An edge verified through a self-reference word is containment, not truth.** On a bundle whose self-reference
  words are pronouns ("he", "she"), any sentence holding the pronoun and the other end verifies a subject edge.

## Storage

- kgspin-core has no database client. It writes its graph and ledger as files; loading them into a graph store is up
  to you.

## Your obligations

- You are responsible for data-protection law where you run the software and for the documents you process. The
  agentic flows send document text to the LLM provider you configure.
