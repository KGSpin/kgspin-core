# kgspin-core: known limitations

These are known and documented, not fixed, in this release.

## Installation and packaging

- **The spaCy pipeline is a separate install step.** PyPI does not accept a dependency given as a URL, and
  `en_core_web_sm` is not on PyPI, so `pip install kgspin-core` does not install it. `kgspin-quickstart
  --allow-model-download` installs it (pinned URL, sha256-checked), the README gives the one-line pip command, and
  `uv sync` in a source checkout installs it from the `spacy-model` dependency group.
- **The spaCy pipeline check trusts the install record.** Before it loads a declared spaCy pipeline, the engine reads
  the installer's record in the installed package's metadata (`direct_url.json`: the URL it was installed from and,
  when the installer wrote one, the sha256 it checked). When that record carries the pinned hash, or a source
  checkout's `uv.lock` pins the URL at that hash, the installed files are not hashed. Anyone who can write the install
  folder can rewrite the record and the files, so this check is defence in depth, not proof. Only an install proven
  by a kept copy of the archive (see `docs/data-locations.md`) has its installed files compared with the archive, at
  every load.
- **An installed engine is identified by its version.** With no git checkout around the package, the ledger's
  `engine_sha` and the provenance `code_sha` read `kgspin-core==<version>`, not a commit.
- **Unused or heavy hard dependencies.** `rapidfuzz` and `beautifulsoup4` are installed but not used by the
  engine's own code. GLiNER, sentence-transformers, transformers and PyTorch are
  hard dependencies even for runs that do not load them. On Linux, PyTorch pulls NVIDIA CUDA wheels unless you install
  it from the CPU index.
- **PyTorch 2.11 to 2.15 only.** kgspin-core requires `torch>=2.11,<2.16`: the Transformers versions it supports
  (below 5.0) call `torch.jit.script`, which PyTorch 2.16 no longer provides, so the entity model does not load with it.

## Models

- **Downloaded weights are not hash-checked, and one file set is not pinned.** The shipped flows name GLiNER and the
  relation model at a commit; what is downloaded is not hash-checked. `microsoft/deberta-v3-base`, the encoder GLiNER's
  checkpoint reads its configuration and tokenizer from, is fetched by name with no pinned revision; the output records
  the commit that was read. Only the spaCy pipeline is pinned by hash. Pre-download reviewed snapshots and run offline
  if you need a fixed model.
- **A flow may name a moving revision.** `name@main` is accepted; the output then records the commit that was loaded, and
  two runs of one flow may differ. No shipped flow does this.
- **A rapid flow asks no model about a seat nothing typed.** The balanced and deep flows ask GLiNER there, at three
  relationship steps. The rapid flows write `models: {}` on those steps, so they name and load no detector but spaCy, and
  a name that only GLiNER would have typed for its seat stays untyped.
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

## Extraction results

- **The same body named two ways can stay two entities.** Two different names for one thing (for example "Supreme
  Court of the United States" and "United States Supreme Court" in the quickstart sample) can come out as two entities.
- **A clause ends at every colon, semicolon, em dash and en dash, between digits too.** The licensing-cue clause
  window and span completion end a clause at every `;`, `:`, em dash and en dash (`HARD_BOUNDARY_CHARS` in
  `execution/_native_precision.py`), so "2019–2021" (en dash) and "10:30" are each cut in two; the ASCII hyphen is not
  a boundary, so "2019-2021" is not cut. With the clause window armed, a licensing cue or an endpoint on the other
  side of such a character is in another clause: the edge is not licensed by that cue, and two endpoints split by it
  are refused as cross-clause. Span completion does not extend a name across one.
- **Matching names inside a document has limits.** Two spellings of a name are one entity only where the type's
  `document_name_matching` says so. It compares words, and knows nothing about the people. Where it lists `ordered_tokens` and
  `lone_token`:
  - *A parent and a child can become one.* "Noel Halvar" stands inside "Jean Noel Halvar", so the two are joined, whoever
    they are.
  - *Two people with one name are one entity.* Nothing in the text is read to tell one "Orla Vennick" from another.
  - *The shown name can be one nobody wrote.* With `naming: fullest_tokens`, "J. Adam Marrow" and "John Marrow" give "John
    Adam Marrow". Every written form stays an alias, and the output row says `written_surface`. Where the initial stood for
    another word, the shown name is wrong.
  - *Some orders and shapes of names are lightly tested*: two family names, particles ("de", "van", "von", "bin"), and names
    written family name first. "Vennick Orla" and "Orla Vennick" are two entities. A family name of two words written alone
    ("van Marrow") is matched like any name of two words.
  - *A word alone joins its only carrier, even where another person is meant.* In "Orla Vennick is director. Her cousin
    Vennick is secretary", both are Orla Vennick. "Ms. Vennick" and "Dr. Vennick" both join the one longer name that
    carries the word.
  - *A word alone with two carriers stays an entity of its own*, often with little evidence. The same goes for a shorter name
    that fits two longer ones.
  - *A longer name need not be a person's.* A candidate no detector voted for can join one that has a vote; a longer reading
    of a badly cut span can then become the shown name.
  - *A name that holds a list word (`list_delimiters`: "and", "or") takes no shorter form without that word.* "Osmund and
    Lisette Moyle", one opera, stays whole, and "Lisette Moyle" or "Moyle" beside it is a second name: the words alone do
    not say whether "and" stands inside one name or between two.
  - *Two names joined by "and" are one where a model reads them as one.* `fan_out_deep` parts "Boris Tannek and Anna Lorre"
    only where the models read each name and none reads both together.
  - *Two names joined by "&" may stay one.* They are parted where both end in a legal form. "Halden Works & Morvane Mills",
    read as one company, stays whole. On the fan-out flows "Pia Dunlin & Boris Tannek" is one run, and the first person is
    found only where the text also writes her alone.
  - *A person behind a title of several words may be lost on the fan-out flows.* From "Halden Corporation's Vice President
    Anna Lorre" they take no person, and in "Senior Vice President Boris Tannek and Vice President Anna Lorre" they lose the
    first. "Chairman Anna Lorre" is found.
  - *"Anna Lorre of Halden Corporation" is one company on the fan-out flows where a model reads it as one.*
- **What a sentence denies or only supposes is read from its parse and a short word list.** With `precision.assertion` enabled:
  - *A question is read as a statement.* "Did Orvik acquire Harvell?" gives the acquisition.
  - *A condition with no listed word is not seen*: "agreed to acquire Harvell, subject to approval" is a planned
    acquisition, and nothing says it hangs on the approval. A verb that denies and is not listed ("refused to") denies nothing.
  - *A denying word that is not listed is not counted*: "it is not untrue that Orvik acquired Harvell" and "never stopped
    offering" lose the fact. So does "had not acquired Harvell until May", which says that it did.
  - *An exclusion behind a colon is not read* ("These are competitors: A, B but not C"): the parser gives the words there
    no clause to hang on.
  - *A sentence the parser takes apart wrongly is read wrongly*, as in "The sale announced last year did not occur".
  - *Tables, headings and lists are not asked.* A marker in a header says nothing of the rows or the list below it.
  - *A plan told by a participle under a noun has no tense*: "agreed to a transaction acquiring Harvell" is kept, unmarked.
- **A list ends with the member its first joining word brings in.** The joining words are the words of the bundle's
  `list_delimiters` ("and", "or", "as well as"). In "A vies with B and C, and D opened the doors" D is no rival. The cost is a
  list written with more than one of them: "B and C and D" and "B and C, as well as D" list B and C, and D is found only if
  another reading finds it. The lorem passage LU13 records it. A joining word inside a name ends nothing where the engine
  has the name whole; a name it reads as two ("Marrow" and "Velt Corporation" for "Marrow and Velt Corporation") ends the list
  there. A second statement behind the first joining word is still read as a member: in "A vies with B in the north, and D
  supplies the paper" D is a rival.
- **The end of a list does not bind the relation model.** The model reads each pair by itself, so a name behind the list can
  still take an edge from it alone. In "A competes with H, M and S, and Q attended" the model may propose Q as a rival. In "A
  acquired H, M and S, and Q attended" it may propose that A divested Q. Where a bundle's `excludes` says that `acquired` and
  `divested` cannot both hold, the relationship listed first stands, whatever the two confidences, so a weak wrong `acquired`
  hides such a proposal and its removal shows it. `relationships.<REL>.confidence_floor.model_proposal` is the setting that
  judges it; a floor high enough to refuse a confident wrong proposal refuses right ones of that confidence too.
- **On the fan-out flows a claimed list forms no edge.** `formation.list_unit_claim` gives its members their type there;
  the edges come from the model and the anchors.
- **A noun cue reads `protagonist_role: either` as `none`.** In "Halden's purchase of Orvik" the value also says which seat the
  possessor takes, and `either` names none. The reading of a noun cue that finds its agent needs `subject` or `object`.
- **With no main entity for it, the fan-out binder can pair two names of one list.** In "Last week, acquired B and C" nobody is
  named as the buyer. Where `protagonist_role` is `none`, or names the other seat, and `reading_order_first_seat` is `subject`
  or `object`, the binder fills the empty subject by reading order and gives a weak edge between B and C. The edge says its
  direction is not determined. `reading_order_first_seat: none` forms no edge there; an undirected relationship pairs the two whatever
  the setting says.
- **Self-reference keys keep letters and digits only.** The key the `self_reference_key` setting of
  `register_doc_aliases` compares is lower-cased letters and digits, so "U.S.", "US" and "us" all have the key `us`:
  on a bundle that declares the pronoun "us" as a self-reference word, a candidate written "U.S." can resolve onto
  the main entity. A self-reference word declared `case: sensitive` matches only as written, so with "the Company"
  declared that way a sentence-initial "The Company" is not matched.
- **Role words match whole words only.** An anchor token with the default `match: word_boundary`, and a
  biography-table row token, must stand as a whole word, so a singular role word does not match its plural:
  "director" does not match "Directors". Declare each form the documents use.

## Tests and tooling

- **Partial test suite.** This repository carries the tests that run on synthetic data only. Tests that need real
  documents, tuned domain bundles or evaluation data are not included, so some modules have no direct test here.
- **The wiring check needs a kgspin-blueprint checkout.** Its passages, lorem bundle and schema are not in this
  repository: both commands read a kgspin-blueprint checkout at the commit `tests/wiring_check/blueprint.pin` names.
  The lorem run also needs the spaCy pipeline the main README installs and the entity and relation models from
  Hugging Face (`--allow-model-download` fetches the ones not in the local cache). See `tests/wiring_check/README.md`.
- **One extraction runner.** Extraction runs through `scripts/spec/run_extract.py` (shipped in the wheel as
  `kgspin_core/_scripts/run_extract.py`); there is no `kgspin extract` command and no extraction function exported
  by the installed package. `--doc` with no `--path` names a pinned test document that is not in this repository: pass
  `--path`.
- **The flows in `tests/fixtures/flows/` are an earlier version.** They are copies of kgspin-blueprint's v6.3
  flows from before the `self_reference_key` setting was added to `register_doc_aliases`, and the test suite compiles
  against them. To run extraction, use kgspin-blueprint's `references/flows/`, the flows the 2Wiki benchmark ran
  and the ones the demo in kgspin-examples (`extract-demo/`) uses.
- **Internal ticket identifiers.** Test file names carry internal ticket and date identifiers
  (`test_bug977_…_20261127.py`), a few recorded test fixtures (JSON run records) keep them in their data, and
  comments, docstrings and some messages in the source still cite them or internal design-note labels. They refer
  to an issue tracker and notes that are not published; no file is renamed for them.
- **One large module.** `src/kgspin_core/flow/spine_bindings.py` holds most flow steps in a single file, with several
  functions over a thousand lines.
- **The schema text allows a cue threshold of 0.** kgspin-blueprint's schema of record
  (`references/schemas/v6.3.48.yaml`) gives `relationships.<REL>.cues.threshold` as `value: float >= 0`, while its
  compiler and linter and this engine's bundle load refuse 0: a sentence carrying no cue sums to 0, so a threshold
  of 0 would claim every sentence. Declare a threshold above 0.

## Agentic flows

- **Experimental.** `agentic_flash` and `agentic_analyst` call an LLM and type entities by the model's own claim; they
  are experimental, and their output depends on the provider, model and upstream you configure.
- **`agentic_flash` shows examples only when the bundle declares them.** The twowiki example bundle shipped in
  kgspin-blueprint declares none, so on it the prompt has no examples section (the run's ledger says so), and the
  model sees the type and relationship definitions only.
- **The declared subject is seated by its declared names and their fuller forms only.**
  - A fuller form binds only when every added word is capitalised or declared decoration ("Example Widgets sensors" is
    another node).
  - When the model wrote the declared name itself, its fuller forms stay nodes of their own: the model told them
    apart.
  - The subject's node takes the surface the text writes, which may be a declared alias such as a surname.
- **An edge verified through a self-reference word is containment, not truth.** On a bundle whose self-reference
  words are pronouns ("he", "she"), any sentence holding the pronoun and the other end verifies a subject edge.
- **A stemmed cue is found only where a word begins with it.** A cue declared with `stem` matches a word that starts
  with it ("product" in "products") or, when the cue ends in a vowel, with it less that vowel ("include" in
  "including"). An inflection that changes another letter is not found: "supply" is not in "supplies". Declare such
  forms as cues of their own. The engine, the evidence validator and the deterministic provenance read this one rule
  and report the whole word as the cue's span.
- **A consensus run's merged window reports the first shot's call.** In `agentic_consensus`, each window of the
  merged result keeps the per-call fields (provider, model, token counts, elapsed time, prompt and response hashes,
  error) of the first shot that covered it, next to the list of shots that did. The other shots' calls are recorded
  as their own `agentic_call` events, not on the window.

## Storage

- kgspin-core has no database client. It writes its graph and ledger as files; loading them into a graph store is up
  to you.

## Your obligations

- You are responsible for data-protection law where you run the software and for the documents you process. The
  agentic flows send document text to the LLM provider you configure.
