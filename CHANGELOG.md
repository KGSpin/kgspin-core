# Changelog

## Unreleased

### Added

- **`relationships.<REL>.formation.list_unit_claim` arms the list a cue heads, and `type_signature` only the pairs.** In "At
  the fair where E hired a stand, A vies with B, C and D", the list gives A's three rivals; the pairs tie E to all three.
  One switch, `type_signature`, armed both, and a bundle that wrote `list_unit_claim`, which its schema declares, was
  refused at load. Now each works alone, both together, and a relationship may arm neither. The setting is written on every
  relationship (bundle schema 6.3.56) and one without it is refused by name. Written with the value of `type_signature` it
  extracts as before. A `cues` block on a relationship that arms the list alone is read, and is accepted at load.
- **How a list's words are compared with the text is read from the bundle's `entry_matching` block**, one required line for
  each kind of token list (`type_anchors`, `keywords`, `stoplist`, `suppress`, `self_reference`, `negation`). The engine no
  longer fills in a `match`, a `case` or a negation cue's `position` that an entry leaves out: a bundle without a line is refused
  at load, by name, and so is an entry that writes one of these itself or any key its reader does not use. A type's
  stoplist is three lists, `whole_surface`, `compositional` and `last_word`; `case: sensitive` holds for all three, where
  only the last read it. A relationship's anchor writes `tokens` and `bind` and nothing else. An entry with `surface: strip`
  writes the side it is taken from, and `birth_max_tokens` may stand beside `birth: false`. Compiled bundles have `artifact_format` 5; an older one is refused and must be
  recompiled.
- **What a sentence says of its own statement is read from the parse.** A sentence that denies a relationship ("did not
  acquire", "failed to acquire", "it is not true that ...") or only supposes it ("may acquire", "is considering") speaks
  against the readings of that statement, and of no other: not a second statement of the sentence, not the next sentence,
  not the list behind it. In "competes with H and P, but not C" only C is denied. What each costs a reading is written:
  `precision.assertion` with `denial_weight` and `speculation_weight` (1 leaves no fact, 0 costs nothing), the two word
  lists, and the two reaches along the parse, `marker_links` and `statement_links`. It replaces
  `relationships.<REL>.negation`, a list with a window of tokens, which a bundle may no longer write. The ledger's events
  are of the new mechanism `assertion`, with the reasons `statement_denied` and `statement_supposed`. An agentic flow does
  not parse and asks nothing, and its validator no longer looks for a cue word before an anchor.
- **A fact that is over or still to come is kept, and its `tense` says so.** The tense reader also takes a past marker that is
  the verb above the statement ("ceased to compete"), an infinitive that a verb or noun takes ("plans to acquire", "an
  agreement to acquire": future), and an `end_markers` word on a past verb ("until the merger"). The verb of another
  clause no longer marks ("A sells X, while B discontinued Y" leaves A and X in the present). The relationship-field data must
  hold four more lists: `end_markers`, `infinitive_markers`, `realised_infinitives` and `infinitive_morphology`.
- **What a contrast costs a reading is written**, `precision.licensing_cue.contrast_weight`. It was 1 in the code.
- **A type's stoplist can refuse a name by its last word.** An entry with `match: last_word` (bundle schema 6.3.54)
  refuses its type to a name that ends in one of its words, whatever voted for it: with `badge` on a product type,
  "Class D Badge" is no product. A name that holds the word elsewhere ("Badge Ledger Pro") is not touched, and the refused
  name may still take another type. A brand mark or full stop after the word is no word. The declared main entity and a
  self-reference are not judged. Refused at load on any other list, `ontology.suppress` included, and beside
  `case: positional`. The run's ledger says so (`suppression`, `stoplist_last_word`). A bundle that has no such entry
  extracts as before.
- **The extractor writes its extract document.** With `--extract-document` every run, on any flow, also writes
  `<name>-extract.json` beside its output and ledger: the graph with its text, evidence and decisions as
  kgspin-interface's `ExtractDocument`. Until now only a Python caller could make one. A run that is refused or degraded
  writes none, and an earlier run's file of that name is removed. The document has no chunk map: `extract_document`'s
  `max_chars` is optional, and without it the reader cuts the text by its own rule.
- **Each document has its own date and genre.** `--document-date` and the new `--document-genre` can be set per document in
  a `--docs` list, and the output records them as given under `document`. A date that names a day or an instant is
  also each fact's `document_time` in the extract document. What the caller does not say is absent, never guessed.
- **The output says when a run was and what it took**: `started_at` and `finished_at` (UTC), `cpu_s`, and `elapsed_s` now to
  the millisecond. It also names the bundle file by its hash (`bundle_sha256`), and a run whose detectors degraded says so
  (`run_degraded`), as a refused one does.
- **Every relationship says what each of its readings rests on.** An edge in the output carries `formations`: one record
  per reading that formed it or met it again, in the order they came. A record names its `producer`; its
  `formation_reason`, the kind of thing in the text that linked the endpoints (`element`: a trigger word, a possessive
  clitic, cue words, a list header, a construction, or `none` for a model) and the rule that read it (`reason`); that
  `element`'s spans and words; both `endpoint_spans`; the `support_span`, which may run past one sentence, and its
  `sentence_index` (a first and last where it does); the `confidence` and its `confidence_basis` (`measured`,
  `declared_strength`, or `undeclared`, which has no number); and the `votes` and `births` it caused. Spans are document
  offsets. A reading of a table row or a signature block is placed in that row or block; a name or a word the row does
  not write, or writes more than once, has no span. The binder turns the records with an edge
  whose ends it swaps, and an edge that two edges fall together into keeps the records of both. The output grows: on a
  long document (39,500 characters) the JSON was 42% larger on `discovery_deep` and 50% on `fan_out_deep`; the ledger
  grew 8%, the run time did not.
- **The ledger says what one more judgment of a reading would decide (record only).** `shadow_independence`, a record of
  the ledger's suppression part written at `admit`: whether both endpoints are what their seats ask on evidence no
  relationship and no list cast. It refuses nothing, numbers no event and enters no decision's chain.
- **The wiring check runs the lorem bed on another flow.** `lorem --flow NAME` runs every passage on one of the bed's
  flow variants, against that flow's own baselines (`tests/wiring_check/baseline-NAME/`). The fan-out flow's are
  recorded (`baseline-lorem_fan_out/`).
- **The wiring check asks for the readings a passage is there to show.** (EXPERIMENTAL) A passage's `readings` each name
  a flow, a relationship and a reason; a run whose relationship carries no `formations` record of that reason reports
  the passage as `unread`, fails, and records no baseline. A bed whose manifest names a passage it does not have is refused.
- **A hierarchy edge says what its parent rests on.** An edge of a relationship that declares a `hierarchy` carries
  `hierarchy_evidence`, a list with `self_reference` where any of its readings writes the parent as the document's own
  reference to itself ("our wholly owned subsidiary", "the Company"; the bundle's `protagonist.self_reference` words),
  and `structured_field` where a table's cell states it. A parent named in prose is neither, and an edge that rests
  on neither kind has no such key. Extraction decides nothing on it. **The master binder does**: a coverage rule that
  keeps a child out of coverage (`hierarchy_child_seat`) and names these kinds under `requires_evidence` found none on
  any extract until now; it now acts on the edges that carry one.
- A test that a bundle declaring `relationships.<REL>.timeline` (blueprint schema 6.3.51) loads and reads the same as
  one without it. The field is for a consumer of the extracts, which reads it from the compiled bundle; no extraction
  step reads it and the engine does not change.

- **An entity lists its other spellings.** An admitted entity in the output carries `aliases`: every other form the
  document writes it in, where its type's record joined them (below). The extract document has them in the entity's
  `metadata.aliases`. An entity nothing was joined to has no such key.

### Changed

- **The precision levers have no switch** (bundle schema 6.3.57). `enabled` is no longer read in `generic_endpoint_sieve`,
  `licensing_cue`, `assertion` and `citation_shape_sieve`, nor a lever written as the bare word `enabled` or `disabled`: a
  bundle that writes one is refused at load, by name, and so is one that leaves out a list or a cost. A lever does nothing
  where its list is empty or its cost is 0, and then nothing is asked: no sieve reads a name, no contrast, denial or
  supposition is looked for, no clause is cut. The ledger's reason code `lever_disabled` is gone with the switch.
- **`licensing_cue.cue_window_tokens` is gone**, and with it the reason code `inverted_licensing_cue`. The words before a
  trigger word were counted only in a text with no parse, and no shipped flow that reads trigger words leaves its text
  unparsed. A contrast is read from the parse alone.
- **What is a fact of the language is read from `relationship_defaults.precision` alone**: all of `assertion`,
  `citation_shape_sieve.reject_pattern`, and `inversion_cues`, `contrast_weight` and `clause_separators` of `licensing_cue`. A
  relationship that writes one is refused by name. It may still write its own `generic_noun_lexicon`, `weight`,
  `refuse_cross_clause`, `require_cue_in_clause` and `bare_and_is_a_boundary`.
- The ledger names the setting that decided a lost licence: `licensing_cue.require_cue_in_clause` for a trigger outside the
  clause, `licensing_cue.refuse_cross_clause` for endpoints in two clauses.
- Wiring check: EV12 loses, on `lorem_deep`, a `bound_person` edge that its ideal graph names as absent. The contrast phrases
  are asked of the seven relationships of the lorem bundle that had switched them off.
- **A relationship step may be told to ask no model.** `claim_spans`, `discover_relationship_candidates` and
  `extract_relationships_trigger` take `models: {}`: the step asks no detector about the names in its seats. A step that
  leaves `models` out is refused as before, and so is an empty map on a step whose work is detection. A flow written this
  way needs no GLiNER in the model cache, at load or later.
- **A relationship's precision settings are read at two levels.** `relationship_defaults.precision` holds them once for
  every relationship, and `relationships.<REL>.precision` holds the keys in which one differs; a list there replaces
  the shared list. The engine lays one over the other when it loads the bundle, in one place
  (`capabilities/relationship_precision`), and fills nothing in: a key written at neither level is refused, by the names of
  the relationship and the key. The word list of the generic-word sieve and the patterns of the citation sieve are now
  among the settings that must be written where the sieve is on. The ledger's `bundle_key` names the level the
  value stands at, and a replay sees a change of the shared block.
- **An entry of the citation sieve's `reject_pattern` is a pattern record** (`{key, pattern, meaning, enabled}`), as in
  every other pattern list. A bare string is refused, and an entry with `enabled: false` matches nothing.
- **A compound name has three readings, and evidence chooses between them.** "<Maker> <Product>" may be one name or two.
  The whole, the lead and the remainder are all raised where the name is born, as one linked group, on every flow. The
  choice is made once, at the collapse, before any relationship votes: the lead and the remainder stand as two names only
  when each clears its own type's `confidence_floor` on its own evidence and a declared relationship joins their two
  types. Otherwise the whole stands and nothing is cut. The remainder's type then says how the split is written
  (`surface_policy`): `maker_retaining` keeps the maker in the product's name, `core` takes it off, `whole` cuts nothing.
  - A vote cast on the whole name counts for the remainder, in full, where it is for the remainder's type: "<Maker>
    <Product>" read as a product says that "<Product>" is one. It never counts for the lead, which needs evidence of its
    own. A detector still has one vote for a type, so its vote on the whole does not add to its vote on the remainder. Where
    the remainder's own evidence already settles its type, the whole's votes for another type change nothing.
  - A master-data vote on a cut name counts only when enough other evidence families vote for its type. The flow says how
    many, in `observe_type.policy.cut_name_master_min_families`, beside `quorum_min_families`; a flow without it is
    refused by name.
  - `ontology.<TYPE>.surface_policy` must be written; a bundle without it is refused by name.
  - Before, a flow split a compound where it was born, on a list of proofs, and the fan-out flows on a master record
    alone. Those rules are gone. So are a compound's vote owner and the ledger class `compound_to_lead`.
  - In a list of rivals written "<Maker> <Product>, <Maker> <Product> and <Maker> <Product>", the makers take the seats of
    a relationship between companies, so the rivals are the makers, and each maker is joined to its own product.
  - Where the detectors read the two names and nothing longer, and the split stands, a maker beside its product still
    opens the attributive construction, so the offer is stated without `compound_formation`.
  - Ledger: `mention_cluster`, reason codes `name_readings_raised`, `name_readings_split` and `name_readings_whole`; the
    last says for each pair why it does not stand. The state export carries the votes a part drew (`part_votes`).
- **Spellings of one name are joined only where the bundle says so.** `ontology.<PARENT>.<TYPE>.document_name_matching`
  (bundle schema 6.3.55) lists the key steps by which two spellings of a type's names are one entity inside a document, and
  the rule that names the merged entity; `document_name_matching_by_genre` replaces it for a genre. **A type without the
  record merges nothing**: "J. Doe" and "Jane Doe" are two entities. The engine used to join legal forms, articles, terms the
  document defines, people's titles, family names and initials, on every type, unasked. A record that is not one of the schema's shapes
  is refused at load. What else changed with it:
  - **A shorter name joins a longer one in passes, safest first**, each a step the record lists. After the spelling steps,
    names with the same words are one (`fold_accents` ignores accents, `split_initials` parts "T.R."). `ordered_tokens`: an
    entity keeps the fullest word seen at each place of its name, and a shorter name joins the one entity whose words hold all
    of its own in the same order, an initial standing for a word. The record writes how many words must match
    (`min_matched_tokens`) and how many of them whole (`min_full_words`); the engine has no value for either. `lone_token`:
    a word alone joins the one name in the document that carries it, at any place. No step is tied to a type, and none reads
    which word is the family name.
  - A conflict joins nothing. A name that fits two entities joins neither ("O. Vennick" beside "Orla Vennick" and "Osric
    Vennick"), nor do two names that would put different words in one place. The ledger says which.
  - Neither pass joins a name to a longer one that writes a list word (`vocabulary.list_delimiters`) the shorter does not:
    "Anna Lorre" is no short form of "Boris Tannek and Anna Lorre", which had taken her votes and her relationships. A name
    that holds such a word ("Osmund and Lisette") stays whole. Ledger: `name_across_list_word`.
  - A closing generation word (`vocabulary.generation_suffixes`: "Jr.", "III") must be the same on both sides, and a word
    alone that has one joins nobody.
  - `naming: fullest_tokens` names the entity by those fullest words, which may be a name the text writes nowhere. Its row
    then carries `written_surface`, and every written form is an alias. The wiring check finds such an entity by its aliases.
  - **A merged entity keeps, for each detector and type, the strongest vote among its spellings**, on every type, and never their sum. It
    kept the vote on the spelling that names it, so with `first_mention` or `most_frequent` naming an entity could fall
    below its type's floor. The weaker vote stays in the marker array, retracted, with the reason.
  - A given name that some language uses as a title ("Don") is no title: only the pack's `name_titles` are set aside. "Don
    Vennick" was joined to "Betty Vennick".
  - The declared main entity always keeps its name; it could become a variant of another. A person who is the main entity no
    longer stands in the way of a word of her own name.
  - A degree and any other word after a name are part of it.
  - The engine no longer scores which spelling is best, and no longer asks master data. The bundle's `naming` rule names
    the entity: `longest_form`, `first_mention`, `most_frequent` or `fullest_tokens`. Inside one written place that several detectors read
    differently, the longest name-shaped reading stands.
  - The flow setting `surface_identity_fold` is gone; a flow that writes it is refused.
    `extract_document()` takes no `flow`, which it read for that setting alone.
- **The shape of a person's name is the language pack's.** The test that refuses a word like "employees" on a person's seat
  reads `person_name_patterns`; a bundle with none, or an empty list, has no such test. Initials are `initial_patterns`,
  and which word is the family name is `family_name_position`, read where a title beside a name needs evidence that it is one. They were code, for English.
- The parser labels of a coordinating word and of punctuation are read from `dependency_roles` (`coordinator`,
  `punctuation`).
- **The flow names every model; the engine names none.** `dependencies.syntax_model` names the parser, `models` on
  `detect_entities`, `evidence_model_ner`, `claim_spans`, `discover_relationship_candidates` and
  `extract_relationships_trigger` names the entity models, and `model` on `extract_relationships_hmodule` and
  `enrich_relation_model` the relation model, each as `name@revision`; `dependencies.model_archives` gives the address and
  hash of a model installed as a package. A step that lacks its model is refused at load, naming it. Gone: the knobs
  `components` and `nli_verify` (an optional `nli_model` takes the second's place), the built-in GLiNER, relation, NLI
  and embedding checkpoints, a bundle's `ner_models.models` and `relation_model.backend`, `.model` and `.revision`, and a
  genre's `ner_models_override`. The shipped flows name the models they ran before, so what they extract is unchanged.
- **An agentic run names its provider and model.** `--provider` and `--model` are required; a run without them is
  refused before it starts. No provider is picked because its key is set, and no model comes from an environment
  variable or from the engine. A replay takes both from the saved replies and asks for them if the file names none.
- **The output says which models ran.** `provenance.models_ran` has one record per model and step: the revision named and
  the one loaded, the files it reads from another repository, the library, the device, and the labels it gave that the
  bundle does not map. An LLM's record keeps what was asked apart from what answered. `provenance.model_differences`
  compares them with the bundle's `tuned_with` record, when it has one; the ledger and one printed line say the same.
  A difference never stops a run or changes its exit status. It replaces
  `provenance.ner_models`, the ledger header's `ner_models` digest and the output's `inference_backend`.
- **One surface engine.** The `surface` flow setting (`v1` or `v2`) and the first engine behind it are gone; every flow
  runs what `v2` ran. A flow file that still writes `surface` is refused as an unknown key. Code that calls the span
  completion outside a run must bind one first.
- **The engine runs what the bundle, the flow and the language pack declare, and nothing where they declare nothing.** A
  mechanism that is not declared is off, a name stands as written, and a tie has no winner. A bundle that relied on one
  of these must now declare it:
  - `relationships.<REL>.formation.acquirer_clause_licence`, `possessor_parent` and `structural_token_endpoint`: off.
    While no relationship wrote one of them, the engine turned it on by the shape of the relationship's seats.
  - `relationships.<REL>.reading_order_first_seat`: two names on one side of the cue, of one type, form no edge. The first
    was taken as the subject.
  - `subject_types` and `object_types` both left out: no edge. The nearest names were taken, of any type.
  - `ontology.<PARENT>.<TYPE>.evidence_weights.spacy.subtype_prior`, declared by no type of the parent: the parser's label
    casts no vote, and the run says which labels it dropped. An only child, or the child named like its parent, took it all.
  - `seat_choice.list_member_seat`: a list member's vote is not cast. It was cast for the object.
  - A flow's `signature_blocks`: off. A genre that names a signature page turned it on. A rendered clause names the first
    declared self-reference in written order, else the document's main entity; with neither none is written.
  - `vocabulary.office_titles`: no title words. The words of every type's adjacent anchors were taken.
  - `vocabulary.definite_determiners`: a self-reference stands only as declared. The function words were taken.
  - An anchor's `position`: a delimiter that states none does not end a name.
  - A flow's `endpoint_types_as`: `mass`. The step read `filter` where the flow named a window only.
- **A name in capitals keeps its capitals.** "ORVIK CORPORATION" was rewritten as "Orvik Corporation".
- **Two types with the same evidence settle neither.** The alphabet chose between two specific types of one parent.
- **The entailment check asks with the relationship's `model_label`.** It asked with the first anchor word, or the
  relationship's name. A relationship with no `model_label` is not checked, and the run says so.
- **Parser labels, clause punctuation and possessive endings are read from the language pack** in every step that seats a
  name. Some steps held their own.
- **Removed:** the old spelling of an anchor's strength (`confidence`), the pack keys of older bundles, the three
  trigger-step settings that moved to the relationship, the date before which an unserved sieve only warned, and the
  version `6.3.1` assumed for a bundle that states no `domain_version`.
- **Every setting the engine reads is written, in the bundle or in the flow.** The engine holds no value to use in place of a
  missing one. A compiled bundle that leaves one out (schema 6.3.55 marks them) is refused at load, and the message names
  each by its path; so is a flow whose step leaves one out. The table of the bundle's settings is
  `capabilities/required_settings.py`, the schema's own rows; a step's are in the capability registry. To write what is missing, run
  kgspin-blueprint's `python -m scripts.compiler.fill` on the bundle source or the flow, then compile. A value that is
  present is obeyed. A list is a setting too: `[]` may be written, and a missing list is refused. Three numbers left the
  code with this: a negation entry's `window`, an anchor's `birth_max_tokens` beside `birth: true`, and
  `ontology.<TYPE>.span_completion_max_extension_tokens`. A mechanism is written off with `false`, `off`, `none`, `any` (a seeding floor) or `refuse` (a lost licence).
- **What says that a common word is a name on record is the bundle's.** `identity_resolution.null_prior` writes
  `signal_weights`, what each of the four signals of the text counts, and `midpoint`, which decides an even case. Both were numbers
  in the code (1 each, and 0.5). An armed record that leaves one out is refused by name. The ledger's event carries them.
- **A capital votes at the weight the bundle writes.** `evidence_weights.<TYPE>.capitalization` is a required setting, where a
  bundle that left it out had no such vote and was not told. A new family, `sentence_opening`, does the same for a capital
  that opens a sentence on a word that is no ordinary word: the ordinary-word lexicon and the pack's function words say
  which are. At 0 neither casts a vote. A bundle that weighs `sentence_opening` above 0 and runs without the lexicon is refused.
- **A key nothing declares is refused at load**, by its path, in a compiled bundle as in a source. The table is
  `capabilities/declared_keys.py`, the schema's own keys. It used to be carried and never read.
- **Span completion has two settings**: on or off, and how many tokens it may add. The map of further keys that the code
  read and no schema declared is gone: four that could hold one value only (`never_cross_enumeration_comma`,
  `never_cross_sentence_boundary`, `strip_terminal_period`, `non_terminal_abbreviations`), and five no bundle could set
  (`corporate_designators`, `organizational_suffixes`, `stop_before_types`, `reject_trailing_punctuation`,
  `reject_unbalanced_brackets`). What a completion takes is `vocabulary.corporate_legal_forms`, as before.
- **A detector's text encoder is part of the comparison with the tuned record.** `provenance.model_differences` compares
  the models a model reads (`reads`), not only its own name and revision.
- **The agentic check of a relationship reads each negation entry's own window and side.** It read the words and used 3
  tokens before the anchor for all of them.
- **Field coverage is measured.** A field counts as covered only by a passage whose graph moves when the field's value is
  changed (`python -m kgspin_core.wiring_check responses` measures it, `tests/wiring_check/field-responses.json` records
  it). A key the engine reads and the schema does not declare fails the check. The fields not yet proven stand by name in
  `tests/wiring_check/field-debt.json`, whose count may only fall.
- **Each flow writes the five engine behaviours** on the steps that host them: `span_attributed_votes`,
  `seat_prior_on_bound_anchor`, `dependency_first`, `mention_index` and `project_mentions`. They had defaults in the code.
  The shipped flows write the value that was in force. `enrich_relation_model` has a setting `pair_threshold` for a
  bundle whose `relation_threshold` is null and whose relationships are on a summed floor (0.3 to start from, the number in force).
- **The name detector is asked in each type's `model_label`, and in nothing else.** The mode that asked for type ids,
  with its aliases (`gliner_label_mode`, `gliner_label_aliases`), is gone; a type with no `model_label` is not asked about.
  A bundle that carries either key is refused at load.
- **Numbers the engine held are the bundle's.** Each is now read from, or calculated from, a field the bundle already has:
  - The fan-out flows' relation-model step kept proposals scored 0.3 or more, whatever the bundle said. It now keeps
    `relation_model.relation_threshold`; where that is null, the lowest `confidence_floor.model_proposal` of the
    bundle's relationships; and where a relationship has no such floor (it is judged on a summed one,
    `confidence_floor.mass`), the step's own `pair_threshold`. The run's record says which of the three it was.
  - A reading formed on a declared word or a construction is judged at the relationship's `signal_strength` on either
    kind of floor. An officer table's row carries it too: it had no confidence, which a floor per source read as 0 and a
    summed floor as 1.
  - In an agentic flow the model's type claim weighs its confidence (1.0 where it gave none) times
    `evidence_weights.<T>.agentic`, and the declared main entity weighs `evidence_weights.<T>.master_data`. Neither
    weight was read.
  - `promote_types_from_relationships` casts a `seat_prior` vote at the bundle's weight (it was half an `anchor` vote).
- **A name of the parent type competes for a seat that is typed by its role.** With `formation.object_typing_by_role`
  (or `subject_typing_by_role`) enabled, an unsettled name whose own evidence names the PARENT of the seat's type
  (`ontology.children_by_parent`: a person, where the seat asks for a leader) is a candidate for the seat, when the
  other seat has a candidate too, and takes the relationship's vote before the types settle. Until now only a name that
  already carried the seat's own type did. Names compete by the weight of their own evidence, the nearest of equals
  first. A name that settles any type, or shows another sub-type of the same parent, takes no vote. What a vote settles
  does not change: alone it says no more than its declared weight against the type's floor. To let a detector's reading
  of the parent count for a sub-type as well, declare `evidence_weights.spacy.subtype_prior`.
- **A contradictor lowers the readings it speaks of, and no other.** A word in `relationships.<REL>.contradictors`
  lowered every reading of its sentence, so a true edge beside a false one was lost with it. It now counts against a
  reading where the parse puts it among the words that join the reading's names, or hangs it on one of them. It does not
  count where it describes a name ("Pellam Corporation, a neighbour, sells the Marrow Engine"), where the reading stands
  inside what it is said of ("reports noise by our products, including the Quellor Suite" speaks against the
  claimant's edge and not against ours), or in a statement joined on by "and". A reading that names several words of its
  own needs one of them clear. The rule is the same for every relationship. In a flow that does not parse, and where a
  sentence holds fewer than two of the reading's parts, a contradictor in the sentence counts as before.
- **On the fan-out flows the generic-word sieve judges every edge.** A word in
  `precision.generic_endpoint_sieve.generic_noun_lexicon` was refused as an endpoint on the discovery flows and could be
  admitted on the fan-out ones, where only the edges an anchor forms were judged: an edge from the relation model, a cue
  or a possessive skipped the sieve. `bind_relationships` now removes such an edge, with the same reason code. The
  citation-shape sieve still judges only the anchor's edges there.
- **The possessive's look from the possessed side asks for a name.** The look from the possessor's side has always
  refused a possessed word that is not written as a name; the look from the other side did not, so "X's revenue" could
  give X `offers` revenue where "Revenue" was a candidate elsewhere in the document. Both looks now make the same test of
  the possessed span's first word. A product written in lower case after its maker's possessive ("X's zumetrol") is not
  read by either look.
- **A document date that cannot be compared is refused** before any model loads. It is `YYYY`, `YYYY-MM`, `YYYY-MM-DD`, or a
  date and time with its time zone. Until now any text was taken, and a tense could be read against it.
- **A contrast phrase denies the words it introduces, and nothing else.** The phrases are
  `precision.licensing_cue.inversion_cues` ("rather than", "instead of", "without"); the words one introduces are read
  from the sentence's parse. A reading whose parts (its two names and its relationship word) stand on both sides of them
  is worth 0, whichever producer formed it; a reading that names no word of its own, a relation model's, is read with
  the declared word that stands between its names. A reading wholly inside a contrast, or wholly outside, is untouched;
  "its" inside stands for the subject of the statement. So "acquired Harvell Corporation instead of Pellam Corporation"
  gives one purchase, and "divested, instead of acquired, Harvell Corporation" the sale and no purchase. The ledger says
  what was denied and by which phrase (`precision_lever`, reason code `contrast_denied`). Until now a phrase within
  `cue_window_tokens` before a trigger word cost that word its licence, whatever it introduced, and a relation model's
  reading was never asked. A flow that does not parse reads no contrast, and its ledger says so (`contrast_unread`).
- **Every reading of a relationship is judged on its own evidence.** A reading is worth its confidence (times its
  producer's weight on a summed floor) less what speaks against that reading, never below 0. On a floor per source each
  reading meets its own source's floor, and the edge stands if any of them reaches it; on a summed floor each producer
  adds its best reading. Every edge, on both kinds of floor, shows the reading worth most of those that hold it up:
  `confidence`, `evidence_source`, `producer` and rule provenance are that reading's, copied whole. Two readings never
  combine into a confidence. Each record in `formations` now also says its `worth`, what was taken off (`against`) and
  whether it `stands`. `confidence`, `against` and `worth` stay three separate fields; `worth` is the number a consumer
  should threshold and sort on.
- **Nothing takes another reading's place.** An anchor, a possessive, a compound or a master's name that met a relation
  model's edge for the same fact replaced it, and one refusal then removed both. Each now forms its own edge, meets the
  gates on its own evidence, and the two become one edge just before the floor (`provenance_dedupe`, reason code
  `one_edge_per_triple`; the supports add up). The refusal code `anchor_edge_over_proposal` and the key `superseded_by`
  on an edge are gone.
- **A lost licence costs the reading that lost it, in every flow.** `precision.licensing_cue` refused the edge at
  `sieve_relationships` and `bind_relationships`; it is now asked at `admit` of each reading a trigger word formed, at
  that word, and takes the setting's `weight` off its worth (blueprint schema 6.3.53; none declared: all of it). A
  relation model's reading, an LLM's, a possessive's and two types in one sentence have no licence to lose. A list
  member stands where its list's header stands (`list_cue_at` on its record), in the header's clause and sentence. The
  fan-out flows read the licence of every trigger's edge, not only the binder's.
- **The clause licence is asked of every reading but the anchor's own**, not of a relation model's only, and takes
  `formation.clause_licence_weight` off (none declared: all of it). Its reason codes are `agent_unlicensed` and
  `object_in_relative_clause`, as `applied` events of `clause_licence`.
- **A contradictor and a sentence distance lower the readings they reach.** The contradictor is looked for in the
  sentences a reading's support stands in, and the distance is that reading's own. The edge keeps the confidence that
  was read; the lowered number is the record's `worth`.
- `relationship_sources.kind_of` and `KIND_OF_SOURCE` are removed; `is_proposal` says whether a model or an LLM asserted
  the edge. The ledger's `shadow_worth` record is gone: admission applies what it described.
- **The main entity fills only a seat the text leaves empty; it never turns a pair.** Where a relationship's two seats
  want one type, `relationships.<REL>.protagonist_role` used to turn any pair the main entity was a side of: the relation
  model's proposals on every flow that runs one, and the anchors' pairs of a relationship without a weighted seat choice.
  With `protagonist_role: object`, a filer that is itself a subsidiary came out as its parent's parent ("Orvik
  Corporation's parent, Larkspan Corporation" gave Larkspan is_subsidiary_of Orvik with Orvik as the main entity). The
  schema has said since 6.3.16 that the role seats the main entity "only in an EMPTY seat"; now every step does that. A
  pair with both ends written (a name, or a word for the main entity such as "our" or "the Company") keeps the order its
  own evidence gives: the anchor's `bind`, the parse, the weighted choice, reading order, or the model's order. The role
  still names the seat the main entity takes where the text writes nobody (an agentless nominal, "a wholly owned
  subsidiary" with no owner; under a weighted seat choice, at the bundle's `filer_unwritten` weight), and claim
  precedence still reads it. The relation-model steps write no
  `endpoint_direction` event any more; reason codes `protagonist_role`, `protagonist_role_kept` and
  `direction_one_side_protagonist_role` are gone. The cost: where the model reads a pair backwards and no anchor states
  its direction, the role no longer turns it back.
- **A relation model's proposal that reverses a bound anchor is refused.** Where an anchor's `bind` seated a pair, a
  proposal of the same pair the other way round from the same sentence is refused at `admit` (`endpoint_direction`,
  reason `model_proposal_reverses_bound_anchor`), as one that reverses a written nominal already was. "Rather than a
  rival, Castrel Corporation is a subsidiary of Darvale Corporation" gave both directions. An anchor without a `bind`
  refuses nothing, nor does one that a contrast denies, or whose trigger word lost its licence and is worth 0 for it.
- **Breaking for bundles: two edge producers have their own names (blueprint schema 6.3.52).** `construction` is an
  edge read off how two names are written together (a possessive, a name written as another's modifier, a maker inside
  its product's name), stamped `anchor` before; `agentic_proposal` is an edge an LLM asserted, stamped
  `model_proposal` before. A per-source `confidence_floor` map and an `evidence_weights` map must each name them: a
  bundle without the two cells is refused at load, naming them. Given the `anchor` and `model_proposal` values, no edge
  appears or disappears. On a summed floor an edge that a declared word and a construction both state now adds two producers, not
  one. No bundle the blueprint ships declares a summed floor on a relationship with a construction.
- **A confidence never falls below 0, and an edge that spends all of its own clears no floor.** What a contradictor or
  a sentence distance takes off stops at 0, on a floor per source and in a summed mass; an edge taken to 0 is refused
  even at a floor of 0.0, where it was compared as 0 >= 0. An edge whose confidence is 0 with nothing against it is
  compared as before.
- An edge's quoted sentence, its offsets and its direction are those of the first reading of the text (of the first
  proposal where nothing read it), whichever reading is in front.
- **A confidence nobody stated is null.** An officer-table row carried 0.0 and an LLM's assertion 1.0 (marked
  uncalibrated); both now carry `confidence: null` with `confidence_basis: undeclared`. A summed floor weighs one at
  1.0; on a floor per source each stands where it stood (a table row on a floor of 0.0 only, an LLM's assertion on any).
- `precision.licensing_cue.per_predicate_cues` is no longer read: no schema declared it, and the cues are the
  relationship's own anchors.
- **The wiring check covers a long document.** The lorem bed gains LD01 (five plain statements among ninety other names)
  and SC01 (a name born by `claim_spans`), with baselines on `lorem_deep` and `lorem_fan_out`; every older passage holds
  about ten names at most, so no limit on a document's names could show. The blueprint's fan-out flows drop
  `birth_slugs.policy.top_k: 50`, and `fan_out_deep` runs `enrich_relation_model` after `claim_spans`. On the 261 older
  passages no baseline moves, on either flow. On long documents expect many more fan-out relationships, false ones among
  them, and a slower run. No engine behaviour changes.
- `birth_slugs.policy.top_k` stays as an optional setting with no default: absent, no name is dropped for the length of
  the document. Its description now says so, and what a value costs on a long document.
- **A name never ends on a possessive clitic, on every flow.** One rule (`_name_without_clitic`, reading the pack's
  `possessive_clitics`) strips a trailing "'s" / "'" from a surface before it is born, on discovery's detections and
  on the fan-out flow's proper-noun births (`birth_slugs`, `_proper_births_whole`), which kept it: "Orvik
  Corporation's chief" bore "Orvik Corporation's", keyed as the plural "orvik corporations", so the legal form never
  typed it and nothing seated it. A bare clitic, or a remainder ending in neither a letter, digit nor ".", is kept.
  The apostrophes a fan-out name may carry are now the pack's too, so "Marrick’s Corporation" with a curly apostrophe
  is born as one name; before, the curly one broke it. The fan-out ledger records the strip
  (`birth_slugs` / `keyword_capture`, reason code `possessive_clitic_stripped`).
- **How an apostrophe is typed changes nothing, on every flow.** The local models (the spaCy parse and names, GLiNER,
  the relation model, the entailment model) read a possessive with a curly apostrophe as another sentence than the
  same one with a straight apostrophe, and named other things in it. They now read one form (`as_read`; one character for
  one, so every offset stands), and the pack says which: a possessive clitic is read in the first form
  `possessive_clitics` lists with its letters, any other apostrophe as the pack's first. A pack may list the clitic in
  capitals too, under another first form: the parser model names a sentence in capitals much better with ’S than with
  'S, and one in mixed case better with 's than with ’s. A clitic listed in capitals is then one to every rule here
  ("ORVIK CORPORATION'S" names Orvik Corporation); one in a case the pack does not list is read as written. Every
  surface, offset, evidence span and field keeps the characters of the text (`as_written`).
- **A capitals run ends where a quotation does.** The mark that closes ‘...’ is the curly apostrophe, and that of
  '...' the straight one, so a run went on through it and "the ‘Opal Engine’ and Quenby Suite" bore one name. A mark
  closes a quotation when one is open (`ParserFacts.quotations`); with none open it is an apostrophe, so "Brisk
  Holdings’ Quenby Suite" and "Marrick’s Corporation" are read as before.
- **One rule cuts a name at a possessive inside it, on both flows.** `_split_named_parts`, which discovery's
  detections pass, now judges the fan-out flow's capitals runs too, once the entity models have read the sentence and
  before their votes are placed (`evidence_model_ner`; the births come before any model has read the text). On both
  flows a name is cut at a possessive when the words after it are named elsewhere in the same text. No model read a
  capitals run, so there the readings inside it are asked too, at each possessive: a reading that spans it keeps the
  name whole ("Yesterday Corrin's Marine Group", where a model reads "Corrin's Marine Group"); with none, the run is
  cut where the rest of it is read as a name ("Orvik Corporation's Quenby Suite"), or where one reading ends at the
  possessive and another begins after it ("Orvik Corporation's President Vera Lisk"). A bare legal form is no name, so
  "Marrick's Corporation" is one. The run's declared main entity is one name wherever a run writes it. The same rule
  cuts a run joining two names by a list connector. Each name joins the candidate of its identity or is born past the
  birth gate discovery's detections pass, with its keyword evidence. A master-data name that owns a possessive
  ("Marrick's") is not cut at it; an embedded-master host stays whole. Ledger: `evidence_model_ner` / `model_detection`, reason code
  `run_split_at_named_parts`.
- **A possessive inside a name may follow an abbreviation's period, on every flow** ("Pellen Inc.'s Quenby Suite",
  "Pellen S.A.'s Quenby Suite"), and may be the apostrophe alone after the clitic's own letter ("Brisk Holdings'
  Quenby Suite"). It was read as a whole clitic after a letter or digit only, so such a name was never cut there. The
  pattern reads the period and the pack's `possessive_clitics`; no legal form is named in it.
- **Naming work grows with the sentence.** Each cut judged every name and every model reading of the sentence again,
  and the declared names were looked for in every stretch of a run. A run's parts alone are judged again, against the
  sentence's readings indexed once, and a run written inside another is not judged twice. The names are the same; a
  name written twice in one run is now recorded where each was cut, not both at the first. A declaration's legal
  forms are read once, not again for each surface of each pair (`surface/bounds.py`).
- **The fan-out binder seats a pair by the weighted seat choice**, where the relationship arms it (its own
  `seat_choice` block or the one in `relationship_defaults`), its two seats take the same types and the verb frame
  names no seat (a noun or copular anchor: "X's wholly owned subsidiary is Y"), on whichever side of the anchor the
  pair stands. The choice reads the inputs discovery's trigger passes it: position, the verb-frame syntax with
  `formation.possessor_seat` and the `anchor_*_seat` votes, list groups, types on independent evidence, a mention at
  the length it is written ("our", "we"), the subject gate and the clause licence against a subject, the unwritten
  filer, the candidates of a declared anchor window and the relationship's pair signals. Every pair it forms is an
  edge at that pair's own confidence, as on discovery's trigger ("X's competitors include Y and Z" is X with Y, X with
  Z and Y with Z where the relationship weighs co-members); an undirected pair is one edge. Before, the last candidate
  before the anchor was the subject and the first after it the object, at the relationship's flat `signal_strength`,
  so "X's wholly owned subsidiary is Y" formed X -> Y. Each further member of a list (`formation.enumeration`) carries
  its own pair's confidence, and a member with no pair forms no edge (reason code `seat_choice_no_pair`). Where the
  choice forms no pair, no edge forms ("X's subsidiaries include Y" formed X -> Y). The choice is recorded
  (`bind_relationships` / `seat_choice`, site `fan_out_binder`).
- **An entity holds one side of an undirected pair, on both flows.** In "X's competitors include Y" the possessor X
  speaks for either seat, so it led both, and Y was dropped from the pair by the entity it pairs with: the weighted
  choice formed no pair. X now holds the side it is stronger on and does not compete for the other. A list still pairs
  within itself, and a directed relationship is unchanged.
- **One edge per triple after a late alias, on both flows.** An edge formed under a short name ("Orvik") that resolved
  to the full one afterwards stood beside the edge already formed under the full name, and the output held the triple
  twice. `admit` now makes them one on the terms they would have met on when formed: an anchor's edge supersedes a
  model proposal, any other two are one edge with the stronger confidence, both supports and every producer (reason
  code `endpoints_became_one_triple`).
- **The main entity is an ordinary candidate of the fan-out binder where the weighted choice is armed.**
  `protagonist_role` no longer seats it first there, ahead of the parse. So a verb frame that names a seat now decides
  for the main entity too: with `protagonist_role: subject`, "Castrel Corporation acquired <main entity>" formed main
  entity -> Castrel Corporation and now forms Castrel Corporation -> main entity. Two readings do not use the weighted
  choice yet and still differ from discovery's: a verb frame that names one seat fills the other by reading order, and
  so does a hit with fewer than two candidates in the anchor's sentence. A relationship that arms no weighted choice
  binds as before. A main entity that merely stands in the sentence is no longer made a side of the relationship: with
  `protagonist_role: object`, "<main entity> is a subsidiary of Y" formed Y is_subsidiary_of <main entity>. A cue noun
  written straight before the name it introduces ("X's subsidiary Y") casts no vote for Y, so there the anchor forms
  no edge, as on discovery's trigger. fan_out_deep has the edge from the relationship model's proposal;
  fan_out_balanced and fan_out_rapid have no relationship model, so there the edge a main entity's `protagonist_role`
  used to give ("the Company's subsidiary Y", "the Company's subsidiaries include Y") is lost.
  A pronoun subject has the same effect: in "The Company said it acquired Y" the parse names "it" as the acquirer, "it"
  is no candidate, and the main entity no longer fills the seat (reason `role_without_candidate`). fan_out_balanced and
  fan_out_rapid form no edge there; fan_out_deep has it from the relationship model, but "After it acquired Y, the
  Company opened a plant" is lost on all three. The old rule was a guess: it also formed main entity
  acquired Z from "The Company said Z acquired Y" and from "Z said it acquired Y from the Company", which no longer
  form.
- **An anchor's edge keeps the stronger confidence of the proposal it supersedes, on both flows.** On a pair both the
  anchor and the relation model assert, the anchor's edge replaced the proposal and carried the anchor's number alone,
  so a true edge the model proposed at 0.99 came out at 0.3 to 0.5. It now carries the higher of the two, as an edge
  discovery's trigger corroborates does. It is still the anchor's edge, judged on `confidence_floor.anchor` at the
  anchor's own number, so no edge is added or removed. The model's number is kept where the model is wrong too: a
  false edge both assert now shows it (seen on a negated statement, on "Neither X nor Y" and on "X's competitors are
  represented by Y").
- **An anchor edge below its own floor no longer takes the model's proposal with it, on both flows.** On a pair both
  assert, the anchor's edge supersedes the proposal only while it stands; one that the relationship's
  `confidence_floor.anchor` will refuse, at the confidence that floor judges (after a contradictor's and the sentence
  distance's reductions), leaves the proposal to be judged on `confidence_floor.model_proposal` (reason code
  `superseding_edge_below_floor`). Before, both were lost.
- **A possessive seat vote counts only for its trigger.** The `possessive` signal is cast by the possessor of what the
  cue is about: a word of the cue ("X's subsidiary"), the noun a cue word modifies ("X's majority-owned unit"), or a
  role holder of the cue's own verb frame. A possessor of any other word casts nothing. Before, "Orvik Corporation's
  chief said Castrel Corporation is a subsidiary of Darvale Corporation." voted Orvik Corporation into the possessor
  seat and formed Castrel Corporation is_subsidiary_of Orvik Corporation.
- **EXPERIMENTAL: a lorem passage may run on a flow variant.** A passage's `flow_variant` names
  `flow/variants/<name>.FLOW.yaml` in the bed, run in place of the bed's flow; the variant's bytes enter the bed
  digests. A missing variant is refused at load.
- **The possessor's seat is the bundle's `formation.possessor_seat`, beside the possessive marker, everywhere a
  possessive is read** (schema 6.3.50). The possessive/attributive fixed point ("X's Y", "X Y", armed by
  `formation.possessive_is_rel_marker`) always seated the possessor as the subject. It now reads the declared seat:
  `subject` seats the possessor as the subject, `object` seats it as the object ("X's unit Y" forms
  Y -> relationship -> X), and the possessed takes the other seat; absent forms no fixed point. Discovery, seating,
  the admission gate and the verb frame's `possessive` signal read the same field. Declaring it arms nothing else:
  a relationship with a `seat_choice` block seats the construction through the weighted seat choice, as before, and
  one with none seats its members directly in the declared seats; before, it did so only with a `subject_coreference`
  type list, and always with the possessor as subject. A possessive fixed-point edge record's `fixed_point` now
  carries `possessor_seat`, the seat its possessor took (output JSON only; not in the canonical graph).
- **Who may be the possessor is one rule on both seats**, computed in one place and read by the load check,
  discovery, the look from the possessed side and the admission gate. A `formation.subject_coreference` type list
  limits the possessor on either seat, and must now be a subset of the types of the seat the possessor takes (the
  object types where `possessor_seat` is `object`; before, always the subject types, which on a person-to-company
  relation left the object seat with no possessor type). With no list, the possessor is any subject-seat type on the
  subject seat (as before) and only the resolved self-reference (the main entity) on the object seat, whichever side
  found it. A list outside the possessor seat's types, and an armed marker whose possessor set is empty, are refused
  at load, naming the fields.
- **The possessive's gate runs before its votes.** A construction is judged by the same gate admission runs (each
  seat in its types; the possessed settling in its seat on its own evidence, relationship votes withheld) once its
  members exist and carry their own evidence, on both flows (the fan-out `claim_spans` step now runs a births pass,
  the at-birth evidence, then the votes pass, as the discover step does). A formation the gate refuses casts no area
  vote, asks the seat-scoped model nothing, writes no `applied` line and makes no claim (ledger
  `possessive_fixed_point` / `refused`, reason code `possessive_not_settled_in_seat`). Before, the votes were cast
  and the gate refused the edge later, which could leave the possessed mistyped ("Orvik Corporation's Quenby Suite"
  with a person-seat relation on the object seat typed the offering AMBIGUOUS). Admission still runs the gate on the
  final verdicts.
- **A refused formation leaves nothing, its births included.** A member the fixed point bore that no admitted
  construction holds is withdrawn at the end of the votes pass, with every marker it took: no entity, mention,
  support or edge (ledger `possessive_fixed_point` / `refused`, reason code `possessive_birth_withdrawn`). Before, it
  stayed `endpoint_only` and shipped when another producer seated it: "Halvern Corporation's Chairman Dana Quillon
  retired." gave the entity "Chairman Dana Quillon" and a `holds_position_at` edge from the refused `offers`
  construction's birth; now the output equals the marker off.
- **The votes pass reads the same master data on both flows.** Discovery reads possessives after the flow's
  `master_data_evidence` step, so its members carry their master-data evidence already (and a member the discover
  step bears is snapped at birth). Fan-out's `claim_spans` runs before that step: when the possessive marker is armed
  and no master-data step has run, it now snaps every candidate on the wire and every member it bore once, between its
  births pass and its votes pass, through the same master-data function, and the master-data step does not offer them
  again. So every reader in the votes pass (the gate, the possessor tests, the look from either side) sees the same
  master-typed members on both flows, in any sentence order: a possessor typed only by master data forms on both, and
  "A's B. B's C." forms B -> C in either order. The gate also reads a member born in the births pass (before, only
  candidates already on the wire, so a born possessed never passed). What is not the same is which constructions each
  flow finds: that is the mention layer's (fan-out can read "X's Y" as one name). With the marker armed, fan-out's
  ledger records the master-data snap under `claim_spans`. A fixed-point record's `possessed_born` is true for a
  member born in the births pass (it read false on fan-out). Tests: `tests/flow/test_possessive_gate_both_flows.py`
  and `tests/unit/test_possessive_seat_is_declared.py`.
- **Output changes from the gate, on discovery flows** (measured on invented sentences; fan-out is identical, the
  fixed point not forming there on them):
  - "Company's Person" with a subject-seat `offers` marker: the refused construction no longer votes the offering
    type onto the person, who types as a person where it read AMBIGUOUS ("Halvern Corporation's Vera Lisk joined the
    board of Brisk Corporation."). No relationship changes.
  - A titled possessed ("Halvern Corporation's Chairman Dana Quillon retired."): the titled duplicate and its edge
    are withdrawn; the untitled person and its edge stay.
  - With a `holds_position_at` marker on either seat ("Chief Scientist Vera Lisk joined Orvik Corporation."): Vera
    Lisk, typed only by the refused construction's own votes, is no longer an entity; the output equals the marker
    off.
  - On the object seat with no list, only the main entity possesses: person possessors ("Orrin Arland's Darvale
    Corporation") form nothing, and the registrant's possessive forms the declared edge.
- **`formation.possessor_seat` is checked at load, and `seat_choice.possessive_seat` is retired.** A value outside
  `subject | object` is refused, naming the legal values. A relationship that sets
  `formation.possessive_is_rel_marker: true` with no seat is refused, naming both fields; before, such a bundle loaded
  and its possessor always took the subject seat. `seat_choice.possessive_seat` (on `relationship_defaults` or a
  relationship), which seated only the verb frame's `possessive` signal, is refused with a message naming the new
  field; a bundle moves its `subject` or `object` there and drops `none`, which is now no declaration.
- The wiring check's baselines are re-recorded for kgspin-blueprint's lorem bed at schema 6.3.50 (the pin moves with
  it). The bed's `offers` and `advises`, which arm the marker, declare `formation.possessor_seat: subject` and no
  `seat_choice` block, so they seat directly, as before. One existing passage moves: GS0184 no longer admits "Chief
  Scientist" (a titled fragment the refused construction's votes typed). New passages PS01-PS05 cover the setting: a
  true subject-seat edge (PS01, and PS04, a possessive inside an `offers` verb frame), the object seat on a bed variant
  (PS02: the construction's edge replaces the relation model's proposal of the same edge, the licensing-cue window
  armed on `holds_position_at` removes the construction's edge, and the model's proposal is admitted as itself; see
  Fixed), the marker off forming nothing on a bed variant
  (PS03, tagged at the marker only), and a refused construction's birth withdrawn (PS05: "Orvik Corporation's
  Chairman Dana Quillon retired this spring." admits no titled duplicate and keeps the person's `holds_position_at`
  edge; the bed's flow is a discovery flow, and on fan-out the fixed point forms no construction on it, so fan-out's
  withdrawal is witnessed by the synthetic tests only). `meta.json` names 174 passages. The `possessive_seat` entry
  leaves `field-coverage-known-gaps.json`.

### Fixed

- **A relationship's date, amount and tense are read from the verb that states it.** In "A paid $5 million in 2021 to B, which it
  acquired in 2019" they were read from "paid", the verb between the two names: the acquisition got the date 2021 and the amount
  $5 million. Now the relationship's own cues in the sentence say which verb states it. Where that verb stands in a relative
  clause on one of the names, whose pronouns stand for the two, the values are read there: 2019, and no amount. Where no verb can
  be tied to the relationship, no value is written. The mentions record names the same verb. `docs/relationship-fields.md` has
  the rule and its limits.
- **A possessive whose cue votes on its names no longer stops a fan-out run.** Where a relationship arms
  `formation.possessive_is_rel_marker` and one of its anchors `bind.role_types`, the step `claim_spans` casts the same votes on
  the two names as the discovery flows' step does. Its registry entry did not name the `role_vote`, so the run ended with a
  `ContractBreach`. The entry names it now.
- **`reading_order_first_seat: none` holds on the fan-out flows where the parse fills one seat.** In "Last week, acquired B and
  C" the parse makes B the object, both names stand behind the cue, and the binder gave the empty subject to C: a weak
  "C acquired B". The schema says of `none` that no edge is formed where every candidate stands on one side of the
  anchor, and that is now read to hold there too, as on the discovery flows. With `subject` or `object`, and for an undirected
  relationship, nothing changes.
- **Two denials of which one stands inside the other state the fact.** "It is not true that Orvik never acquired Harvell" was
  read as one denial, because every negation word of a statement counted once together. Now each verb they negate counts, as
  a listed denying verb ("failed to") always did, and an even count denies nothing. Two negation words on one verb, or on
  verbs joined side by side ("did not and never will acquire"), are still one denial, and so is a mark on a name beside the
  verb's ("did not acquire Pellam, not even Harvell"). "It is not true that Orvik did not fail to acquire Harvell" has three
  and is denied; it was read as a fact.
- **`protagonist_role: either` seats the main entity.** The schema allows the value and the engine read it as `none`. Now, in
  "Halden Corporation filed the plan. Last week, acquired Orvik Corporation." the main entity takes the empty subject, and in
  "Last week, Orvik Corporation acquired." the empty object: whichever one seat the sentence leaves open. Where both are
  written or neither is, nothing is added, nor in a passive sentence that names no agent. An officer table's rows and
  `formation.claim_precedence` read the value too.
- **The fan-out flows fill an empty seat as the discovery flows do.** Their binder asked the weighted seat choice, where an
  unwritten main entity competes (`seat_choice.weights.filer_unwritten`), only after its own rule: with seats of two types it
  refused the sentence before that ("can only fill both seats with the same candidate"), and with seats of one type it gave
  the empty subject of "acquired B and C" to B or C. Now a seat that is empty is offered to the main entity first. A name
  whose type is not settled does not hold a seat against it. A relationship with no `seat_choice` reads as before.
- **The main entity's type is asked of the seat it takes**, not always of the subject's. With `protagonist_role: object` and
  seats of two types ("Anna Lorre was appointed controller." says the post is at the main entity) it never took its seat.
- **A name takes no seat of a type beside its own.** In the fan-out binder a name settled in one type of a family could take
  the seat of another type of that family, if it carried any evidence for it. Only the family's head reaches the types below
  it, and they it: a person may still fill a leader's seat, and a leader a person's.
- **A list ends with the member its first joining word brings in.** In "A vies with B, C and D, and E opened the doors" the
  second "and" was read as one more joint of the list, so E became a rival, and took part in the vote on the type of B, C
  and D. The comma and the words of the bundle's `list_delimiters` were read as the same thing; now the item behind the
  first of its words is the list's last. A joining word inside a name the engine has whole ("Norrick Foundry and Steel Works")
  ends nothing. It holds for every list the engine's list reader finds: under a cue, an anchor or a colon, on rows, or under
  none of these. The cost is a list with two joining words, "B and C and D" (see `KNOWN_LIMITATIONS.md`).
- **A noun in apposition opens no list.** In "Halden Corporation, the Orvik Corporation subsidiary, opened a plant" the comma
  was read as the comma of a list, so "is a subsidiary of" was refused between the two. Where the parse has a common noun in
  apposition with the first name, and the second name belongs to that noun, the pair is now judged like any other. Names in
  a list, and names that follow such a noun in a list ("Halden Corporation, a tools maker, Orvik Corporation and ..."), are
  still members of it.
- **A title makes no second person of a possessed name.** With `possessive_is_rel_marker` on, "Halden Corporation's Chairman
  Anna Lorre" gave "Anna Lorre" and "Chairman Anna Lorre", each with the post. The person already found behind the title is
  now the one the construction names. A type that keeps titles in its names (`surface_policy: whole`) is read as before.
- **People behind titles are cut apart on the fan-out flows.** "Chairman Boris Tannek and Chairman Anna Lorre of Halden
  Corporation" was cut into "Boris Tannek and Chairman Anna" and "Lorre of Halden Corporation": the models read each name
  without its title, so the run was not seen to hold two names. A declared title in front is now passed, and behind one the
  run is also cut at a name connective such as "of", under the same test: a name read on each side and none across.
- **Every name of a list is found on the fan-out flows.** "Boris Tannek and Anna Lorre" is one run of capitals, and only its
  last name was a candidate: the first was lost unless the text also wrote it alone. The run is now cut at a connector word
  where the models read a name on each side of it and none across it. A name the models read whole ("Kelmouth School of
  Mines and Forestry"), one whose first part they read only in part ("Duke of Halden and Orvik") and the declared main
  entity stay whole.
- **An ampersand between two legal names parts them.** "Halden Corporation & Morvane Corporation" was one company; it is two
  on every flow. On the discovery flows a reading no longer grows across an ampersand into a piece of a longer name: of
  "Pia Dunlin & Boris Tannek" both people are found. Where a side ends in no legal form the name stays whole
  ("Brask & Harvell Corporation").
- **The name behind a capitalised post is found where "of the" stands between.** From "Director of Halden Works" the fan-out
  flows took "Halden Works" as a candidate; from "Deputy Governor of the Halden Works" they took nothing, as the words
  after "of" open with "the". Every connective there is now passed, so "Halden Works and the Morvane Mills" gives both too.
- **The declared main entity is found behind a title.** Where a type keeps titles in its names (`surface_policy: whole`),
  the text's "Dr. Halvor Quenby" was not matched with the declared "Halvor Quenby": a declared alias ("Quenby") took the
  seat on a bare word that was often refused, and with no alias the run was refused although the text writes the name. The main name now also
  matches a candidate that is that name behind a declared honorific or office title, and a candidate that is the main
  name outranks one that is only an alias, on every flow. An alias is still compared with the name as written only. The
  `protagonist_resolution` event has the new match basis `untitled`.
- The wiring check hands a passage's `main_entity_aliases` to the extractor.
- **A person beside a title keeps its relationships on a flow with no name detector.** "Chairman <Name>'s <Company>": a
  name beside a title that the name detector (GLiNER) did not name is taken for a piece of the title
  (`structural_token_title_fragment`) and its edges are refused. The rule now runs only where the flow runs that
  detector; `discovery_rapid`, `discovery_balanced` and `fan_out_rapid` do not, and refused such a person every time.
- **A type's `surface_policy` decides what comes off its names, on every flow, and the engine has no value of its own.**
  Only `core` takes a title off; what the setting does to a compound name is said above.
  Before, the discovery flows split a compound and took a title off as if `core` were declared, and took a title off
  under every value.
- **`surface_policy: core` is read on the fan-out flows for a person's title.** "Chairman <Given> <Surname>" and
  "Dr. <Given> <Surname>" are named "<Given> <Surname>", as on the discovery flows. The written form is an alias, the
  title an attribute (`role_title`, `honorific`) and a vote, and a model's reading of the written form counts for the
  name. A name written with and without its title is one entity. One word behind a title keeps the title.
- **A title seats the name it is written with on the fan-out flows.** In "Chairman <Name>, President <Name> and Director
  <Name>" beside one company, each title is a trigger of the position. Where the two seats want different types, every
  trigger took the heaviest name of the sentence, and of equals the first, so one name held all three positions and the
  others none. A trigger that is part of a name's written form (`titled_forms`) now seats that name.
- **The language pack decides whether a title taken off a name votes as an anchor.** A title declared
  `position: adjacent` cast its anchor vote as it came off the name, even where the pack asks for name evidence
  (`office_titles_adjacency_requires`) and the anchor step refused it. Only the anchor step casts that vote now. The
  title's keyword vote stays, and so does the vote of an honorific, which is not read beside a name.
- **On a flow with no name detector, spaCy's person reading is name evidence for a title.** Where the pack asks for name
  evidence before an office title types the name beside it (`office_titles_adjacency_requires`), only the name detector's
  (GLiNER's) reading counted, so on `discovery_rapid`, `discovery_balanced` and `fan_out_rapid` a title could type
  nobody but a surname or name cell the layout vouched for: "<Company> is led by President <Name>." gave no leader. There a
  name that spaCy reads as a person now counts, and so does a later mention by surname. The cost: a phrase spaCy wrongly reads
  as a person beside a title word becomes a leader. Flows that run the detector read as before.
- **A common word that the text itself types keeps its master record.** The null prior (`identity_resolution.null_prior`)
  asks whether the name is already read as the record's type. It asked for a settled type, and nothing has settled when
  master data is read, so the answer was always "no". It now reads the name's own evidence against the type's
  `confidence_floor`.
- **The ledger no longer says that an object seated by its role with no vote cast on it receives evidence.**
- **A name written with a comma before its legal form is one name on the fan-out flows** ("Tarnoq Systems, Inc."). A
  capitals run ended at every comma, so the name lost its legal form, its type evidence and most of its relationships,
  and the form could open a name of its own ("Inc. and Pravik Corporation"). A run now crosses a comma when what follows
  is a declared legal form (`linguistic.corporate_legal_forms`, the longest that fits), and ends on it. The form stays
  with the next name when it opens one ("Orvik, AG Brisk"). Once the models have read the sentence, the readings at
  that comma decide: one of a type that declares the legal forms as an anchor keeps the name whole; without one, a
  reading that ends at the comma keeps its own name ("Dana Quillon, PC", a person whose letters are also a form), and
  a comma no reading reaches ends the name ("<Place>, CO"). A bundle where no type declares the forms reads the name
  whole when a reading crosses the comma. Known limits: a model that reads a place, or the words before a name, as one
  company keeps the state or those words in the name ("Pellen of Denver, CO", "In Orvane, Trust Corporation"); and a
  company every model reads as a person up to the comma still loses its form, which shows most on `fan_out_rapid`: it
  reads names with one model. When a firm in the same text carries a person's name ("Dana Quillon" and "Dana Quillon,
  Inc."), the person's relationship can be lost, as it already was without the comma. Names that were split hid some
  wrong relationships that now appear, mostly deals that were called off and are read as done.
- **A negated relationship is refused when an endpoint has no recorded span.** The gate looked at recorded spans only,
  and passed what it could not place; the binder places a name by its written words. Both now do, and an edge that
  still cannot be placed is refused when every anchor of its predicate in its evidence is negated. Known limit: a cue
  counts whatever stands between it and the anchor, so "X not only acquired Y but also ..." and "X, though not
  profitable, acquired Y" are read as denials. They always were when alone in a text; they now are beside other
  sentences too.
- **A declared value that cannot be read is refused when the bundle loads**, with its key named. A negation `window` or
  `position` the reader cannot use, a cue longer than its window, and a cue that is empty or no text switched the
  negation off; an unknown `seat_choice` key or signal, a negative weight, a bad closed value or a block that is no
  mapping stopped the run at first use, and a weight that is no number was used; an unknown key or value of an anchor,
  keyword, stoplist or suppress entry (`match`, `case`, `position`, ...) was read as the default; a
  `confidence_floor` or `dominance_ratio` written as text was taken. Each is now refused at load, and so is every value
  a type's or a relationship's view refuses. This includes two negation windows the schema allows: `window: 0`, and
  `window: 1` with a cue of two words such as "no longer". A bare string (`ontology.suppress`, whose entry was dropped, or an entry's
  `tokens`) is read as one token.
- **A legal form of several words is stripped whole.** Only the last word was compared, so "Orvane Limited Liability
  Company" and "Orvane" were two companies. Every reader now matches the declared form whole, by its one key. Such a
  name now meets the clause rules that already held for "Orvane Corp", so a later sentence with its short form can lose
  an edge on the discovery flows as it does there.
- **Master records that share a surface name none of them.** The first in the file decided the type. Now the type they
  all agree on is evidence, at the lowest confidence among them, and no record is named; where they differ there is
  none (ledger `master_data_match`, reason code `ambiguous_surface`).
- **A relationship the model proposes from several sentences stands on its best one.** The first was kept, so a weak
  first sentence, or one that denies the relationship, lost an edge a later sentence states. The sentence with the
  highest score is now kept; one whose every anchor of the predicate is negated comes last. Inside a sentence the first
  proposal of a pair still speaks for it.
- **A capital dotted I (U+0130) moves no offset.** Its lower case is two characters, so an anchor after it was looked up
  at the wrong place and its edge was weakened or lost. Text is now lowered one character for one.
- **The period of an abbreviated name does not end the clause of a colon list or a copula** ("Rivals of Orvane Corp.
  are: ..."); the pack's `abbreviations` say which words those are.
- **`case: sensitive` is read on an anchor beside the name** (`position: adjacent`), on the line under it and in its
  table row, as it already was inside the name.
- **A title beside any spelling of a name is evidence about it.** With "Orvik Corporation" and "ORVIK CORPORATION, warden"
  in one text, the mention spelled otherwise than the candidate was skipped.
- **An undirected edge written in its canonical order keeps each end's own span and sentence** (`seat_spans`, the
  sentence indexes); only the endpoints were exchanged.
- **Agentic replies.** The JSON object is read with prose around it, braces included, unless that prose opens an object
  with a quoted key of its own before the reply (`{"entities": ...}`). A name the model gives two
  types is the one it claims most often, and on a tie the one it gave it in a relationship; the first was kept and
  could refuse the relationship. A repeated relationship keeps the quote that stands in the text. A name's position is
  one where it is a whole word. The consensus judge reads a quote given as `{quote, ...}`.
- **`run_extract.py` refuses a file that is not UTF-8**, by name and before a model loads; it replaced the letters it
  could not read. A byte-order mark is no longer part of the text.
- **The quickstart reports only the graphs its own run wrote**, and says when the run failed.
- **A superseded proposal is dropped only while its superseder stands.** When an anchor-sourced re-assertion (an
  anchor bind, the possessive fixed point and the other fixed points) meets its pair already proposed by the relation
  model, it forms its own edge and marks the proposal superseded, and admission drops the proposal. Admission now
  drops it only if the superseding edge is still on the wire. When a sieve removed that edge, the proposal is judged
  as itself and admitted on its own evidence (ledger `provenance_dedupe` / `no_op`, reason code
  `superseding_edge_removed`). Before, the pair was lost though no lever refused the proposal: "Orvik Corporation's
  Orrin Arland opened the annual meeting." with an object-seat possessive on `holds_position_at` lost the model's true
  Orrin Arland `holds_position_at` Orvik Corporation, because the construction's edge has no licensing cue in the
  clause. Test: `tests/unit/test_superseded_proposal_stands_when_its_superseder_falls.py`.
- **A keyword's `case` is read.** A keyword entry declaring `case: sensitive` now captures only where its token is
  written exactly as declared, in the name and in an appositive after it; before, it folded case like `insensitive`.
  `insensitive` (the default) and `positional` are unchanged.
- **A relationship's `seat_prior_seeding_floor` can exceed 1.** The floor is compared with the mass the agreeing
  families add up to, which can be above 1, so the loader now takes any finite number of 0 or more, as the bundle
  schema states; it refused values above 1.
- **Two ledger messages name what decided.** A seat that casts no relationship typing vote no longer blames the
  parse when no candidate on that side carried evidence for a type the seat admits (the parse is named only when it
  ran on candidates and wrote the role empty). An object seated by its role with no seat prior no longer reads "no
  prior weight declared" when a weight is declared: it says no prior was cast on that candidate. Messages only.
- **The verb frame's `possessive` signal names the field it reads.** Its description said the seat came from
  `formation.possessor_parent`; it comes from `formation.possessor_seat` (see above).
- **A declared reason code is always written.** A ledger event whose site declares a `reason_code` now always
  carries it; before, the code was left out whenever the message text held no digit, so rewording a message could
  drop it. Events that lacked a code for that reason now have one; nothing else in the ledger changes.

### Renamed

- **The engine-contract tests are now the wiring check.** One rename, with no aliases left behind:
  - module `kgspin_core.contract` -> `kgspin_core.wiring_check`, and its class `ContractReport` -> `WiringReport`;
  - command `python -m kgspin_core.contract coverage|lorem` -> `python -m kgspin_core.wiring_check coverage|lorem`;
  - folder `tests/contract/` -> `tests/wiring_check/` (its README, `blueprint.pin`, `field-coverage-known-gaps.json`
    and `baseline/`), and `tests/unit/test_contract_modules.py` -> `tests/unit/test_wiring_check_modules.py`;
  - CI job `engine-contract` -> `wiring-check`, and its artifact `engine-contract-reports` -> `wiring-check-reports`;
  - format ids `kgspin-contract-graph/1` -> `kgspin-wiring-graph/1` (every baseline file and `meta.json`, no other
    change to them), `kgspin-contract-report` -> `kgspin-wiring-report`, and `kgspin-contract-known-gaps/2` ->
    `kgspin-wiring-known-gaps/2`.
- The wiring check's accepted list is now refused when it is missing or not format `kgspin-wiring-known-gaps/2`
  (it was read as empty), and unit tests hold the shipped accepted list, baselines and blueprint pin to the paths
  and format ids the commands and CI read.

### Master growth

**Experimental.** This work lives on the `experimental` branch, not on `main`: it is not stable, its formats and
behaviour may change without notice, and it is proven together with the other features on this branch before any of it
is merged to `main`. It depends on the `experimental` branch of kgspin-interface, pinned by commit.

- **The binder program can grow the master list.** A step after the binding ladder decides names the ladder left
  unbound, per type, by growth settings read from their own file (`--growth-settings`, format
  `kgspin-growth-settings/1`, with a record per genre that replaces the base record): `off` changes nothing;
  `snap_only` binds a name to a master with an equal name or a close variant; `grow` also adds the variant as an
  alias, and makes a new master once the name has been seen in enough documents, genres and documents with the
  same maker, else holds it as evidence. The candidates come in a file (`--growth`), and `--genre-of-record` names
  the genre ids a document's genre and the settings' genre keys must be among. Every decision is recorded on the
  name's binding (`growth_decision`), and stdout gains a `growth` block with the writes, held rows and maker
  observations; nothing is written. One rule decides, in a fixed order: equal name, close variant (core, source
  or blended score, a fixed margin, makers that must agree when asked), then admission and hold; two names of one
  document that would share a master through a variant are left unbound. A maker with no master is unknown: it
  neither agrees nor conflicts and never counts as the same maker. `master_growth` is declared in the mechanism
  registry. See `docs/master-growth.md`.
- **`bind_with_source`** runs one document with growth fed by a candidate source object (the protocols of
  `kgspin_interface.candidate_source`); a source that can only look up is refused for `grow`
  (`source_lookup_only`). `kgspin_core.master_sources.InMemoryCandidateStore` is the in-memory reference source,
  and `python -m kgspin_core.growth_folder` runs growth over a folder of extracts with it. Its `apply` takes an
  optional `expected_state` and refuses an output decided against a state that is no longer current.
- **The binder program can ask a candidate source directly**: `python -m kgspin_core.master_binding --source
  <module>:<factory> --genre <genre id>` imports the module, calls the factory, and asks the object it returns for
  the candidates, as `bind_with_source` does, instead of reading a `--growth` file. The growth block names the
  source. The program still stores nothing. `kgspin_core.master_binding.plan_from_source` builds the same plan in
  Python without binding or storing. See `docs/master-data-hook.md`.
- **The binder program's output format is `kgspin-core-binder/4`.** The fingerprint adds `growth=on|off` and the
  growth settings' hash. Without `--growth` every other field is unchanged.
- **BREAKING: unknown keys are refused, with or without growth.** The binder's snapshot declaration and every level
  of the binding service mapping (`MasterBindingService.from_mapping`) refuse a key they do not read, naming it,
  instead of ignoring it. A caller that passes any other key now fails. The keys accepted:
  - declaration: read `schema`, `types`, `hierarchy`, `uncovered_condition`, `key_shapes`, `suffix_tiers`;
    carried `version`, `domain`, `provenance`, `name_alias_guards`;
  - service mapping, top level: `versions`, `policy`, `coverage`, `key_shapes`, `masters`;
  - `versions`: `snapshot_version`, `policy_version`, `coverage_version`, `master_version`;
  - `policy`: `safe`, `ambiguous`, `safe_suffixes`, `ambiguous_suffixes`, `suffix_tiers`; `policy.suffix_tiers`:
    `safe`, `ambiguous`, `safe_suffixes`, `ambiguous_suffixes`;
  - `coverage`: `types`, `hierarchy`, `uncovered_condition`; each `coverage.hierarchy[]`: `predicate`,
    `parent_seat`; each `coverage.types.<TYPE>`: `authorities`, `out_of_coverage`, `identity_attributes`; each
    `out_of_coverage[]`: `id`, `kind`, `predicates`, `tokens`, `to_authorities`, `requires_evidence`; each
    `identity_attributes[]`: `name`, `kind`, `tokens`;
  - `key_shapes`: `identity_kinds`, `name_alias_kinds`, `corroboration_kinds`, `structured_fields`,
    `short_alias_max_chars`, `adjacency_max_gap`; each `key_shapes.identity_kinds.<KIND>`: `zero_pad`,
    `requires_qualifier`.
  Master rows (`masters`) are not checked.
- Requires kgspin-interface 0.60.0.

### Relationship fields and the mentions record

**Experimental.** This work lives on the `experimental` branch, not on `main`: it is not stable, its formats and
behaviour may change without notice, and it is proven together with the other features on this branch before any of it
is merged to `main`. It depends on the `experimental` branch of kgspin-interface, pinned by commit.

- **The fields are read from the whole stating sentence, never from the cut evidence quote.** Producers cut an edge's
  `evidence` at 300 characters; the readers read that quote, so a value or an endpoint after the cut was not seen, a
  quote cut on a space was not located, and a quote two sentences share had no place. The stating sentence is now
  the whole layout sentence the edge was formed in, read from the document's text at that sentence's place (an edge
  formed across sentences reads the stretch its formation covers): the layout sentence its evidence opens, compared
  up to whitespace, that holds every endpoint the engine placed (of several, the one that does). The endpoints are
  read at the positions of the edge's `endpoint_provenance` record (each seat placed in the full sentence), not at
  `subject_span` / `object_span`, which lie inside the cut quote only. An edge with no such sentence carries no field and the run record says why (`fields_sentence_unlocated`, `fields_sentence_ambiguous`,
  `fields_sentence_synthetic` for a clause the layout pass wrote). The mentions record's edge verbs and the agentic
  request read the same sentence: the agentic entry point takes it from the deterministic run's record
  (`<doc>-ledger.jsonl`). The 300-character evidence itself is unchanged.
- **A participle that names a member is seen through; every other modifier participle stays a barrier.** A word of
  the field data's new `membership_participles` list ("including", "comprising") in a modifier role (the language
  pack's `clausal_modifier` or `preposition` labels; a conjunct is read in the role of the word it is conjoined to)
  whose own object is an endpoint is not the governing verb: "acquired several units in 2019, including X" reads 2019.
  The noun it hangs from is the member's group, and a value that reaches the relationship there is the group's
  ("reported revenue of $90 million in 2021, including X" gives no date). An edge through a see-through participle
  is a member's edge wherever the participle hangs: it reads only a single date and the tense that date gives,
  never an amount, a range or an open range ("acquired several units for $90 million in 2019, including X" gives X
  2019 only). A date in the member's own phrase replaces the group's ("including X in 2018" gives 2018); one refused
  there leaves the member undated. Every other modifier participle
  ("excluding", "following", "regarding", "acquiring", "declared") stays the governing verb as before, so nothing
  beyond it is read.
- **An amount may pass a price noun, and only as its price.** The amount's attachment walk may pass a noun of the
  new `price_nouns` list that hangs from one of the `relationship_prepositions`, when the amount stands inside the
  noun's phrase ("in a $40 million deal") or is linked to it by a `price_links` preposition ("for a purchase price
  of $40 million", "for total consideration of EUR 12.5 million"), and no `amount_rates` word hangs from it. An
  amount the parse hangs directly on a relationship word is the price only on a governing verb of the new
  `payment_verbs` list ("paid $40 million for X"). An amount right after an `amount_limits` phrase ("less than", "up
  to"), right before an `amount_limits_after` phrase ("or more", "or less") or right before an `amount_rates` phrase
  ("per share") is not written. Any other
  noun still stops the walk ("recorded an impairment charge of $8.9 million" gives no amount).
- **Verbs of several times sharing one complement give no tense.** "Who is, was or will be a member of X" and
  "acquired and will integrate X" state several times at once, so neither the future auxiliary nor a finite form is
  read as the relationship's tense. A past and a present joined as facts that both hold ("offered and still offers
  X") read present; joined by a word of the new `alternative_conjunctions` list ("was or is") they give none. Two
  dates joined by such a word ("in 2019 or 2020") give no date.
- **BREAKING (experimental):** the field data requires the `price_nouns`, `price_links`, `amount_limits`,
  `amount_limits_after`, `amount_rates`, `payment_verbs`, `membership_participles` and `alternative_conjunctions`
  lists; the runner's default data is kgspin-blueprint's
  `references/lexicon/relationship-fields-en-0.2.0`, and every field entry's `by` names it. `fillers.Grammar` takes
  `modifier_labels`, `conjunct_labels`, `noun_part_labels` and `subject_labels`; `fillers.frame_of` takes the
  see-through words; `fillers.attaches` takes the price words (`PriceWords`, with the payment verbs; `None` outside the amount
  reader); `fillers.Frame` carries `members` (`through_member`).
  `stamp.stamp_admitted` requires the layout's sentences (`layout=`, `layout_sentences`); `stamp.stating_sentence`
  takes the edge, the document text and those sentences and returns `(sentence or None, reason code)`.
- **Admitted relationships carry the fields their bundle declares** (schema 6.3.49 `relationships.<REL>.fields`:
  `when`, `tense`, `version`, `amount`, `title`). Deterministic readers read each edge's stating sentence and write
  entries `{field, value, raw, span, status, by, experimental}` under the edge's `fields`; nothing is written for a
  field the sentence does not state, and a value the interface's shapes refuse is kept `unparsed` with its text. One
  rule per field, every candidate found before any is kept (see `docs/relationship-fields.md`). The words,
  patterns, the thousands separator, the morphology feature name and the agentic request text are data, handed to
  the extractor as `--relationship-fields-data <dir>` (sha256-pinned manifest; a bundle that declares fields is
  refused without it); `title` reads the bundle's `office_titles`. `--document-date` gives
  the document's date, which a tense read only from dates needs: without it none is written.
- **The store document carries them.** `extract_document` writes each row's entries as its assertion's
  `typed_metadata` and the fact's roll-up (`build_fact_rollup`) as the fact's; it takes `document_time` and writes
  it on every fact.
- **The mentions record.** A bundle that switches on `mentions_record` gets one record per document
  (`<doc>-mentions.json`, the interface's `MentionsRecord`): the syntax model's spans with the kept labels, and the
  governing verb of every sentence that states an admitted edge. A record over an interface cap is refused whole
  (`mentions_over_cap`), never cut.
- **An agentic hook** (`kgspin_core.relationship_fields.agentic`): the request for one sentence, the parsing and
  checks of a producer's answer into the same entries (`by` names the producer), and an entry point that runs it
  over a lorem run. It calls no model unless a backend is named. A value is kept only when it is read from its own
  `raw` (the deterministic date and money readers, inside `raw`'s span), and `raw` may not hold both endpoints'
  names; replies with words around their JSON are read; `--backend-options` passes a JSON object to the backend.
- **An unreadable syntax model refuses, never crashes.** The fields and the mentions record are refused for the run
  with a recorded reason (`fields_parser_unavailable`, `mentions_parser_unavailable`).
- **A wrong value is worse than none.** A value attaches only when it reaches the relationship's frame without passing
  another verb, auxiliary or noun, not at an endpoint's own token (except the object's through a preposition), and
  with no other verb between it and the governing verb; a value reached through a preposition counts only when the
  preposition is one of the data's `relationship_prepositions` ("with $3 billion in assets" gives no amount). Two
  or more distinct values of one field on one edge write none (noted `ambiguous` in the run record). A title hanging
  from an endpoint is not the edge's. A past marker
  ("former", "formerly", "previously", "no longer") applies only within its own conjunct.
- **Tense is the relationship's state at the document's date.** A past verb form alone writes none ("joined" begins
  a role that holds); past comes from a past marker in the relationship's own clause or from its dates against the
  document date. Telling an event relationship from a state relationship needs a bundle fact that does not exist yet.
- **A title written directly before a name** ("Chairman A of B") is the edge's title when the relationship has no
  verb between the two names.
- **Only in a flow that parses.** Both read the flow's own parse: a new `Capability.parses` marks the capabilities
  whose rule reads it. In a flow with none (the agentic flows) declared fields are skipped with a recorded reason, and
  a bundle that switches the mentions record on is refused by name (`MentionsUnavailable`).
- **The mentions record never crashes a document.** Every interface cap is checked, and a record over one, or one the
  interface refuses for any other reason, is refused whole with a named reason (`mentions_over_cap`,
  `mentions_invalid`).
- `relationship_fields` and `mentions_record` are declared in the mechanism registry. A bundle that declares no field
  and leaves the record off gets exactly the output it got before: the 102 lorem passages give 0 differences.
- The wiring-check runner passes the blueprint's field data, grades ideal `fields` on relationship rows and ideal
  `mentions`, and shows both in its diffs. "No other field" on an ideal edge is not earned when the edge is missing.
  A passage may name a bed variant (`bundle_variant`): an overlay on the lorem bundle's source (maps merge, any
  other value replaces), compiled by the blueprint's compiler into the run's work folder, run in its own batch; and
  a document date (`document_date`), handed to the extractor. The lorem bundle leaves the mentions record off; MR01
  runs on the variant that switches it on. The lorem bed adds RF01 to RF33 and MR01; RF18 and RF29 record the
  known limits (two objects of one verb whose dates the parse hangs on the verb, so neither gets one; a past marker
  the bundle's negation list also holds drops the edge).
- Requires kgspin-interface `experimental` 62bf42f6 and kgspin-blueprint `experimental` at the commit
  `tests/wiring_check/blueprint.pin` names (schema 6.3.49, lorem ideal format 2).
- **Lorem gold is tied to its passages.** The wiring-check reader reads ideal graphs of format
  `kgspin-lorem-ideal/2` only: every item (entity, relationship, absent entity, absent relationship, mention, and
  `no_other_relationships`) names the passages it is read from (`passages`), and an item with no passage, naming a
  passage twice, or naming one outside its graded unit is refused (`BedError`). A passage is graded alone, so every
  item names its own passage. `absent_entities` rows are objects (`name`, `passages`); `no_other_relationships` is
  an object holding `passages`. The scores are unchanged but for RF06, which the blueprint rewrote so that its two
  statements of one acquisition carry one date: it leaves the known misses (5/6 to 5/5 on its re-recorded graph).
  The limit it recorded stays (one stating sentence per relationship; a relationship restated with another date is
  read from its first statement only); no lorem passage grades it. `score_graph` refuses an ideal that is not format 2
  or whose items do not name their passages (the loader's own check, `bed.check_ideal`), and the loader refuses an
  `absent_entities` row with no name. XC0 to XC3's ideals add the true `Orvik Corporation -acquired-> Quintar
  Corporation`: XC0's graph has it (its score rises by one fact), XC1 to XC3 miss it (a known limit, in their notes).

### Experimental: fixes

**Experimental.** This work lives on the `experimental` branch, not on `main`.

- **A name written after "<Name>, " is refused as that name's legal designation only where the parse reads it as
  an apposition.** The alias step refuses a name ending in a legal form written directly after another name and a
  comma, because there it is usually the first name's designation ("<Bank>, Federal Savings Corporation, as
  trustee"). It also refused the subject of a new clause: in lorem passage DT01 ("..., by Brassvane Corporation,
  Larkspan Corporation said that ...") Larkspan Corporation was never admitted. The refusal now applies only where
  the sentence parse gives one of the two names a label of the language pack's `dependency_roles.apposition` group,
  attached to the other name. A new clause's subject and a possessor ("..., Larkspan Corporation's board said") are
  kept. Where the test cannot be made (no parser installed, or the name before is not found), the refusal applies
  as before. The lorem bed adds DT02 to DT05 and SP01; the DT01
  baseline gains Larkspan Corporation.
- **A noun anchor adds the agent its own reading names to the clause licence.** The clause licence refuses a
  relation-model proposal whose agent the sentence's own reading does not license. At a noun anchor ("the
  divestiture of <Y> by <X>") the seat signals licensed no one. So in lorem passage CL01 ("Following the
  divestiture of Orvik Corporation by Brassvane Corporation, its rival Pellam Corporation has not divested.")
  Brassvane was licensed only by its position before the verb "has not divested". Pellam, that verb's subject,
  outweighed it there, and the true proposal `Brassvane divested Orvik` was refused. The licence now also takes the
  agent that the nominal reading names: the company after one of the language pack's `agent_markers` ("by"), or a
  possessor. This is the same reading the nominal seating uses, through one call with the same conditions (seats
  of one shared type, a declared `protagonist_role`, the possessor index, the bundle's
  `formation.subject_coreference`), and only where the parse tags the anchor a noun. Where that reading names no
  agent, the licence stays as the seat signals give it. The lorem bed adds CL02 to CL12; the CL01 baseline gains
  the relationship. Recorded as misses: "No divestiture of <Y> by <X> occurred", "... did not occur", "The proposed
  divestiture ... was abandoned" and a "by" phrase that may belong to another noun (CL09 to CL12) are now admitted,
  where the missing licence refused them before. The lorem bundle's `relationships.divested.negation` list has no
  entry "no".
- **A coordination-group member rides its group only with its own mass on the seat.** The per-seat dominance test
  keeps or drops a coordination group whole. A member whose own mass on the seat is not above 0 is now dropped, so
  no pair is formed with it at confidence 0 (lorem passage SP01). An unwritten filer is not in a group and is
  unaffected.
- **The clause-licence event names the nominal agent as its own reason.** When the noun anchor's reading adds an
  agent to the licence, the event now records it apart from the seat signals' licence (`licensed_by_seat_signals`,
  `licensed_by_nominal_agent`, basis `seat_signals_positive_subject_mass+nominal_agent`).
- The lorem bed adds CL13 ("A, B and C acquired D"): a list on the subject side, where each member keeps its edge.

### kgspin-errors removed

- kgspin-core no longer depends on kgspin-errors, which is retired. `PreprocessingError`, which a document plugin
  raises to stop a document it cannot transform without corrupting it, is now `kgspin_interface.PreprocessingError`;
  the engine catches that class. The object-store errors (`ObjectStoreError` and its subclasses) are based on
  `Exception` instead of `KGSpinError`; their message, `context` and rendering are unchanged.
- For plugin authors: a plugin must raise `kgspin_interface.PreprocessingError`. One that raises the retired package's
  class is treated as any other plugin failure: the plugin is skipped and the document continues with the previous text.
- CI, the README, CONTRIBUTING and the `kgspin` package notes no longer check out, install or mention kgspin-errors.
  A test fails if the source imports it or a pyproject names it.

### Experimental: removed

**Experimental.** This work lives on the `experimental` branch, not on `main`.

- **`config.yaml` is removed, with its template, the first-run copy and the `KGSPIN_CORE_CONFIG` lookup.** No
  setting in it reached an extraction: the extraction runner, the quickstart and the agentic flows never read it, and
  a `kgspin` command only copied its values into environment variables whose readers have the same defaults. `kgspin`
  commands no longer create or read the file, and `kgspin config show` has no `config_file` row. These environment
  variables work as before when you set them, and no longer print a deprecation note: `KGSPIN_PLUGIN_CACHE_DIR`,
  `OLLAMA_BASE_URL` and `NEXA_BASE_URL`. `KGSPIN_PRIMARY_BACKEND`,
  `KGSPIN_FALLBACK_BACKEND` and `KGSPIN_FAST_BACKEND` are removed with the module that read them
  (`kgspin_core.agents.fleet_aliases`), because nothing called that module. Also removed: the `KGSPIN_ENV=prod`
  warning about default models, `default_models_from_settings`, the uncalled helpers of `kgspin_core.config`
  (`schema_archive_dir`, `dev_mode_enabled`, `entity_lists_path`), and the `pydantic-settings` dependency.
  `KGEN_DEV_MODE`, `KGEN_ENTITY_LISTS_PATH` and `KGSPIN_SCHEMA_ARCHIVE_DIR` had no reader and still have none.
- **19 unused modules are removed from the engine, with their own tests.** Nothing imported them: most are pieces of
  the extractor that came before flows, and the engine now does their job another way. Each is still in `v0.3.3`.
  `docs/removed-modules.md` lists every one, what it was for, why it went, and how to read it from the tag. The
  environment variables only they read (`KGSPIN_LOIRPS_DUMP`, `KGSPIN_BUNDLE_VALIDATOR_STRICT`,
  `KGSPIN_DIAG_SEGMENTATION`, `KGSPIN_DIAG_RELATIONSHIP_RULE`, `KGSPIN_DIAG_DISCOVERY_FUNNEL`) had no reader and still have none.
- **16 more unused modules are removed, with their own tests**, each listed in `docs/removed-modules.md`:
  - the entity-mastering cascade in `kgspin_core.resolver` (candidate retrieval, a judge-model interface, a
    personal-data scrubber, calibrated thresholds). The engine does not master entities: it binds names to master
    records a caller supplies, and any master-data service plugs in through the candidate source hook
    (`docs/master-data-hook.md`);
  - the old typing pool and its policy (`execution.credibility`, `execution.type_resolution`,
    `execution.typing_policy`), replaced by the flow's `observe_type` step;
  - `execution.document_parser` (Docling HTML and PDF parsing; files go through `kgspin_core.preprocessing`),
    `execution.entity_detection` (the old detection types), `execution._tight_window_coalescence`,
    `execution._drop_ledger`, `execution.pipeline_resolver` (`execution.pipeline_resolver_ref` stays) and
    `logging_config` (an unused `TRACE` level).

  `KGSPIN_DIAG_DROP_LEDGER` had no other reader and now has none. The `docling` type-check exemption is gone with
  its only importer. The preprocessing parity tests now drive the file entry point `pipeline.run_on_path`.

### Clean-up

- The binder program's module docstring no longer names another component's environment setting, and a mechanism
  summary no longer refers to a planning period.

### Fixes

- **Fixes from an outside review.**
  - Reading a state export back resolves a name only to a class defined in a kgspin_core module at exactly that name,
    and of the kind the record holds (an object record a `TypedObject`, `$enum` an enum, `$dc` a dataclass). Before,
    any attribute chain under a kgspin_core module resolved, so `kgspin_core.data_root:subprocess.run` reached
    `subprocess.run`, which `rehydrate` then called.
  - A bundle's `ner_models` `artifact_sha256` must be 64 lowercase hex digits; it names a folder under the data root,
    so a value such as `../../..` pointed outside it. An `artifact_url` whose last segment is not a file name is
    refused, and the fetch and install commands a missing-archive refusal prints quote the URL and path for the shell.
  - `lint_type_ambiguity` raised `NameError` on any input with a `types_hierarchy` (its import sat inside the module
    docstring).
  - A `file://` URI carries its path verbatim in every direction: `to_uri` percent-encoded it while `join_uri`,
    `list_uris` and `local_path` did not, so a path with a space, `#`, `%` or a non-ASCII letter did not round-trip.
  - An automatic type colour is the same in every process (crc32 of the name, not the salted `hash()`).
  - `kgspin-interface` is bounded above (`>=0.60.0,<0.61`), so a later minor release cannot change what an exact
    install of this release gets.
  - The release workflow runs the whole CI workflow on the tagged commit and publishes only when it passes; it also
    refuses a tag that is not on `main` or whose `kgspin_core.__version__` differs from the tag. The quickstart CI job
    fails when a passage's graph admitted no entity, not only when the file is missing.
    A release now waits for the whole CI workflow, including the wiring check (about an hour).
  - Ruff runs every pyflakes rule (undefined names among them); the unused imports, placeholder-less f-strings, loop
    variables that shadowed an import, and two test helpers that named removed classes are fixed or removed.

- **A negated relationship anchor refuses every producer's edge on the pair it governs.** The negation bound at hit
  birth (`scan_relationship_signals`, `confidence = 0.0` on the `rel_signal` hit) did not reach two producers: the
  trigger rule scans the anchors again itself, and the relation model reads no anchor. On lorem passage E043
  ("Brassvane Corporation has not divested Orvik Corporation.") both formed `Brassvane divested Orvik`, and the edge
  was admitted as the model proposal's at 0.8297. `admit` now judges every edge of a predicate that has a negated
  anchor on the wire, in one place, before any floor or support tally: the edge's pair is placed (the seat spans its
  producer recorded, else the nearest pair of its endpoints' mentions in its evidence sentence or span), and the
  anchor of the same predicate nearest the later mention, among those written between the two mentions, decides. A
  negated one refuses the edge (`negation_bind`, reason code `relationship_negated`), whichever producer formed it.
  `admit` declares `rel_signal` as an optional input. The lorem bed adds NG01-NG07; the E043 baseline loses its edge.
- **The negation is applied once, at admission.** The trigger rule's skip of a negated hit is removed with its
  `negation_bind/vetoed` ledger record, and `extract_relationships_trigger` no longer declares `negation_bind`: the
  trigger reads its own scan, never the `rel_signal` wire, so the skip could never fire. The three skips that read the
  wire stay (`discover_relationship_candidates`, the relation model's `per_anchor_predicate` mode,
  `bind_relationships`).
- **A negated hit says so.** `_negation_bind` sets `AnchorHit.negated` (new field, default False), and every reader
  asks it instead of `confidence == 0.0`: a hit's `confidence` is its entry's `signal_strength`, and 0.0 is a legal
  value of that field, so a predicate declaring it read as negated everywhere.
- **A negated anchor after both names reaches back to them when its object is the clause's gap.** When no anchor of
  the predicate stands between a pair's two mentions, the first anchor written after the later mention governs the
  pair, in the sentence that holds both, provided no other mention and no clause break (a comma, semicolon, dash or
  bracket) stands between the later mention and the anchor, and the anchor's object is the relative-clause gap: nothing but punctuation, or the sentence's end, is written right
  after the anchor's word. An anchor with its object written after it ("... a buyer that has not divested it", "...,
  which has not divested Pellam Corporation") governs nothing behind it. Lorem NG07 ("Orvik Corporation, which
  Brassvane Corporation has not divested, remains in the group.") now refuses `Brassvane divested Orvik` (2/4 to 4/4),
  and so does NG11 ("..., which Brassvane Corporation has not divested, remains beside Pellam Corporation."). The
  refusal record says where the governing anchor stood (`anchor_place`: `between` or `after`). Controls, where the edge
  holds: NG08 (an un-negated anchor after both names), NG09 (the negated anchor's object is another name), NG10 (another
  name stands between the pair and the negated anchor) and NG12 (the negated anchor's object is a pronoun: "sold to a
  buyer that has not divested it") and NG13 (a clause break: "After the divestiture of Orvik Corporation by Brassvane Corporation in May, its rival
  has not divested."). Known limit, recorded by NG14: a word after the negated verb ("has not divested
  yet,", "since 2019") reads as its written object, so the anchor does not reach back and the false edge is admitted.
- **A trademark sign never opens a name.** spaCy splits a sign glued to the word before it ("Dirve 2000® Index") into
  a token of its own and can tag the sign alone; the mark-run continuation then carried it to "® Index", a name with
  its head lost, born and typed on its own (lorem passage TM01: "® Index" admitted as a COMPANY). A detector span that
  starts on a declared mark written straight after a letter or digit now starts where the run the mark closes starts:
  the glued word (a word or a number), then the name-shaped words before it, one space apart, at most four
  (`_mark_runs.marked_run_start`, applied in `_mark_run_extend` to spaCy and GLiNER spans alike). The walk stops at the
  pack's function words and definite determiners, at a possessive (the pack's `possessive_clitics`: "Larkspan
  Corporation's Dirve 2000® Index" starts at "Dirve", TM03), at the first word of the layout sentence ("Today Dirve
  2000® Index" starts at "Dirve", TM04), at a number before the glued word ("Item 7 Dirve 2000® Index" starts at
  "Dirve"), and at any other gap, a word ending in a period ("U.S.") included. A word written straight after opening
  punctuation (a quote or a bracket) is taken and the walk stops there. A detector span (the chunk's spaCy and GLiNER
  hits) that ends exactly where the glued word ends names the head: the run starts at that span's start, with the
  sentence-start and number stops waived inside it, so a table row that opens on the name keeps it whole (TM05). The
  growth counts as growth, so the detector's type vote on the fragment is not carried onto the name. A sign after a
  space or a line break opens nothing; names that end with a sign or carry one inside are unchanged (TM02, TM08,
  TM09). Known limit: a name that opens a sentence or a table row with no detected head loses its first word
  ("2000® Index", TM06, TM07).
  unchanged (TM02). The marks are the artifact's declared `role: delimiter` tokens; core names none.
- **One identity key, one admitted entity, one type verdict per document, checked.** Every birth path registers its
  candidate through the flow state, which refuses a second object on one id, and `admit` vetoes a mention that
  resolves to another identity, so this holds by construction; `admit` now checks it on what ships: two admitted
  entities on one identity key refuse the run as an engine defect, both named, and every admitted entity gets one
  `identity_record` event (new mechanism, declared on `admit`) naming its identity key, its mention counts
  (`mention_count` in the document, `inserted_mention_count` in text the layout pass inserted), its first ten mentions
  in document offsets, and the family, source and type of every vote its verdict counted. No output, field or join
  changes. Lorem passages: OT01 (a leader's name written four times), OT02 (one source voting on every occurrence counts
  as one source), OT03 (a leader's name written twice) and OT04 (a lender's one-word name, written once more as the
  ordinary word; that name is never admitted, so OT04 records a miss and checks nothing about two occurrences). The
  check is per section: the identity key carries the section, so one name in two sections is two keys.

## 0.3.3: 2026-12-17

### Documentation

- `CONTRIBUTING.md` names the lint command CI runs, `ruff check src`; it named `ruff check .` and `mypy src`,
  which CI does not run and which do not pass on a clean checkout.
- `README.md` "Where kgspin writes" says that choosing a data folder also moves the model library caches
  (`HF_HOME` and the others) under `<data folder>/shared/models/`, as `docs/data-locations.md` already did.
- `README.md` "Extract one document from a source checkout" names the input file (`passage.txt`) its example
  output line starts with.
- `KNOWN_LIMITATIONS.md` also states: clause boundaries at every colon and dash, self-reference keys, whole-word role
  words, the spaCy install-record check, and the consensus window's per-call fields.
- `README.md` "Develop (from source)" clones the default branch of kgspin-core and kgspin-blueprint; the release tags
  it named before (v0.3.2, v0.2.1) do not carry the file and module names the rest of the README uses.
- `README.md` "Develop (from source)" and `CONTRIBUTING.md` install the `kgspin` package
  (`uv pip install -e packaging/kgspin --no-deps`), which a unit test imports; without it that test skips and says
  why, instead of stopping `pytest tests/unit` at collection. CI checks that the package imports.
- The comments and provenance fields of `flow/_schema_defaults.py`, `flow/_compiled_shape.py`,
  `docs/architecture/contracts/field-step-map.json`, `docs/contracts/core-evidence-families.json`,
  `tests/fixtures/flows/` and `tests/fixtures/round/twowiki/SOURCE.json`, and two error messages, say the files are
  maintained in this repository. The quickstart's `discovery_deep` flow carries kgspin-blueprint's new first comment
  line (the flow's content is unchanged); `packaging/kgspin/src/kgspin/data/MANIFEST.json` and
  `tests/fixtures/flows/manifest.json` record the new sha256.

### Fixes

- **A stemmed cue is found and reported as the whole word, by one rule.** The evidence validator, the deterministic
  provenance and the engine's cue claim read a stemmed cue the same way: a word that starts with the cue, or with the
  cue less a final vowel ("include" finds "including", "merge" "merging", "license" "licensing", "acquire"
  "acquiring", "produce" "producing"). All three report the whole word they matched. "supply" still does not match
  "supplies". The validator's version is now `"3"`.
- **The NLI gate scores with the model the run asks for.** The NLI tool was one shared instance, so the first model
  loaded scored every later request. Tools are now kept per (model, revision), load through the offline-first loader,
  and the default model is pinned to a revision; every `nli_entailment` ledger event names the model and revision.
- **A relation model other than the default no longer takes the default model's revision.** The default revision
  goes with the default model only. A bundle naming another `relationships.<REL>.relation_model.model` with no
  `revision` is refused at load and asked to write one (`revision: null` reads the model's current files).

- **The registrant check compares whole words.** A candidate was refused as the registrant when its letters ran
  inside the registrant's name ("Micro" for "Microsoft Corp", "OS" for a name ending in "os"); the registrant's short
  name ("Apple" for "Apple Inc.") is still the registrant. Word edges are read as for evidence surface offsets.
- **A cue threshold of 0 or below is refused at load**, naming `relationships.<REL>.cues.threshold`. A sentence
  carrying no cue sums to 0, so a threshold of 0 claimed every sentence for the predicate. A boolean or nan threshold
  is refused too, and a refused threshold now gets its own message rather than the cue-weight one.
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
- **The evidence validator finds endpoint surfaces and cues as whole words**, by the same rule as evidence surface
  offsets: "Intel" in "Intelligent Systems acquired Beta" no longer verifies an edge whose subject is "Intel". Quotes
  are still found as written. An endpoint surface is no longer verified inside a longer word, and that includes a
  singular inside its plural ("iPhone" in "iPhones") and an abbreviation inside its longer form ("Acme Corp" in
  "Acme Corporation"): such an edge now gets an `unverified` / `surface_missing` verdict, and under the default
  `keep` evidence policy it is kept and flagged by that verdict, not dropped. A cue declared with `stem` is found
  where it starts a word, also when the word runs on ("product" in "products", with the cue as written for its
  span); by the shared rule a word also starts after an underscore or next to a letter of a script written without
  spaces. An inflection that drops or changes a letter of the cue is not found ("include" in "including").
  `VALIDATOR_VERSION` is now "2"; verdicts recorded with "1" can differ.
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
- **GLiNER's default model loads at a pinned revision** (`urchade/gliner_medium-v2.1` at
  `40ec419335d09393f298636f471328b722c6da9e`), as the default relation model already did; the run's model check asks
  for that revision in the local cache. Another GLiNER model passed to the tool loads at the revision its caller gives.
  The `onnx-int8` export folder is named by the model and its revision name (`org--model@<revision>`, the revision
  percent-encoded so two names never share a folder on a case-sensitive file system; a commit sha is written
  unchanged). Exports are keyed by the revision name, not by the commit it points at: an export made under another
  name is not read, but a moving name such as a branch keeps reusing its export. An existing export of the default
  model, made before the pin, is not read and the model is exported again once. An empty revision is read as none given; a revision holding `@` or a
  backslash, or longer than 128 characters, is refused before anything loads.
- **An empty genre file is refused at load** instead of loading as a genre with no sections.
- **Gemini with `max_retries: 0` makes the call once**; it used to make no call and return nothing, which read as an
  empty reply.
- **A request for a second GLiNER model gets that model.** `get_gliner_tool` kept the first tool it built, so in
  one process a later request for another model, revision or device silently got the first model. There is now one
  tool per model name, revision and device, kept for the life of the process (on the `torch-cpu` backend no device
  and `"cpu"` are one tool); callers asking at once for one tool get the same one, and extraction and the placement
  check use the default model's tool. A failed model load is remembered per model and revision, so it no longer
  stops another revision of the same model from loading.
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
- **The extraction runner requires `--flow-dir`.** Without it a run fell back to the older test copies in
  `tests/fixtures/flows/` without saying so; it now stops before any model loads, naming the option, and a
  `--flow-dir` that does not hold the flow stops naming the folders searched.
- **The temp fallback data root is checked by every writer**, not only by `prepare()`: library code that creates a
  folder under it refuses a fallback folder that is a link or another user's.
- **Extract slots work without `ps`** (minimal Linux images): the parent process is read from `/proc`, and a missing
  `ps` elsewhere is "cannot tell", not a crash.
- **A genre identifier shape that is not a mapping is refused by name** instead of raising `AttributeError`.
- **Trace paths in `KGSPIN_CANDIDATE_TRACE_PATH`, `KGSPIN_CANDIDATE_TRACE_TARGETS` and
  `KGSPIN_FANOUT_DIAGNOSTIC_PATH` expand `~`.**
- **`DocumentParser` without docling:** a repeated heading title starts its own section, and the preprocessed temp
  file is removed also when parsing raises.

### Packaging

- kgspin-core declares `torch>=2.11,<2.16`, and every CI job installs torch from the CPU index within that range.
  Transformers below 5.0 calls `torch.jit.script`, which torch 2.16 no longer provides, so with torch 2.16 the
  entity model fails to load; 2.11 is the lowest version the lock is tested on. `uv.lock` records the new
  requirement (the locked versions are unchanged).
- kgspin-core declares classifiers: Alpha, the Apache-2.0 licence, macOS and Linux, Python 3.11 and 3.12 (the
  versions CI runs).
- `kgspin` pins `kgspin-blueprint==0.2.2`, the first kgspin-blueprint release with the flow, genre and example
  bundle names this core reads (0.2.1 has the old names, so the runner could not load a flow from it). The
  quickstart CI job checks that the installed runner loads a bundle, a genre and a flow from the installed
  kgspin-blueprint.
- `packaging/kgspin/scripts/sync_data.py` names the release tags it copies from (`BLUEPRINT_TAG`, `EXAMPLES_TAG`)
  and picks the kgspin-blueprint paths by the tag: the old names up to v0.2.1, the new names from v0.2.2 on.
- The `kgspin` package's bundled bundle, genre and flow are copied from kgspin-blueprint v0.2.2, the release it
  pins (`BLUEPRINT_TAG = "v0.2.2"`; they were from v0.1.0): the bundle is v0.2.2's `examples/twowiki.compiled.json`,
  compiled with kgspin-core 0.3.3. Against the v0.1.0 copy it differs only in `compile_provenance` and in the list
  records the engine drops at load (`<list>__origins`, `<list>__removed`). The genre and flow bytes are unchanged.
  `data/MANIFEST.json` records the v0.2.2 tag and commit, so `sync_data.py --check` passes with kgspin-blueprint and
  kgspin-examples cloned beside kgspin-core. The passages are still kgspin-examples v0.1.0's.
- The engine-contract tests (`tests/contract/blueprint.pin`, the baseline `meta.json`), the vendored 2Wiki test
  bundle (`tests/fixtures/round/twowiki/SOURCE.json`) and the quickstart CI job read kgspin-blueprint at the commit
  of its v0.2.2 release. The lorem bed and the 2Wiki bundle are byte for byte the ones the baselines were recorded
  with.

### Tests

- A test of where the model-library caches go no longer fails when the developer's shell exports `HF_HOME` (or
  `SENTENCE_TRANSFORMERS_HOME`, `TORCH_HOME`, `FASTEMBED_CACHE_PATH`): such tests take the `no_library_cache_env`
  fixture, which unsets them for that test only.
- **Engine-contract tests** (`kgspin_core.contract`, `tests/contract/`). `python -m kgspin_core.contract coverage`
  checks, statically, that every behavioural schema field has a lorem passage, a read site in core and a call path
  from a lorem-flow step to it, or is on the accepted list with a class and a reason; it fails on an empty
  list-reader table. `python -m kgspin_core.contract lorem --allow-model-download` extracts kgspin-blueprint's lorem
  passages and prints each graph's difference from its baseline and its score against the passage's ideal graph.
  Both read kgspin-blueprint at the commit `tests/contract/blueprint.pin` names; CI runs them in the
  `engine-contract` job. See `tests/contract/README.md`.
- The sibling pins move to kgspin-errors 0.1.1 and kgspin-interface 0.59.1.
- **CI runs every test file.** The new `more-tests` job runs the test folders the other jobs did not (`tests/`
  minus `unit`, `architecture` and `install`), with GLiNER's default model cached. A guard,
  `tests/architecture/test_every_test_file_runs_in_ci.py`, fails when a test file is run by no CI job that fails on
  it: a pytest command in a job or step with `if: false` or `continue-on-error: true`, one that narrows what runs
  (`-k`, `-m`, `--deselect`, `--ignore-glob`, `--collect-only`) or one followed by `|| true` does not count.

### Renamed

- The schema version is no longer part of these script, folder and test names (no old names are kept):
  - the extraction runner `scripts/spec/run_v63_extract.py` is now `scripts/spec/run_extract.py`, and its copy in the
    wheel `kgspin_core/_scripts/run_v63_extract.py` is now `kgspin_core/_scripts/run_extract.py`;
  - `scripts/spec/v63_flow_report.py` is now `scripts/spec/flow_report.py`;
  - the test flows in `tests/fixtures/flows/v63/` are now directly in `tests/fixtures/flows/`;
  - `tests/fixtures/list_fields/schema-v6.3.48-list-fields.json` is now
    `tests/fixtures/list_fields/schema-list-fields.json`;
  - the runner's tests are `tests/unit/test_run_extract_docs_list.py` and
    `tests/unit/test_run_extract_requires_flow_dir.py`.
- Core reads kgspin-blueprint's data files under their new names, without the schema version, and no longer finds
  the old names:
  - a flow is `<name>.FLOW.yaml` (was `<name>.FLOW-v6.3.yaml`) and a genre `<name>.GENRE.yaml` (was
    `<name>.GENRE-v6.3.yaml`): `--flow-dir` in `scripts/spec/run_extract.py` and `scripts/spec/resume_from_state.py`
    looks for `<flow>.FLOW.yaml`;
  - the engine-contract tests read the lorem bed's `bundle/lorem.yaml`, `bundle/lorem.compiled.json`,
    `flow/lorem_deep.FLOW.yaml` and `genre/lorem.GENRE.yaml`, so they need a kgspin-blueprint checkout with the new
    names;
  - the test flows are `tests/fixtures/flows/<name>.FLOW.yaml`;
  - the quickstart data in the `kgspin` package is `bundle/twowiki.compiled.json`, `flows/discovery_deep.FLOW.yaml`
    and `genres/news_article.GENRE.yaml`, with the same contents as before.
- Messages that tell you to recompile a bundle name kgspin-blueprint's compiler at its current path,
  `scripts/compiler/compile.py`.

### Removed

- **The example-disjointness check: the `kgspin validate-disjoint` command and the library function
  `validate_examples_disjoint` (`execution/disjointness_gate.py`).** It read only an earlier bundle layout
  (`types.<T>.subtypes`, `relationship_patterns`, top-level stoplists, `class_anchors`, `cross_hub_linking_prompt`,
  `orchestration.prompts`), so on a current bundle it scanned no field and reported success. Its exact-alias helper
  `execution/entity_alias_matching.py`, which nothing else used, is removed with it. The surface normalizer and the
  compiled-artifact reads in `execution/eval_disjointness_normalize.py` stay.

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
