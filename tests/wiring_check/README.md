# Wiring check

Checks that a change did not break the engine, runnable by anyone on a clean clone (no LLM, no service):

| check | command | fails by itself on |
|---|---|---|
| field coverage (static, seconds) | `python -m kgspin_core.wiring_check coverage` | a behavioural schema field with no lorem passage tagged at it, no read site, or no call path from a lorem-flow step to that read site, unless `field-coverage-known-gaps.json` accepts it; a tagged field whose change moves no passage's graph, unless `field-debt.json` names it; a debt list that grew; an engine read of a key the schema does not declare; an accepted entry the check can see is wrong; a field-step map that no longer matches the code; an empty list-reader table |
| field responses (models, an hour) | `python -m kgspin_core.wiring_check responses` | an engine read of a key the schema does not declare. It writes `field-responses.json` |
| lorem passages (models, minutes) | `python -m kgspin_core.wiring_check lorem --allow-model-download` | a crash, a passage with no baseline, a baseline with no passage; with `--record`, any passage that did not run (nothing is then written) |

`--allow-model-download` lets the lorem check fetch the models the lorem flow needs that are not in the local cache;
they come from Hugging Face. Without it, a missing model stops the run before the first passage. The spaCy pipeline
is installed as the main README describes.

Both read kgspin-blueprint at the commit `blueprint.pin` names (`--blueprint DIR`, `$KGSPIN_BLUEPRINT`, or
`../kgspin-blueprint`). The lorem check prints, for every passage, the difference from its baseline graph and its
score against the passage's ideal graph, before and after. A difference or a lower score does not fail the check:
the reviewer decides. A change that is meant re-records the baselines in the same pull request and says why:

```bash
python -m kgspin_core.wiring_check lorem --record          # rewrites tests/wiring_check/baseline/
```

`lorem --flow NAME` runs every passage on one of the bed's flow variants (`flow/variants/NAME.FLOW.yaml`) in place of
the flow it runs on otherwise, and compares with and records that flow's own baselines, `baseline-NAME/`. The fan-out
flow's (`--flow lorem_fan_out`) are recorded here, on every passage of the bed.

A passage may name the `readings` it is there to show (EXPERIMENTAL): a flow, a relationship of its gold, and the
reason one of that relationship's `formations` records must carry. Where the run does not show it the passage is
reported as `unread` and the check fails, whatever its baseline says.

A record run writes only when every passage ran and made its `readings`: if one crashed, was refused (for example, no
ordinary-word lexicon) or is `unread`, it writes nothing and exits 1.

- `baseline/<passage>.json`: the canonical graph this engine produced (format `kgspin-wiring-graph/1`: admitted
  entities and relationships, confidence rounded to 4 places); `baseline/meta.json` says which engine, blueprint,
  bundle and flow recorded them.
- `field-coverage-known-gaps.json`: the behavioural fields accepted without a passage, read site and path of their own,
  each with its class and reason (and, for `not_a_lever`, its basis). Shrink the real gaps.
- `field-responses.json`: for each proven field, the passage whose graph moves, the flow, the setting, its value and the
  other value, and what moved. Written by the `responses` command, never by hand.
- `field-debt.json`: the fields a passage is tagged with and none is known to prove. `max` is how many there are. The
  list may only shrink: a new field comes with a passage that moves.

**When a code path is replaced, its settings are removed in the same change**: the schema rows, the values in the
bundles, the readers, and the entries in these files.

Baselines re-recorded with the sentence-window passages. The window passages (XS01-XS07, XD0-XD3, XC0-XC3, XDP)
use three existing predicates of the lorem bundle, each given its own `seat_choice` block with a `sentence_window`:
`acquired`, `divested` and `is_subsidiary_of`. Declaring a `seat_choice` block switches the weighted seat choice on
for that predicate, at any width, 0 included. That alone moved four existing baselines, each on that predicate's own
anchor edge and in its confidence only (no edge added or removed, no score changed): E021 (`is_subsidiary_of`,
0.3 to 0.9983), E043 (`divested`, 0.3 to 0.8297), E1568 (`acquired`, 0.3 to 0.9974) and E3117 (`acquired`, 0.3 to
0.6293). They were re-recorded with the rest; every other existing baseline is unchanged. The window itself is
experimental (see the schema's `sentence_window` description). A change to the set or wording of the model labels
(`model_label`) moves every baseline whose edges the relation model scored, because the relation model is asked every
label in one prompt; such a change re-records them all.

Baselines re-recorded with the relationship-negation passages (NG01-NG07). `admit` now refuses every producer's edge
on a pair whose governing anchor (the predicate's anchor nearest the later mention, among those written between the
two mentions) was negated at hit birth. That moved one existing baseline: E043 ("Brassvane Corporation has not
divested Orvik Corporation.") loses `Brassvane Corporation -divested-> Orvik Corporation` (0.8297, anchor and model
proposal), the relationship its ideal graph lists as absent; its score goes from 2/4 to 4/4. Every other existing
baseline is unchanged. NG04 records `Brassvane Corporation -acquired-> Pellam Corporation`, a relation-model proposal
on the pair the negated `divested` anchor governs: the negation binds only its own predicate, so the edge stays, and
the passage's ideal graph counts it as a miss.

Baselines re-recorded with the after-both-names negation passages (NG08-NG12). When no anchor of the predicate stands
between a pair's mentions, the first anchor after the later mention governs the pair, in the sentence that holds
both, when no other mention stands between them and the anchor's object is the relative-clause gap (nothing but
punctuation, or the sentence's end, right after the anchor's word). That moved one existing baseline: NG07 ("Orvik
Corporation, which Brassvane Corporation has not divested, remains in the group.") loses `Brassvane Corporation
-divested-> Orvik Corporation` (0.9175, anchor and model proposal), the relationship its ideal graph lists as absent;
its score goes from 2/4 to 4/4. NG11 loses the same relationship the same way. NG08, NG09, NG10 and NG12 are the
controls (the edge holds), and so is NG13 (a comma between the later mention and the anchor ends the pair's clause).
NG14 records a known limit: a word after the negated verb ("has not divested yet,") reads as its written object, so
the false edge is admitted.

Baselines recorded with the trademark-sign passages (TM01-TM04) and the one-name-one-type passages (OT01-OT04). A
detector span that starts on a declared mark glued to the word before it now starts where the run that mark closes
starts; TM01 no longer admits "® Index", TM03 does not take the possessive owner and TM04 does not take the sentence's
first word, and the table row of TM05, whose head a detector proposes, keeps the name whole. TM06 and TM07 record the
known limit: a name opening a sentence or row with no detected head loses its first word. OT04 records a miss: its
lender's name is never admitted (the ordinary word in the same document makes it read as ordinary), so it checks
nothing about two occurrences. The identity record and the one-key-one-entity check change no output.

Two passages recorded possible engine defects, scored as misses: DT01 (a full name with its legal form written
directly after "<Name>, " was vetoed as that name's designation tail even as the subject of a new clause) and CL01
(once a third company is admitted as the main clause's subject, the model's true divested edge is refused as
unlicensed). Every other existing baseline was unchanged.

Baselines re-recorded with the designation passages (DT02-DT05, SP01) and the noun-anchor licence passages
(CL02-CL12). Three rules changed:
- The designation-tail veto now holds only where the sentence parse reads the name as an apposition of the name
  before it (the pack's `dependency_roles.apposition` labels).
- A noun anchor's clause licence adds the agent that its nominal reading names (the pack's `agent_markers`, or a
  possessor).
- A coordination-group member whose own seat mass is not above 0 no longer rides its group.

That moved two existing baselines: DT01 gains `Larkspan Corporation` (COMPANY), 4/5 to 5/5, and CL01 gains
`Brassvane Corporation -divested-> Orvik Corporation`, 4/5 to 5/5. In the controls DT02-DT04 the run's record shows
the designation "Federal Savings Corporation" refused. DT05 keeps a possessor, and SP01 forms no pair at confidence 0.
CL02 and CL04 license no new company; CL05, CL06, CL07 and CL08 license the true agent. CL03, CL05, CL08 and CL09-CL12
record known limits as misses (see their notes); CL09-CL12 are admissions that the missing licence used to refuse.
Every other existing baseline is unchanged.

Experimental: relationship fields and the mentions record (blueprint schema 6.3.49). The lorem bundle declares
fields on `holds_position_at`, `acquired`, `divested` and `offers` and leaves the mentions record off; MR01 runs on
the bed's variant `variants/mentions-record`, which switches it on. A variant is an overlay holding only the keys
that differ; the runner merges it onto `lorem.yaml` (maps merge key by key; any other value, a list included,
replaces), compiles the result with the blueprint checkout's own compiler into its work folder, and runs the passages
that name it (`passage.json` `bundle_variant`) in their own batch; so do passages that name a genre of record (`genre`). No compiled variant is committed. A passage may
also give its document date (`passage.json` `document_date`), handed to the extractor, and is batched by it. A
baseline graph now carries each edge's `fields` and the passage's `mentions` (both only when present), and an ideal
may grade them. With the bundle stripped of every field,
the 102 existing passages give 0 baseline differences. With the bundle as shipped, 9 of them move, and only by added
field entries: no entity, edge, confidence or mention changes, and the score on them is unchanged (339/395). The bed
adds RF01-RF33, MR01 and CL13; RF18 and RF29 record known limits as misses.

Ideal graphs of format `kgspin-lorem-ideal/2`: every gold item names the passages it is read from (`passages`), and
`bed.load_passage` refuses an item with no passage or one outside its graded unit (a passage is graded alone, so each
item names its own). RF06 was rewritten in the blueprint: its two sentences stated one acquisition with two dates; they
now state it with one date (2018), and its ideal expects that date once. Its baseline is re-recorded with the new text. XC0 to
XC3's ideals add `Orvik Corporation -acquired-> Quintar Corporation`, which each passage states (the unit goes to
Orvik); XC0's graph has it, and XC1 to XC3 record a known limit as a miss (the buyer reaches Quintar only through "the
unit", named a sentence later, and "bought" is not an `acquired` anchor). No baseline changes for them.

Baselines re-recorded with the stating-sentence passages (RF34-RF65) and relationship-field data 0.2.0. The field
readers now read the whole layout sentence at the engine's endpoint positions, see through a participle that names a
member ("including") when they choose the governing verb, read only a single date for such a member, and let an
amount pass a price noun only as its price. Of the 137 existing passages, 33 move, and only in the `by` of their field
entries (`relationship-fields-en@0.1.0` becomes `@0.2.0`; 53 entries): no value, entity, edge, confidence or mention
changes, and no score changes. The 32 new passages score 149/157 on this engine (140/157 on the engine before the
change); RF37 and RF38 record known limits as misses (a line break inside a sentence, a legal form ending in a
period), RF52 records a date stated in a relative clause the frame does not reach as a miss, and RF63 a year the
parser hangs on a member's group. RF39, RF49-RF61, RF64 and RF65 are near misses that must write no wrong value. `meta.json` names
data 0.2.0 and 169 passages; the blueprint pin moves with the blueprint commit that adds the passages.

Baselines re-recorded with the declared possessor seat (blueprint schema 6.3.50). The possessive/attributive fixed
point seats the possessor where `formation.possessor_seat` says, beside the marker, and an armed
`formation.possessive_is_rel_marker` with no seat is refused at load, so the lorem bundle's `offers` and `advises`
(which arm the marker) declare `possessor_seat: subject`. Declaring the seat arms no weighted seat choice: neither
declares a `seat_choice` block, so both seat their members directly, as before. One existing passage moves: GS0184 no
longer admits "Chief Scientist", a titled fragment the refused construction's own votes typed. GS0189's `advises`
edge is a false positive, which its ideal records as a miss. Four passages cover the setting: PS01 (a true
subject-seat edge), PS04 (a possessive inside an `offers` verb frame), PS02 (the object seat on the variant
`possessive-object`, the possessor the main entity: the construction's edge replaces the relation model's proposal of
the same edge, the licensing-cue window armed on `holds_position_at` removes the construction's edge, and admission
keeps the proposal, whose superseder no longer stands) and PS03
(the marker off on the variant `possessive-none`: no `advises` edge; tagged at the marker only). PS05 witnesses the
withdrawal of a refused possessive's birth: "Orvik Corporation's Chairman Dana Quillon retired this spring." admits
no "Chairman Dana Quillon" and keeps "Dana Quillon" and their `holds_position_at` edge (lorem_deep is a discovery
flow; on fan-out the fixed point forms no construction on it, so the fan-out side rests on the synthetic tests in
`tests/flow/test_possessive_gate_both_flows.py`). `meta.json` names 174 passages.

Baselines recorded for the corrected-behaviour passages CN01-CN07, LC01, LF01, LU01, MR02, NG15 and NG16. The changes
they cover (a name that carries its legal form past a comma, and a person who does not; a legal form of several words, a
negated pair whose endpoint has no recorded span, the best sentence of a relationship proposed from several, the capital
dotted I, master records that share a surface) moved one existing baseline: RF06 (`Talbrin Corporation -acquired->
Orvel Corporation`, 0.9892 to 0.9944, confidence only), because the model proposes the edge from two sentences and the
one with the higher score is now kept. Two record known
limits: CN03 (the first of two joined subjects gets no relationship, with or without a comma in its name) and LU01 (the
cross-clause lever refuses the model's pairs at a list's colon, with or without an abbreviated name).

Baselines recorded with the passages for names and seats on both flows (PS06-PS30). All but PS08, PS09, PS13, PS14
and PS27 run on the flow variant `lorem_fan_out`; those five run on `lorem_deep`.
- Naming: PS06 and PS11 (a name's own clitic and the one that ends it, straight and curly), PS16, PS17 and PS22 (a
  possessor and what it possesses), PS18 (two legal names joined by "and"), PS19 (a company, a title and a person in
  one run), PS20 (a list of possessives), PS21 (a run longer than the name in it), PS23 (a curly apostrophe the models
  read otherwise), PS24 (the possessive of a name ending in s), PS26 (a closing quotation mark), PS27 and PS28 (the
  clitic in capitals).
- Seats: PS07 and PS09 (a noun anchor, on each flow), PS08, PS13 and PS14 (what a possessive speaks for), PS10 (an
  anchor's edge refused at its own floor, on the variant `subsidiary-anchor-floor`), PS12 (every member of a list, on
  `acquired-enumeration`), PS15 (a written self-reference), PS25 and PS30 (a list of rivals and one rival, on
  `competitors-co-members`).
- PS29: one edge where a short name resolves to the full one after its edge was formed.

Recorded as misses: PS14's false `is_subsidiary_of` edge, PS19's person, the offerings of PS22 and PS24. PS25 forms all
three pairs; two are scored as misses because they are written the other way round, and the score reads direction.
Two known gaps are closed (`anchor_complement_seat`, `anchor_possessor_seat`).

An anchor's edge that supersedes the relation model's proposal now carries the stronger of the two confidences. That
moved 18 existing baselines, each in the confidence of one edge only (no entity, edge, field or score changed): E001,
E115, E1622, FN23a, L27a, L31a, OT01, OT03, PS01, RF02, RF07, RF08, RF15, RF16, RF19, RF24, RF28 and TM03, from 0.3 to
between 0.598 (L27a) and 0.998 (FN23a). Every other existing baseline is unchanged. `meta.json` names 199 passages,
818/903.

The coverage check counts behavioural fields only: a schema slot outside the engine (the agentic and reference
surfaces, the bundle's own record) and a container (a slot whose only content is the slots below it) are in neither
count. For each behavioural field it checks three things: a lorem passage tagged at the field (the bed manifest), a
read site in core (the field-step map, or core's list-reader table for a `vocabulary` list), and a call path in
core's call graph from a step of the lorem flow to that read site. It prints:

- the behavioural fields;
- **move a passage's graph when changed**: all three hold, and `field-responses.json` names a tagged passage whose graph
  is another one when this field alone has another value. Where only a confidence moves, the field is counted apart as
  well. A record stands while the bed writes the recorded value and the passage has the recorded text; otherwise the
  check asks for a new measurement;
- **known debt**: all three hold and no passage is known to move. That the block around a field is read is no proof;
- the accepted fields, by class; and the failing fields.

The check also looks the other way. The lorem bundle is loaded and every view of it read, with each key the engine asks
for noted; the `responses` command notes the same through whole runs. A key the schema does not declare fails the check.

`responses` measures one field at a time: a truth value is turned over, a number, a word or a list is replaced, and the
first tagged passage whose graph moves is the proof. `--fields TEXT` measures the fields whose path holds the text and
keeps the other records.

Limits of the coverage check. The split between `exercised_not_asserted` ("exercised but not asserted") and
`no_passage` rests on the reasons written in `field-coverage-known-gaps.json`, not on anything the check measures:
an entry can be moved between those two classes (both need the lorem bundle to set the field and, for a tagged field,
`overrides` naming every tagged passage) without the check failing. The check does not read the ideal graphs, so it
cannot tell whether a fact depends on a field. An empty list-reader table fails the check.

| class | meaning |
|---|---|
| `not_a_lever` | no passage could exercise it. The entry names a `basis` the check verifies against the schema's own text for the slot: `identity`, `retired`, `compile_only`, `deployment_pin`, `prose`, `single_legal_value`, `governance`, or `no_extraction_read` (the schema says core has no main-line read and the field-step map holds no read site of the field). A field on the TUNABLE surface is never `not_a_lever` |
| `exercised_not_asserted` | a passage exercises it, but no fact of any passage's ideal graph depends on it |
| `bundle_unset` | a real gap: the lorem bundle does not set this value |
| `not_on_flow` | a real gap: core does not read it on the lorem flow (the entry names the step that does) |
| `no_passage` | a real gap: the lorem bundle sets it and no passage tests it |

Of the 239 behavioural fields of schema 6.3.57, 118 move a passage's graph (2 of them only a confidence), 12 are on the
debt list and 109 are accepted without a passage of their own.

- The code is the library `kgspin_core.wiring_check` (bed, coverage, reads, responses, codegraph, graph,
  score, runner, report). Another
  tool may import it and add columns of its own to the same report instead of keeping its own runner.

The lorem bundle declares `embedded_master_factors.tail_common_penalty`, so the lorem check needs an ordinary-word
lexicon (a WordNet 3.0 directory in the format `kgspin_core.execution._ordinary_lexicon` reads). kgspin-core ships no
word list: by default the check reads the one kgspin-blueprint ships at `references/lexicon/wordnet-3.0/`, in the
blueprint checkout it tests against; `--ordinary-lexicon DIR` or `$KGSPIN_ORDINARY_LEXICON` names another. Without one
every passage is refused and reported as crashed. The baselines record the lexicon's pin in `baseline/meta.json`.

Baselines recorded with the passages on what a relationship rests on (EV01-EV73), on both flows. No existing baseline
moved. Where a baseline and its passage's ideal graph differ the engine is wrong, not the ideal: most of the contrast
passages (EV10, EV13-EV16A, EV18, EV19, EV23, EV24, EV26) admit a relationship the contrast takes back, and the title passages
(EV50-EV55) miss the leadership a title states and, on the fan-out flow, the name behind it.
`field-coverage-known-gaps.json` loses the inversion cues, the switch of their licence, a cue's weight and the cue
threshold, which now have passages.

Baselines recorded with the long document (LD01) and the name born by the span claim (SC01), on both flows, for the
fan-out flows without a cap on a document's names and with the relation model after `claim_spans`. No existing baseline
moved, on either flow. Both passages name `readings`, so putting `top_k: 50` back, or the old step order, fails the
check. On `lorem_fan_out` SC01 records a miss: the piece "Corvexa" is admitted beside "Corvexa® Desk Lamp". LD01
records a few of its filler places as entities there, which its ideal graph does not grade.

Baselines re-recorded for the two producers' own names and the strongest reading in front (blueprint schema 6.3.52),
and recorded with the licensing-setting passages (LW01-LW04). No edge and no entity appears or disappears on either flow
and no score changes on the older passages (1089/1236 and 1024/1236). What moves, 15 edges on `lorem_deep` and 12 on
`lorem_fan_out`:

- `sources` names `construction` where it named `anchor`, on an edge a possessive or a compound formed: EV01, EV02 (two
  edges), EV71, GS0189, PS01, PS04, PS16, PS17 and PS20 (two edges) on both flows, TM03 on `lorem_deep` and PS02 on
  `lorem_fan_out`.
- The confidence of EV30, EV31 and EV32's edge on `lorem_deep` (0.9954 to 0.6292, 0.9954 to 0.6294, 0.9858 to 0.6289):
  the relationship is judged on a summed floor there, and the edge carries the confidence of its strongest reading, the
  trigger word's (weight 1.0), not the model's (weight 0.6), which came first.

LW01-LW04 each change one setting of the licensing window, which judges edges on `lorem_deep`; there each meets its
ideal graph. On `lorem_fan_out` LW03 and LW04 record misses: the flow does not read the window for them.

Baselines re-recorded for admission judging each reading on its own worth (blueprint schema 6.3.53), and recorded with
the licence-weight passages (LW05-LW07). A reading of the text no longer replaces a proposal of the same fact: both stay
on the edge, and each is judged with what speaks against it. No entity changes and no older passage scores lower
(1204/1348 to 1211/1348 on `lorem_deep`, 1136/1348 to 1139/1348 on `lorem_fan_out`):

- Edges gained on `lorem_deep`, all true: EV03 (`Orvik Corporation -offers->` both products), EV04 (`Castrel Corporation
  -is_subsidiary_of-> Orvik Corporation`) and LU01 (three `competes_with`). The licence test refused the edge for its
  trigger word; it now takes that word's reading to 0 and leaves the model's to its own floor.
- Edges lost, all false: EV30 on both flows (the contradictor now lowers the summed mass too), and LW03 and LW04's
  `Orvik Corporation -offers-> Vessal Kit` on `lorem_fan_out` (the licensing window is read at admission, which both
  flows reach).
- Where a trigger word and the relation model read one edge, the reading in front is now mostly the model's: it was the
  trigger word's. The confidence shown changes on 11 and 8 edges; it is always what the reading in front
  states, and `worth` holds what admission judged.
- `support` rises on 57 and 134 edges, because a model's reading that a trigger word used to replace is now counted.
- Every edge with a floor per source now names its `producer`, and every reading its `against`, `worth` and `stands`.

LW05 and LW06 meet their ideal on both flows. LW07 does on `lorem_fan_out`, which does not parse the clause; on
`lorem_deep` it records one miss, the trigger word's reading of the nearest company as the buyer.

Baselines re-recorded for a contrast phrase denying only the words it introduces, and recorded with the contrast passages
(CT01-CT16, CX01-CX10). Of the 289 older passages 11 move on each flow, and none scores lower (1222/1360 to 1233/1360 on
`lorem_deep`, 1151/1360 to 1163/1360 on `lorem_fan_out`):

- Edges lost, all false: EV10, EV13 (two), EV14, EV15, EV16A, EV19, EV23, EV24 (two on `lorem_fan_out`) and EV26's
  `acquired`. Each took a name or a word the contrast sets aside.
- Edge gained, true: EV26's `Orvik Corporation -divested-> Harvell Corporation`, which the denied purchase excluded.
- LW05 and LW06 have a new text. "Without delay, acquired" no longer costs the trigger word its licence; an aside
  between dashes does.

The CX passages are written to break the rule: 3 of 10 meet their ideal on each flow, and the misses are left standing.
CX03 records the one true edge the rule costs ("without Harvell Corporation, which it acquired": "it" is not read as the
subject). CT07 and CT08 keep a false purchase stated wholly inside a contrast; CT12 admits one on `lorem_deep` because
"is almost absent" introduces nothing. CT16 holds the rule that a bound anchor a contrast denies refuses no proposal: were it to
refuse, `lorem_deep` would lose the true `Larkspan Corporation -is_subsidiary_of-> Orvik Corporation` and `lorem_fan_out`
would keep it on the trigger word's reading alone (0.2293 for 0.9903).

Baselines recorded with the passages on who offers what (OF01-OF21, there is no OF05), on both flows, for a contradictor
that lowers only the readings it joins or describes, a possessive before a common noun, and the generic-word sieve on every
fan-out edge. The twenty new passages meet 81 of 97 expectations on
`lorem_deep` and 92 of 97 on `lorem_fan_out`; no baseline of another passage moves.
`field-coverage-known-gaps.json` loses the generic-word sieve's two fields, which now have passages. The misses:

- OF01, OF02, OF03 and OF07 (`lorem_deep`): a written "we" or "our" is a subject candidate there only where the sentence
  names no other company, so the company beside it takes the main entity's product. OF07 misses the product on
  `lorem_fan_out` too.
- OF08: "a company" is read as the main entity, by the self-reference word on `lorem_deep` and by the relation model on
  `lorem_fan_out`.
- OF09: the true edge of its first sentence does not form, with or without this change. The false edge from "Pellam
  Corporation's deposits", which the engine before it gave on `lorem_deep` (0.333), is gone.
- OF14: the contradictor no longer lowers the main entity's own product, which misses the cue's floor by itself
  (0.100 against 0.3) on `lorem_fan_out` and is not proposed on `lorem_deep`.
- OF15 and OF20 (`lorem_deep`): the product is not typed. On `lorem_fan_out` both meet their ideal graph.

Baselines recorded with the passages on a name's last word (NW01-NW06), on both flows, for the stoplist's
`match: last_word`. They meet 24 of 28 expectations on each flow, and no baseline of another passage moves. The misses: NW06
is the known cost, a product whose name ends in a listed word; NW01 on `lorem_deep` (the product beside the badge is not
typed) and NW05 on `lorem_fan_out` (one of two purchases does not form) are the same without the entry.

## Binder baselines

The binder program (`python -m kgspin_core.master_binding`) has its own recorded outputs under
`tests/fixtures/binder_program/`, run by `tests/unit`:

- `expected-output-lorem.json`: the program's output on the lorem extract with no growth. Every field but
  `binder_fingerprint` (which names the program format, `growth=off` and the settings) must stay the same.
- `growth/<case>/`: one folder per growth mechanism. `case.json` is written by hand: the invented document, the
  candidates, the settings and the ideal outcome per name, as a careful reader states it. `extract.json`,
  `growth-input.json` and `growth-settings.json` are built from it, and `expected.json` is the program's recorded
  output. A case fails when the output differs from either the ideal or the recording.

After a change meant to move an output, re-record with
`pytest tests/unit/test_master_growth_lorem.py --record-binder-baselines`, check that every case still meets its
ideal, and say in the change's description which recordings moved and why.

Baselines recorded with the passages on who takes the parent's seat (PS31-PS48), on both flows, for a main entity that
fills only a seat the text leaves empty. All 18 meet their ideal graphs on both flows. `field-coverage-known-gaps.json`
loses `protagonist_role`, which now has passages. Four existing baselines move, the same way on both flows, all on
`bound_subsidiary`; no other reading moves, and the older passages score 1115/1259 on `lorem_deep` (1112 before) and
1048/1259 on `lorem_fan_out` (1045 before):

- EV11, EV13 and EV24 lose "Darvale Corporation bound_subsidiary Castrel Corporation" (0.5771, 0.8847, 0.7302), a relation
  model's proposal that reverses the seats the anchor's `bind` gave the pair in the same sentence. Their ideal graphs
  name it as absent.
- L27a keeps its edge and loses the model from its `sources` (0.598 to 0.3): the model reads "SpinCo's principal
  subsidiary is Quenby Ipsum Corp" the wrong way round for this relationship. The main entity's seat used to turn that
  proposal and count it as support; now it is refused, and the edge rests on the anchor alone.

PS49 ("Orvik Corporation is a wholly owned subsidiary.", with the other company as the main entity) is recorded beside
them: the main entity takes the parent's seat, which the text leaves empty, at the `filer_unwritten` weight its variant
sets. It meets its ideal graph on `lorem_deep` (4/4) and misses the edge on `lorem_fan_out` (3/4), whose binder weighs the
seats only where the anchor's sentence has two names. No other baseline moves with it.

Baselines recorded on both flows with the passages on what says that a capitalised word is a name (NP02-NP18, CP01-CP05).
All 22 meet their ideal graphs on `lorem_deep`; on `lorem_fan_out` all but NP08, where no detector reads the second
"Orchard" as a company strongly enough for the record's vote to carry it over the type's floor. `field-coverage-known-gaps.json` loses
the null prior's `arm` and `weight`, which now have a passage that moves, for every document and for a genre.
`weight_source` stays: a weight may stand only beside `declared`, so it never changes alone. No other baseline moves.

Baselines recorded on both flows with the passages on a main entity written behind a title (MT01-MT05), for the main name
matched without its title and before an alias. The person types keep titles in their names there. MT01, MT02 and MT04 fail
on the engine before: the alias took the seat (MT01, MT04), or the run was refused (MT02). MT03 and MT05 are controls
and read the same on both. All five meet their ideal graphs but MT05 on `lorem_deep`, which does not form the purchase its second sentence
states, with or without this change. No other baseline moves.

Baselines recorded on both flows with the passages on a list of names (NM73, NM74), for a run of capitals cut at a connector
word between two names the models read. The rule is on the fan-out flows. NM60 to NM68, which run on `lorem_fan_out` on both
beds, gain the name at the head of their list (NM62: its first mention) and meet their ideal graphs. Six more move on
`lorem_fan_out`: EV06 and NW05 gain the first company of two, NW05 with its purchase; GS0605 gains "Sarnet Suite" and its
offer; CR02 gains "Ombrel Murell" and its statement, on the type it has on `lorem_deep`; in TM02 the fragment "Index and
the Tamsin" is "the Tamsin". EV53 gains "Ostrevan Corporation" and, with it, a post the sentence does not state, which
`lorem_deep` forms too. NM74 is a control: the title is not cut, and it has too little evidence to be an entity. No other
baseline moves.

Baselines recorded on both flows with the passages on an ampersand between names (NM75 to NM78). On the engine before,
NM76's two legal names were one company on both flows, and NM75 lost a person on both. NM75 is right on `lorem_deep` now; on
`lorem_fan_out` it shows a known limit and still misses her. NM77 and NM78 are controls: a company whose name holds an
ampersand reads the same. No other baseline moves.

Baselines recorded on both flows with the passages on a name behind two connectives (NM79 to NM82). NM79, NM80 and NM82 fail
on `lorem_fan_out` on the engine before, which never took the name behind "of the", "for the" or "and the" as a candidate.
NM81 is a control: a company whose name holds "of the" stays whole. All four meet their ideal graphs. GS0605 gains
"Nimbrel Scanner" and its offer on `lorem_fan_out`. No other baseline moves.

Baselines recorded on both flows with the passages on a noun in apposition (AP01 to AP05). On the engine before, AP01 and AP02
had no relationship on either flow: the comma was read as a list's. AP03 to AP05 are controls, two lists and an apposition that
states no relationship of the bundle, and read the same on both. All five meet their ideal graphs. Twenty-seven existing
baselines move on `lorem_deep`, each by a gain that its sentence states: EV08 finds its subsidiary, a known miss until now, and
NM32, NM33, NM35 to NM41, NM43, NM44, NM46 to NM56, RF08, RF24, ST13 and ST14 ("<Name>, chief executive officer of
<Company>, ...") gain the leader edge of a post they had. On `lorem_fan_out` EV08 moves the same way, and OF06 gains that
"our subsidiary" is one of the main entity. No other baseline moves.

Baselines recorded on both flows with the passages on a possessive before a title and a name (PS50 to PS52). On the engine
before, PS50 on both flows and PS51 on `lorem_deep` gave a second person, title and name, with a second post. PS51 shows a known
limit on `lorem_fan_out`, which finds no person behind a title of two words, with or without this change. PS52 is a control: a
title alone is no person. No other baseline moves.

Baselines recorded on both flows with the passages on people behind titles (NM83 to NM86). The rule is on the fan-out flows,
where NM83, NM84 and NM85 lost people on the engine before; `lorem_deep` reads the same. NM86 is a control: a title alone is no
person. All four meet their ideal graphs. RF33 gains its person and his post on `lorem_fan_out`. So do NT12 and NT13, the
same sentence on two fan-out flows, and with them a post at the company that sued, at 0.3, which the sentence does not
state. No other baseline moves.

Baselines recorded on both flows with the passages on the two switches of a cue (LU02 to LU07, blueprint schema 6.3.56):
`formation.list_unit_claim` arms the list a cue heads, `formation.type_signature` the pairs of a sentence. LU02 to LU05 are one
sentence under the four combinations. On `lorem_deep` LU02 meets its ideal graph; LU03 and LU04 record the pairs' false edges,
LU05 finds the first rival only, and LU07 recorded a limit of the list, which read the subject of a second statement as one
more member. On `lorem_fan_out` neither switch forms an edge by itself: a claimed list gives its members their type, and the
edges come from the model and the anchors, so LU02 to LU05 read the same there. No other baseline moves.

Baselines recorded on both flows with the passages on where a list ends (LU07 to LU14): behind the item its first joining word
brings in. LU07 meets its ideal graph on `lorem_deep`, and so do LU08 (a comma before the joining word), LU09 (a joining word
inside a name), LU12 ("or"), LU14 and the controls LU10 and LU11. LU13 records the cost: of "B and C and D" the list has B and C.
On `lorem_fan_out`, where a claimed list forms no edge, the model's edges are all there is. LU14 is the same fault under an anchor:
"A acquired B and C, and D hired a stand" gave a weak `acquired` to D on `lorem_deep`, and no longer does. No other baseline moves.

Baselines recorded on both flows with the passages on the seat a sentence leaves empty (PF01 to PF17), under the four values of
`protagonist_role`. All meet their ideal graphs on both flows. On the engine before, `either` was read as `none` (PF01, PF03,
PF10), a main entity of the object's type took no seat where the two seats differ in type (PF14), and `lorem_fan_out` left
the seat empty (PF05, PF11, PF17), gave it to the second name of the object's list (PF09), or to a name of a type beside the
seat's (PF16). PF02, PF04, PF06, PF07, PF08, PF12, PF13 and PF15 are controls. No other baseline moves.

Baselines recorded on both flows with the passages on denials of denials (DN01 to DN09), on the seat reading order may give
(RO01 to RO07) and on the votes a possessive casts (RV01, RV02). On the engine before, DN01 lost its fact and DN09 kept one it
denies, on both flows; RO04 and RO05 had a weak wrong edge on `lorem_fan_out`; and both RV passages ended that flow's run. The
others are controls. Two passages record a known miss: RO06 on `lorem_fan_out` and RO07 on `lorem_deep`, as their notes say. No
other baseline moves.

CU03 is recorded again on both flows, for a new text: the relationship `offers` writes its own list of generic words, which
replaces the bundle-wide list. AS79, AS87, AS88, AS89 and AS91 are gone from the bed with their baselines: each showed one
relationship writing its own `assertion` or `contrast_weight`, which schema 6.3.57 writes for the whole bundle. AS02, AS07,
AS27, AS75 and AS78 hold the same sentences. EV12 moves on `lorem_deep`: "Rather than Jane Pell, Castrel Corporation is ..."
loses a `bound_person` edge to Jane Pell, which its ideal graph names as absent. The contrast phrases are written for the whole
bundle now, so they are asked of the seven relationships that had switched them off, and of `bound_person` with them. No other
baseline moves.

Baselines recorded on both flows with the passages on the verb a relationship's date and amount are read from (RF66 to RF70).
All meet their ideal graphs on both flows. On the engine before, the acquisition in RF66, RF67 and RF68 had the date or the amount of
another verb: of a payment or a suit. RF69 and RF70 are controls. RF52, the same clause behind "regarding", was a miss and gains its
date, 2019. No other baseline moves.
