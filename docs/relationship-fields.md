# Relationship fields and the mentions record

> **Experimental.** This work lives on the `experimental` branch, not on `main`: it is not stable, its formats and
> behaviour may change without notice, and it is proven together with the other features on this branch before any of it
> is merged to `main`. It depends on the `experimental` branch of kgspin-interface, pinned by commit.

A relationship can carry **fields**: values its stating sentence gives about it. There are five: `when` (a date or a
range), `tense` (past, present or future), `version` (written beside a product's name), `amount` (money) and
`title` (a position title). Dates and amounts are values on the relationship, never entities.

A bundle declares which fields each relationship reads (`relationships.<REL>.fields`, schema 6.3.49), each with an
`experimental` marker that is copied onto every entry it writes. A bundle that declares no field gets exactly the
output it got before: the step returns the edges unread and parses nothing.

## What is written

For every admitted edge of a declared relationship, the readers look at the edge's **stating sentence** and write one
entry per value found:

```json
{"field": "when", "value": {"start": "2019-03", "end": "2022-06"}, "raw": "from March 2019 until June 2022",
 "span": {"char_start": 41, "char_end": 72}, "status": "parsed", "by": "rules:fields/relationship-fields-en@0.2.0",
 "experimental": true}
```

`raw` is the sentence's own text at `span` (document offsets). `status` is `parsed` with a value, or `unparsed` with
the text only (a relative date such as "earlier this year", or a value the interface's shapes refuse, such as a
calendar error). No value is ever invented: a field the sentence does not state is not written.

In the extractor's output each edge carries its entries under `fields`. In the store document
(`execution.extract_document`) they become the assertion's `typed_metadata` (the interface's fields container), and
the fact's `typed_metadata` is the interface's roll-up of its assertions (`build_fact_rollup`): each distinct value
once, with the assertions that state it. The extractor writes that document with `--extract-document`; the date given
as `--document-date` is each fact's `document_time` when it names a day or an instant.

## The stating sentence

The stating sentence is the whole layout sentence the edge was formed in, read from the document's own text at that
sentence's place. It is never the edge's `evidence` quote: producers cut that quote at 300 characters, and a value,
or an endpoint, written after the cut would be invisible. The sentence is found the way the relationship sieve
recovers it:

- an edge formed across sentences reads the stretch its formation covers, from the first of its sentences to the
  last (a line break inside it included);
- any other edge reads the layout sentence its evidence opens, compared up to whitespace (runs of whitespace read as
  one space, the equality the evidence offsets use) and that holds every endpoint the engine placed; when its
  evidence opens several sentences, the one of them that does.

The endpoints are read where the engine placed them in that sentence: each seat's position in the edge's
`endpoint_provenance` record, which places an endpoint written after the cut, or in a quote two sentences share, in
the full sentence the quote was cut from. The edge's `subject_span` and `object_span` lie inside the cut quote only,
so they are not what the readers use. An endpoint that record leaves unplaced has no frame, and no value is written.

When no sentence is found (or the one found does not hold the endpoints), several are found that the endpoints do
not tell apart, or the sentence is a clause
the layout pass wrote (a signature or officer-table render, which has no place in the document), no field is written
and the run record says which (`fields_sentence_unlocated`, `fields_sentence_ambiguous`,
`fields_sentence_synthetic`). A wrong value is worse than none. The 300-character evidence quote itself is unchanged.

## The rules

All of the readers' words and patterns are data: the relationship-field data directory (`fields.yaml` and its
sha256-pinned `manifest.json`), handed to a run as `--relationship-fields-data <dir>`; kgspin-blueprint ships the
English one. A bundle that declares fields and a run with no data is refused, never read as empty. `title` reads the
bundle's own `office_titles` list.

**The frame.** The tokens on the dependency path between the subject's and the object's head tokens. Its governing
verb is the deepest token of the path tagged as a verb or an auxiliary (the language pack's `dependency_roles`),
except a see-through participle: a word of the data's `membership_participles` ("including", "comprising") in a
modifier role (its dependency role, or for a conjunct the role of the word it is conjoined to, is one of the pack's
`clausal_modifier` or `preposition` labels) whose own object is an endpoint. "Acquired several units in 2019,
including X" names X as one of the units, so the verb above the participle, "acquired", governs and the year is
read. Every other participle in a modifier role stays the governing verb when the path runs through it, as
"excluding", "following", "regarding", "acquiring" and "as and if declared by" do: the dependency role alone cannot
tell a member from another event or from a thing left out ("expanded in 2020 following its acquisition of X" gives
the acquisition no date), so nothing beyond it is read and its own form gives no tense. A participle in a modifier
role can state the relationship itself: a reduced relative ("X, acquired by Y in 2019, makes valves") is read as the
clause that states it. The noun a see-through participle hangs from is the group the member belongs to: a value that
reaches the relationship there is the group's ("reported revenue of $90 million in 2021, including X" gives no
date). An edge whose path runs through a see-through participle is a member's edge, wherever the parse hangs the
participle: the verb's values describe the whole group, so the member reads only a single date (a full or partial
date or a year, never a range, an open range such as "since 2015", or an unparsed time) and the tense that date
gives against the document's date, and never an amount. "Acquired several units for $90 million in 2019, including
X" gives X 2019 and no amount; "has acquired several units since 2015, including X" and "acquired units from 2015
to 2019, including X" give X no date and no tense; "will acquire several units in 2025, including X" gives 2025 and,
with a document date before it, future. A date written in the member's own phrase is the member's and replaces the
group's ("acquired several units in 2019, including X in 2018" gives X 2018); when a date in that phrase is refused
for any reason ("including X, founded in 2015"), the member's date is unknown and none is written.

**The frame must state the relationship.** The verb between the two names may say something else. In "A paid $5 million in
2021 to B, which it acquired in 2019" it is "paid", and the acquisition stands in the clause on B. The relationship's own
cues, where the anchor scan found them in the sentence, tell the two apart. A cue belongs to the verb above it, or to the
path where it stands in the phrase of a word on it ("Chairman A of B", "A's majority-owned unit is B").

- Where a cue belongs to the path, the path is the frame.
- Where its verb stands in a relative clause on one of the names, and that clause speaks of both ("which" for the one, its
  one other pronoun, as subject or object, for the other), that clause is the frame: the acquisition above is dated 2019 and
  has no amount.
- A cue in any other clause leaves no frame, and no value is written: "sued B in 2021 after it acquired the company in 2019"
  gives the acquisition no date. A cue whose statement names somebody else is left aside, so "bought B in 2019 and acquired
  C in 2021" gives B 2019.
- Where the sentence writes no cue, the path is the frame, as it is for a relationship that declares no cue. Only a
  relative clause that speaks of both names takes that away: with no cue, nothing says which verb states the relationship
  ("paid $5 million to B, which it took over in 2019" gives no value).

**Attachment.** A candidate value belongs to the relationship only when its head tokens reach the frame:

- without passing another verb, auxiliary or noun: a date in a relative clause ("which was founded in 1998") or
  under another event's noun ("after its merger in 2019") is not the relationship's. An amount may pass one kind of
  noun: a word of the data's `price_nouns` that hangs from one of the `relationship_prepositions`, because it names
  the relationship's own price, when the amount stands inside that noun's phrase ("in a $40 million deal") or is
  linked to it by a `price_links` preposition ("for a purchase price of $40 million", "for total consideration of
  EUR 12.5 million"), and no `amount_rates` word hangs from the noun ("a price per share of $40"). "Recorded an
  impairment charge of $8.9 million", "for a price above $40 million" and "for a price well above the $40 million
  paid for Z in 2019" give no amount;
- through a preposition only when it is one of the data's `relationship_prepositions`, the ones that introduce a
  deal's price or date ("for", "in", ...): "A acquired B, with $3 billion in assets" gives no amount. An amount the
  parse hangs directly on a word of the relationship (no word between) is its price only when that word is the
  governing verb and one of the data's `payment_verbs`: "A paid $40 million for B" gives $40 million; "acquired B
  for a price twice the $40 million paid by C", which the parser reads with the amount as the object of "acquired",
  gives none;
- not at an endpoint's own token, except the object's through such a preposition (the parser hangs "for EUR 12.5
  million" on the verb or the object alike): "A, with $3 billion in revenue, acquired B" and "acquired B, a $3
  billion company" give no amount;
- with no other verb between that point and the governing verb: "A said in 2020 that it acquired B" gives no date.

**A wrong value is worse than none.** When two or more distinct values of one field attach to one edge, none is
written and the run record notes the field `ambiguous`. The parse ties a value to its own conjunct where it hangs
under that conjunct; where it hangs every date on the one verb ("acquired X in 2019 and Y in 2021"), neither edge
gets a date.

**All candidates are found first**, then each is kept or refused:

- `when`: range forms first ("from March 2019 until June 2022", "since 2019"), then full and partial dates, then a
  year alone only after one of the `year_leads` words ("in 2020"); then the unparsed forms. A date joined to another
  date by an `alternative_conjunctions` word ("acquired X in 2019 or 2020") is one of two alternatives and is not
  written. A date keeps the
  precision it is written at (`2019`, `2019-03`, `2019-03-01`).
- `amount`: a currency (symbol, code or word) with a number and an optional scale word; an `approximate_markers`
  word directly before it sets `approximate` and is part of `raw`. An amount right after an `amount_limits` phrase
  ("less than $40 million", "up to $40 million") or right before an `amount_limits_after` phrase ("$40 million or
  more", "for consideration of $40 million or less") is a bound and one right before an `amount_rates` phrase ("$12
  per share") is a rate: neither is written.
- `version`: a `version_forms` match written directly beside the subject or the object (inside the product's name,
  or right after it). A number alone is never a version: it may be the name ("Quellor 10").
- `title`: an `office_titles` entry on the frame or directly under it, never one hanging from an endpoint ("A, chief
  executive officer of B, joined C" gives the edge with C no title); or, where the relationship has no verb, one
  written directly before an endpoint's name that it modifies ("Chairman A of B").
- `tense` is the state of the relationship at the document's date. A verb joined to verbs of other times that share
  its complement ("is, was or will be a member of X", "acquired and will integrate X", "offered, and will offer
  again, X") states several times at once and gives no tense. The one mix that is read is a past and a present
  joined as facts that both hold ("offered and still offers X": it held and still holds, so present), not as
  alternatives (an `alternative_conjunctions` word: "was or is"); a verb form with no time of its own ("acquired and
  integrated X in 2019") adds none. Otherwise, in this order: a `future_auxiliaries` auxiliary
  of the governing verb (future); a `past_markers` phrase that attaches ("former", "formerly", "previously", "no
  longer"), so only within its own conjunct ("previously offered X and now offers Y" marks X only), or that is the verb
  the governing verb completes ("ceased to compete with X") (past; a phrase that is the verb of another clause marks
  nothing here); an infinitive (`infinitive_markers`) that a verb takes ("plans to acquire X", "agreed to acquire X")
  or that says what a noun is for ("an agreement to acquire X"), unless the verb is one of `realised_infinitives` ("continues to
  offer X") (future); a present
  finite verb form (`tense_morphology` names the feature), except that a present perfect auxiliary ("has served")
  leaves the tense open (present); the relationship's own dates against the document's date; last, an
  `end_markers` word that attaches to a past verb form ("was a member of X until the merger") (past). A past verb form
  alone writes no tense: "A joined B" begins a role that still holds. "A acquired B in 2019" is past from its date
  when a document date (`--document-date`) is given, and has no tense without one. An ended role is kept, marked
  past. The tense reader never decides whether an edge is admitted: a bundle's
  `relationship_defaults.precision.assertion` does that, before, for what a sentence denies or only supposes.

## The mentions record

A bundle may switch on `mentions_record` (`enabled`, `labels`). The run then writes one record per document
(`<doc>-mentions.json` from the extractor; the interface's `MentionsRecord`): every span the run's syntax model labels
with a kept label, per sentence, linked to an admitted entity when it covers that entity's span exactly, and the
governing verb, auxiliaries and morphology of every sentence that states an admitted edge, keyed by the edge's
decision event. A record over any interface cap (mentions, edge verb lines, labels, edge ids per line, auxiliaries
per line) is **refused whole** with a `mentions_over_cap` event, and one the interface refuses for any other reason
with `mentions_invalid`; it is never cut, and the document's run goes on.

## Flows that do not parse

Both read the flow's own parse, so they run only in a flow that holds a step whose capability parses
(`Capability.parses`: the trigger rule, the relation model, the relationship binder and candidate discovery). In a
flow that holds none (the agentic flows) declared fields are skipped with a `fields_flow_does_not_parse` event (the
agentic hook is their path there), and a bundle that switches the mentions record on is refused by name
(`MentionsUnavailable`), as a mechanism that needs the parser is refused where none is declared. In a flow that
parses but whose syntax model cannot be read, both are refused for the run with a recorded reason
(`fields_parser_unavailable`, `mentions_parser_unavailable`) and the edges pass on unchanged: never a crash, never a
silent success.

## The agentic hook

`kgspin_core.relationship_fields.agentic` builds the request for one stating sentence (the whole sentence the
deterministic step located for the edge, read from that run's record, `<doc>-ledger.jsonl` beside the output; an edge
the record gives no sentence gets no request), parses an agentic producer's
answer into the same entries (with `by` naming the producer) and checks it: an undeclared field is dropped, `raw`
must occur once in the edge's own sentence (the span is computed from there), a value of the wrong shape is kept
`unparsed`, and an edge with no located sentence gets no request. A value must be the sentence's own, read from its
own `raw`: `raw` may not hold both endpoints' names (`raw_holds_the_relationship`), and a `when` value's every date,
and an `amount`'s number and currency, must be ones the deterministic readers read inside `raw` (a date may be
coarser than the one read, never finer; `value_not_in_raw`). The answer is read the way the engine's other agentic
replies are read (fenced JSON cleaned, else the first `{...}` span). The request text (instruction, field guide, answer
shape, rules) is data: the `agentic_prompt` block of the field data file. It calls no model by itself:

```bash
python -m kgspin_core.relationship_fields.agentic --outputs <lorem run folder> --bundle <lorem.compiled.json> \
    --relationship-fields-data <dir>
# add --backend <name> [--model <id>] [--backend-options <JSON>] [--write <folder>] to ask a model and write
# the checked entries (--backend-options is handed to the backend's constructor as it is)
```

## Known limits

Each is recorded by the lorem passage named with it, except the first, which no passage grades.

- A relationship stated in several sentences keeps one stating sentence (the first), so only that sentence's values
  are read. No lorem passage grades it: the lorem bed states a repeated relationship only with the same values (RF06
  states one acquisition twice with one date); a relationship restated with another date is not tested.
- Two objects of one verb with their own dates ("acquired X in 2019 and Y in 2021"): the parse hangs both dates on
  the verb, so neither edge gets a date (RF18, missed rather than wrong).
- Telling an event relationship ("acquired", over once it happened) from a state relationship ("serves as", which
  holds until it ends) needs a fact about the relationship in the bundle that does not exist yet. Until it does, a
  past verb form gives no tense for either, and a date before the document date reads past for both (RF24, RF30,
  RF31).
- A line break ends a layout sentence. An edge formed inside one line reads that line only, so a value written on
  the next line of the same sentence is not read (RF37, missed). An edge whose names stand on both sides of the line
  break is formed across the two layout sentences and reads both (RF36).
- A legal form that ends in a period and is followed by a parenthesis ("Quellor Inc. (Orbex: QLR) completed ...")
  ends a layout sentence, so a date written before the name stands in another sentence than the anchor; on the lorem
  bed the edge itself is not formed there (RF38, missed). The
  sentence splitter's abbreviation list holds no legal forms; adding them would change sentence boundaries for every
  step, not only this one, and is not done here.
- Signature and officer blocks ("Name: ... Title: ...") are read by the layout pass into clauses it writes itself;
  those clauses have no place in the document, so their edges carry no field (`fields_sentence_synthetic`). No table
  reader exists for them.
- A participle in a modifier role that is not a member word stays the governing verb, so a value beyond it is not
  read even where the relationship is the one it modifies: "acquired the business of X, excluding its Asian
  operations ("Y"), in 2019", where the defined term names the business acquired, gives the edge to Y no date; nor
  does "when, as and if declared by X, ..." give a tense (RF39 grades the near miss: an edge to the company left out
  gets no date).
- A relationship stated in a relative clause is read there only where the clause's own pronouns stand for the two names
  ("paid $5 million in 2021 to X, which it acquired in 2019": RF66, RF52). "Which the company acquired", "which was acquired by
  it", "whose shares it acquired", "a valve maker it acquired" and "X, acquired in 2019" behind another verb give no value.
- Where neither the verb between the names nor the one in such a clause is a cue, no value is written, also where the first
  one's was right: "bought X, which it had supplied since 2010, in 2019" gives no date, as "bought" is no cue of the lorem
  bundle; "acquired X, which it had supplied since 2010, in 2019" gives 2019 (RF69).
- A cue that is a noun belongs to the verb above it. In "paid X $5 million in 2021 after its acquisition of the company in
  2019" that is "paid", so the acquisition gets the payment's date and amount. No lorem passage grades it.
- A member named through a see-through participle when the parser hangs the year on the group noun ("acquired in
  2019 several units, including X", where the parse reads "2019 several units" as one phrase): the year reaches the
  relationship at the group noun, so it is the group's and is not read. The parse is the same as "announced in 2018
  several acquisitions, including X", where the year is the announcement's, and only the verb's meaning tells them
  apart, so neither gets a date (RF63, missed rather than wrong).
- A member's edge reads no tense from the verb, only from its own single date: "will acquire several units,
  including X", with no date, gives X no tense.
- Proceeds are not read as a price: "for net proceeds of $9 million" names what a seller received, which is not the
  buyer's price, so `price_nouns` holds no "proceeds" and the amount is not written. Reading proceeds on the
  divested side would be a separate, declared rule.
- A member whose own phrase holds a date that is refused gets no date even where the group's date would be right
  ("acquired several units in 2019, including X, which it had agreed to buy in 2017").
- Two group dates on one verb ("acquired several units in 2019 and others in 2020, including X") are ambiguous, so
  the member gets no date, as RF18.
- A relationship read through another event's noun that the parse puts on the path ("completed in 2019 the
  integration of X", with or without "several units, including") takes that event's date; this predates the member
  rule.
- An approximation written after the amount ("$40 million or so", "or thereabouts", ", more or less") is written
  with `approximate` false: `approximate_markers` are read before the amount only.
- A limit phrase of `amount_limits_after` that does not close the amount refuses a right amount too ("for $40
  million and over three years invested ...", "for $40 million at least in part with debt"): missed, not wrong.
- An amount followed by a contingent part ("$40 million plus up to $10 million in earn-out payments") writes the
  fixed part, $40 million; the bound on the contingent part is not written.
- A word in both a bundle's `denial_words` and the data's `past_markers` refuses the edge before its fields are read, so
  the past marker never applies. No bundle of kgspin-blueprint lists a word in both.
