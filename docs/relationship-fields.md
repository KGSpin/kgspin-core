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

For every admitted edge of a declared relationship, the readers look at the edge's **stating sentence** (its evidence,
located in the document) and write one entry per value found:

```json
{"field": "when", "value": {"start": "2019-03", "end": "2022-06"}, "raw": "from March 2019 until June 2022",
 "span": {"char_start": 41, "char_end": 72}, "status": "parsed", "by": "rules:fields/relationship-fields-en@0.1.0",
 "experimental": true}
```

`raw` is the sentence's own text at `span` (document offsets). `status` is `parsed` with a value, or `unparsed` with
the text only (a relative date such as "earlier this year", or a value the interface's shapes refuse, such as a
calendar error). No value is ever invented: a field the sentence does not state is not written.

In the extractor's output each edge carries its entries under `fields`. In the store document
(`execution.extract_document`) they become the assertion's `typed_metadata` (the interface's fields container), and
the fact's `typed_metadata` is the interface's roll-up of its assertions (`build_fact_rollup`): each distinct value
once, with the assertions that state it. `extract_document(..., document_time=...)` writes the document's date on
every fact's provenance.

## The rules

All of the readers' words and patterns are data: the relationship-field data directory (`fields.yaml` and its
sha256-pinned `manifest.json`), handed to a run as `--relationship-fields-data <dir>`; kgspin-blueprint ships the
English one. A bundle that declares fields and a run with no data is refused, never read as empty. `title` reads the
bundle's own `office_titles` list.

**The frame.** The tokens on the dependency path between the subject's and the object's head tokens. Its governing
verb is the deepest token of the path tagged as a verb or an auxiliary (the language pack's `dependency_roles`).

**Attachment.** A candidate value belongs to the relationship only when its head tokens reach the frame:

- without passing another verb, auxiliary or noun: a date in a relative clause ("which was founded in 1998") or
  under another event's noun ("after its merger in 2019") is not the relationship's;
- through a preposition only when it is one of the data's `relationship_prepositions`, the ones that introduce a
  deal's price or date ("for", "in", ...): "A acquired B, with $3 billion in assets" gives no amount;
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
  year alone only after one of the `year_leads` words ("in 2020"); then the unparsed forms. A date keeps the
  precision it is written at (`2019`, `2019-03`, `2019-03-01`).
- `amount`: a currency (symbol, code or word) with a number and an optional scale word; an `approximate_markers`
  word directly before it sets `approximate` and is part of `raw`.
- `version`: a `version_forms` match written directly beside the subject or the object (inside the product's name,
  or right after it). A number alone is never a version: it may be the name ("Quellor 10").
- `title`: an `office_titles` entry on the frame or directly under it, never one hanging from an endpoint ("A, chief
  executive officer of B, joined C" gives the edge with C no title); or, where the relationship has no verb, one
  written directly before an endpoint's name that it modifies ("Chairman A of B").
- `tense` is the state of the relationship at the document's date, in this order: a `future_auxiliaries` auxiliary
  of the governing verb (future); a `past_markers` phrase that attaches ("former", "formerly", "previously", "no
  longer"), so only within its own conjunct ("previously offered X and now offers Y" marks X only) (past); a present
  finite verb form (`tense_morphology` names the feature), except that a present perfect auxiliary ("has served")
  leaves the tense open (present); last, the relationship's own dates against the document's date. A past verb form
  alone writes no tense: "A joined B" begins a role that still holds. "A acquired B in 2019" is past from its date
  when a document date (`--document-date`) is given, and has no tense without one. An ended role is kept, marked
  past. The tense reader never decides whether an edge is admitted: a bundle's `negation` list does that, before.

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

`kgspin_core.relationship_fields.agentic` builds the request for one stating sentence, parses an agentic producer's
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
- A word in both a bundle's `negation` list and the data's `past_markers` ("formerly" in the lorem bundle's
  holds_position_at) drops the edge before its fields are read, so the past marker never applies (RF29, missed).
