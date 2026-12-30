# Master growth

> **Experimental.** This work lives on the `experimental` branch, not on `main`: it is not stable, its formats and
> behaviour may change without notice, and it is proven together with the other features on this branch before any of it
> is merged to `main`. It depends on the `experimental` branch of kgspin-interface, pinned by commit.

After extraction, the binder program (`python -m kgspin_core.master_binding`) binds each extracted name to a
master record from a staged snapshot, by a fixed ladder of rules (identity keys, names and aliases, out of
coverage). Master growth is a step after that ladder, for names it left unbound: it can bind a name to a master
someone else holds, add a new spelling to a master, hold a name as evidence, or make a new master.

Growth never writes anything. It returns what should be written; whoever owns the master list decides to apply it.

## What decides

Each type has a growth setting with one of three modes:

- `off` (also when the type has no setting): nothing changes. The output is the same as without growth.
- `snap_only`: an unbound name is bound to an existing master whose name or alias is equal (ignoring case and
  spacing; punctuation counts, so "Hub-Pro" is not "Hub Pro") or a close variant. Nothing is ever created and no
  alias is added. A name with nothing to bind to, that takes part in a relationship, is held as evidence
  (`admission_held`, recording the hold test); otherwise it ends `snap_only`.
- `grow`: as `snap_only`, and a close variant is added to its master as a new alias; a name with nothing to bind to
  is made into a new master when the evidence is enough (see admission below), else it is held.

For each name, in a fixed order (the order of the names' keys, never the order of the input files):

1. **Equal name.** A candidate master whose name or alias equals the name binds it, with no write. Two such
   candidates are a tie: the name is left unbound, never guessed.
2. **Close variant.** Otherwise each candidate is scored. Core's own score is the mean of the share of words the
   two names have in common and how few single-character edits turn one into the other. The best candidate binds
   the name when its score reaches the setting's threshold and leads the next one by a fixed margin (0.10). A name
   of one word binds only to an equal name.
3. **Admission.** Otherwise, under `grow`, a new master is made when the name has been seen in at least
   `min_documents` documents, in at least `min_genres` genres, and with the same maker in at least
   `min_same_maker_documents` documents (counting this one and the evidence held from earlier documents). A name
   that fails is held when it takes part in at least one relationship (`admission_held`), else it ends
   `admission_refused`; both record the tests they ran.

When `maker_must_agree` is set, a candidate is used only when it has no maker or shares a maker with the name. A
name's makers come from the document's hierarchy relationships, and only a maker bound to a master counts: a
maker with no master has an id that belongs to its document alone, so it is UNKNOWN. An unknown maker neither
agrees nor conflicts, is never recorded on a master, and never counts toward `min_same_maker_documents`. A name
that is equal to a candidate of another known maker is left unbound (`maker_conflict`) rather than made into a
second master of the same name.

Two names in one document that end on the same master are both kept only when each is an equal name; a close
variant that collides is left unbound (`same_document_veto`). A name grown in a document can be bound to by later
names of the same document with an equal name, but not by a close variant: two spellings such as "Kestrel Hub
Pro" and "Kestrel Hub-Pro" in one document with no master yet become two masters.

A new master's id is made from its type family and name (`grown:<id>`), so the same name grows the same master in
any run.

Every decision is recorded in the output (`growth_decision` on the name's binding): the step, the reason, the
candidates with their scores, the tests, and what it would write.

## Ranking

`match.ranking` chooses whose score decides a close variant: `core` (the starting value), `source` (the candidate
source's own score, on the scale it declares), or `blend` (a weighted mean, `blend_weight` being the source's
share). When any candidate has no source score, core's score is used for all of them and the decision records
`core_fallback`; a name decided by an equal name records `core` instead, since names, not scores, decided it.

## Settings

Growth settings live in their own file (`kgspin-growth-settings/1`), passed with `--growth-settings`:

```json
{"format": "kgspin-growth-settings/1",
 "types": {"GADGET": {
   "master_growth": {"mode": "snap_only", "match": {"threshold": 0.85, "maker_must_agree": true}},
   "master_growth_by_genre": {"news_article": {
     "mode": "grow", "match": {"threshold": 0.9, "maker_must_agree": false},
     "admission": {"min_documents": 2, "min_genres": 1, "min_same_maker_documents": 0}}}}}}
```

The decisions and the output record the settings as `file:` and the SHA-256 of the file's bytes. `bind_with_source`
is handed the parsed settings, not the file: give it the file's hash as `settings_source` to record the same
value; without one it records the SHA-256 of the settings' canonical JSON.

A genre's record replaces the type's base record whole. A document's genre must be given, and both the document's
genre and every genre key must be among the genre ids passed with `--genre-of-record`. An unknown key, a value with
more than six decimal places, or a blend weight without `blend` ranking is refused, never ignored.

## Running it

The binder program takes the candidates as a file (`--growth`, format `kgspin-core-growth-input/1`): for each name
to decide, the candidates a source found and the evidence it holds. Or it asks a source itself:
`--source <module>:<factory> --genre <genre id>` (see [master-data-hook.md](master-data-hook.md)). From Python, `bind_with_source` asks a source
directly:

```python
from kgspin_core.master_binding import bind_with_source

bound = bind_with_source(document, service, compiled, settings_file, "news_article", source,
                         genres_of_record=["news_article", "sec_filing"])
bound.result.growth.output   # the writes, held rows and maker observations
```

`python -m kgspin_core.growth_folder` runs growth over a folder of extracts, one after another, with the
in-memory reference source; `tests/fixtures/growth_folder/` is a small example.

## Bring your own source

[master-data-hook.md](master-data-hook.md) has a complete example, run from Python and from the command line.

A candidate source is any object that follows the protocols in `kgspin_interface.candidate_source`:

- **Lookup** (`capability: "lookup"`): `describe()` and `lookup(name, entity_type, type_family, doc_id=...)`,
  returning the masters that might be this name, ranked by the interface's order. A lookup source can serve
  `off` and `snap_only`; growth set to `grow` against it is refused (`source_lookup_only`), because it keeps no
  evidence to admit by.
- **Store** (`capability: "lookup_and_store"`): also `state()` (where its master list is), `held(...)` (evidence
  from earlier documents) and `apply(output)` (applies a growth output, all or nothing). `bind_with_source` reads
  the state before the lookups and refuses to apply if it has moved since. A store shared by several writers should
  also compare and set inside `apply`, as the reference store does with `expected_state`.

A source may report its own score for each candidate, with the scale it uses (`score_scale`); the raw score travels
as decimal text beside its value in millionths.

`kgspin_core.master_sources.InMemoryCandidateStore` is the reference store: it keeps everything in memory and is the
example to follow. Check your own source with the interface's conformance kit:

```python
from kgspin_interface.testing import candidate_source_conformance

for check in candidate_source_conformance(make_source):   # make_source(seed) -> your source, loaded with seed.masters
    check()
```
