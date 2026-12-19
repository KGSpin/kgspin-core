# The master-data hook

> **Experimental.** This work lives on the `experimental` branch, not on `main`: it is not stable, and its formats
> and behaviour may change without notice. It depends on the `experimental` branch of kgspin-interface, pinned by
> commit.

Core does not master entities. After extraction it binds each extracted name to a master record that someone else
holds, and records how it decided. The master data comes from you, through two inputs:

- **The master snapshot** that the binding ladder reads (identity keys, names and aliases, coverage): a staged
  snapshot directory (`--snapshot`), or from Python a `MasterBindingService` built from a mapping
  (`MasterBindingService.from_mapping`). This is data you export, not code core calls.
- **A candidate source**, for names the ladder leaves unbound: any object that follows the protocols in
  `kgspin_interface.candidate_source`. This is the hook. Core asks it for candidates and, for a source that stores,
  hands it what should be written. Nothing is registered: you pass the object in (Python) or name its factory
  (command line).

## The contract

| Level | `capability` | Methods | What it is for |
|---|---|---|---|
| 1, `CandidateLookup` | `lookup` | `describe()` returns a `CandidateSourceInfo` (name, capability, version, score scale); `lookup(name, entity_type, type_family, *, doc_id)` returns `GrowthCandidate` rows in the interface's candidate order | Binds names to masters that exist (`off`, `snap_only`). Setting a type to `grow` against it is refused (`source_lookup_only`). |
| 2, `CandidateStore` | `lookup_and_store` | also `state()` (where the master list is now), `held(would_be_id, *, doc_id)` (evidence from earlier documents), `apply(output)` (stores one growth output, all or nothing) | Also adds aliases and new masters when the evidence is enough (`grow`). |

A lookup must always include the masters whose name equals the query and the master whose id is the query's grown
id, keep every tie at a cut, and refuse more than the interface's ceiling (`candidate_overflow`) rather than cut. A
source may give its own score with the scale it uses (`score_scale`); see [master-growth.md](master-growth.md).

Not covered: the binding ladder itself (it reads the snapshot, not the source), how your service searches or
stores, and its access control. The output records the source's `name` (the growth block's `source`), not its
version, so it does not show when the source's data changed: until the output carries the version, record the
source's version (its `describe().version`) in your own run record.

## A minimal source

A lookup-only source over a fixed table; a real one would call its own service inside `lookup`:

```python
"""A master-data service of your own, as a level 1 candidate source (lookup only)."""
from kgspin_interface.candidate_source import CandidateSourceInfo
from kgspin_interface.master_binding import raw_name_of
from kgspin_interface.master_growth import (
    GROWN_AUTHORITY, GrowthCandidate, grown_master_id, rank_candidates)


class TableSource:
    """Answers from a list of masters; a real source would call its own service here."""

    def __init__(self, masters):
        self.masters = list(masters)  # (master_id, canonical_name, aliases, entity_type, type_family)

    def describe(self):
        return CandidateSourceInfo(name="my-master-service", capability="lookup", version="1")

    def lookup(self, name, entity_type, type_family, *, doc_id):
        words = set(raw_name_of(name).split())
        grown_id = grown_master_id(GROWN_AUTHORITY, type_family, name)
        found = []
        for master_id, canonical, aliases, etype, family in self.masters:
            names = (canonical, *aliases)
            if family == type_family and (master_id == grown_id or any(
                    words & set(raw_name_of(n).split()) for n in names)):
                found.append(GrowthCandidate(
                    master_id=master_id, canonical_name=canonical,
                    aliases=tuple(sorted(set(aliases))), entity_type=etype,
                    type_family=family, search_rank=1))
        return rank_candidates(found)  # the interface's one candidate order, ranks 1..n


def make_source():
    """The factory the binder program calls: --source my_source:make_source"""
    return TableSource([("acme:pad-1", "Kestrel Pad", ("KP-1",), "GADGET", "PRODUCT"),
                        ("acme:hub-2", "Vexor Hub", (), "GADGET", "PRODUCT")])
```

Save it as `my_source.py` on the Python path, with a settings file that binds `GADGET` names to masters that exist
(`settings-snap.json`):

```json
{"format": "kgspin-growth-settings/1",
 "types": {"GADGET": {"master_growth": {"mode": "snap_only", "match": {"threshold": 0.85, "maker_must_agree": false}}}}}
```

**From the command line**, against the repository's example extract, snapshot and artifact:

```
python -m kgspin_core.master_binding \
  --extract-json tests/fixtures/growth_folder/extract-03.json \
  --snapshot tests/fixtures/binder_program/snapshots/lorem/7777777777777777777777777777777777777777777777777777777777777777 \
  --artifact tests/fixtures/binder_program/artifact-lorem.json \
  --source my_source:make_source --genre news_article --growth-settings settings-snap.json \
  --genre-of-record news_article --genre-of-record sec_filing
```

The document's one name, "KESTREL PAD", is not in the snapshot; the source offers "Kestrel Pad", and the name binds
to it. From the output (one JSON object), shortened:

```
"growth": {"format": "kgspin-core-growth-output/1", "source": "my-master-service", "writes": [], "held": [], ...}
"growth_decision": {"name": "KESTREL PAD", "mode": "snap_only", "step": "exact_alias", "state": "bound",
                    "resulting_id": "acme:pad-1", "candidates": [{"master_id": "acme:pad-1", "search_rank": 1, ...}], ...}
```

`--source <module>:<factory>` imports the module and calls the factory with no arguments. This runs the named
module's code with your permissions, so name only code you trust; only the command line can choose it, never
anything in a document, bundle or settings file. It replaces `--growth`
(a file of candidates you looked up yourself, format `kgspin-core-growth-input/1`), and `--genre` gives the
document's genre, which a growth file carries itself. The program stores nothing, also for a level 2 source: you
apply the printed `growth` block to your store.

**From Python**, the same document:

```python
import json
from pathlib import Path
from kgspin_interface.ingest import ExtractDocument
from kgspin_core.binder_program import kg_dict, load_snapshot_service
from kgspin_core.master_binding import bind_with_source
from my_source import make_source

fixtures = Path("tests/fixtures")
compiled = json.loads((fixtures / "binder_program/artifact-lorem.json").read_text())
service, _ = load_snapshot_service(fixtures / "binder_program/snapshots/lorem" / ("7" * 64), compiled)
document = kg_dict(ExtractDocument.model_validate_json(
    (fixtures / "growth_folder/extract-03.json").read_text()))
bound = bind_with_source(document, service, compiled, json.loads(Path("settings-snap.json").read_text()),
                         "news_article", make_source(), genres_of_record=["news_article", "sec_filing"])
bound.result.growth.output.source                               # 'my-master-service'
[(d.state, d.resulting_id) for d in bound.result.growth.decisions.values()]   # [('bound', 'acme:pad-1')]
```

`bind_with_source` calls `apply` for a level 2 source (after checking that its `state()` has not moved), and
`plan_from_source` builds the same growth plan without binding or storing anything.

## Check a source

The interface ships the checks every source must pass:

```python
from kgspin_interface.testing import candidate_source_conformance

def make(seed):   # a fresh source holding seed.masters
    return TableSource([(m.master_id, m.canonical_name, m.aliases, m.entity_type, m.type_family)
                        for m in seed.masters])

for check in candidate_source_conformance(make):
    check()
```

The source above passes the seven level 1 checks (`describe`, `shapes_and_order`, `ties_kept`, `exact_fetch`,
`overflow`, `score_scale`, `deterministic`); a level 2 source gets the store checks too.
`kgspin_core.master_sources.InMemoryCandidateStore` is a level 2 reference to follow.

## What core does and does not do

- It binds: the ladder against your snapshot, then growth through your source, by the rules in
  [master-growth.md](master-growth.md).
- It records how: every binding carries its decision, the candidates it saw and their scores, and the growth block
  names the source.
- It never writes master data. It returns what should be written, and only a level 2 source's own `apply`
  (called by `bind_with_source`) stores it.
- It holds no master list of its own and no search index. An earlier in-engine mastering cascade (candidate
  retrieval, a judge model, thresholds) was removed: see [removed-modules.md](removed-modules.md).
