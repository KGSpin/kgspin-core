# Removed modules

These modules were removed from the engine because nothing used them: no flow, command, test of another module or
other package imported them, and the engine already does their job another way or no longer needs it. Each one is
still in the git history. The last release that contains every one of them is `v0.3.3`; to read one, run
`git show v0.3.3:<path>`, for example `git show v0.3.3:src/kgspin_core/execution/fusion.py`.

Their own tests were removed with them. Paths are under `src/kgspin_core/`.

| Module | What it was for | Why it was removed | Lines | Where to find it |
|---|---|---|---|---|
| `capabilities/compositions.py` | Declared a default set of vocabulary lists for a cross-chunk carry step. | Never wired: no step of that name exists in the engine, so nothing could apply the default, and nothing resolved it. | 101 | `v0.3.3` |
| `execution/_bundle_shape_validators.py` | Refused a compiled bundle that carried the retired `coreference` block or mixed-case `self_reference_tokens`. | Never wired, and the engine no longer reads either field: self-reference is read from the bundle's protagonist declaration. | 143 | `v0.3.3` |
| `execution/_diagnostic_log.py` | Logging switched on by environment variables, written for an investigation of the old extractor. | The investigation it was written for is closed; nothing called it. | 117 | `v0.3.3` |
| `execution/_selectivity.py` | Worked out which types are leaves and which are parents, for one term of the coalescence scorer below. | Removed with the scorer it fed. | 129 | `v0.3.3` |
| `execution/_self_ref_regex.py` | Built a self-reference pattern that tolerates quotes between words ("the 'Company'"). | Its callers in the old extractor were removed; the current self-reference readers share `kgspin_core.execution._self_reference_case`. | 59 | `v0.3.3` |
| `execution/automata_coalescence.py` | A clean-up pass after extraction that switched types on and off across the graph and dropped relationships whose types no longer fitted. | Approach replaced: the flow engine checks relationship seat types while it chooses seats, and no flow ran this pass. | 608 | `v0.3.3` |
| `execution/capability_report.py` | A per-run report of which extraction heads of the old pipelines ran. | Approach replaced: every flow step records what it did as mechanism events in the signal ledger (`kgspin_core.algebra.ledger`). | 115 | `v0.3.3` |
| `execution/dlq.py` | A dead-letter file of the candidates the old sieves rejected. | Superseded: rejections are recorded, with their reason, as events in the signal ledger (`kgspin_core.algebra.ledger`). | 116 | `v0.3.3` |
| `execution/entity_detection/span_reconciliation.py` | Grouped detected mentions whose spans overlapped, for the old entity-detection dispatch. | That dispatch was removed earlier; the flow engine's collapse decides which mentions are one entity. The package's types stay. | 223 | `v0.3.3` |
| `execution/fusion.py` | Merged the outputs of a multi-stage pipeline (union, last stage wins, or relationships kept only between entities of the first stage). | Approach replaced: multi-stage pipelines gave way to flows, which run their steps over one shared state. | 286 | `v0.3.3` |
| `execution/manifest_verify.py` | Checked a compiled bundle's hash, and a master data file's hash, against a manifest. | Never wired: nothing in the engine writes or reads that manifest. The hash function stays in `kgspin_interface.hashing`. | 96 | `v0.3.3` |
| `execution/rejection_codes.py` | A list of reason codes for rejected relationships. | Superseded: each rejection site now records its own reason code in the signal ledger (`kgspin_core.algebra.ledger`). | 102 | `v0.3.3` |
| `execution/slugs/__init__.py` | The package entry for the slug helpers below. | Removed with them; the package is gone. | 18 | `v0.3.3` |
| `execution/slugs/merger.py` | Merged surname-only person candidates into full names, and removed overlapping candidates, in the old fan-out's candidate registry. | Approach replaced: the old fan-out path was removed, and candidates are now settled by the flow's collapse. | 249 | `v0.3.3` |
| `execution/superposition_scan.py` | Scanned back from a pronoun for candidate names it might refer to, for a resolver of the old extractor. | Its only consumer, the pronoun resolver, was removed earlier; nothing read its output. Nothing in the engine resolves pronouns today. | 204 | `v0.3.3` |
| `execution/types.py` | Data classes for the old extractor's sieve candidates and results. | Approach replaced with the old extractor. | 106 | `v0.3.3` |
| `experiments/__init__.py` | An empty package (a docstring only) meant for experiment helpers. | Never used. Experiment flows are still recognised by their folder, `flows/experiments/`. | 7 | `v0.3.3` |
| `shadow_replay.py` | Compared a cached graph with the same graph after a simulated bundle change (dropping a type, raising a floor). | Never wired into the engine or its commands; a change is measured by running the extraction. | 211 | `v0.3.3` |
| `state_dump.py` | Wrote one chunk's extraction inputs to a file, when an environment variable was set, for the old extractor. | Superseded by `kgspin_core.flow.state_export`, which saves and restores flow state. | 171 | `v0.3.3` |
