# Where kgspin writes

kgspin-core keeps everything it writes on its own in **one data folder**, `~/kgspin-data` unless you choose another.
Paths you name yourself (`--out`, `KGSPIN_STATE_EXPORT=<dir>`, a dead-letter file, a calibration log) are written
where you name them; this page is about the places kgspin picks.

## Layout

```text
<data folder>/
  shared/                        safe for every checkout and branch to share
    models/                      onnx/ (ONNX exports); hf/, sentence-transformers/, torch/, fastembed/ (see "Models")
    cache/                       plugins/ (fetched plugin code), <name>/ (named caches)
    corpus/                      fetched source documents
  kgspin-core/<namespace>/       the writes of one checkout
    outputs/  runs/  state/  logs/         (logs/traces/ holds the debug traces)
```

The **namespace** keeps two checkouts that share one data folder from writing over each other's outputs; it is `main`
unless you set one, and most people never need to. Names are 1-64 characters from `a-z`, `0-9`, `.`, `_` and `-`,
starting with a letter or a digit; `common` and `shared` are reserved.

## Choosing the folder

Strongest first:

| Where | Data folder | Namespace | Scope |
|---|---|---|---|
| command-line flag | `kgspin --data-root DIR` | `kgspin --namespace NAME` | one command |
| environment | `KGSPIN_DATA_ROOT` | `KGSPIN_NAMESPACE` | one shell or one service |
| `.kgspin.local.toml` at the top of the git checkout | `data_root = "..."` | `namespace = "..."` | one checkout |
| `~/.config/kgspin/config.toml` (`$XDG_CONFIG_HOME/kgspin/config.toml`) | `data_root = "..."` | `namespace = "..."` | every command |
| built in | `~/kgspin-data` | `main` | |

Both TOML files take only these two top-level keys; any other key gives a warning. `.kgspin.local.toml` is for local
settings only: never commit it (the repository's `.gitignore` lists it).

A command that resolves the folder passes it to the processes it starts, in `KGSPIN_DATA_ROOT`, `KGSPIN_NAMESPACE`
and `KGSPIN_DATA_ROOT_SOURCE` (`explicit` when you chose it, `default` for the built-in folder).

### Safety rules

The data folder decides where fetched plugin code (which is executed) and, when you set it, model weights are read
from. So:

- the folder must be an absolute path (`~` is expanded), and an existing one must be yours and not writable by group
  or others;
- a folder named in a config file must lie outside every git repository;
- `.kgspin.local.toml` is read only at the top of the git checkout you run in (never above it, never outside a
  repository), and is ignored, with a warning, when git tracks it, when another user owns it, or when group or others
  can write it. A `config.yaml` at the top of a checkout is treated the same way, also when you run from the top of
  the checkout;
- the plugin and trace folders are created owner-only (0700, trace files 0600) and a folder that is a link or belongs
  to someone else is refused, wherever the data folder came from. These checks need a disk that records ownership: on
  a volume mounted with ownership disabled every file appears to be yours and the checks cannot protect anything;
- every folder kgspin creates in the data folder is owner-only (0700) whatever your umask, so a data folder kgspin
  made is never refused on the next run. A data folder made by an earlier version under umask 002 is refused (or,
  for the built-in one, replaced by the temp folder) until you close it: `chmod 700 ~/kgspin-data`;
- a folder you chose that cannot be created or written (a disk that is not mounted, or a link to one) is an error
  naming it and where the setting came from. Only the built-in `~/kgspin-data` falls back, when it cannot be written, to a folder
  named for you in the temp folder (`<tmp>/kgspin-<uid>`).

## Seeing what was resolved

Every `kgspin` command and every extraction run prints one line on stderr:

```text
kgspin data-root: /home/you/kgspin-data (default) namespace: main (default)
```

`kgspin config show` (or `kgspin config show --json`) prints the whole picture and writes nothing:

```text
data_root: /home/you/kgspin-data
data_root_source: default
namespace: main
namespace_source: default
local_file: None
data_root_explicit: False
temp_fallback: False
config_files_read: none
paths:
  plugin_cache: /home/you/kgspin-data/shared/cache/plugins
  named_caches: file:///home/you/kgspin-data/shared/cache/<name>  (KGSPIN_CACHE_ROOT_<NAME> moves one cache)
  onnx_exports: /home/you/kgspin-data/shared/models/onnx
  candidate_trace: /home/you/kgspin-data/kgspin-core/main/logs/traces/kgspin-candidate-trace.jsonl
  fanout_diagnostic_trace: /home/you/kgspin-data/kgspin-core/main/logs/traces/kgspin-fanout-diagnostic-trace.jsonl
  runner_outputs: ./kgspin-out  (in the working folder; set a data root to move it)
  old_cache_read: /home/you/.cache/kgspin  (read only: items cached here before are used until the new place has them)
exceptions:
  extract_slot_pool: /home/you/.cache/kgspin-extract-slots  (one pool per machine: does not follow the data root)
  quickstart_outputs: ./kgspin-quickstart-out  (in the working folder; --out moves it)
  config_file: /home/you/project/config.yaml
overrides_in_effect: none
library_caches:
  HF_HOME: not set (the library's own default)
  SENTENCE_TRANSFORMERS_HOME: not set (the library's own default)
  TORCH_HOME: not set (the library's own default)
  FASTEMBED_CACHE_PATH: not set (the library's own default)
  spacy: n/a (spaCy pipelines are installed packages)
```

The JSON form has the same fields, in the same order (`data_root`, `data_root_source`, `namespace`,
`namespace_source`, `local_file`, ..., `paths`, `overrides_in_effect`, `exceptions`, `library_caches`).

## Variables that name one path still win

| Variable | Location it sets | Default without it |
|---|---|---|
| `KGSPIN_PLUGIN_CACHE_DIR` (or `plugins.cache_dir` in `config.yaml`) | fetched plugins | `<data folder>/shared/cache/plugins` |
| `KGSPIN_CACHE_ROOT_<NAME>` | one named cache (any `file://` or `s3://` URI) | `<data folder>/shared/cache/<name>` |
| `KGSPIN_CACHE_ROOT_DEFAULT` | every named cache | `<data folder>/shared/cache` |
| `KGSPIN_ONNX_CACHE` | ONNX exports of the entity model | `<data folder>/shared/models/onnx` |
| `KGSPIN_CANDIDATE_TRACE_PATH` | candidate trace file | `<data folder>/kgspin-core/<namespace>/logs/traces/` |
| `KGSPIN_FANOUT_DIAGNOSTIC_PATH` | fan-out diagnostic trace file | `<data folder>/kgspin-core/<namespace>/logs/traces/` |
| `KGSPIN_EXTRACT_SLOT_DIR` | the extract-slot pool | `~/.cache/kgspin-extract-slots` (see below) |
| `KGSPIN_CORE_CONFIG` | `config.yaml` | see "config.yaml" |

## What does not follow the data folder

- **The quickstart** writes to `./kgspin-quickstart-out`, in the folder you run it in (`--out` moves it).
- **The extraction runner** writes to `./kgspin-out` (`--out` moves it). When you set a data folder (flag,
  environment or config file), its default becomes `<data folder>/kgspin-core/<namespace>/outputs`.
- **The extract-slot pool** stays at `~/.cache/kgspin-extract-slots`. It limits how many extractions run at once
  across the whole machine (`KGSPIN_EXTRACT_MAX_CONCURRENT`, default 2), so every process must see the same folder,
  whatever data folder it was given. The folders it creates (`~/.cache` when missing, the pool and its `queue/`) are
  readable by you alone (0700), whatever the umask; a pool folder that already exists is left as it is (one set up
  with `KGSPIN_EXTRACT_SLOT_DIR` to be shared stays shared).
- **`config.yaml`** is looked up as: `KGSPIN_CORE_CONFIG`, then `./config.yaml`, then `config.yaml` at the top of the
  git checkout, then `~/.config/kgspin/core.yaml` (`$XDG_CONFIG_HOME/kgspin/core.yaml`). When none exists, the first
  run copies the template into `./config.yaml`, as before. A `config.yaml` found this way that is plainly not
  kgspin's (none of its top-level keys is a kgspin setting, or it is not a YAML mapping) is skipped with a warning;
  if it sits where the first-run copy would go, the template's defaults are used and nothing is written. Only the
  `kgspin` command reads `config.yaml`; the extraction runner (`scripts/spec/run_extract.py`) and the quickstart do
  not, and no setting in it reaches an extraction.

## Models

Model weights are downloaded by their libraries (Hugging Face hub, sentence-transformers, torch) into the libraries'
own caches. With the built-in data folder kgspin leaves those caches alone, so upgrading does not download the models
again. When you choose a data folder, every `kgspin` command, the extraction runner and the quickstart set
`HF_HOME`, `SENTENCE_TRANSFORMERS_HOME`, `TORCH_HOME` and `FASTEMBED_CACHE_PATH` to
`<data folder>/shared/models/{hf,sentence-transformers,torch,fastembed}`, each only when you have not set it yourself.
Importing kgspin-core as a library never changes them. spaCy pipelines are installed Python packages and have no cache
to move.

**Kept model archives.** Before it loads a spaCy pipeline, the engine proves that the installed files are the pinned
archive. pip records the archive hash it checked, and that record is the proof. uv records no hash, so for a pipeline
installed by uv the engine keeps a copy of the archive at
`<data folder>/shared/models/archives/<sha256>/<file>.whl`. It hashes that copy against the pin at every load and
compares every installed file of the pipeline with the copy (any edited, missing or extra file is refused).
`--allow-model-download` (runner or quickstart) fetches and checks the copy; the refusal message prints a `curl`
command that does the same. Deleting the folder is safe: the copy is fetched again when it is needed.

## Upgrading from `~/.cache/kgspin`

Nothing is moved or deleted for you. Items cached at the old place (`~/.cache/kgspin/plugins`, `~/.cache/kgspin/<name>`,
`~/.cache/kgspin/onnx`) are still read, one item at a time, until the same item exists at the new place; new items are
written to the new place. An old cached plugin is used only when its folders are yours alone and the file is yours and
not writable by others, as before; otherwise it is fetched again. Old debug traces stay where they are; new ones start
in the new folder.

An ONNX export's folder is named by the model and the revision name it was exported under (`org--model@<revision>`;
the model name alone for a model loaded with no revision). The revision is percent-encoded, so `refs/pr/1` is written
`refs%2Fpr%2F1` and two names never share a folder (except names that differ only in letter case, on a file system
that ignores case, as macOS does by default); a commit sha is written unchanged. The folder is keyed by the name,
not by the commit behind it: an export made under a moving name such as a branch is reused after the branch moves.
Delete that folder to export again. An export of GLiNER's default model made before its revision was
pinned sits in a folder named by the model alone and is not read: the model is exported again at the pinned revision,
and the old folder is left where it is.

| Old default | New default |
|---|---|
| `~/.cache/kgspin/plugins` | `~/kgspin-data/shared/cache/plugins` (old entries still read) |
| `~/.cache/kgspin/<name>` (named caches) | `~/kgspin-data/shared/cache/<name>` (old entries still read) |
| `~/.cache/kgspin/onnx` | `~/kgspin-data/shared/models/onnx` (old exports still read) |
| `~/.cache/kgspin/traces` | `~/kgspin-data/kgspin-core/main/logs/traces` |
| `~/.cache/kgspin-extract-slots` | unchanged |
| `./kgspin-out` (runner) | unchanged; `<data folder>/kgspin-core/<namespace>/outputs` when you set a data folder |
| `./kgspin-quickstart-out` | unchanged |
| model library caches (`~/.cache/huggingface`, ...) | unchanged; `<data folder>/shared/models/...` when you set a data folder |
| `./config.yaml` (and the first-run copy) | unchanged; also read from the checkout top and `~/.config/kgspin/core.yaml` |

**To keep the old places**, set:

```bash
export KGSPIN_CACHE_ROOT_DEFAULT="file://$HOME/.cache/kgspin"
export KGSPIN_PLUGIN_CACHE_DIR="$HOME/.cache/kgspin/plugins"
export KGSPIN_ONNX_CACHE="$HOME/.cache/kgspin/onnx"
```

**To move existing data yourself** (copy, check, then delete), with no kgspin command running:

```bash
(umask 077; mkdir -p ~/kgspin-data/shared/cache ~/kgspin-data/shared/models)
chmod 700 ~/kgspin-data ~/kgspin-data/shared ~/kgspin-data/shared/cache ~/kgspin-data/shared/models
cp -Rp ~/.cache/kgspin/plugins ~/kgspin-data/shared/cache/plugins
cp -Rp ~/.cache/kgspin/onnx    ~/kgspin-data/shared/models/onnx
# and each named cache: cp -Rp ~/.cache/kgspin/<name> ~/kgspin-data/shared/cache/<name>
diff -r ~/.cache/kgspin/plugins ~/kgspin-data/shared/cache/plugins && \
diff -r ~/.cache/kgspin/onnx    ~/kgspin-data/shared/models/onnx && \
echo "copies match; the originals can be deleted"
```

Delete the originals only after the copies match. Leave `~/.cache/kgspin-extract-slots` where it is.
