"""``kgspin-quickstart``: one extraction on the bundled example, from an installed ``kgspin``.

    kgspin-quickstart --allow-model-download        # first run: fetches the models (about 3.4 GB, once)
    kgspin-quickstart                               # later runs: reads them from the local cache

It runs kgspin-core's extraction runner (shipped in the kgspin-core wheel) over the four bundled Wikipedia passages
with the inputs of kgspin-core's README quickstart: the 2WikiMultiHopQA example bundle, the news-article genre and
the ``discovery_deep`` flow, CPU only, no LLM, no API key. Each passage writes ``<name>-output.json`` (the graph) and
``<name>-ledger.jsonl`` (every decision) to ``--out``; a summary with a few relationships is printed at the end.

``--passages DIR`` runs your own folder of ``.txt`` files instead (each with no subject, as the bundled ones).

This module adds no engine behaviour: it builds one runner command line, runs it, and reads the outputs.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

DATA = Path(__file__).resolve().parent / "data"
BUNDLE = DATA / "bundle" / "twowiki.compiled.json"
GENRE = DATA / "genres" / "news_article.GENRE.yaml"
FLOW_DIR = DATA / "flows"
FLOW = "discovery_deep"
PASSAGES = DATA / "passages"

#: the spaCy English pipeline the bundle declares (its ``ner_models`` block): name, version, the pinned archive URL
#: and that archive's sha256 (the same pin as kgspin-core's uv.lock). It is not on PyPI and PyPI refuses a URL
#: dependency, so it is installed here, by pip, from the pinned URL with the hash checked.
SPACY_MODEL = "en-core-web-sm"
SPACY_MODEL_VERSION = "3.8.0"
SPACY_MODEL_URL = ("https://github.com/explosion/spacy-models/releases/download/"
                   "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl")
SPACY_MODEL_SHA256 = "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"

#: the run's environment, as kgspin-examples' extract-demo sets it: CPU inference, a fixed hash seed and thread count
RUN_ENV = {"KGSPIN_INFERENCE_BACKEND": "torch-cpu", "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "4",
           "MKL_NUM_THREADS": "4"}

EXIT_SETUP = 2


def runner_path() -> Path:
    """The extraction runner inside the installed kgspin-core (``kgspin_core/_scripts/run_extract.py``)."""
    import kgspin_core

    return Path(kgspin_core.__file__).resolve().parent / "_scripts" / "run_extract.py"


def spacy_model_installed() -> Optional[str]:
    """The installed en-core-web-sm version, or None."""
    try:
        return importlib.metadata.version(SPACY_MODEL)
    except importlib.metadata.PackageNotFoundError:
        return None


def spacy_install_command(python: str = sys.executable) -> list[str]:
    """pip when the environment has it; else uv's pip interface (a `uv venv` has no pip)."""
    target = f"{SPACY_MODEL_URL}#sha256={SPACY_MODEL_SHA256}"
    if python == sys.executable and importlib.util.find_spec("pip") is None and shutil.which("uv"):
        return ["uv", "pip", "install", "--python", python, "--no-deps", target]
    return [python, "-m", "pip", "install", "--no-deps", target]


def runner_command(out: Path, passages: Path, allow_model_download: bool, python: str = sys.executable) -> list[str]:
    cmd = [python, str(runner_path()), "--scenario-dir", str(passages), "--no-protagonist",
           "--native", str(BUNDLE), "--genre", str(GENRE), "--flow", FLOW, "--flow-dir", str(FLOW_DIR),
           "--out", str(out)]
    if allow_model_download:
        cmd.append("--allow-model-download")
    return cmd


def _written(out: Path) -> dict[Path, int]:
    """Each graph in ``out`` and when it was written."""
    return {f: f.stat().st_mtime_ns for f in out.glob("*-output.json")}


def summarise(out: Path, passages: Path, examples: int = 3, before: Optional[dict[Path, int]] = None) -> list[str]:
    """One line per passage (entities, relationships) and up to ``examples`` relationships each, as
    ``subject -[predicate]-> object``. A graph that stood in ``out`` ``before`` the run and was not written again is
    an earlier run's, so its passage has no output here."""
    written = _written(out)
    lines, n_ent, n_rel = [], 0, 0
    for txt in sorted(passages.glob("*.txt")):
        f = out / f"{txt.stem}-output.json"
        if f not in written or written[f] == (before or {}).get(f):
            lines.append(f"  {txt.stem:<28} no output (see the runner's messages above)")
            continue
        o = json.loads(f.read_text(encoding="utf-8"))
        ents = o.get("admitted_entities") or []
        rels = o.get("relationships") or []
        n_ent, n_rel = n_ent + len(ents), n_rel + len(rels)
        lines.append(f"  {txt.stem:<28} {len(ents):>3} entities  {len(rels):>3} relationships")
        name = {str(e.get("object_id")): str(e.get("surface")) for e in ents}
        for r in rels[:examples]:
            s, o_ = name.get(str(r.get("subject")), str(r.get("subject"))), name.get(str(r.get("object")),
                                                                                    str(r.get("object")))
            lines.append(f"      {s} -[{r.get('predicate', '?')}]-> {o_}")
    lines.append(f"  total: {n_ent} entities, {n_rel} relationships; graphs and ledgers in {out}")
    return lines


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kgspin-quickstart",
        description="Run one deterministic extraction (CPU, no LLM, no API key) on the bundled example passages.")
    ap.add_argument("--out", type=Path, default=Path("kgspin-quickstart-out"),
                    help="where the graphs and ledgers go (default: ./kgspin-quickstart-out)")
    ap.add_argument("--passages", type=Path, default=PASSAGES,
                    help="a folder of .txt files to run instead of the bundled passages")
    ap.add_argument("--allow-model-download", action="store_true",
                    help="first run: install the pinned spaCy English pipeline (pip or uv, hash-checked) and let the "
                         "runner download the entity, relation and embedding models from Hugging Face "
                         "(about 3.4 GB, third-party weights; see kgspin-core's README, 'Models')")
    ap.add_argument("--print-command", action="store_true", help="print the runner command and exit")
    a = ap.parse_args(argv)

    out = a.out.resolve()
    passages = a.passages.resolve()
    cmd = runner_command(out, passages, a.allow_model_download)
    if a.print_command:
        print(" ".join(cmd))
        return 0
    if not any(passages.glob("*.txt")):
        print(f"kgspin-quickstart: no .txt files in {passages}", file=sys.stderr)
        return EXIT_SETUP
    if not runner_path().is_file():
        print(f"kgspin-quickstart: the extraction runner is missing from the installed kgspin-core "
              f"({runner_path()}); reinstall kgspin-core from its wheel", file=sys.stderr)
        return EXIT_SETUP

    installed = spacy_model_installed()
    if installed is None:
        if not a.allow_model_download:
            print("kgspin-quickstart: the spaCy English pipeline en_core_web_sm 3.8.0 is not installed.\n"
                  "Run again with --allow-model-download, or install it yourself:\n  "
                  + " ".join(spacy_install_command()), file=sys.stderr)
            return EXIT_SETUP
        print(f"installing en_core_web_sm {SPACY_MODEL_VERSION} from its pinned release URL (sha256 checked) ...",
              flush=True)
        r = subprocess.run(spacy_install_command(), check=False)
        if r.returncode != 0:
            print("kgspin-quickstart: installing en_core_web_sm failed; the command was:\n  "
                  + " ".join(spacy_install_command()), file=sys.stderr)
            return EXIT_SETUP
    elif installed != SPACY_MODEL_VERSION:
        print(f"kgspin-quickstart: en_core_web_sm {installed} is installed; the bundle declares "
              f"{SPACY_MODEL_VERSION}. Install the pinned one:\n  " + " ".join(spacy_install_command()),
              file=sys.stderr)
        return EXIT_SETUP

    # The data root (kgspin-core's one data folder) is resolved here and handed to the runner. The quickstart's own
    # output stays in the working folder (--out); with a data root set explicitly, the model libraries' caches go
    # under it, as they do for every kgspin command.
    from kgspin_core import data_root
    try:
        res = data_root.resolve()
    except data_root.DataRootError as exc:
        print(f"kgspin-quickstart: {exc}", file=sys.stderr)
        return EXIT_SETUP
    run_env = {**os.environ, **RUN_ENV}
    data_root.export_env(run_env, res)
    data_root.apply_library_cache_env(run_env, res)

    if not out.is_dir():
        # the extraction output of your documents: readable by you alone, whatever the umask, like the data folder
        # (a folder that already exists is left as it is)
        out.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(out, 0o700)
        except OSError as exc:  # some filesystems refuse a mode change; the run does not need the mode
            print(f"kgspin-quickstart: could not make {out} readable by you alone ({exc}); continuing",
                  file=sys.stderr)
    n = len(list(passages.glob("*.txt")))
    print(data_root.log_line(res), file=sys.stderr, flush=True)
    print(f"running {FLOW} on {n} passages (CPU, no LLM) -> {out}", flush=True)
    # cwd = the output folder: anything the runner writes relative to its working directory lands there
    before = _written(out)
    r = subprocess.run(cmd, cwd=str(out), env=run_env, check=False)
    print("\n".join(summarise(out, passages, before=before)))
    if r.returncode != 0:
        print(f"kgspin-quickstart: the run failed (exit code {r.returncode}); see the runner's messages above",
              file=sys.stderr)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
