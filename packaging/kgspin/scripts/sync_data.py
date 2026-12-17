#!/usr/bin/env python3
"""Copy the quickstart's example inputs into ``src/kgspin/data/`` from the sibling repositories' RELEASE TAGS.

    python packaging/kgspin/scripts/sync_data.py [--public-root DIR] [--check]

Every file is read with ``git show <tag>:<path>`` (never from a working tree), and ``data/MANIFEST.json`` records,
per file, the source repository, tag, commit, path and sha256. ``--check`` writes nothing and exits 1 when a bundled
file differs from its tagged source or from the manifest.

The sources (``SOURCES`` below) are the inputs of kgspin-core's README quickstart: the 2WikiMultiHopQA example bundle,
the news-article genre and the ``discovery_deep`` flow from kgspin-blueprint at ``BLUEPRINT_TAG``, and four of the
eight Wikipedia passages (with their CC BY-SA 4.0 notice) from kgspin-examples' extract-demo at ``EXAMPLES_TAG``
(``QUICKSTART_PASSAGES``). To copy from a newer release, change the tag; the blueprint paths follow its file names.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "src" / "kgspin" / "data"

#: The four extract-demo passages the quickstart runs. Chosen so that the summary a new user sees first holds only
#: correct relationships and no passage with no entities: the other four of the eight (LucasArts, Pareherwenemef,
#: Ramesses II, The Adventurer) give, with no subject, a doubtful or wrong relationship (``employed_by``, ``spouse_of``)
#: or no entity at all. They are two linked pairs: a director and his film, a justice and his son.
QUICKSTART_PASSAGES = ("gary-sinyor", "philip-pendleton-barbour", "sextus-barbour", "stiff-upper-lips")

#: The release tags the bundled files are copied from; ``data/MANIFEST.json`` records each file's tag and commit.
BLUEPRINT_TAG = "v0.1.0"
EXAMPLES_TAG = "v0.1.0"

#: The kgspin-blueprint files, as (path in the repository, path under data/), by the tag's file-name layout. Up to
#: v0.2.1 a genre, flow or example bundle name carries the schema number (``news_article.GENRE-v6.3.yaml``); from
#: v0.2.2 on it does not (``news_article.GENRE.yaml``). ``blueprint_paths`` picks the table by the tag's version.
BLUEPRINT_PATHS_UP_TO_V0_2_1: tuple[tuple[str, str], ...] = (
    ("examples/twowiki.v6.3.48.compiled.json", "bundle/twowiki.compiled.json"),
    ("references/genres/news_article.GENRE-v6.3.yaml", "genres/news_article.GENRE.yaml"),
    ("references/flows/discovery_deep.FLOW-v6.3.yaml", "flows/discovery_deep.FLOW.yaml"),
)
BLUEPRINT_PATHS_FROM_V0_2_2: tuple[tuple[str, str], ...] = (
    ("examples/twowiki.compiled.json", "bundle/twowiki.compiled.json"),
    ("references/genres/news_article.GENRE.yaml", "genres/news_article.GENRE.yaml"),
    ("references/flows/discovery_deep.FLOW.yaml", "flows/discovery_deep.FLOW.yaml"),
)


def blueprint_paths(tag: str) -> tuple[tuple[str, str], ...]:
    """The kgspin-blueprint paths of the quickstart's bundle, genre and flow at release tag ``tag`` (``vX.Y.Z``)."""
    version = tuple(int(part) for part in tag.removeprefix("v").split("."))
    return BLUEPRINT_PATHS_FROM_V0_2_2 if version >= (0, 2, 2) else BLUEPRINT_PATHS_UP_TO_V0_2_1


#: (repository folder, tag, path in the repository, path under data/)
SOURCES: list[tuple[str, str, str, str]] = [
    ("kgspin-blueprint", BLUEPRINT_TAG, src, dest) for src, dest in blueprint_paths(BLUEPRINT_TAG)
] + [
    ("kgspin-examples", EXAMPLES_TAG, "extract-demo/NOTICE", "passages/NOTICE"),
] + [
    ("kgspin-examples", EXAMPLES_TAG, f"extract-demo/passages/{name}.txt", f"passages/{name}.txt")
    for name in QUICKSTART_PASSAGES
]


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def build_manifest(public_root: Path) -> tuple[dict, dict[str, bytes]]:
    files, blobs = [], {}
    for repo_name, tag, src, dest in SOURCES:
        repo = public_root / repo_name
        blob = _git(repo, "show", f"{tag}:{src}")
        commit = _git(repo, "rev-parse", f"{tag}^{{commit}}").decode().strip()
        files.append({"path": dest, "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob),
                      "source": {"repository": repo_name, "tag": tag, "commit": commit, "path": src}})
        blobs[dest] = blob
    return {"format": "kgspin-quickstart-data/1", "files": files}, blobs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--public-root", type=Path, default=HERE.parents[3],
                    help="the folder holding the sibling checkouts (default: the one holding kgspin-core)")
    ap.add_argument("--check", action="store_true", help="compare only; write nothing")
    a = ap.parse_args(argv)
    manifest, blobs = build_manifest(a.public_root)
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    if a.check:
        bad = [d for d, b in blobs.items() if not (DATA / d).is_file() or (DATA / d).read_bytes() != b]
        if (DATA / "MANIFEST.json").read_text(encoding="utf-8") != text:
            bad.append("MANIFEST.json")
        for d in bad:
            print(f"differs from its tagged source: {d}", file=sys.stderr)
        return 1 if bad else 0
    for dest, blob in blobs.items():
        (DATA / dest).parent.mkdir(parents=True, exist_ok=True)
        (DATA / dest).write_bytes(blob)
    (DATA / "MANIFEST.json").write_text(text, encoding="utf-8")
    print(f"wrote {len(blobs)} files and MANIFEST.json under {DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
