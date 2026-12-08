"""The ordinary-word lexicon check — the rule behind ``alias.common``, for core's own reads.

The embedded-master claim tests the OBJECT REMAINDER (the tokens after the mastered head) with the SAME
membership check the master pack's ``alias.common`` was computed with. That check is
the ingest adapter's alias classifier (``classify``); core does not
depend on the adapter, so this module is a line-for-line port of its classification half, and
``tests/execution/test_ordinary_lexicon_parity_20261103.py`` holds the two to the same verdict on the
adapter's own lexicon whenever the adapter checkout is present. Overrides are NOT ported: they are
keyed by (entity id, alias surface) and a remainder is not an alias.

The rule (as the adapter states it): after normalization (lowercase, whitespace collapsed, trimmed),
the WHOLE token run, each token lemma-matched (WordNet ``morphy``: the exception list first, then the
per-POS detachment rules), is an entry of the pinned lexicon (nouns, verbs, adjectives; lowercase
lemmas only); a multi-token run is an entry only as a whole collocation. Any digit makes the surface
an identifier, never common.

Domain-agnostic and data-free: core ships NO word list. The lexicon is a directory (``manifest.json``
plus per-POS lemma and exception files, each sha256-verified against the manifest) handed to the run
as a service; its pin (``<name>-<version>@sha256:<upstream sha256>``) is recorded on every event that
reads it. Stdlib only.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

__all__ = ["LexiconRefused", "OrdinaryLexicon", "Verdict", "normalize_surface", "SERVICE_KEY"]

#: ``ctx.services[SERVICE_KEY]`` — the run's lexicon of record, when the artifact reads one.
SERVICE_KEY = "ordinary_lexicon"

POS = ("noun", "verb", "adj")

#: WordNet morph.c detachment rules, per POS: (suffix, replacement), tried in order (adapter parity).
_DETACH: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "noun": (("s", ""), ("ses", "s"), ("xes", "x"), ("zes", "z"), ("ches", "ch"), ("shes", "sh"),
             ("men", "man"), ("ies", "y")),
    "verb": (("s", ""), ("ies", "y"), ("es", "e"), ("es", ""), ("ed", "e"), ("ed", ""),
             ("ing", "e"), ("ing", "")),
    "adj": (("er", ""), ("est", ""), ("er", "e"), ("est", "e")),
}

_WHITESPACE_RUN = re.compile(r"\s+")

_LOADED: Dict[Path, "OrdinaryLexicon"] = {}


class LexiconRefused(Exception):
    """The lexicon directory is missing, incomplete or does not match its manifest."""


def normalize_surface(value: str) -> str:
    """Lowercase + trim + collapse whitespace (the adapter's ``schema.normalize_surface``)."""
    return _WHITESPACE_RUN.sub(" ", value).strip().lower()


@dataclass(frozen=True)
class Verdict:
    """The lexicon's answer for one raw surface. ``matched_form`` is the entry (the lemma) matched."""

    common: bool
    matched_form: Optional[str]
    pos: Optional[str]
    reason: str


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class OrdinaryLexicon:
    """A verified lexicon: per-POS lemma sets, morphy exception maps and the manifest."""

    root: Path
    manifest: Dict[str, Any]
    lemmas: Dict[str, FrozenSet[str]]
    exceptions: Dict[str, Dict[str, Tuple[str, ...]]]
    prefixes: Dict[str, FrozenSet[str]]

    @classmethod
    def load(cls, root: Path) -> "OrdinaryLexicon":
        """Load and verify ``root``; cached per process per resolved root. No default root."""
        resolved = Path(root).resolve()
        if resolved not in _LOADED:
            _LOADED[resolved] = cls._read(resolved)
        return _LOADED[resolved]

    @classmethod
    def _read(cls, root: Path) -> "OrdinaryLexicon":
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise LexiconRefused(f"no manifest at {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("name", "version", "upstream_sha256"):
            if not manifest.get(key):
                raise LexiconRefused(f"{manifest_path} has no {key!r}: the lexicon cannot be pinned")
        files = manifest.get("files") or {}
        lemma_files = manifest.get("lemma_files") or {}
        exception_files = manifest.get("exception_files") or {}
        required = {lemma_files.get(p) for p in POS} | {exception_files.get(p) for p in POS}
        if None in required or not required <= set(files):
            raise LexiconRefused(f"manifest does not list a lemma and an exception file per POS {POS}")
        blobs: Dict[str, bytes] = {}
        for name, entry in sorted(files.items()):
            path = root / name
            if not path.is_file():
                raise LexiconRefused(f"missing lexicon file {path}")
            body = path.read_bytes()
            if _sha256(body) != (entry or {}).get("sha256"):
                raise LexiconRefused(f"sha256 mismatch on {path}")
            blobs[name] = body

        def text(name: str) -> str:
            body = blobs[name]
            return (gzip.decompress(body) if name.endswith(".gz") else body).decode("utf-8")

        lemmas: Dict[str, FrozenSet[str]] = {}
        prefixes: Dict[str, FrozenSet[str]] = {}
        exceptions: Dict[str, Dict[str, Tuple[str, ...]]] = {}
        counts = manifest.get("lemma_counts") or {}
        for pos in POS:
            words = frozenset(w for w in text(lemma_files[pos]).split("\n") if w)
            if pos in counts and counts[pos] != len(words):
                raise LexiconRefused(f"{pos}: {len(words)} lemmas, manifest says {counts[pos]}")
            lemmas[pos] = words
            pre = set()
            for w in words:
                parts = w.split("_")
                for i in range(1, len(parts)):
                    pre.add("_".join(parts[:i]) + "_")
            prefixes[pos] = frozenset(pre)
            exc: Dict[str, Tuple[str, ...]] = {}
            for line in text(exception_files[pos]).splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    exc[parts[0]] = tuple(parts[1:])
            exceptions[pos] = exc
        return cls(root=root, manifest=manifest, lemmas=lemmas, exceptions=exceptions,
                   prefixes=prefixes)

    def pin(self) -> str:
        """``<name>-<version>@sha256:<full upstream sha256>`` (the adapter's ``Lexicon.pin``)."""
        m = self.manifest
        return f"{m['name']}-{m['version']}@sha256:{m['upstream_sha256']}"

    # ------------------------------------------------------------------ the rule (adapter parity)

    def _detach(self, token: str, pos: str) -> List[str]:
        if pos == "noun":
            if token.endswith("ful") and len(token) > 3:
                return [f + "ful" for f in self._detach(token[:-3], pos)]
            if token.endswith("ss") or len(token) <= 2:
                return []
        forms = []
        for suffix, repl in _DETACH[pos]:
            if token.endswith(suffix) and len(token) > len(suffix):
                forms.append(token[: -len(suffix)] + repl)
        return forms

    def _candidates(self, token: str, pos: str) -> List[str]:
        bases = self.exceptions[pos].get(token)
        forms = [token, *(bases if bases is not None else self._detach(token, pos))]
        return list(dict.fromkeys(forms))

    def morphy(self, token: str, pos: str) -> Optional[str]:
        for form in self._candidates(token, pos):
            if form in self.lemmas[pos]:
                return form
        return None

    def _match_phrase(self, tokens: List[str], pos: str) -> Optional[str]:
        entries, prefixes = self.lemmas[pos], self.prefixes[pos]
        options = [self._candidates(t, pos) for t in tokens]

        def walk(i: int, head: str) -> Optional[str]:
            last = i == len(options) - 1
            for form in options[i]:
                joined = head + form
                if last:
                    if joined in entries:
                        return joined
                elif joined + "_" in prefixes:
                    found = walk(i + 1, joined + "_")
                    if found:
                        return found
            return None

        return walk(0, "")

    def classify(self, surface_raw: str) -> Verdict:
        """Classify one raw surface (the adapter's ``classify``, verdict for verdict)."""
        if any(c.isdigit() for c in surface_raw):
            return Verdict(False, None, None, "identifier: contains a digit")
        norm = normalize_surface(surface_raw)
        if not norm:
            return Verdict(False, None, None, "empty surface")
        tokens = norm.split(" ")
        for pos in POS:
            found = (self.morphy(tokens[0], pos) if len(tokens) == 1
                     else self._match_phrase(tokens, pos))
            if found:
                return Verdict(True, found, pos,
                               f"{self.manifest['name']}-{self.manifest['version']} {pos} entry {found}")
        return Verdict(False, None, None, "no lexicon entry")
