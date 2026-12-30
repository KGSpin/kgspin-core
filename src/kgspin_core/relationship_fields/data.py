"""The relationship-field data: the lists and patterns the deterministic field readers read (EXPERIMENTAL).

Core ships no word list. The data is a directory handed to the run, exactly as the ordinary-word lexicon is
(``--relationship-fields-data DIR``; kgspin-blueprint ships the English one at
``references/lexicon/relationship-fields-en-<version>/``): ``manifest.json`` (``name``, ``version``, ``pin``,
``files`` with each file's sha256) and ``fields.yaml``, the lists. Every file is checked against the manifest; a
directory that does not match is refused, never read in part.

``fields.yaml`` holds typed named lists in the language pack's shapes (``words``, ``map``, ``pattern``). A pattern
may name another list in braces (``{month}``, ``{number}``); the placeholder becomes that list's alternation. The
rules that read the lists live in :mod:`kgspin_core.relationship_fields.fillers`; nothing here decides anything.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import regex
import yaml

__all__ = ["SERVICE_KEY", "DATA_FILE", "FieldsData", "FieldsDataRefused", "REQUIRED_LISTS"]

#: the run service the data is bound under (``RunContext.services``)
SERVICE_KEY = "relationship_fields_data"
#: the one data file a data directory holds beside its manifest
DATA_FILE = "fields.yaml"

#: every list the readers read, with its type. A data file missing one, or giving another type, is refused.
REQUIRED_LISTS: Mapping[str, str] = {
    "months": "map", "date_forms": "pattern", "year_form": "pattern", "year_leads": "words",
    "range_forms": "pattern", "unparsed_date_forms": "pattern",
    "currency_symbols": "map", "currency_codes": "words", "currency_words": "map", "magnitudes": "map",
    "number_form": "pattern", "thousands_separators": "words", "money_forms": "pattern", "approximate_markers": "words",
    "relationship_prepositions": "words", "price_nouns": "words", "price_links": "words", "amount_limits": "words",
    "amount_limits_after": "words", "amount_rates": "words", "payment_verbs": "words", "membership_participles": "words",
    "alternative_conjunctions": "words",
    "future_auxiliaries": "words", "perfect_auxiliaries": "words", "past_markers": "words",
    "end_markers": "words", "infinitive_markers": "words", "realised_infinitives": "words",
    "tense_morphology": "map", "finite_morphology": "map", "infinitive_morphology": "map",
    "version_forms": "pattern",
}

#: a letter or digit may not stand directly before or after a match: every pattern is read on whole words
_EDGE_BEFORE = r"(?<![\p{L}\p{N}])"
_EDGE_AFTER = r"(?![\p{L}\p{N}])"


class FieldsDataRefused(ValueError):
    """The data directory is missing, does not match its manifest, or lacks a list the readers read."""


def _alternation(values: Sequence[str]) -> str:
    """A regex alternation of literal values, longest first (so ``sept`` is tried before ``sep``)."""
    return "(?:" + "|".join(regex.escape(v) for v in sorted(set(values), key=lambda v: (-len(v), v))) + ")"


@dataclass(frozen=True)
class Form:
    """One compiled pattern entry: its key and the compiled pattern (case-insensitive, on whole words)."""
    key: str
    pattern: Any


@dataclass(frozen=True)
class FieldsData:
    """A verified data directory: its manifest and its lists, with every pattern compiled."""

    root: Path
    manifest: Mapping[str, Any]
    lists: Mapping[str, Mapping[str, Any]]
    #: the agentic producer's request text (``agentic_prompt`` of the data file); empty when the file has none
    prompt: Mapping[str, Any] = field(default_factory=dict)
    _compiled: Dict[str, Tuple[Form, ...]] = field(default_factory=dict, compare=False, repr=False)

    # -- loading -------------------------------------------------------------------------------------------------

    @classmethod
    def load(cls, root: Path | str) -> "FieldsData":
        root = Path(root)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FieldsDataRefused(f"no manifest at {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("name", "version", "pin", "files"):
            if not manifest.get(key):
                raise FieldsDataRefused(f"{manifest_path} has no {key!r}: the data cannot be pinned")
        files = manifest["files"]
        if DATA_FILE not in files:
            raise FieldsDataRefused(f"{manifest_path} does not list {DATA_FILE}")
        for name, entry in files.items():
            path = root / name
            if not path.is_file():
                raise FieldsDataRefused(f"{path} is listed in the manifest and missing")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != (entry or {}).get("sha256"):
                raise FieldsDataRefused(f"{path}: sha256 {digest} does not match the manifest")
        doc = yaml.safe_load((root / DATA_FILE).read_text(encoding="utf-8")) or {}
        if doc.get("name") != manifest["name"] or str(doc.get("version")) != str(manifest["version"]):
            raise FieldsDataRefused(f"{DATA_FILE} names {doc.get('name')}@{doc.get('version')}, the manifest "
                                    f"{manifest['name']}@{manifest['version']}")
        return cls.of(doc.get("lists") or {}, root=root, manifest=manifest, prompt=doc.get("agentic_prompt") or {})

    @classmethod
    def of(cls, lists: Mapping[str, Any], *, root: Path | str = ".",
           manifest: Optional[Mapping[str, Any]] = None, prompt: Optional[Mapping[str, Any]] = None) -> "FieldsData":
        """Data from plain lists (a caller or a test that holds no directory). Checked as a loaded file is."""
        missing = [name for name in REQUIRED_LISTS if name not in lists]
        if missing:
            raise FieldsDataRefused(f"the data has no list {missing}: every reader's list is required")
        for name, kind in REQUIRED_LISTS.items():
            got = (lists[name] or {}).get("type")
            if got != kind:
                raise FieldsDataRefused(f"list {name!r} is {got!r}, the readers read it as {kind!r}")
            if kind == "words" and not all(isinstance(v, str) for v in lists[name].get("entries") or ()):
                raise FieldsDataRefused(f"list {name!r} holds an entry that is not text (a YAML word such as on or "
                                        "no read as a boolean must be quoted)")
        data = cls(root=Path(root), manifest=dict(manifest or {"name": "inline", "version": "0", "pin": "inline"}),
                   lists={k: dict(v) for k, v in lists.items()}, prompt=dict(prompt or {}))
        for name, kind in REQUIRED_LISTS.items():   # compile every pattern now: a bad one is refused at load
            if kind == "pattern":
                data.forms(name)
        return data

    # -- reads ---------------------------------------------------------------------------------------------------

    def pin(self) -> str:
        return str(self.manifest.get("pin"))

    @property
    def producer(self) -> str:
        """The ``by`` of every entry these rules write: the rule set and the data it read."""
        return f"rules:fields/{self.manifest.get('name')}@{self.manifest.get('version')}"

    def words(self, name: str) -> Tuple[str, ...]:
        return tuple(str(v) for v in self.lists[name].get("entries") or ())

    def folded_words(self, name: str) -> frozenset:
        return frozenset(v.casefold() for v in self.words(name))

    def mapping(self, name: str) -> Dict[str, Any]:
        return dict(self.lists[name].get("entries") or {})

    def folded_mapping(self, name: str) -> Dict[str, Any]:
        return {str(k).casefold(): v for k, v in self.mapping(name).items()}

    def _placeholders(self) -> Dict[str, str]:
        """``{name}`` -> its alternation. A single date (``{start}``, ``{end}``, ``{on}``, ``{date}``) is any date
        form or a year, with its groups renamed so a range can hold two."""
        def bare(name: str) -> str:
            return "(?:" + "|".join(f"(?:{e['pattern']})" for e in self.lists[name]["entries"]) + ")"
        out = {
            "month": r"\b" + _alternation(list(self.mapping("months"))) + r"\b",
            "symbol": _alternation(list(self.mapping("currency_symbols"))),
            "code": r"\b" + _alternation(self.words("currency_codes")) + r"\b",
            "word": r"\b" + _alternation(list(self.mapping("currency_words"))) + r"\b",
            "magnitude": r"\b" + _alternation(list(self.mapping("magnitudes"))) + r"\b",
            "number": bare("number_form").replace("{separator}", _alternation(self.words("thousands_separators"))),
        }
        date_one = "(?:" + "|".join(f"(?:{e['pattern']})" for e in self.lists["date_forms"]["entries"]) \
            + "|" + bare("year_form") + ")"
        date_one = date_one.replace("{month}", out["month"])
        for slot in ("start", "end", "on", "date"):
            # one range holds two dates: each slot's groups carry the slot's name (year -> start_year)
            out[slot] = regex.sub(r"\(\?P<(\w+)>", lambda m, s=slot: f"(?P<{s}_{m.group(1)}>", date_one)
        return out

    def forms(self, name: str) -> Tuple[Form, ...]:
        """The compiled entries of pattern list ``name``, in their written order."""
        if name not in self._compiled:
            subs = (self._placeholders() if name != "number_form"
                    else {"separator": _alternation(self.words("thousands_separators"))})
            out: List[Form] = []
            for entry in self.lists[name].get("entries") or ():
                if entry.get("enabled", True) is False:
                    continue
                text = str(entry["pattern"])
                for key, value in subs.items():
                    text = text.replace("{" + key + "}", value)
                try:
                    pattern = regex.compile(_EDGE_BEFORE + "(?:" + text + ")" + _EDGE_AFTER,
                                            regex.IGNORECASE)
                except regex.error as exc:
                    raise FieldsDataRefused(f"{name}.{entry.get('key')}: pattern does not compile: {exc}") from exc
                out.append(Form(key=str(entry.get("key")), pattern=pattern))
            self._compiled[name] = tuple(out)
        return self._compiled[name]
