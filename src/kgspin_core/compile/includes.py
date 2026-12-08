"""Include and reference resolution for bundle list fields (FLEET-ADR-114).

WHAT IT IS. A pure library function, :func:`resolve`, that turns a bundle SOURCE (the mapping a bundle YAML parses
to) into the plain compiled lists the engine reads. It applies the source's ``include:`` files, explodes every
``{ref: <file>@<version>#<list>}`` record in place, applies every ``{not: <value>}`` record, checks that each entry
has the one entry type its field declares, records where each entry came from, and records the sha256 of every file
it read. Blueprint's compiler calls it from a pinned core; core's loader re-runs the cross-list checks on
the compiled form (:func:`check_cross_lists`). It reads only the files a ``include``/``ref`` names, under
the ``root`` the caller passes; no network, no clock, no environment. Same inputs give the same output, byte for byte
under ``json.dumps(..., sort_keys=True)``.

THE FIELD TABLE IS A PARAMETER. The schema (blueprint) owns which fields exist and the entry type of each. The caller
passes ``field_types: {field name: FieldType}``; this module hard-codes no field name. A field name is a dotted path
into the bundle source (``vocabulary.function_words``) and into an include file's ``fields:`` mapping.

ENTRY TYPES (ADR §4). One per field:

=============  ===========================================================================================
``WORDS``      strings only (a non-empty string; ``"-"`` is a legal token, never a negation)
``PATTERN``    record ``{key, pattern, meaning}`` required, ``enabled`` (bool, default true); nothing else.
               ``pattern`` must compile under the ``regex`` module (the engine's pattern reader).
``LEGAL_FORM`` record ``{form}`` required, ``aliases`` (list of non-empty strings) and ``enabled`` (default true)
               optional, plus the provenance keys the field's :class:`FieldType` declares
               (``provenance_keys``; empty by default, so the schema names them). Values of provenance keys are
               JSON scalars or lists of scalars.
``MAP``        fixed keys declared by the :class:`FieldType`; each key holds a flat array of ONE inner type
               (``WORDS``, ``PATTERN`` or ``LEGAL_FORM``). A ``{ref}`` may supply the whole map.
``SINGLE``     one scalar (string, number or bool), inline or from a ``{ref}`` to a single.
=============  ===========================================================================================

Compiled records are normalised: ``enabled`` is always written; ``aliases`` only when the source gave it.

THE GRAMMAR.

* ``include:`` (top level of the source) is a list of records ``{include: "<file>@<version>"}``, applied in order:
  a later include overrides an earlier one, and the bundle's own fields override every include (ADR §5). Override is
  WHOLE-FIELD: the last provider that sets a field gives its whole value (a bundle that wants to add to a defaults
  field restates it, e.g. ``[{ref: ...}, extra]``). Nothing is implied: an absent field stays absent.
* ``<file>`` is a relative path (letters, digits, ``_ . - /``; no ``..``, no absolute path); ``<version>`` is an
  exact ``X.Y.Z``. By default ``<file>@<version>`` is read from ``root / "<file>@<version>.yaml"``; a caller with
  another layout passes ``locate(file, version) -> relative path``. The resolved path must stay under ``root``.
* A FILE (include or reference target) is a mapping with ``version`` (a string equal to the version asked for),
  optional ``description``, ``lists`` (named typed lists a ``{ref}`` may name) and ``fields`` (field values an
  ``include`` applies, which may themselves hold ``{ref}`` and ``{not}`` records). Nothing else: a file carries no
  ``include`` of its own (refused ``nested_include``).
* A named list in ``lists`` is ``{type: words|pattern|legal_form, entries: [...]}``,
  ``{type: map, of: <inner type>, entries: {<key>: [...]}}`` or ``{type: single, value: <scalar>}``. Its entries
  are plain entries: a referenced list holds no ``{ref}`` or ``{not}`` (refused ``nested_ref``).
* A list field (and each key of a map) is one flat array of entries, ``{ref}`` records and ``{not}`` records. A
  ``{ref}`` explodes in place, whole list only (no selection). A ref to a list of another type is refused.
* ``{not: <value>}`` removes that value from the field's array at compile, wherever in the array it came from.
  Words match on the string; a pattern on its ``key``; a legal form on ``form_key(form)`` — core's one key function
  (``kgspin_core.surface.legal_forms.form_key``), not a copy. Aliases are not matched. A ``not`` that matches
  nothing, or repeats a ``not`` already applied, is refused.
* A value arriving twice (same string; same pattern key; same legal-form key) is kept ONCE at its first position with
  every origin. Two arrivals that share the identity but differ in content (a pattern key with another pattern; a
  legal form with other aliases or ``enabled``) are refused ``conflicting_duplicate``; provenance keys may differ
  (the first arrival's are kept). Two DIFFERENT enabled legal forms whose spellings share a ``form_key`` are refused
  ``key_collision`` (one decision per key; the loader's refusal (g), here at compile).

Order of work inside one array: explode in order -> dedupe -> apply each ``{not}`` in order.

THE SHAPE NOTE (the full note is the sprint artifact
``docs/sprints//artifacts/compiled-list-shape.md``). :meth:`Resolved.compiled` returns
``{lists, files, includes, resolver}``. Under ``lists``, beside each field ``F``:

* ``F`` — the plain value (array; ``{key: array}`` for a map; the scalar for a single);
* ``F__origins`` — parallel to ``F``: one ``{source, removed_by_not: false}`` per entry (a map: per key; a single:
  one record, not an array). ``source`` is ``"inline"`` (the bundle's own array), ``"<file>@<version>#<list>"`` (a
  reference) or ``"<file>@<version>"`` (written literally in an include file's ``fields``; (b)
  ``include_origin``). An entry with more than one origin has ``source`` as a LIST of those strings, in arrival order;
  one origin is a plain string;
* ``F__removed`` — (a) ``removed_record`` (of record; the tuner's ``contradicts_negation`` reads it): the
  entries a ``{not}`` removed, which are no longer in ``F``: ``{value, source, removed_by_not: true, not_position,
  not_source}`` — the removed entry, its origin(s), the index of the ``{not}`` in its array, and where the ``{not}``
  was written (``"inline"`` or the include file). Always present for list and map fields (``[]`` when nothing was
  removed); absent for a single.

``files`` maps every file read, ``"<file>@<version>"`` -> ``{path, sha256}`` (sha256 of the file's bytes);
``includes`` is the applied include list in order; ``resolver`` is ``{module, version}``.

REFUSALS. Every refusal is :class:`IncludeRefused` with a ``.code`` and the ``field``, ``entry``, ``ref`` and
``rule`` it concerns. None is skipped and there is no lenient mode. Codes: ``bad_field_type`` ``bad_source``
``bad_include`` ``nested_include`` ``bad_ref`` ``bad_not`` ``bad_file`` ``unknown_file`` ``outside_root``
``version_mismatch`` ``hash_mismatch`` ``unknown_list`` ``unknown_field`` ``wrong_type`` ``bad_value`` ``bad_entry``
``unknown_key`` ``nested_ref`` ``not_unmatched`` ``duplicate_not`` ``conflicting_duplicate`` ``key_collision``, and
the cross-list codes ``one_block_n`` ``anchor_position_j`` ``anchor_surface_k`` (letters as in
``flow/list_fields``).

CROSS-LIST CHECKS. :class:`CrossChecks` names the fields (the schema's names, never written here):
(n) an enabled legal-form spelling sharing a ``form_key`` with a member of a ``one_block_fields`` words field;
(j) an anchor sourced from the legal-form field declaring a position other than trailing / end_of_name;
(k) an anchor sourced from the cue field declaring ``surface: strip`` or ``replace``. :func:`resolve` runs them on
its result; the loader calls :func:`check_cross_lists` (or :func:`check_one_block` / :func:`check_anchor_sources`)
on a compiled bundle whenever both lists are present.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import regex
import yaml

from kgspin_core.surface.legal_forms import form_key

__all__ = ["RESOLVER_VERSION", "EntryKind", "FieldType", "CrossChecks", "IncludeRefused", "Resolved", "resolve",
           "check_cross_lists", "check_one_block", "check_anchor_sources", "source_sha256"]

#: Bumped on any change to what :func:`resolve` emits; blueprint's compile records it (risk of compiler skew).
RESOLVER_VERSION = "1.0.0"

INCLUDE_KEY = "include"
REF_KEY = "ref"
NOT_KEY = "not"
INLINE = "inline"
ORIGINS_SUFFIX = "__origins"
REMOVED_SUFFIX = "__removed"
#: Top-level keys a file may carry.
_FILE_KEYS = frozenset({"version", "description", "lists", "fields"})
_PATTERN_KEYS = ("key", "pattern", "meaning", "enabled")
_LEGAL_FORM_KEYS = ("form", "aliases", "enabled")

_ID = r"(?P<file>[A-Za-z0-9_][A-Za-z0-9_./-]*)@(?P<version>[0-9]+\.[0-9]+\.[0-9]+)"
_INCLUDE_RE = re.compile(rf"^{_ID}$")
_REF_RE = re.compile(rf"^{_ID}#(?P<list>[A-Za-z0-9_][A-Za-z0-9_.-]*)$")


class EntryKind(str, Enum):
    WORDS = "words"
    PATTERN = "pattern"
    LEGAL_FORM = "legal_form"
    MAP = "map"
    SINGLE = "single"


_ARRAY_KINDS = (EntryKind.WORDS, EntryKind.PATTERN, EntryKind.LEGAL_FORM)


class IncludeRefused(ValueError):
    """A compile refusal. ``code`` names the rule; ``field``, ``entry`` and ``ref`` locate it; ``rule`` says it."""

    def __init__(self, code: str, rule: str, *, field: Optional[str] = None, entry: Any = None,
                 ref: Optional[str] = None) -> None:
        self.code = code
        self.field = field
        self.entry = entry
        self.ref = ref
        self.rule = rule
        where = []
        if field is not None:
            where.append(f"field {field!r}")
        if entry is not None:
            where.append(f"entry {entry!r}")
        if ref is not None:
            where.append(f"ref {ref!r}")
        super().__init__(f"[{code}] {' '.join(where)}{': ' if where else ''}{rule}")


@dataclass(frozen=True)
class FieldType:
    """The declared entry type of one field (the schema's table supplies these)."""
    kind: EntryKind
    #: MAP only: the fixed keys, in order
    keys: Tuple[str, ...] = ()
    #: MAP only: the entry type of every key's array
    inner: Optional[EntryKind] = None
    #: LEGAL_FORM (or a MAP of LEGAL_FORM): the provenance keys an entry may carry
    provenance_keys: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        kind = EntryKind(self.kind)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "keys", tuple(self.keys))
        object.__setattr__(self, "provenance_keys", frozenset(self.provenance_keys))
        if kind is EntryKind.MAP:
            if self.inner is None or EntryKind(self.inner) not in _ARRAY_KINDS:
                raise IncludeRefused("bad_field_type", f"a map's inner type is one of "
                                     f"{[k.value for k in _ARRAY_KINDS]}, got {self.inner!r}")
            object.__setattr__(self, "inner", EntryKind(self.inner))
            if not self.keys or len(set(self.keys)) != len(self.keys) or not all(
                    isinstance(k, str) and k and k not in (REF_KEY, NOT_KEY) for k in self.keys):
                raise IncludeRefused("bad_field_type", f"a map declares distinct non-empty string keys other than "
                                     f"{REF_KEY!r}/{NOT_KEY!r}, got {self.keys!r}")
        elif self.keys or self.inner is not None:
            raise IncludeRefused("bad_field_type", f"only a map declares keys or an inner type ({kind.value})")
        if self.provenance_keys:
            if self.array_kind is not EntryKind.LEGAL_FORM:
                raise IncludeRefused("bad_field_type", "only a legal-form type declares provenance keys")
            clash = sorted(self.provenance_keys & set(_LEGAL_FORM_KEYS))
            if clash or not all(isinstance(k, str) and k for k in self.provenance_keys):
                raise IncludeRefused("bad_field_type", f"provenance keys must be non-empty strings other than the "
                                     f"record's own keys, got {sorted(self.provenance_keys)!r}")

    @property
    def array_kind(self) -> Optional[EntryKind]:
        """The entry type of the field's array(s): the kind itself, a map's inner type, or None for a single."""
        if self.kind is EntryKind.MAP:
            return self.inner
        return self.kind if self.kind in _ARRAY_KINDS else None

    @classmethod
    def words(cls) -> "FieldType":
        return cls(EntryKind.WORDS)

    @classmethod
    def pattern(cls) -> "FieldType":
        return cls(EntryKind.PATTERN)

    @classmethod
    def legal_form(cls, provenance_keys: Iterable[str] = ()) -> "FieldType":
        return cls(EntryKind.LEGAL_FORM, provenance_keys=frozenset(provenance_keys))

    @classmethod
    def map_of(cls, keys: Sequence[str], inner: EntryKind = EntryKind.WORDS,
               provenance_keys: Iterable[str] = ()) -> "FieldType":
        return cls(EntryKind.MAP, keys=tuple(keys), inner=inner, provenance_keys=frozenset(provenance_keys))

    @classmethod
    def single(cls) -> "FieldType":
        return cls(EntryKind.SINGLE)


@dataclass(frozen=True)
class CrossChecks:
    """Which fields the cross-list checks compare. Field names come from the schema."""
    #: the legal-form field ((n) and (j))
    legal_form_field: Optional[str] = None
    #: (n): words fields an enabled legal-form spelling may not share a ``form_key`` with
    one_block_fields: Tuple[str, ...] = ()
    #: (k): the cue-word field whose anchors may not strip or replace a surface
    cue_field: Optional[str] = None


@dataclass(frozen=True)
class Resolved:
    """What :func:`resolve` returns. :meth:`compiled` is the I2 shape (see the module docstring)."""
    fields: Dict[str, Any]
    origins: Dict[str, Any]
    removed: Dict[str, Any]
    files: Dict[str, Dict[str, str]]
    includes: Tuple[str, ...]

    def compiled(self) -> Dict[str, Any]:
        lists: Dict[str, Any] = {}
        for name, value in self.fields.items():
            lists[name] = value
            lists[name + ORIGINS_SUFFIX] = self.origins[name]
            if name in self.removed:
                lists[name + REMOVED_SUFFIX] = self.removed[name]
        return {"lists": lists, "files": {k: dict(self.files[k]) for k in sorted(self.files)},
                "includes": list(self.includes),
                "resolver": {"module": __name__, "version": RESOLVER_VERSION}}


def source_sha256() -> str:
    """The sha256 of this module's source (for blueprint's compile record; not called by :func:`resolve`)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------- files

def _default_locate(file: str, version: str) -> str:
    return f"{file}@{version}.yaml"


def _check_file_path(file: str, *, field: Optional[str], ref: str, code: str) -> None:
    parts = file.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise IncludeRefused(code, "a file path is relative, with no empty, '.' or '..' segment",
                             field=field, ref=ref)


class _Files:
    def __init__(self, root: Path, locate: Callable[[str, str], str],
                 expected_hashes: Optional[Mapping[str, str]]) -> None:
        self._root = Path(root)
        self._root_resolved = self._root.resolve()
        self._locate = locate
        self._expected = dict(expected_hashes or {})
        self._docs: Dict[str, Mapping[str, Any]] = {}
        self.read: Dict[str, Dict[str, str]] = {}

    def load(self, file: str, version: str, *, field: Optional[str], ref: str) -> Mapping[str, Any]:
        ident = f"{file}@{version}"
        if ident in self._docs:
            return self._docs[ident]
        rel = str(self._locate(file, version))
        path = (self._root / rel).resolve()
        try:
            path.relative_to(self._root_resolved)
        except ValueError:
            raise IncludeRefused("outside_root", f"{ident} locates to {rel!r}, outside the include root",
                                 field=field, ref=ref) from None
        if not path.is_file():
            raise IncludeRefused("unknown_file", f"no file for {ident} (looked for {rel!r} under the include root)",
                                 field=field, ref=ref)
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if ident in self._expected and self._expected[ident] != sha:
            raise IncludeRefused("hash_mismatch", f"{ident} has sha256 {sha}, expected {self._expected[ident]}",
                                 field=field, ref=ref)
        try:
            text = data.decode("utf-8")
            doc = json.loads(text) if rel.endswith(".json") else yaml.safe_load(text)
        except (UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
            raise IncludeRefused("bad_file", f"{ident} does not parse: {exc}", field=field, ref=ref) from None
        if not isinstance(doc, Mapping):
            raise IncludeRefused("bad_file", f"{ident} is not a mapping", field=field, ref=ref)
        if INCLUDE_KEY in doc:
            raise IncludeRefused("nested_include", f"{ident} carries '{INCLUDE_KEY}'; a file includes nothing "
                                 "(only a bundle includes)", field=field, ref=ref)
        unknown = sorted(str(k) for k in doc if k not in _FILE_KEYS)
        if unknown:
            raise IncludeRefused("bad_file", f"{ident}: unknown top-level key(s) {unknown}; a file carries "
                                 f"{sorted(_FILE_KEYS)}", field=field, ref=ref)
        got = doc.get("version")
        if not isinstance(got, str):
            raise IncludeRefused("bad_file", f"{ident}: 'version' must be a quoted X.Y.Z string, got {got!r}",
                                 field=field, ref=ref)
        if got != version:
            raise IncludeRefused("version_mismatch", f"{ident} resolved to {rel!r}, whose version is {got!r}",
                                 field=field, ref=ref)
        for section in ("lists", "fields"):
            if section in doc and not isinstance(doc[section], Mapping):
                raise IncludeRefused("bad_file", f"{ident}: '{section}' must be a mapping", field=field, ref=ref)
        self._docs[ident] = doc
        self.read[ident] = {"path": Path(rel).as_posix(), "sha256": sha}
        return doc


# ------------------------------------------------------------------------------------------------- markers

def _marker(raw: Any, *, field: str, entry: str) -> Optional[Tuple[str, Any]]:
    """``("ref", str)`` / ``("not", value)`` for a marker record; None for anything else."""
    if not isinstance(raw, Mapping) or not (REF_KEY in raw or NOT_KEY in raw):
        return None
    if set(raw) == {REF_KEY}:
        return (REF_KEY, raw[REF_KEY])
    if set(raw) == {NOT_KEY}:
        return (NOT_KEY, raw[NOT_KEY])
    code = "bad_ref" if REF_KEY in raw else "bad_not"
    raise IncludeRefused(code, f"a marker record holds exactly one key ({REF_KEY!r} or {NOT_KEY!r}), got "
                         f"{sorted(map(str, raw))}", field=field, entry=entry)


def _parse_ref(value: Any, *, field: str) -> Tuple[str, str, str]:
    if not isinstance(value, str) or not _REF_RE.match(value):
        raise IncludeRefused("bad_ref", "a reference is '<file>@<X.Y.Z>#<list>'", field=field, ref=str(value))
    m = _REF_RE.match(value)
    assert m is not None
    _check_file_path(m["file"], field=field, ref=value, code="bad_ref")
    return m["file"], m["version"], m["list"]


# ------------------------------------------------------------------------------------------------- entries

def _is_scalar(v: Any) -> bool:
    return isinstance(v, (str, int, float, bool))


def _norm_entry(kind: EntryKind, ft: FieldType, raw: Any, *, field: str, entry: str,
                ref: Optional[str]) -> Any:
    if kind is EntryKind.WORDS:
        if not isinstance(raw, str):
            hint = " (an unquoted YAML true/false/null/number; quote it)" if raw is None or _is_scalar(raw) else ""
            raise IncludeRefused("bad_entry", f"a words field holds strings only, got {type(raw).__name__} "
                                 f"{raw!r}{hint}", field=field, entry=entry, ref=ref)
        if raw == "":
            raise IncludeRefused("bad_entry", "an empty string is not a token", field=field, entry=entry, ref=ref)
        return raw
    if not isinstance(raw, Mapping):
        raise IncludeRefused("bad_entry", f"a {kind.value} field holds records, got {type(raw).__name__} {raw!r}",
                             field=field, entry=entry, ref=ref)
    if kind is EntryKind.PATTERN:
        unknown = sorted(str(k) for k in raw if k not in _PATTERN_KEYS)
        if unknown:
            raise IncludeRefused("unknown_key", f"a pattern record holds {list(_PATTERN_KEYS)}, got extra "
                                 f"{unknown}", field=field, entry=entry, ref=ref)
        for k in _PATTERN_KEYS[:3]:
            if not isinstance(raw.get(k), str) or not raw[k]:
                raise IncludeRefused("bad_entry", f"a pattern record requires a non-empty string {k!r}",
                                     field=field, entry=entry, ref=ref)
        enabled = _enabled(raw, field=field, entry=entry, ref=ref)
        try:
            regex.compile(raw["pattern"])
        except regex.error as exc:
            raise IncludeRefused("bad_entry", f"pattern {raw['key']!r} does not compile: {exc}",
                                 field=field, entry=entry, ref=ref) from None
        return {"key": raw["key"], "pattern": raw["pattern"], "meaning": raw["meaning"], "enabled": enabled}
    # LEGAL_FORM
    unknown = sorted(str(k) for k in raw if k not in _LEGAL_FORM_KEYS and k not in ft.provenance_keys)
    if unknown:
        raise IncludeRefused("unknown_key", f"a legal-form record holds {list(_LEGAL_FORM_KEYS)} and the declared "
                             f"provenance keys {sorted(ft.provenance_keys)}, got extra {unknown}",
                             field=field, entry=entry, ref=ref)
    form = raw.get("form")
    if not isinstance(form, str) or not form_key(form):
        raise IncludeRefused("bad_entry", "a legal-form record requires a 'form' holding a letter or digit",
                             field=field, entry=entry, ref=ref)
    out: Dict[str, Any] = {"form": form}
    if "aliases" in raw:
        aliases = raw["aliases"]
        if not isinstance(aliases, list) or not all(isinstance(a, str) and form_key(a) for a in aliases):
            raise IncludeRefused("bad_entry", f"'aliases' is a list of strings each holding a letter or digit, got "
                                 f"{aliases!r}", field=field, entry=entry, ref=ref)
        out["aliases"] = list(aliases)
    out["enabled"] = _enabled(raw, field=field, entry=entry, ref=ref)
    for k in sorted(k for k in raw if k in ft.provenance_keys):
        v = raw[k]
        if not (v is None or _is_scalar(v) or (isinstance(v, list) and all(x is None or _is_scalar(x) for x in v))):
            raise IncludeRefused("bad_entry", f"provenance key {k!r} holds a scalar or a list of scalars, got {v!r}",
                                 field=field, entry=entry, ref=ref)
        out[k] = list(v) if isinstance(v, list) else v
    return out


def _enabled(raw: Mapping[str, Any], *, field: str, entry: str, ref: Optional[str]) -> bool:
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise IncludeRefused("bad_entry", f"'enabled' is a bool, got {enabled!r}", field=field, entry=entry, ref=ref)
    return enabled


def _identity(kind: EntryKind, e: Any) -> str:
    if kind is EntryKind.WORDS:
        return e
    if kind is EntryKind.PATTERN:
        return e["key"]
    return form_key(e["form"])


def _content(kind: EntryKind, e: Any) -> Any:
    """What must agree for two arrivals of one identity to be one entry (legal-form provenance may differ)."""
    if kind is EntryKind.LEGAL_FORM:
        return (e["form"], tuple(e.get("aliases", ())), e["enabled"])
    return e


def _not_identity(kind: EntryKind, value: Any, *, field: str, entry: str) -> str:
    if not isinstance(value, str) or value == "":
        raise IncludeRefused("bad_not", f"a {{not}} names a non-empty string, got {value!r}", field=field, entry=entry)
    if kind is EntryKind.LEGAL_FORM:
        key = form_key(value)
        if not key:
            raise IncludeRefused("bad_not", f"{{not: {value!r}}} holds no letter or digit, so it names no legal form",
                                 field=field, entry=entry)
        return key
    return value


def _source(sources: List[str]) -> Any:
    return sources[0] if len(sources) == 1 else list(sources)


def _removed_record(entry: Any, sources: List[str], not_position: int, not_source: str) -> Dict[str, Any]:
    """The ``__removed`` record, of record (a) ``removed_record``."""
    return {"value": entry, "source": _source(sources), "removed_by_not": True, "not_position": not_position,
            "not_source": not_source}


# ------------------------------------------------------------------------------------------------- lists

def _ref_list(ref: Any, files: _Files, *, field: str) -> Tuple[str, Mapping[str, Any]]:
    file, version, name = _parse_ref(ref, field=field)
    doc = files.load(file, version, field=field, ref=ref)
    lists = doc.get("lists") or {}
    rec = lists.get(name)
    if rec is None:
        raise IncludeRefused("unknown_list", f"{file}@{version} has no list {name!r} (it has "
                             f"{sorted(map(str, lists))})", field=field, ref=ref)
    if not isinstance(rec, Mapping) or "type" not in rec:
        raise IncludeRefused("bad_file", f"list {name!r} is a record {{type, entries}} (or {{type: single, value}})",
                             field=field, ref=ref)
    try:
        kind = EntryKind(rec["type"])
    except ValueError:
        raise IncludeRefused("bad_file", f"list {name!r} declares unknown type {rec['type']!r}",
                             field=field, ref=ref) from None
    allowed = {"type", "value"} if kind is EntryKind.SINGLE else (
        {"type", "of", "entries"} if kind is EntryKind.MAP else {"type", "entries"})
    if set(rec) != allowed:
        raise IncludeRefused("bad_file", f"list {name!r} of type {kind.value} holds exactly {sorted(allowed)}, got "
                             f"{sorted(map(str, rec))}", field=field, ref=ref)
    return ref, rec


def _type_of(rec: Mapping[str, Any]) -> str:
    return f"map of {rec['of']}" if rec["type"] == EntryKind.MAP.value else str(rec["type"])


def _ref_array(ref: Any, kind: EntryKind, ft: FieldType, files: _Files, *, field: str) -> List[Any]:
    """The normalised entries of a referenced array list, checked against ``kind``."""
    ref, rec = _ref_list(ref, files, field=field)
    if rec["type"] != kind.value:
        raise IncludeRefused("wrong_type", f"the field's entries are {kind.value}; the referenced list is "
                             f"{_type_of(rec)}", field=field, ref=ref)
    return _plain_entries(rec["entries"], kind, ft, field=field, ref=ref)


def _plain_entries(items: Any, kind: EntryKind, ft: FieldType, *, field: str, ref: str) -> List[Any]:
    if not isinstance(items, list):
        raise IncludeRefused("bad_file", f"the referenced list's entries are an array, got {type(items).__name__}",
                             field=field, ref=ref)
    out = []
    for i, raw in enumerate(items):
        if isinstance(raw, Mapping) and (REF_KEY in raw or NOT_KEY in raw):
            raise IncludeRefused("nested_ref", "a referenced list holds plain entries only (no {ref}, no {not})",
                                 field=field, entry=f"{ref}[{i}]", ref=ref)
        out.append(_norm_entry(kind, ft, raw, field=field, entry=f"{ref}[{i}]", ref=ref))
    return out


def _array(items: Any, kind: EntryKind, ft: FieldType, files: _Files, *, field: str, provider: str,
           markers: bool = True) -> Tuple[List[Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Resolve one flat array: explode refs in place, dedupe, apply each {not}. Returns (entries, origins, removed).
    ``markers=False`` for an array that came whole from a reference (its entries were checked plain)."""
    if not isinstance(items, list):
        raise IncludeRefused("bad_value", f"a {kind.value} field is an array, got {type(items).__name__} {items!r}"
                             f"{' (write [] for an empty list)' if items is None else ''}", field=field)
    exploded: List[Tuple[Any, str]] = []
    nots: List[Tuple[Any, int]] = []
    for pos, raw in enumerate(items):
        where = f"{provider}[{pos}]"
        m = _marker(raw, field=field, entry=where) if markers else None
        if m is not None and m[0] == REF_KEY:
            exploded.extend((e, m[1]) for e in _ref_array(m[1], kind, ft, files, field=field))
        elif m is not None:
            nots.append((m[1], pos))
        else:
            exploded.append((raw if not markers else _norm_entry(kind, ft, raw, field=field, entry=where, ref=None),
                             provider))
    kept: List[Any] = []
    sources: List[List[str]] = []
    index: Dict[str, int] = {}
    for e, src in exploded:
        ident = _identity(kind, e)
        i = index.get(ident)
        if i is None:
            index[ident] = len(kept)
            kept.append(e)
            sources.append([src])
            continue
        if _content(kind, e) != _content(kind, kept[i]):
            raise IncludeRefused("conflicting_duplicate", f"{ident!r} arrives from {_source(sources[i])!r} as "
                                 f"{kept[i]!r} and from {src!r} as {e!r}; one value per identity", field=field,
                                 entry=e, ref=None if src == provider else src)
        if src not in sources[i]:
            sources[i].append(src)
    removed_at: Dict[int, Dict[str, Any]] = {}
    applied: Dict[str, int] = {}
    for value, pos in nots:
        where = f"{provider}[{pos}]"
        nid = _not_identity(kind, value, field=field, entry=where)
        if nid in applied:
            raise IncludeRefused("duplicate_not", f"{{not: {value!r}}} repeats the {{not}} at position "
                                 f"{applied[nid]}", field=field, entry=where)
        i = index.get(nid)
        if i is None:
            raise IncludeRefused("not_unmatched", f"{{not: {value!r}}} matches no entry of the field (a typo cannot "
                                 "pass silently)", field=field, entry=where)
        applied[nid] = pos
        removed_at[i] = _removed_record(kept[i], sources[i], pos, provider)
    entries = [e for i, e in enumerate(kept) if i not in removed_at]
    origins = [{"source": _source(s), "removed_by_not": False} for i, s in enumerate(sources) if i not in removed_at]
    removed = [removed_at[i] for i in sorted(removed_at, key=lambda j: removed_at[j]["not_position"])]
    if kind is EntryKind.LEGAL_FORM:
        _refuse_key_collision(entries, field=field)
    return entries, origins, removed


def _refuse_key_collision(entries: Sequence[Mapping[str, Any]], *, field: str) -> None:
    owner: Dict[str, str] = {}
    for e in entries:
        if not e.get("enabled", True):
            continue
        for s in [e["form"], *e.get("aliases", ())]:
            k = form_key(s)
            if k in owner and owner[k] != e["form"]:
                raise IncludeRefused("key_collision", f"spelling {s!r} of {e['form']!r} and entry {owner[k]!r} share "
                                     f"the key {k!r}; one decision per key", field=field, entry=e["form"])
            owner[k] = e["form"]


# ------------------------------------------------------------------------------------------------- fields

def _field(name: str, ft: FieldType, value: Any, files: _Files, *, provider: str) -> Tuple[Any, Any, Any]:
    """(value, origins, removed-or-None) for one field from the provider that sets it."""
    if ft.kind in _ARRAY_KINDS:
        return _array(value, ft.kind, ft, files, field=name, provider=provider)
    if ft.kind is EntryKind.SINGLE:
        m = _marker(value, field=name, entry=provider)
        if m is not None and m[0] == NOT_KEY:
            raise IncludeRefused("bad_not", "a single value takes no {not}", field=name, entry=provider)
        if m is not None:
            ref, rec = _ref_list(m[1], files, field=name)
            if rec["type"] != EntryKind.SINGLE.value:
                raise IncludeRefused("wrong_type", f"the field is a single; the referenced list is {_type_of(rec)}",
                                     field=name, ref=ref)
            value, src = rec["value"], ref
        else:
            src = provider
        if not _is_scalar(value):
            raise IncludeRefused("bad_value", f"a single holds one scalar, got {type(value).__name__} {value!r}",
                                 field=name, ref=None if src == provider else src)
        return value, {"source": src, "removed_by_not": False}, None
    # MAP
    inner = ft.inner
    assert inner is not None
    m = _marker(value, field=name, entry=provider)
    if m is not None and m[0] == NOT_KEY:
        raise IncludeRefused("bad_not", "a {not} goes inside a map key's array, not in place of the map",
                             field=name, entry=provider)
    if m is not None:
        ref, rec = _ref_list(m[1], files, field=name)
        if rec["type"] != EntryKind.MAP.value or rec["of"] != inner.value:
            raise IncludeRefused("wrong_type", f"the field is a map of {inner.value}; the referenced list is "
                                 f"{_type_of(rec)}", field=name, ref=ref)
        body = rec["entries"]
        if not isinstance(body, Mapping):
            raise IncludeRefused("bad_file", "a map list's entries are a mapping", field=name, ref=ref)
        _refuse_unknown_map_keys(body, ft, field=name, ref=ref)
        body = {k: _plain_entries(v, inner, ft, field=f"{name}.{k}", ref=ref) for k, v in body.items()}
        provider_k, markers = ref, False
    elif isinstance(value, Mapping):
        body, provider_k, markers = value, provider, True
    else:
        raise IncludeRefused("bad_value", f"a map field is a mapping or a {{ref}}, got {type(value).__name__} "
                             f"{value!r}", field=name)
    _refuse_unknown_map_keys(body, ft, field=name, ref=None if provider_k == provider else provider_k)
    values, origins, removed = {}, {}, {}
    for k in ft.keys:
        if k in body:
            values[k], origins[k], removed[k] = _array(body[k], inner, ft, files, field=f"{name}.{k}",
                                                       provider=provider_k, markers=markers)
    return values, origins, removed


def _refuse_unknown_map_keys(body: Mapping[str, Any], ft: FieldType, *, field: str, ref: Optional[str]) -> None:
    unknown = sorted(str(k) for k in body if k not in ft.keys)
    if unknown:
        raise IncludeRefused("unknown_key", f"the map's keys are {list(ft.keys)}, got extra {unknown}", field=field,
                             ref=ref)


_ABSENT = object()


def _lookup(mapping: Mapping[str, Any], dotted: str) -> Any:
    cur: Any = mapping
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return _ABSENT
        cur = cur[part]
    return cur


def _unknown_paths(mapping: Mapping[str, Any], names: Iterable[str], prefix: str = "") -> List[str]:
    """Leaf paths of an include file's ``fields`` that name no declared field."""
    names = tuple(names)
    out: List[str] = []
    for k, v in mapping.items():
        path = f"{prefix}{k}"
        if path in names:
            continue
        if isinstance(v, Mapping) and any(n.startswith(path + ".") for n in names):
            out.extend(_unknown_paths(v, names, path + "."))
        else:
            out.append(path)
    return out


def _check_field_types(field_types: Mapping[str, FieldType]) -> None:
    if not isinstance(field_types, Mapping):
        raise IncludeRefused("bad_field_type", "field_types is a mapping {field name: FieldType}")
    for name, ft in field_types.items():
        if not isinstance(name, str) or not name or any(not p for p in name.split(".")):
            raise IncludeRefused("bad_field_type", f"a field name is a non-empty dotted path, got {name!r}")
        if name.endswith((ORIGINS_SUFFIX, REMOVED_SUFFIX)):
            raise IncludeRefused("bad_field_type", f"a field name may not end in {ORIGINS_SUFFIX!r} or "
                                 f"{REMOVED_SUFFIX!r}", field=name)
        if not isinstance(ft, FieldType):
            raise IncludeRefused("bad_field_type", f"the type is a FieldType, got {type(ft).__name__}", field=name)


def resolve(source: Mapping[str, Any], *, root: Path, field_types: Mapping[str, FieldType],
            cross_checks: CrossChecks, anchor_types: Optional[Mapping[str, Any]] = None,
            expected_hashes: Optional[Mapping[str, str]] = None,
            locate: Optional[Callable[[str, str], str]] = None) -> Resolved:
    """Resolve the list fields of one bundle source. See the module docstring for the grammar and the shape.

    ``cross_checks`` is required (pass ``CrossChecks()`` to declare no cross-list pairs). ``anchor_types`` is the
    ``{TYPE: {anchors: [...]}}`` mapping for checks (j)/(k), as the caller's schema locates it. ``expected_hashes``
    (``"<file>@<version>"`` -> sha256) refuses a file whose bytes changed. Raises :class:`IncludeRefused`."""
    _check_field_types(field_types)
    if not isinstance(source, Mapping):
        raise IncludeRefused("bad_source", f"the bundle source is a mapping, got {type(source).__name__}")
    files = _Files(Path(root), locate or _default_locate, expected_hashes)
    raw_includes = source.get(INCLUDE_KEY, [])
    if not isinstance(raw_includes, list):
        raise IncludeRefused("bad_include", f"'{INCLUDE_KEY}' is a list of {{{INCLUDE_KEY}: <file>@<X.Y.Z>}} records")
    providers: List[Tuple[str, Mapping[str, Any]]] = []
    for i, rec in enumerate(raw_includes):
        if not (isinstance(rec, Mapping) and set(rec) == {INCLUDE_KEY} and isinstance(rec[INCLUDE_KEY], str)):
            raise IncludeRefused("bad_include", f"an include is the record {{{INCLUDE_KEY}: <file>@<X.Y.Z>}}",
                                 entry=f"{INCLUDE_KEY}[{i}]")
        ident = rec[INCLUDE_KEY]
        m = _INCLUDE_RE.match(ident)
        if not m:
            raise IncludeRefused("bad_include", "an include names '<file>@<X.Y.Z>'", entry=f"{INCLUDE_KEY}[{i}]",
                                 ref=ident)
        _check_file_path(m["file"], field=None, ref=ident, code="bad_include")
        if any(p == ident for p, _ in providers):
            raise IncludeRefused("bad_include", f"{ident} is included twice", entry=f"{INCLUDE_KEY}[{i}]", ref=ident)
        doc = files.load(m["file"], m["version"], field=None, ref=ident)
        if "fields" not in doc:
            raise IncludeRefused("bad_include", f"{ident} has no 'fields' to include", entry=f"{INCLUDE_KEY}[{i}]",
                                 ref=ident)
        unknown = _unknown_paths(doc["fields"], field_types)
        if unknown:
            raise IncludeRefused("unknown_field", f"{ident} sets {sorted(unknown)}, which the schema does not "
                                 "declare", ref=ident)
        providers.append((ident, doc["fields"]))
    providers.append((INLINE, source))
    fields: Dict[str, Any] = {}
    origins: Dict[str, Any] = {}
    removed: Dict[str, Any] = {}
    for name, ft in field_types.items():
        for provider, mapping in reversed(providers):
            value = _lookup(mapping, name)
            if value is _ABSENT:
                continue
            fields[name], origins[name], rem = _field(name, ft, value, files, provider=provider)
            if rem is not None:
                removed[name] = rem
            break
    check_cross_lists(fields, cross_checks, anchor_types)
    return Resolved(fields=fields, origins=origins, removed=removed, files=dict(files.read),
                    includes=tuple(p for p, _ in providers[:-1]))


# ------------------------------------------------------------------------------------------------- cross-list (I6)

def check_one_block(legal_entries: Sequence[Mapping[str, Any]], others: Mapping[str, Sequence[str]], *,
                    legal_form_field: str) -> None:
    """Refusal (n): an ENABLED legal-form spelling (form or alias) whose ``form_key`` equals the key of a member of a
    field in ``others`` ({field name: words}). A disabled entry is not read, so it never collides."""
    keys: Dict[str, Tuple[str, str]] = {}
    for e in legal_entries:
        if not isinstance(e, Mapping) or e.get("enabled", True) is not True:
            continue
        for s in [e.get("form", ""), *(e.get("aliases") or ())]:
            k = form_key(s)
            if k:
                keys.setdefault(k, (str(e.get("form")), str(s)))
    for name, members in others.items():
        for member in members:
            k = form_key(member)
            if k and k in keys:
                form, spelling = keys[k]
                raise IncludeRefused("one_block_n", f"{legal_form_field} entry {form!r} (spelling {spelling!r}) and "
                                     f"{name} member {member!r} share the key {k!r}: a word is in one list only (R5)",
                                     field=name, entry=member)


def _source_list(source: str) -> str:
    """The list an anchor's ``source`` names: after ``#`` for a reference, else the last path segment."""
    return source.rsplit("#", 1)[-1] if "#" in source else source.rsplit("/", 1)[-1]


def _names_of(field_name: str) -> Tuple[str, str]:
    """An anchor names a field by its full dotted name or by its last segment (today's sources end in the list)."""
    return (field_name, field_name.rsplit(".", 1)[-1])


def check_anchor_sources(types: Mapping[str, Any], *, legal_form_field: Optional[str],
                         cue_field: Optional[str], fields: Optional[Mapping[str, Any]] = None) -> None:
    """Refusals (j) and (k) over ``{TYPE: {anchors: [...]}}``, with the field names passed in (the loader's
    ``check_anchors`` rule, parameterised).

    Which list an anchor came from is told BY CONTENT (``compile.anchor_lists``, BUG-968): the list its ``source``
    names, else a passed field (``fields``, the resolved values) whose spellings its tokens are. So an anchor the
    bundle source writes inline (``source: literal``) is refused as a referencing one is."""
    from kgspin_core.compile.anchor_lists import anchor_lists, legal_form_spellings
    candidates: Dict[str, Any] = {}
    for name, as_legal in ((legal_form_field, True), (cue_field, False)):
        value = (fields or {}).get(name) if name else None
        if isinstance(value, list):
            candidates[name] = legal_form_spellings(value) if as_legal else [v for v in value if isinstance(v, str)]
    for type_name, spec in (types or {}).items():
        if not isinstance(spec, Mapping):
            continue
        for i, a in enumerate(spec.get("anchors") or ()):
            if not isinstance(a, Mapping):
                continue
            src = str(a.get("source") or "")
            listed = _source_list(src) if src else ""
            known = {n for f in (legal_form_field, cue_field) if f for n in _names_of(f)}
            told = {listed} if listed in known else set(anchor_lists({**a, "source": None}, candidates))
            if legal_form_field and told & set(_names_of(legal_form_field)):
                position = str(a.get("position", "trailing")).strip().lower()
                if position not in ("trailing", "end_of_name"):
                    raise IncludeRefused("anchor_position_j", f"an anchor sourced from {legal_form_field} declares "
                                         f"position {position!r}; a legal form matches only at the end of a name",
                                         field=legal_form_field, entry=f"{type_name}.anchors[{i}]")
            if cue_field and told & set(_names_of(cue_field)):
                surface = str(a.get("surface", "")).strip().lower()
                if surface in ("strip", "replace"):
                    raise IncludeRefused("anchor_surface_k", f"an anchor sourced from {cue_field} declares surface: "
                                         f"{surface}; a cue word types only and never changes a surface",
                                         field=cue_field, entry=f"{type_name}.anchors[{i}]")


def check_cross_lists(fields: Mapping[str, Any], checks: CrossChecks,
                      anchor_types: Optional[Mapping[str, Any]] = None) -> None:
    """Run (n), (j), (k) over compiled fields ({field name: plain value}); a pair runs when both sides are present.
    :func:`resolve` calls it at compile; the loader calls it on a compiled bundle."""
    lf = checks.legal_form_field
    if lf and isinstance(fields.get(lf), list):
        others = {n: [m for m in fields[n] if isinstance(m, str)]
                  for n in checks.one_block_fields if isinstance(fields.get(n), list)}
        check_one_block(fields[lf], others, legal_form_field=lf)
    if anchor_types is not None:
        check_anchor_sources(anchor_types, legal_form_field=lf, cue_field=checks.cue_field, fields=fields)
