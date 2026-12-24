"""The one legal-form matcher.

Every core reader of a company legal form — signature blocks, the identity fold, surface cuts, span completion, the
COMPANY anchors, the strip sets and the disjointness normaliser — reads the compiled block ``corporate_legal_forms``
through :class:`LegalForms`, and none keeps its own set. ONE rule, applied here, once:

* **a trailing run of whole name tokens is a legal form when its letters and digits, case-folded, equal the letters
  and digits of a listed, enabled spelling** (:func:`form_key`). So ``L.L.C.`` = ``LLC`` = ``llc``; ``S. A.`` =
  ``S.A.`` = ``SA``; ``Co., Ltd.`` = ``Co Ltd``. No rule reads capitals, letter counts or a final period;
* enabled entries only (compile inlines enabled entries only; the filter is a guard, a no-op there);
* ``position: end_of_name`` — a form is a designation only at the END of a name (:meth:`designation_at_end`);
* one decision per key: two entries whose spellings share a key are refused (the content merges them).

Pure and stdlib-only; no lexical literal lives here — every form comes from the block. :func:`validate_block` raises
:class:`LegalFormsRefusal` with a message naming the block, and the loader turns it into a load refusal.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

BLOCK = "corporate_legal_forms"
CUE_BLOCK = "company_cue_words"
#: The retired block names; present in a format-4 artifact = refused by the loader (refusal (f): an inlined
#: block nobody reads). The flow runs that loader from T11; until then it reads the TRANSITIONAL legacy bridge.
RETIRED_BLOCKS = ("corporate_suffixes", "corporate_legal_suffixes")

#: Block attributes core implements, with the one value each may take; ``consolidated_from`` is provenance only.
_ATTRIBUTE_VALUES = {"position": ("end_of_name",)}
#: ``final_period``: OPTIONAL to declare (the compiler no longer writes it): when present it
#: may only say ``optional``, which the one key already makes true (a period is punctuation, which the key ignores).
_OPTIONAL_ATTRIBUTE_VALUES = {"final_period": ("optional",)}
_KNOWN_ATTRIBUTES = frozenset(_ATTRIBUTE_VALUES) | frozenset(_OPTIONAL_ATTRIBUTE_VALUES) | {"consolidated_from"}


class LegalFormsRefusal(ValueError):
    """The ``corporate_legal_forms`` block (or its attributes) cannot be read as the contract states.

    ``code`` is the load-refusal letter (``flow/list_fields`` docstring), set where the refusal is raised:
    ``c`` malformed entry or settings, ``d`` single-letter form,
    ``g`` two entries on one key (:func:`form_key`), ``h`` an attribute key or value core does not implement."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class PackShapeRefusal(ValueError):
    """The compiled pack list cannot be read as the legal-forms contract states. The message starts with the
    refusal letter in brackets (``[a]`` … ``[k]``, ``[digest]``) and names the block or key. Defined here (a light,
    stdlib-only module) so the public ``execution.eval_disjointness_normalize`` re-exports it without importing the
    flow package; ``flow/list_fields`` raises it."""


class PackBlockMissing(PackShapeRefusal):
    """A flat pack block a reader requires is absent from the artifact, or empty (message ``[m] <block> …``, naming
    the block and the reader). A reader reads one existing block,
    whole, and never reads an absent block as empty. The migration is a receipt entry and a recompile."""


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def form_key(text: str) -> str:
    """THE key: the letters and digits of ``text``, NFC, case-folded; every other character
    (space, period, comma, slash, bracket …) dropped. A token run's key is the key of its tokens joined."""
    return "".join(c for c in _nfc(str(text)).casefold() if c.isalnum())


def is_single_letter(form: str) -> bool:
    """Blueprint curation R1: a spelling whose key is one character (CJK included)."""
    return len(form_key(form)) == 1


@dataclass(frozen=True)
class LegalFormEntry:
    form: str
    aliases: Tuple[str, ...] = ()
    provenance: Tuple[Tuple[str, Any], ...] = ()

    @property
    def spellings(self) -> Tuple[str, ...]:
        return (self.form,) + self.aliases


def _text(v: Any) -> str:
    return v if isinstance(v, str) else ""


#: the list-level settings the contract states when a bundle declares none (schema 6.3.47: the single field
#: ``corporate_legal_forms_position``)
CONTRACT_ATTRIBUTES = {"position": "end_of_name"}


def validate_block(entries: Any, attributes: Any = None, *, block: str = BLOCK) -> Tuple[LegalFormEntry, ...]:
    """Parse and check a declared legal-form list; every refusal names ``block``. Returns the ENABLED entries (none
    enabled: ``()``, which reads empty). A pure parser of the field:
    nothing is required here; an ABSENT field is refused where a reader reads it (``flow/list_fields``).
    ``attributes`` absent: the contract's (:data:`CONTRACT_ATTRIBUTES`)."""
    if not isinstance(entries, (list, tuple)):
        raise LegalFormsRefusal("c", f"{block}: must be a list of entries, got {type(entries).__name__}")
    _check_attributes(attributes, block)
    out: List[LegalFormEntry] = []
    keys: Dict[str, Tuple[int, str]] = {}      # form_key -> (entry index, entry form)
    for i, raw in enumerate(entries):
        if not isinstance(raw, Mapping):
            raise LegalFormsRefusal("c", f"{block}[{i}]: malformed entry (not a mapping): {raw!r}")
        form = raw.get("form")
        if not isinstance(form, str) or not form.strip():
            raise LegalFormsRefusal("c", f"{block}[{i}]: malformed entry: no 'form'")
        enabled = raw.get("enabled")
        if not isinstance(enabled, bool):
            raise LegalFormsRefusal("c", f"{block}[{i}] {form!r}: malformed entry: 'enabled' must be a bool, "
                                    f"got {enabled!r}")
        aliases = raw.get("aliases")
        if aliases is None:
            aliases = ()
        # a dict, a string or a scalar is refused (never iterated into keys or letters, never a TypeError)
        if not isinstance(aliases, (list, tuple)) or not all(isinstance(a, str) and a.strip() for a in aliases):
            raise LegalFormsRefusal("c", f"{block}[{i}] {form!r}: malformed entry: 'aliases' must be a list of "
                                         f"non-empty strings, got {aliases!r}")
        if not enabled:
            continue
        for spelling in (form, *aliases):
            key = form_key(spelling)
            if not key:
                raise LegalFormsRefusal("c", f"{block}[{i}] {form!r}: malformed entry: spelling {spelling!r} holds "
                                             f"no letter or digit")
            if len(key) == 1:
                raise LegalFormsRefusal("d", f"{block}[{i}] {form!r}: enabled single-letter form {spelling!r} "
                                        f"(one letter or digit)")
            # one decision per key: a key reached from a DIFFERENT entry is refused (the content merges entries
            # that are equal under the key); an entry's own aliases may share its key
            if key in keys and keys[key][0] != i:
                raise LegalFormsRefusal("g", f"{block}: {spelling!r} (entry [{i}] {form!r}) and entry "
                                             f"[{keys[key][0]}] {keys[key][1]!r} share the key {key!r} (letters and "
                                             f"digits, case-folded); one decision per key")
            keys[key] = (i, form)
        prov = tuple(sorted((k, v) for k, v in raw.items() if k not in ("form", "enabled", "aliases")
                            and isinstance(v, (str, int, float, bool, type(None)))))
        prov += tuple(sorted((k, tuple(v)) for k, v in raw.items() if isinstance(v, (list, tuple))
                             and k != "aliases"))
        out.append(LegalFormEntry(form=form.strip(),
                                  aliases=tuple(a.strip() for a in aliases), provenance=prov))
    return tuple(out)


def _check_attributes(attributes: Any, block: str) -> None:
    if attributes is None:
        attributes = CONTRACT_ATTRIBUTES
    if not isinstance(attributes, Mapping):
        raise LegalFormsRefusal("c", f"{block}: list settings must be a mapping, got {type(attributes).__name__}")
    unknown = sorted(set(attributes) - _KNOWN_ATTRIBUTES)
    if unknown:
        raise LegalFormsRefusal("h", f"{block}: unknown block attribute(s) {unknown}; core implements "
                                f"{sorted(_KNOWN_ATTRIBUTES)} (a new attribute arrives with its reader)")
    for name, allowed in _ATTRIBUTE_VALUES.items():
        value = attributes.get(name)
        if value not in allowed:
            raise LegalFormsRefusal("h", f"{block}: attribute {name}={value!r} is not implemented; core reads "
                                    f"{name} in {list(allowed)}")
    for name, allowed in _OPTIONAL_ATTRIBUTE_VALUES.items():
        if name in attributes and attributes[name] not in allowed:
            raise LegalFormsRefusal("h", f"{block}: attribute {name}={attributes[name]!r} is not implemented; when "
                                    f"declared it is one of {list(allowed)}")


class LegalForms:
    """The enabled legal forms of one compiled block, matched under the one rule (:func:`form_key`)."""

    def __init__(self, entries: Iterable[LegalFormEntry], *, consolidated_from: Tuple[str, ...] = ()) -> None:
        self.entries: Tuple[LegalFormEntry, ...] = tuple(entries)
        self.consolidated_from = tuple(consolidated_from)
        self._by_key: Dict[str, LegalFormEntry] = {}
        for e in self.entries:
            for s in e.spellings:
                k = form_key(s)
                if k:
                    self._by_key.setdefault(k, e)
        self._max_key = max((len(k) for k in self._by_key), default=0)
        self._sorted_spellings: Tuple[str, ...] = tuple(sorted({s for e in self.entries for s in e.spellings}))

    # -- construction -------------------------------------------------------------------------------------------

    @classmethod
    def from_block(cls, entries: Any, attributes: Any = None, *, block: str = BLOCK) -> "LegalForms":
        parsed = validate_block(entries, attributes, block=block)
        cf = attributes.get("consolidated_from") if isinstance(attributes, Mapping) else None
        return cls(parsed, consolidated_from=tuple(str(x) for x in (cf or ())))

    @classmethod
    def none(cls) -> "LegalForms":
        """No forms: a declared list with nothing enabled, or a pure function called with no bundle."""
        return cls(())

    # -- queries ------------------------------------------------------------------------------------------------

    def __bool__(self) -> bool:
        return bool(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def forms(self) -> Tuple[str, ...]:
        """Every enabled spelling (forms and aliases), sorted — the strings a COMPANY anchor carries."""
        return self._sorted_spellings

    def spellings(self) -> Tuple[str, ...]:
        """Every enabled spelling (forms and aliases), sorted, as listed."""
        return self._sorted_spellings

    def entry(self, token: str) -> Optional[LegalFormEntry]:
        """The entry a spelling (or a run of tokens joined) belongs to, by :func:`form_key`."""
        return self._by_key.get(form_key(token))

    def keys(self) -> frozenset:
        """The :func:`form_key` of every enabled spelling."""
        return frozenset(self._by_key)

    def is_form(self, raw_token: str) -> bool:
        """Is one running-text token, by itself, a listed form under the key?"""
        k = form_key(raw_token)
        return bool(k) and k in self._by_key

    def _run_at_end(self, keys: Sequence[str], end: int) -> int:
        """The token count of the LONGEST run ``keys[end - n:end]`` whose joined key is a listed key; 0 when none.
        A run starts at a token holding a letter or digit (a lone ``&`` or ``,`` never opens a designation)."""
        best, joined = 0, ""
        for n in range(1, end + 1):
            joined = keys[end - n] + joined
            if len(joined) > self._max_key:
                break
            if keys[end - n] and joined in self._by_key:
                best = n
        return best

    def designation_at_end(self, tokens: Sequence[str]) -> int:
        """Index where the designation of a NAME starts: the longest trailing run of forms, repeated for stacked
        forms (``Co., Ltd.``, ``Company N.A.``); ``len(tokens)`` when the name ends in none."""
        keys = [form_key(t) for t in tokens]
        end = len(keys)
        while end > 0 and keys[end - 1]:
            n = self._run_at_end(keys, end)
            if not n:
                break
            end -= n
        return end

    def form_at_start(self, tokens: Sequence[str]) -> int:
        """The token count of the LONGEST listed form ``tokens`` opens with; 0 when they open with none."""
        best, joined = 0, ""
        for n, token in enumerate(tokens, 1):
            joined += form_key(token)
            if len(joined) > self._max_key:
                break
            if form_key(token) and joined in self._by_key:
                best = n
        return best

    def digest_payload(self) -> List[Dict[str, Any]]:
        """A stable description (for provenance marks and cache keys)."""
        return [{"form": e.form, "aliases": list(e.aliases)} for e in self.entries]


def legal_forms_of(pack: Optional[Mapping[str, Any]]) -> LegalForms:
    """The :class:`LegalForms` a surface ``pack`` mapping carries under :data:`BLOCK` — the loader puts the parsed
    object there (``surface/dispatch.py`` ``_pack_of``). A raw entry list (a literal pack in a unit test) is parsed
    with the contract attributes; an absent block is :meth:`LegalForms.none` (pure-function default; from T11 a
    loaded bundle cannot reach here without the block)."""
    value = (pack or {}).get(BLOCK)
    if isinstance(value, LegalForms):
        return value
    if value is None:
        return LegalForms.none()
    return LegalForms.from_block(value, {"position": "end_of_name", "final_period": "optional"})
