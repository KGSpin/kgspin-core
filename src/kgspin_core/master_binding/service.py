"""The master-binding SERVICE as core reads it: master rows, the coverage declaration,
the key-shape table and the normalization policy — all DATA, all supplied by the caller.

The service is built by the consumer
(the demo's master-data service) and handed to :func:`~kgspin_core.master_binding.bind_master`
on every call. Core holds no list of its own: every token set, authority, key kind,
condition and suffix tier below is read from the mapping, and every default is EMPTY.
A service that declares nothing binds nothing — every entity comes out
``unmastered:out_of_coverage`` under the uncovered-type condition, which is the honest
outcome of consulting no authority.

THE SHAPE (``MasterBindingService.from_mapping``; a key outside it is refused by name,
:data:`SERVICE_KEYS`)::

    versions:   {policy_version, coverage_version, snapshot_version}   # required, non-blank
    masters:    [{master_id, authority, name, legal_name?, display_name?,
                  aliases: [{surface, kind}], locations: [str]}]
    policy:     {suffix_tiers: {safe: [...], ambiguous: [...]}}         # or flat *_suffixes
    coverage:
      uncovered_condition: <id>          # the condition id of a type no authority covers
      # (hierarchy is NOT here: the parent seat of a hierarchy predicate is the COMPILED ARTIFACT's
      #  `relationships.<REL>.hierarchy.parent_seat`, rule 7, read by :func:`hierarchy_of`; a
      #  `coverage.hierarchy` that disagrees with the artifact is refused)
      types:
        <TYPE>:
          authorities: [<authority>, ...]
          out_of_coverage:
            - {id, kind: trailing_token, tokens: [...]}
            - {id, kind: hierarchy_child_seat, predicates: [...],   # [] = every declared one
               requires_evidence: [...]}   # [] = any edge; else the edge's hierarchy_evidence
                                           # must name one of these kinds
            - {id, kind: token_route, tokens: [...], to_authorities: [...]}
          identity_attributes:
            - {name, kind: trailing_token, tokens: [...]}
            - {name, kind: recorded}
    key_shapes:
      identity_kinds: {<kind>: {requires_qualifier: bool, zero_pad: int}}
      structured_fields: {<field name>: <kind>}
      adjacency_max_gap: int
      name_alias_kinds: [<kind>, ...]       # rung (iii) compares these besides name / legal name
      corroboration_kinds: [<kind>, ...]    # rung (ii) aliases that need in-document corroboration
      short_alias_max_chars: int            # ... and any alias this short after normalization

The index over the master rows is built ONCE per service object (``index``), keyed by
the engine's own ``_normalize`` exactly as rung (ii) reads it.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

__all__ = [
    "MasterBindingUnavailable", "MalformedMasterBindingService", "MasterRecord",
    "CoverageCondition", "TypeCoverage", "MasterBindingService", "TRAILING_TOKEN",
    "HIERARCHY_CHILD_SEAT", "TOKEN_ROUTE", "RECORDED", "CONDITION_KINDS",
    "ATTRIBUTE_KINDS", "punct_token", "trailing_token", "hierarchy_of", "undirected_of",
    "SERVICE_KEYS", "refuse_unknown_keys",
]


def _relationships_of(compiled: Any) -> Mapping[str, Any]:
    """The compiled artifact's ``relationships`` block: ``compiled`` is the parsed artifact (a mapping) or a
    ``NativeBundle`` (whose raw artifact it reads)."""
    raw = getattr(compiled, "_d", compiled)
    if not isinstance(raw, Mapping):
        raise MalformedMasterBindingService(
            f"the compiled artifact must be a mapping or a NativeBundle; got {type(compiled).__name__}")
    rels = raw.get("relationships")
    if not isinstance(rels, Mapping):
        raise MalformedMasterBindingService("the compiled artifact carries no `relationships` block")
    return rels


def hierarchy_of(compiled: Any) -> Dict[str, str]:
    """``{predicate: parent_seat}``: every predicate whose ``relationships.<REL>.hierarchy`` the compiled artifact
    declares (rule 7). A declaration without ``parent_seat`` in {subject, object} is
    refused by name; a predicate that declares no ``hierarchy`` is not a hierarchy predicate."""
    out: Dict[str, str] = {}
    for name, spec in _relationships_of(compiled).items():
        seat = parent_seat_of(str(name), spec)
        if seat is not None:
            out[str(name)] = seat
    return out


def parent_seat_of(name: str, spec: Any) -> Optional[str]:
    """The seat that holds the parent in one relationship (``hierarchy.parent_seat``); None where it declares no
    ``hierarchy``, refused by name where the declaration is malformed."""
    h = spec.get("hierarchy") if isinstance(spec, Mapping) else None
    if h is None:
        return None
    seat = str(h.get("parent_seat") or "") if isinstance(h, Mapping) else ""
    if seat not in ("subject", "object"):
        raise MalformedMasterBindingService(
            f"relationships.{name}.hierarchy: {{parent_seat: subject|object}}; got {h!r}")
    return seat


def undirected_of(compiled: Any) -> Tuple[str, ...]:
    """The predicates the compiled artifact declares ``direction: undirected``, sorted."""
    return tuple(sorted(str(n) for n, spec in _relationships_of(compiled).items()
                        if isinstance(spec, Mapping) and str(spec.get("direction") or "") == "undirected"))

#: coverage-condition predicate kinds (engine vocabulary; their DATA is the caller's)
TRAILING_TOKEN = "trailing_token"
HIERARCHY_CHILD_SEAT = "hierarchy_child_seat"
TOKEN_ROUTE = "token_route"
CONDITION_KINDS = (TRAILING_TOKEN, HIERARCHY_CHILD_SEAT, TOKEN_ROUTE)
#: identity-attribute kinds
RECORDED = "recorded"
ATTRIBUTE_KINDS = (TRAILING_TOKEN, RECORDED)

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


class MasterBindingUnavailable(RuntimeError):
    """``bind_master`` was called with no service. Refused loudly, never run unbound."""


class MalformedMasterBindingService(ValueError):
    """A service mapping core cannot read. Refused at construction, before any document."""


def punct_token(token: str) -> str:
    """Punctuation-only normalization of one token (rule Q12): NFC, punctuation
    dropped, casefold. One form is never mapped to another."""
    return _PUNCT.sub("", unicodedata.normalize("NFC", str(token))).casefold()


def trailing_token(surface: str) -> str:
    """The surface's last whitespace token, punctuation-normalized (``", Inc."`` and
    ``"Inc"`` give the same token). Empty when the surface has fewer than two tokens:
    a one-word name has no trailing form to speak of."""
    parts = [p for p in (punct_token(t) for t in str(surface).split()) if p]
    return parts[-1] if len(parts) >= 2 else ""


def _strs(value: Any, where: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise MalformedMasterBindingService(f"{where} must be a list of strings; got {value!r}")
    return tuple(str(v) for v in value)


def _blank(value: Any) -> bool:
    return not str(value or "").strip()


#: Every key core reads, per mapping of the service shape. ONE rule: a mapping core reads
#: refuses a key it does not read, naming the key and where it is (an ignored key is a
#: setting someone believes is in force).
SERVICE_KEYS: Mapping[str, Tuple[str, ...]] = {
    "": ("versions", "masters", "policy", "coverage", "key_shapes"),
    "versions": ("policy_version", "coverage_version", "snapshot_version", "master_version"),
    "policy": ("suffix_tiers", "safe", "ambiguous", "safe_suffixes", "ambiguous_suffixes"),
    "policy.suffix_tiers": ("safe", "ambiguous", "safe_suffixes", "ambiguous_suffixes"),
    "coverage": ("uncovered_condition", "hierarchy", "types"),
    "coverage.hierarchy[]": ("predicate", "parent_seat"),
    "coverage.types.<TYPE>": ("authorities", "out_of_coverage", "identity_attributes"),
    "coverage.types.<TYPE>.out_of_coverage[]": ("id", "kind", "tokens", "predicates",
                                                "to_authorities", "requires_evidence"),
    "coverage.types.<TYPE>.identity_attributes[]": ("name", "kind", "tokens"),
    "key_shapes": ("identity_kinds", "structured_fields", "adjacency_max_gap",
                   "name_alias_kinds", "corroboration_kinds", "short_alias_max_chars"),
    "key_shapes.identity_kinds.<KIND>": ("requires_qualifier", "zero_pad"),
}


def refuse_unknown_keys(mapping: Any, known: Iterable[str], where: str) -> None:
    """Refuse (by name) a key of ``mapping`` that is not in ``known``."""
    if not isinstance(mapping, Mapping):
        return
    allowed = set(known)
    unknown = sorted(str(k) for k in mapping if k not in allowed)
    if unknown:
        raise MalformedMasterBindingService(
            f"{where or 'the service mapping'} has unknown key(s) {unknown}; core reads only "
            f"{sorted(allowed)}")


def _check_service_keys(data: Mapping[str, Any]) -> None:
    keys = SERVICE_KEYS
    refuse_unknown_keys(data, keys[""], "")
    refuse_unknown_keys(data.get("versions"), keys["versions"], "versions")
    policy = data.get("policy")
    refuse_unknown_keys(policy, keys["policy"], "policy")
    if isinstance(policy, Mapping):
        refuse_unknown_keys(policy.get("suffix_tiers"), keys["policy.suffix_tiers"],
                            "policy.suffix_tiers")
    cov = data.get("coverage")
    refuse_unknown_keys(cov, keys["coverage"], "coverage")
    if isinstance(cov, Mapping):
        for i, h in enumerate(cov.get("hierarchy") or ()):
            refuse_unknown_keys(h, keys["coverage.hierarchy[]"], f"coverage.hierarchy[{i}]")
        types = cov.get("types")
        for tname, spec in (types.items() if isinstance(types, Mapping) else ()):
            where = f"coverage.types.{tname}"
            refuse_unknown_keys(spec, keys["coverage.types.<TYPE>"], where)
            if not isinstance(spec, Mapping):
                continue
            for i, c in enumerate(spec.get("out_of_coverage") or ()):
                refuse_unknown_keys(c, keys["coverage.types.<TYPE>.out_of_coverage[]"],
                                    f"{where}.out_of_coverage[{i}]")
            for i, a in enumerate(spec.get("identity_attributes") or ()):
                refuse_unknown_keys(a, keys["coverage.types.<TYPE>.identity_attributes[]"],
                                    f"{where}.identity_attributes[{i}]")
    ks = data.get("key_shapes")
    refuse_unknown_keys(ks, keys["key_shapes"], "key_shapes")
    if isinstance(ks, Mapping):
        kinds = ks.get("identity_kinds")
        for kind, spec in (kinds.items() if isinstance(kinds, Mapping) else ()):
            refuse_unknown_keys(spec, keys["key_shapes.identity_kinds.<KIND>"],
                                f"key_shapes.identity_kinds.{kind}")


@dataclass(frozen=True)
class MasterRecord:
    """One master row: its key (``<authority>:<local id>``), names and kinded aliases."""

    master_id: str
    authority: str
    name: str
    legal_name: str = ""
    display_name: str = ""
    aliases: Tuple[Tuple[str, str], ...] = ()   # (surface, kind)
    locations: Tuple[str, ...] = ()

    @property
    def local_id(self) -> str:
        return self.master_id[len(self.authority) + 1:]

    @property
    def shown_name(self) -> str:
        """The display name the service supplied, else the master's name."""
        return self.display_name or self.name

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "MasterRecord":
        mid, auth, name = str(row.get("master_id") or ""), str(row.get("authority") or ""), \
            str(row.get("name") or "")
        if _blank(mid) or _blank(auth) or _blank(name):
            raise MalformedMasterBindingService(
                f"a master row needs master_id, authority and name; got {dict(row)!r}")
        if not mid.startswith(auth + ":") or len(mid) == len(auth) + 1:
            raise MalformedMasterBindingService(
                f"master_id {mid!r} is not '<authority>:<local id>' under authority {auth!r}")
        aliases = []
        for a in row.get("aliases") or ():
            if not isinstance(a, Mapping) or _blank(a.get("surface")) or _blank(a.get("kind")):
                raise MalformedMasterBindingService(
                    f"master {mid}: an alias is {{surface, kind}}; got {a!r}")
            aliases.append((str(a["surface"]), str(a["kind"])))
        return cls(master_id=mid, authority=auth, name=name,
                   legal_name=str(row.get("legal_name") or ""),
                   display_name=str(row.get("display_name") or ""),
                   aliases=tuple(aliases),
                   locations=_strs(row.get("locations"), f"master {mid} locations"))


@dataclass(frozen=True)
class CoverageCondition:
    """One declared out-of-coverage condition (or route)."""

    id: str
    kind: str
    tokens: FrozenSet[str] = frozenset()
    predicates: FrozenSet[str] = frozenset()
    to_authorities: Tuple[str, ...] = ()
    #: hierarchy_child_seat only: the edge must carry one of these hierarchy-evidence
    #: kinds. Empty = any document-stated edge counts.
    requires_evidence: FrozenSet[str] = frozenset()

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any], where: str) -> "CoverageCondition":
        cid, kind = str(row.get("id") or ""), str(row.get("kind") or "")
        if _blank(cid) or kind not in CONDITION_KINDS:
            raise MalformedMasterBindingService(
                f"{where}: a condition is {{id, kind in {CONDITION_KINDS}}}; got {dict(row)!r}")
        tokens = frozenset(punct_token(t) for t in _strs(row.get("tokens"), f"{where}.tokens"))
        to = _strs(row.get("to_authorities"), f"{where}.to_authorities")
        if kind == TOKEN_ROUTE and not to:
            raise MalformedMasterBindingService(f"{where}: a token_route names to_authorities")
        if kind in (TRAILING_TOKEN, TOKEN_ROUTE) and not tokens:
            raise MalformedMasterBindingService(f"{where}: a {kind} condition names its tokens")
        return cls(id=cid, kind=kind, tokens=tokens,
                   predicates=frozenset(_strs(row.get("predicates"), f"{where}.predicates")),
                   to_authorities=to,
                   requires_evidence=frozenset(_strs(row.get("requires_evidence"),
                                                     f"{where}.requires_evidence")))


@dataclass(frozen=True)
class TypeCoverage:
    """One type's coverage: its authorities, conditions and identity attributes."""

    authorities: Tuple[str, ...] = ()
    conditions: Tuple[CoverageCondition, ...] = ()
    #: (name, kind, tokens)
    identity_attributes: Tuple[Tuple[str, str, FrozenSet[str]], ...] = ()


@dataclass(frozen=True)
class MasterBindingService:
    """The immutable master-binding snapshot one ``bind_master`` call reads."""

    policy_version: str
    coverage_version: str
    snapshot_version: str
    masters: Tuple[MasterRecord, ...] = ()
    safe_suffixes: FrozenSet[str] = frozenset()
    ambiguous_suffixes: FrozenSet[str] = frozenset()
    types: Mapping[str, TypeCoverage] = field(default_factory=dict)
    uncovered_condition: str = "type_not_covered"
    #: predicate -> parent seat ("subject" | "object")
    hierarchy: Mapping[str, str] = field(default_factory=dict)
    #: key kind -> (requires_qualifier, zero_pad)
    identity_kinds: Mapping[str, Tuple[bool, int]] = field(default_factory=dict)
    structured_fields: Mapping[str, str] = field(default_factory=dict)
    adjacency_max_gap: int = 0
    name_alias_kinds: FrozenSet[str] = frozenset()
    corroboration_kinds: FrozenSet[str] = frozenset()
    short_alias_max_chars: int = 0
    #: The 64-hex id of the named master snapshot this service was
    #: built from (``versions.master_version``, optional). Copied onto every
    #: ``MasterBinding.master_version`` so the adapter stamps ``resolved_with``; the
    #: free-form ``snapshot_version`` label is unchanged beside it.
    master_version: Optional[str] = None

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, compiled: Any) -> "MasterBindingService":
        """``compiled``: the compiled artifact the run used (a mapping or a ``NativeBundle``); the hierarchy
        predicates and their parent seats are read from it (rule 7)."""
        if not isinstance(data, Mapping):
            raise MalformedMasterBindingService(
                f"a master-binding service is a mapping; got {type(data).__name__}")
        _check_service_keys(data)
        versions = data.get("versions") or {}
        for k in ("policy_version", "coverage_version", "snapshot_version"):
            if _blank(versions.get(k)):
                raise MalformedMasterBindingService(
                    f"versions.{k} is required: a binding decision records the snapshot it "
                    f"read, and an unversioned snapshot cannot be rebound against")
        master_version = versions.get("master_version")
        if master_version is not None:
            # the interface's single validator, imported directly: a pure function, no I/O
            from kgspin_interface.provenance import master_version_problem
            problem = master_version_problem(master_version)
            if problem is not None:
                raise MalformedMasterBindingService(
                    f"versions.master_version {master_version!r}: {problem} ("
                    f"a master version is a named snapshot's id)")
        masters = tuple(MasterRecord.from_mapping(r) for r in data.get("masters") or ())
        seen: Dict[str, int] = {}
        for m in masters:
            seen[m.master_id] = seen.get(m.master_id, 0) + 1
        dup = sorted(k for k, n in seen.items() if n > 1)
        if dup:
            raise MalformedMasterBindingService(f"duplicate master ids: {dup[:5]}")
        policy = data.get("policy") or {}
        tiers = policy.get("suffix_tiers") or policy
        cov = data.get("coverage") or {}
        types: Dict[str, TypeCoverage] = {}
        for tname, spec in (cov.get("types") or {}).items():
            where = f"coverage.types.{tname}"
            spec = spec or {}
            attrs = []
            for a in spec.get("identity_attributes") or ():
                if _blank(a.get("name")) or a.get("kind") not in ATTRIBUTE_KINDS:
                    raise MalformedMasterBindingService(
                        f"{where}.identity_attributes: {{name, kind in {ATTRIBUTE_KINDS}}}; "
                        f"got {a!r}")
                attrs.append((str(a["name"]), str(a["kind"]), frozenset(
                    punct_token(t) for t in _strs(a.get("tokens"), f"{where}.tokens"))))
            types[str(tname)] = TypeCoverage(
                authorities=_strs(spec.get("authorities"), f"{where}.authorities"),
                conditions=tuple(CoverageCondition.from_mapping(c, f"{where}.out_of_coverage")
                                 for c in spec.get("out_of_coverage") or ()),
                identity_attributes=tuple(attrs))
        # rule 7 (set 4): the hierarchy is the compiled artifact's; a service mapping's own `coverage.hierarchy`
        # (blueprint's declaration still writes one) must say the same, or the service is refused by name
        hierarchy = hierarchy_of(compiled)
        declared: Dict[str, str] = {}
        for h in cov.get("hierarchy") or ():
            seat = str(h.get("parent_seat") or "")
            if _blank(h.get("predicate")) or seat not in ("subject", "object"):
                raise MalformedMasterBindingService(
                    f"coverage.hierarchy: {{predicate, parent_seat: subject|object}}; got {h!r}")
            declared[str(h["predicate"])] = seat
        if declared and declared != hierarchy:
            raise MalformedMasterBindingService(
                f"coverage.hierarchy {declared} disagrees with the compiled artifact's "
                f"relationships.<REL>.hierarchy {hierarchy}: the artifact is the one source (rule 7)")
        ks = data.get("key_shapes") or {}
        kinds: Dict[str, Tuple[bool, int]] = {}
        for kind, spec in (ks.get("identity_kinds") or {}).items():
            spec = spec or {}
            kinds[str(kind)] = (bool(spec.get("requires_qualifier", False)),
                                int(spec.get("zero_pad", 0) or 0))
        sfields = {str(k): str(v) for k, v in (ks.get("structured_fields") or {}).items()}
        bad = sorted(v for v in sfields.values() if v not in kinds)
        if bad:
            raise MalformedMasterBindingService(
                f"key_shapes.structured_fields names undeclared identity kinds {bad}")
        return cls(
            policy_version=str(versions["policy_version"]),
            coverage_version=str(versions["coverage_version"]),
            snapshot_version=str(versions["snapshot_version"]),
            masters=masters,
            safe_suffixes=frozenset(punct_token(t) for t in _strs(
                tiers.get("safe") or tiers.get("safe_suffixes"), "policy.safe")),
            ambiguous_suffixes=frozenset(punct_token(t) for t in _strs(
                tiers.get("ambiguous") or tiers.get("ambiguous_suffixes"), "policy.ambiguous")),
            types=types,
            uncovered_condition=str(cov.get("uncovered_condition") or "type_not_covered"),
            hierarchy=hierarchy,
            identity_kinds=kinds,
            structured_fields=sfields,
            adjacency_max_gap=int(ks.get("adjacency_max_gap", 0) or 0),
            name_alias_kinds=frozenset(_strs(ks.get("name_alias_kinds"), "name_alias_kinds")),
            corroboration_kinds=frozenset(_strs(ks.get("corroboration_kinds"),
                                                "corroboration_kinds")),
            short_alias_max_chars=int(ks.get("short_alias_max_chars", 0) or 0),
            master_version=None if master_version is None else str(master_version),
        )

    # ------------------------------------------------------------------ reads

    @property
    def authorities(self) -> FrozenSet[str]:
        return frozenset(a for t in self.types.values() for a in t.authorities)

    def coverage_of(self, entity_type: str) -> TypeCoverage:
        return self.types.get(entity_type) or TypeCoverage()

    def identity_value(self, kind: str, value: str) -> str:
        """An identity key's comparison form: stripped, casefolded, zero-padded when the
        kind declares a width and the value is all digits."""
        v = str(value).strip().casefold()
        pad = self.identity_kinds.get(kind, (False, 0))[1]
        if pad and v.isdigit():
            v = v.zfill(pad)
        return v

    def peel(self, normalized: str) -> str:
        """Rung (iii)'s reduction: trailing SAFE-tier tokens peeled while more than one
        token remains; an ambiguous-tier token stops the peel and is kept."""
        toks = normalized.split()
        while len(toks) > 1 and toks[-1] in self.safe_suffixes:
            toks.pop()
        return " ".join(toks)

    @cached_property
    def index(self) -> "MasterIndex":
        return MasterIndex.build(self)

    def by_id(self, master_id: str) -> Optional[MasterRecord]:
        return self.index.by_id.get(master_id)


@dataclass(frozen=True)
class MasterIndex:
    """Built once per service: id, identity-key, exact-alias and peeled-name lookups."""

    by_id: Mapping[str, MasterRecord]
    #: (kind, identity value) -> master ids
    identity: Mapping[Tuple[str, str], Tuple[str, ...]]
    #: normalized alias -> ((master id, alias kind, alias surface), ...)
    exact: Mapping[str, Tuple[Tuple[str, str, str], ...]]
    #: peeled normalized name -> ((master id, source name), ...)
    peeled: Mapping[str, Tuple[Tuple[str, str], ...]]
    #: master id -> the normalized forms that corroborate a short alias in a document
    corroborators: Mapping[str, FrozenSet[str]]

    @classmethod
    def build(cls, svc: MasterBindingService) -> "MasterIndex":
        from kgspin_core.flow.spine_bindings import _normalize

        identity: Dict[Tuple[str, str], List[str]] = {}
        exact: Dict[str, List[Tuple[str, str, str]]] = {}
        peeled: Dict[str, List[Tuple[str, str]]] = {}
        corro: Dict[str, set] = {}

        def add(d: Dict[Any, List[Any]], k: Any, v: Any) -> None:
            bucket = d.setdefault(k, [])
            if v not in bucket:
                bucket.append(v)

        for m in svc.masters:
            if m.authority in svc.identity_kinds:
                add(identity, (m.authority, svc.identity_value(m.authority, m.local_id)),
                    m.master_id)
            names = [(m.name, "name")] + ([(m.legal_name, "legal_name")] if m.legal_name else [])
            for surface, kind in [*names, *((s, k) for s, k in m.aliases)]:
                if kind in svc.identity_kinds:
                    add(identity, (kind, svc.identity_value(kind, surface)), m.master_id)
                    continue
                n = _normalize(surface)
                if not n:
                    continue
                add(exact, n, (m.master_id, kind, surface))
                if kind in ("name", "legal_name") or kind in svc.name_alias_kinds:
                    p = svc.peel(n)
                    if p:
                        add(peeled, p, (m.master_id, surface))
                if not _is_short(svc, kind, n):
                    corro.setdefault(m.master_id, set()).add(n)
            for loc in m.locations:
                n = _normalize(loc)
                if n:
                    corro.setdefault(m.master_id, set()).add(n)
        return cls(by_id={m.master_id: m for m in svc.masters},
                   identity={k: tuple(v) for k, v in identity.items()},
                   exact={k: tuple(v) for k, v in exact.items()},
                   peeled={k: tuple(v) for k, v in peeled.items()},
                   corroborators={k: frozenset(v) for k, v in corro.items()})


def _is_short(svc: MasterBindingService, kind: str, normalized: str) -> bool:
    """An alias that needs in-document corroboration at rung (ii)."""
    return kind in svc.corroboration_kinds or (
        svc.short_alias_max_chars > 0 and len(normalized) <= svc.short_alias_max_chars)


def needs_corroboration(svc: MasterBindingService, kind: str, normalized: str) -> bool:
    return _is_short(svc, kind, normalized)
