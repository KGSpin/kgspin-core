"""The field-coverage check: which schema fields the engine reads does a lorem passage tag, and does core read each
one on the lorem flow?

Static, seconds, no model. It reads the schema of record (blueprint ``references/schemas/v<ver>.surface.json``, whose
slots are the schema's flat field list; a field id is the slot path as written there, e.g.
``relationships/<REL_NAME>/contradictors``) and sorts every slot into exactly one of:

* **outside the engine** (``NOT_ENGINE``): the schema itself declares it outside the engine (the AGENTIC surface, the
  REFERENCE surface, a ``read_site`` of ``identity`` or ``consumer:... no kgspin-core read site``), or the field-step
  map says only the agentic flows read it;
* **container** (``CONTAINER``): a slot with slots below it and no value of its own (``relationships``,
  ``relationships/<REL_NAME>/seats``). Its leaves are the fields; a container is in neither count. Three slots have
  both slots below them and values of their own (:data:`OWN_VALUE_SLOTS`) and are fields;
* **behavioural field**: every other slot. Each one is checked for three things:

  - *passage*: the bed manifest (``references/beds/lorem/manifest.json``) TAGs a passage under exactly this slot
    (the bundle sets the field and the passage names it; a tag below a field does not count for it);
  - *read site*: core reads it. A ``vocabulary`` list (and ``ner_models.dependency_roles``) is matched against core's
    own list-reader table (:data:`kgspin_core.flow.list_fields.LIST_FIELDS`), every other field against the
    field-step map (``docs/architecture/contracts/field-step-map.json``). A map key whose schema path is the field or
    lies below it is a read site **of the field**; a key whose schema path is a container of the field (``ontology``,
    ``relationships.<REL_NAME>.formation``), and the compiled list layer for ``include``, read the whole block, so
    they show only that core reads **the block** the field sits in;
  - *path*: a call path in core's call graph (:mod:`.codegraph`, built from the source at check time) from the
    handler of a step of the lorem flow to the read site (for a list, a reader whose step the flow runs).

  A field with all three is then **proven** or **owed**:

  - proven (``MOVES_A_GRAPH``): with this one field changed and nothing else, the graph of a tagged passage changes.
    ``python -m kgspin_core.wiring_check responses`` measures it on the engine and records the passage, the value and
    what moved in ``tests/wiring_check/field-responses.json``. The record stands while the bed writes that value and
    the passage has that text. That the block around a field is read is no proof;
  - owed (``KNOWN_DEBT``): no such passage is known. The field is named in ``tests/wiring_check/field-debt.json``,
    whose ``max`` says how many there are. The list may only shrink; a field in neither file fails.

**The other direction**: while a bundle is loaded and run, every key the engine asks it for is noted
(:mod:`.reads`). A read of a key the schema does not declare fails the check: no bundle can answer it.

**When a code path is replaced, its settings are removed in the same change**: the schema rows, the bundle values, the
readers and the entries in the lists here. A setting that outlives its reader is what this check exists to find.

**The accepted list** (``tests/wiring_check/field-coverage-known-gaps.json``) gives every other behavioural field its
class and a true one-line reason (:data:`ACCEPTED_CLASSES`): ``not_a_lever`` (no passage could exercise it),
``exercised_not_asserted`` (a passage exercises it, but no fact of any passage's ideal graph depends on it), and the
three real gaps ``bundle_unset`` (the lorem bundle does not set it), ``not_on_flow`` (core does not read it on the
lorem flow) and ``no_passage``. The check verifies what it can: a ``not_a_lever`` entry names a ``basis``
(:data:`NOT_A_LEVER_BASES`) that the schema's own text for the slot (and, for ``no_extraction_read``, the absence of a
read site of the field) must bear out, and a field on the TUNABLE surface is never ``not_a_lever``; ``bundle_unset``
that neither the lorem bundle instance nor its compiled form carries the field; ``no_passage`` and
``exercised_not_asserted`` that one of them does; ``not_on_flow`` that the named step is not a step of the flow.
``exercised_not_asserted`` and ``no_passage`` may stand on a field the manifest tags: the entry's ``overrides`` then
names every tagged passage and its reason says why each tag grades nothing, and the field is not counted as read on
the flow. A passage tagged later that the entry does not name fails the check until the entry is judged again.

The check fails on a behavioural field that has no passage, no read site or no path and is not accepted; on an
accepted entry that names no behavioural field, has an unknown class or no reason, or is contradicted by what the
check verifies (an entry for a field that now passes all three must be removed); on a missing lorem bundle; and on a
field-step map that no longer describes the code (a seam or handler the call graph does not hold). A new schema field
therefore fails until a passage tags it or a reviewer accepts it with a class and a reason.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .bed import FLOW_SUFFIX, BedError, flow_name_of
from .codegraph import CodeGraph, build_code_graph
from .reads import Reads

#: a passage tagged with the field has another graph when this one field is changed (a measured record, still current)
COVERED = "MOVES_A_GRAPH"
#: tagged by a passage and read on the flow, and no passage is known whose graph the field moves: known debt
DEBT = "KNOWN_DEBT"
ACCEPTED = "ACCEPTED"
NOT_ENGINE = "NOT_ENGINE"
CONTAINER = "CONTAINER"
NO_PASSAGE, NO_READ_SITE, NO_PATH, NOTHING_MOVES = "NO_PASSAGE", "NO_READ_SITE", "NO_PATH", "NOTHING_MOVES"
NOT_ENGINE_SURFACES = ("AGENTIC", "REFERENCE")

#: The classes of the accepted list, each with what it means. The order is the report's.
NOT_A_LEVER = "not_a_lever"
EXERCISED_NOT_ASSERTED = "exercised_not_asserted"
BUNDLE_UNSET = "bundle_unset"
NOT_ON_FLOW = "not_on_flow"
NO_PASSAGE_YET = "no_passage"
ACCEPTED_CLASSES: Dict[str, str] = {
    NOT_A_LEVER: "no passage could exercise it (a version tag, a retired key, prose, a pin, an invariant with one "
                 "legal value, a field read only outside extraction)",
    EXERCISED_NOT_ASSERTED: "a passage exercises it, but no fact of any passage's ideal graph depends on it",
    BUNDLE_UNSET: "a real gap: the lorem bundle does not set this value",
    NOT_ON_FLOW: "a real gap: core does not read it on the lorem flow",
    NO_PASSAGE_YET: "a real gap: the lorem bundle sets it and no passage tests it",
}
#: classes an entry may hold for a field the bed manifest tags: the entry says why that tag grades nothing
TAG_OVERRIDING_CLASSES = (EXERCISED_NOT_ASSERTED, NO_PASSAGE_YET)

#: A surface whose fields are declared levers: never ``not_a_lever``.
LEVER_SURFACE = "TUNABLE"


#: The bases a ``not_a_lever`` entry may name, each with what it means. Each is a test (:func:`not_a_lever_basis_holds`)
#: on the schema's own text for the slot (its scalar keys in the schema YAML) and, for ``no_extraction_read``, on
#: whether core has a read site of the field itself. An entry whose basis is missing, unknown, or not borne out fails.
NOT_A_LEVER_BASES: Dict[str, str] = {
    "identity": "a field of the bundle's own identity block",
    "retired": "the schema marks the key retired",
    "compile_only": "the schema's read_site says it is read at compile time only",
    "deployment_pin": "a DEPLOYMENT field, or one the schema calls a pin or a model checkpoint",
    "prose": "a `definition` the schema calls prose",
    "single_legal_value": "the schema's value is an enum of one member",
    "governance": "the schema calls it a governance fact",
    "no_extraction_read": ("the schema's read_site says core has no read on its main line (or only master binding "
                           "reads it), and the field-step map holds no read site of the field"),
}


def not_a_lever_basis_holds(basis: str, fid: str, doc: Mapping[str, Any], own_read: bool) -> bool:
    """Does ``basis`` hold for field ``fid``, whose schema slot text is ``doc``?"""
    read_site = str(doc.get("read_site") or "")
    why = str(doc.get("surface_why") or "")
    if basis == "identity":
        return fid.startswith("identity/")
    if basis == "retired":
        return bool(re.search(r"\bretired\b", f"{why} {read_site}", re.I))
    if basis == "compile_only":
        return read_site.startswith("compile only")
    if basis == "deployment_pin":
        return doc.get("surface") == "DEPLOYMENT" or bool(re.search(r"\b(pin|pinned|checkpoint)\b", why))
    if basis == "prose":
        return fid.rsplit("/", 1)[-1] == "definition" and "PROSE" in why
    if basis == "single_legal_value":
        return bool(re.fullmatch(r"enum [^\s|]+", str(doc.get("value") or "")))
    if basis == "governance":
        return "GOVERNANCE" in why
    if basis == "no_extraction_read":
        return not own_read and bool(re.search(r"no read|nothing on core's main line reads it|master binding",
                                               read_site))
    return False


def not_a_lever_problems(fid: str, entry: Mapping[str, Any], doc: Mapping[str, Any], own_read: bool) -> List[str]:
    """Why a ``not_a_lever`` entry does not hold, or [] when its basis is borne out."""
    if doc.get("surface") == LEVER_SURFACE:
        return [f"accepted {fid} (not_a_lever): the schema puts it on the {LEVER_SURFACE} surface, a declared lever"]
    basis = str(entry.get("basis") or "")
    if basis not in NOT_A_LEVER_BASES:
        return [f"accepted {fid} (not_a_lever): basis {basis!r} is not one of {sorted(NOT_A_LEVER_BASES)}"]
    if not not_a_lever_basis_holds(basis, fid, doc, own_read):
        return [f"accepted {fid} (not_a_lever): basis {basis} ({NOT_A_LEVER_BASES[basis]}) does not hold for this "
                "slot"]
    return []

#: Slots that have slots below them AND a value of their own, so they are fields, not containers. Each is credited
#: only by a passage tagged at the slot itself.
OWN_VALUE_SLOTS: Dict[str, str] = {
    "relationships/<REL_NAME>/anchors": "an anchor entry's own tokens; only `bind` is a slot below",
    "ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/anchors": "an anchor entry's own tokens; only `birth_max_tokens` is a slot below",
    "ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/negation": "a negation entry's own tokens; only `window` is a slot below",
    "ontology/<SPACY_TYPE>/anchors": "as for a domain type",
    "ontology/<SPACY_TYPE>/negation": "as for a domain type",
    "ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/evidence_weights":
        "the per-family weights; only `capitalization`, `sentence_opening` and `model_label_drop` are slots below",
}

#: The field-step map records every read of the compiled list layer under one key, `lists`. The retired pack keys
#: and `include` (compiled into that layer) are matched to it; the `vocabulary` lists themselves are matched to core's
#: per-list reader table instead (:func:`_list_readers`).
LIST_LAYER_KEY = "lists"
LIST_LAYER_FIELDS = ("include", "identity/linguistic_pack", "identity/linguistic_packs")
#: the flow step whose `policy.sieves` declares the candidate sieves a conditional `sieve:<name>` list reader needs
SIEVE_STEP = "clean_candidates"


def _norm(path: str) -> str:
    """One spelling for the schema's and the field-step map's paths: dotted, ``<TYPE>``, ``<REL>``."""
    return (path.replace("/", ".").replace("<SPACY_TYPE>.<DOMAIN_TYPE>", "<TYPE>").replace("<REL_NAME>", "<REL>"))


def _related(a: str, b: str) -> Optional[str]:
    if a == b:
        return "exact"
    if a.startswith(b + "."):
        return "container"  # the map key reads a container of the field
    if b.startswith(a + "."):
        return "child"      # the map reads below the field
    return None


@dataclass
class FieldStatus:
    field: str
    surface: str
    status: str
    failures: List[str] = field(default_factory=list)
    passages: List[str] = field(default_factory=list)
    read_keys: List[str] = field(default_factory=list)
    read_match: str = ""
    #: ``field`` (a read site of the field itself), ``block`` (only a read of the block it sits in) or ""
    read_level: str = ""
    seams: List[str] = field(default_factory=list)
    path: List[str] = field(default_factory=list)
    why: str = ""
    accepted_class: str = ""
    accepted_reason: str = ""
    #: the measured record: which passage moves, and by what change
    response: Dict[str, Any] = field(default_factory=dict)

    @property
    def behavioural(self) -> bool:
        return self.status not in (NOT_ENGINE, CONTAINER)

    def as_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in ("", [], None, {})}


@dataclass
class CoverageReport:
    schema_version: str
    flow: str
    fields: List[FieldStatus]
    #: read-site seam on the flow -> the passages of the fields that move a graph and have their own read site there
    mechanisms: Dict[str, List[str]]
    problems: List[str]
    inputs: Dict[str, str]

    @property
    def behavioural_fields(self) -> List[FieldStatus]:
        return [f for f in self.fields if f.behavioural]

    @property
    def covered(self) -> List[FieldStatus]:
        return [f for f in self.fields if f.status == COVERED]

    @property
    def debt(self) -> List[FieldStatus]:
        return [f for f in self.fields if f.status == DEBT]

    @property
    def failing(self) -> List[FieldStatus]:
        """Behavioural fields that no passage proves, and that neither the accepted list nor the debt list names."""
        return [f for f in self.behavioural_fields
                if f.status not in (COVERED, DEBT) and not f.accepted_class]

    @property
    def ok(self) -> bool:
        return not self.failing and not self.problems

    def counts(self) -> Dict[str, Any]:
        """The numbers the report states. No count includes a container or a field outside the engine."""
        beh = self.behavioural_fields
        by_class = {c: sum(1 for f in beh if f.status == ACCEPTED and f.accepted_class == c) for c in ACCEPTED_CLASSES}
        by_failure: Dict[str, int] = {}
        for f in beh:
            if f.status not in (COVERED, DEBT):
                for x in f.failures:
                    by_failure[x] = by_failure.get(x, 0) + 1
        mech = self.mechanisms
        return {"schema_fields": len(self.fields),
                "not_engine": sum(1 for f in self.fields if f.status == NOT_ENGINE),
                "containers": sum(1 for f in self.fields if f.status == CONTAINER),
                "behavioural_fields": len(beh), "moves_a_graph": len(self.covered),
                "moves_only_a_number": sum(1 for f in self.covered if f.response.get("moved") == "numbers"),
                "known_debt": len(self.debt),
                "accepted": sum(by_class.values()), "accepted_by_class": by_class,
                "failing": len(self.failing), "by_failure": by_failure, "mechanisms": len(mech),
                "mechanisms_covered": sum(1 for v in mech.values() if v)}

    def summary(self) -> str:
        """The numbers, in words: behavioural fields; proven by a passage whose graph moves; known debt; accepted,
        by class; failing."""
        c = self.counts()
        classes = ", ".join(f"{n} {k}" for k, n in c["accepted_by_class"].items())
        return (f"{c['behavioural_fields']} behavioural fields (of {c['schema_fields']} schema fields: "
                f"{c['not_engine']} outside the engine and {c['containers']} containers are not counted); "
                f"{c['moves_a_graph']} move a passage's graph when changed ({c['moves_only_a_number']} of them only a "
                f"confidence); {c['known_debt']} known debt (tagged and read, and no graph is known to move); "
                f"{c['accepted']} accepted ({classes}); {c['failing']} failing")

    def as_dict(self) -> Dict[str, Any]:
        return {"schema_version": self.schema_version, "flow": self.flow, "counts": self.counts(),
                "summary": self.summary(), "ok": self.ok, "problems": self.problems, "inputs": self.inputs,
                "accepted_classes": dict(ACCEPTED_CLASSES),
                "not_a_lever_bases": dict(NOT_A_LEVER_BASES),
                "fields": [f.as_dict() for f in self.fields],
                "mechanisms": {k: v for k, v in sorted(self.mechanisms.items())}}


# ── inputs ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def schema_fields(surface_path: Path) -> Tuple[str, Dict[str, str]]:
    """(schema version, field id -> surface) from the schema's surface export."""
    doc = json.loads(Path(surface_path).read_text(encoding="utf-8"))
    out: Dict[str, str] = {}
    for surface, block in (doc.get("surfaces") or {}).items():
        for slot in block.get("slots") or ():
            out[slot] = surface
    return str(doc.get("schema_version")), out


def containers(slots: Iterable[str]) -> Set[str]:
    """The slots with a slot below them and no value of their own (:data:`OWN_VALUE_SLOTS` are fields)."""
    slots = set(slots)
    return {s for s in slots if s not in OWN_VALUE_SLOTS and any(o.startswith(s + "/") for o in slots)}


def schema_slot_docs(schema_yaml: Path, field_ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """field id -> the scalar keys the schema YAML writes for the slot (``surface``, ``value``, ``read_site``,
    ``surface_why``, ...), where the schema writes the slot as a mapping."""
    import yaml  # the schema is YAML; PyYAML is a core dependency

    doc = yaml.safe_load(Path(schema_yaml).read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}
    for fid in field_ids:
        cur: Any = doc
        for part in fid.split("/"):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if isinstance(cur, dict):
            out[fid] = {k: v for k, v in cur.items() if not isinstance(v, (dict, list))}
    return out


def schema_read_sites(schema_yaml: Path, field_ids: Sequence[str]) -> Dict[str, str]:
    """field id -> the schema's own ``read_site`` text, where the schema writes one."""
    return {fid: str(d["read_site"]) for fid, d in schema_slot_docs(schema_yaml, field_ids).items()
            if d.get("read_site") is not None}


def _flow_doc(flow_yaml: Path) -> Dict[str, Any]:
    import yaml

    return yaml.safe_load(Path(flow_yaml).read_text(encoding="utf-8")) or {}


def flow_steps(flow_yaml: Path) -> List[str]:
    return [s["step"] for s in _flow_doc(flow_yaml).get("flow") or () if isinstance(s, dict) and "step" in s]


def flow_sieves(flow_yaml: Path) -> Set[str]:
    """The candidate sieves the flow declares (``clean_candidates.policy.sieves``)."""
    out: Set[str] = set()
    for s in _flow_doc(flow_yaml).get("flow") or ():
        if isinstance(s, dict) and s.get("step") == SIEVE_STEP:
            out.update(str(x) for x in ((s.get("policy") or {}).get("sieves") or ()))
    return out


def bundle_sets(docs: Iterable[Any], slot: str) -> bool:
    """Does any of ``docs`` (the bundle instance, its compiled form) carry a value at schema slot ``slot``? A ``<...>``
    segment matches every key; a list is looked into entry by entry."""
    parts = slot.split("/")
    cur: List[Any] = [d for d in docs if d is not None]
    for i, part in enumerate(parts):
        nxt: List[Any] = []
        for c in cur:
            if not isinstance(c, dict):
                continue
            vals = list(c.values()) if part.startswith("<") else ([c[part]] if part in c else [])
            for v in vals:
                if v is None:
                    continue
                nxt.extend(v if isinstance(v, list) and i < len(parts) - 1 else [v])
        cur = nxt
    return bool(cur)


def _declared_outside_engine(surface: str, read_site: str) -> str:
    if surface in NOT_ENGINE_SURFACES:
        return f"surface {surface}"
    rs = read_site.strip()
    if rs == "identity" or rs.startswith("identity.provenance"):
        return "read_site identity: the bundle's own record"
    if rs.startswith("consumer:") and "no kgspin-core read site" in rs:
        return f"read_site {rs}"
    return ""


def _agentic_only(fsm: Dict[str, Any], key: str) -> bool:
    """True when every non-agentic flow of the map declares the key `not_read`."""
    flows = {n: f for n, f in (fsm.get("flows") or {}).items() if not n.startswith("agentic")}
    return bool(flows) and all(((f.get("fields") or {}).get(key) or {}).get("class") == "not_read"
                               for f in flows.values())


def _list_table() -> Dict[str, Any]:
    """schema path (``vocabulary.copulas``) -> core's row for that list (``flow.list_fields.LIST_FIELDS``). An import
    error is not swallowed: without the table every list field would read as unread."""
    from kgspin_core.flow.list_fields import LIST_FIELDS

    return {row.path: row for row in LIST_FIELDS.values()}


def _list_readers(row: Any, steps: Sequence[str], sieves: Set[str]) -> List[str]:
    """``reader@step`` for every reader of a list row that the flow runs. A reader marked ``@run`` reads at every
    run's entry; a conditional ``sieve:<name>`` reader only when
    the flow declares that sieve."""
    from kgspin_core.flow.list_fields import RUN

    out = []
    for r in row.readers:
        if r.reader.startswith("sieve:") and r.reader.split(":", 1)[1] not in sieves:
            continue
        for s in r.steps:
            if s == RUN or s in steps:
                out.append(f"{r.reader}@{s.lstrip('@')}")
                break
    return out


def normalize_accepted(entries: Optional[Mapping[str, Any]]) -> Dict[str, Dict[str, str]]:
    """field id -> ``{class, reason[, step][, overrides]}``. A bare string is a reason of class ``no_passage``; a list
    value (``overrides``) is kept as space-separated ids."""
    out: Dict[str, Dict[str, str]] = {}
    for fid, v in (entries or {}).items():
        out[str(fid)] = ({"class": NO_PASSAGE_YET, "reason": str(v)} if isinstance(v, str)
                         else {k: (" ".join(map(str, x)) if isinstance(x, (list, tuple)) else str(x))
                               for k, x in dict(v).items() if x is not None})
    return out


def _bundle_docs(blueprint_root: Path, manifest: Dict[str, Any], bed: Path) -> Tuple[List[Any], List[str]]:
    """(the lorem bundle instance and its compiled form, problems). Each must be there: the bundle-sets checks of the
    accepted list cannot run without them, and a check that cannot run fails."""
    import yaml

    docs: List[Any] = []
    problems: List[str] = []
    inst = (manifest.get("bundle") or {}).get("instance")
    paths = [blueprint_root / inst] if inst else sorted((bed / "bundle").glob("*.yaml"))
    if not paths or not all(p.is_file() for p in paths):
        problems.append(f"the lorem bundle instance is missing ({inst or bed / 'bundle' / '*.yaml'})")
    for p in paths:
        if p.is_file():
            docs.append(yaml.safe_load(p.read_text(encoding="utf-8")))
    compiled = sorted((bed / "bundle").glob("*.compiled.json"))
    if not compiled:
        problems.append(f"the compiled lorem bundle is missing ({bed / 'bundle' / '*.compiled.json'})")
    for p in compiled:
        docs.append(json.loads(p.read_text(encoding="utf-8")))
    return docs, problems


def _debt_problems(debt: Mapping[str, Any], slots: Mapping[str, str]) -> List[str]:
    """The debt list may only shrink: its length is written beside it, and a shorter list lowers the number."""
    fields, most = list(debt.get("fields") or ()), debt.get("max", 0)
    out = [f"debt list: {f} is not a field of the schema" for f in fields if f not in slots]
    out += [f"debt list: {f} is listed twice" for f in sorted({f for f in fields if fields.count(f) > 1})]
    if len(fields) > most:
        out.append(f"debt list: {len(fields)} fields and `max` is {most}: a new field is proven by a passage, not owed")
    elif len(fields) < most:
        out.append(f"debt list: {len(fields)} fields and `max` is {most}: lower `max` to {len(fields)}")
    return out


def _read_problems(responses: Mapping[str, Any], reads: Optional[Reads]) -> List[str]:
    """An engine read of a key the schema does not declare: no bundle can answer it."""
    asked = set(responses.get("undeclared_reads") or ()) | {"/".join(p) for p in (reads.undeclared if reads else ())}
    return [f"the engine asks a bundle for {p}, which the schema does not declare" for p in sorted(asked)]


def _standing(moved: Mapping[str, Any], blueprint_root: Path, problems: List[str]) -> Dict[str, Any]:
    """The measured records that are still true of the bed."""
    from .bed import load_bed
    from .responses import stale

    bed, sources, out = load_bed(blueprint_root), {}, {}
    for fid, record in moved.items():
        why = stale(record, bed, sources)
        if why:
            problems.append(f"field responses: {fid}: {why}; measure it again")
        else:
            out[fid] = record
    return out


# ── the check ──────────────────────────────────────────────────────────────────────────────────────────────────────

def check_coverage(*, blueprint_root: Path, core_root: Path, schema_version: Optional[str] = None,
                   known_gaps: Optional[Mapping[str, Any]] = None, graph: Optional[CodeGraph] = None,
                   flow_path: Optional[Path] = None, manifest: Optional[Dict[str, Any]] = None,
                   list_table: Optional[Dict[str, Any]] = None, responses: Optional[Mapping[str, Any]] = None,
                   debt: Optional[Mapping[str, Any]] = None, reads: Optional[Reads] = None) -> CoverageReport:
    """Run the field-coverage check. ``known_gaps`` is the accepted list: field id -> ``{class, reason[, basis]}``
    (a bare string is read as a ``no_passage`` reason). ``list_table`` replaces core's list-reader table (tests).
    ``responses`` is the record of measured movements (:mod:`.responses`), ``debt`` the debt list, ``reads`` what the
    engine asked of the lorem bundle in this process."""
    blueprint_root, core_root = Path(blueprint_root), Path(core_root)
    bed = blueprint_root / "references/beds/lorem"
    if manifest is None:
        manifest = json.loads((bed / "manifest.json").read_text(encoding="utf-8"))
    if schema_version is None:
        schema_version = str((manifest.get("bundle") or {}).get("bundle_schema_version") or "")
    surface_path = blueprint_root / f"references/schemas/v{schema_version}.surface.json"
    schema_yaml = blueprint_root / f"references/schemas/v{schema_version}.yaml"
    if flow_path is None:
        flows = sorted((bed / "flow").glob(f"*{FLOW_SUFFIX}"))
        if not flows:
            raise BedError(f"{bed / 'flow'}: no *{FLOW_SUFFIX}")
        flow_path = flows[0]
    fsm_path = core_root / "docs/architecture/contracts/field-step-map.json"
    fsm = json.loads(fsm_path.read_text(encoding="utf-8"))
    version, slots = schema_fields(surface_path)
    slot_docs = schema_slot_docs(schema_yaml, list(slots))
    read_sites = {fid: str(d["read_site"]) for fid, d in slot_docs.items() if d.get("read_site") is not None}
    steps = flow_steps(flow_path)
    sieves = flow_sieves(flow_path)
    bundle, problems = _bundle_docs(blueprint_root, manifest, bed)
    lists = _list_table() if list_table is None else list_table
    if not lists:
        # an empty table would read every list field through the field-step map alone, with the same counts
        problems.append("core's list-reader table is empty: the vocabulary list fields cannot be checked")
    boxes = containers(slots)
    if graph is None:
        graph = build_code_graph(core_root / "src/kgspin_core")
    accepted = normalize_accepted(known_gaps)
    for slot in OWN_VALUE_SLOTS:
        if slot in slots and not any(o.startswith(slot + "/") for o in slots):
            problems.append(f"own-value slot {slot} has no slot below it: it is a plain field, drop it from OWN_VALUE_SLOTS")

    # the map must describe the code in this tree
    handlers = fsm.get("capability_handlers") or {}
    for step in steps:
        hs = handlers.get(step)
        if not hs:
            problems.append(f"field-step map: the lorem flow's step {step!r} has no capability handler")
        for h in hs or ():
            if h not in graph.nodes:
                problems.append(f"field-step map: handler {h} (step {step}) is not in the code")
    for key, entry in (fsm.get("fields") or {}).items():
        for site in entry.get("sites") or ():
            if site.get("seam") and site["seam"] not in graph.nodes:
                problems.append(f"field-step map: key {key} names seam {site['seam']}, which is not in the code")

    moved = dict((responses or {}).get("fields") or {})
    owed = list((debt or {}).get("fields") or ())
    problems += _debt_problems(debt or {}, slots)
    problems += _read_problems(responses or {}, reads)
    standing = _standing(moved, blueprint_root, problems) if moved else {}

    # passages per slot, from the bed manifest (TAGGED entries only: the bundle sets the field and a passage exercises it)
    passages_by_slot: Dict[str, Set[str]] = {}
    for fid, entry in (manifest.get("fields") or {}).items():
        if (entry or {}).get("status") == "TAGGED" and entry.get("slot"):
            passages_by_slot.setdefault(entry["slot"], set()).update(entry.get("passages") or ())
    for slot in passages_by_slot:
        if slot not in slots:
            problems.append(f"bed manifest: slot {slot} is not a field of schema {version}")
        elif slot in boxes:
            problems.append(f"bed manifest: slot {slot} is a container; a passage is tagged on the leaf it exercises")

    keys = {k: [_norm(p) for p in (v.get("schema_paths") or ())] for k, v in (fsm.get("fields") or {}).items()}
    reach_cache: Dict[str, Optional[List[str]]] = {}

    def reach(seam: str, site_steps: Sequence[str]) -> Optional[List[str]]:
        on_flow = [s for s in site_steps if s in steps]
        ck = seam + "|" + ",".join(on_flow)
        if ck not in reach_cache:
            starts = [h for s in on_flow for h in handlers.get(s, ())]
            reach_cache[ck] = graph.path(starts, seam) if starts else None
        return reach_cache[ck]

    out: List[FieldStatus] = []
    mechanisms: Dict[str, Set[str]] = {}
    for fid in sorted(slots):
        surface = slots[fid]
        why = _declared_outside_engine(surface, read_sites.get(fid, ""))
        if why:
            out.append(FieldStatus(fid, surface, NOT_ENGINE, why=why))
            continue
        nf = _norm(fid)
        dotted = fid.replace("/", ".")
        row = lists.get(dotted)
        matches: List[Tuple[str, str]] = []
        if row is None:
            for k, paths in keys.items():
                kinds = [m for m in (_related(nf, p) for p in paths) if m]
                if kinds:
                    matches.append((k, "exact" if "exact" in kinds else kinds[0]))
            if fid in LIST_LAYER_FIELDS and LIST_LAYER_KEY in keys \
                    and not any(k == LIST_LAYER_KEY for k, _ in matches):
                matches.append((LIST_LAYER_KEY, "list_layer"))
            if matches and all(_agentic_only(fsm, k) for k, _ in matches):
                out.append(FieldStatus(fid, surface, NOT_ENGINE, read_keys=sorted(k for k, _ in matches),
                                       why="read only by the agentic flows (field-step map: not_read on every other flow)"))
                continue
        if fid in boxes:
            out.append(FieldStatus(fid, surface, CONTAINER, why="a container: the slots below it are the fields"))
            continue
        st = FieldStatus(fid, surface, COVERED)
        st.passages = sorted(passages_by_slot.get(fid, ()))
        seams: Set[str] = set()
        own_seams: Set[str] = set()   # read sites of the field itself (a key at the field or below it)
        if row is not None:
            st.read_keys, st.read_match = [f"list_fields:{row.field}"], "list_table"
            on_flow = _list_readers(row, steps, sieves)
            st.seams, st.path = on_flow, on_flow[:1]
            own_seams = set(on_flow)
            has_read, has_path, own_read = bool(row.readers), bool(on_flow), bool(row.readers)
        else:
            st.read_keys = sorted(k for k, _ in matches)
            st.read_match = ("exact" if any(m == "exact" for _, m in matches)
                             else "child" if any(m == "child" for _, m in matches)
                             else "list_layer" if any(m == "list_layer" for _, m in matches)
                             else "container" if matches else "")
            own_read = any(m in ("exact", "child") for _, m in matches)
            best: Optional[List[str]] = None
            best_own: Optional[List[str]] = None
            for k, kind in matches:
                for site in fsm["fields"][k].get("sites") or ():
                    p = reach(site["seam"], site.get("steps") or ())
                    if p:
                        seams.add(site["seam"])
                        if best is None or len(p) < len(best):
                            best = p
                        if kind in ("exact", "child"):
                            own_seams.add(site["seam"])
                            if best_own is None or len(p) < len(best_own):
                                best_own = p
            st.seams, st.path = sorted(seams), best_own or best or []
            has_read, has_path = bool(matches), bool(seams)
        st.read_level = "field" if own_read else "block" if has_read else ""
        if not st.passages:
            st.failures.append(NO_PASSAGE)
        if not has_read:
            st.failures.append(NO_READ_SITE)
        elif not has_path:
            st.failures.append(NO_PATH)
        acc = accepted.get(fid)
        if acc:
            cls, reason = acc.get("class", ""), acc.get("reason", "").strip()
            st.accepted_class, st.accepted_reason = cls, reason
            if cls not in ACCEPTED_CLASSES:
                problems.append(f"accepted {fid}: class {cls!r} is not one of {list(ACCEPTED_CLASSES)}")
            if not reason:
                problems.append(f"accepted {fid}: no reason")
            overrides = sorted(x for x in str(acc.get("overrides", "")).replace(",", " ").split() if x)
            if st.passages and (cls not in TAG_OVERRIDING_CLASSES or overrides != st.passages):
                if not st.failures and not overrides:
                    problems.append(f"accepted {fid} now has a passage, a read site and a path: remove it from the "
                                    "accepted list")
                else:
                    problems.append(f"accepted {fid} ({cls}): the bed manifest tags {st.passages}, the entry overrides "
                                    f"{overrides}; a tagged field is not accepted, or is accepted as "
                                    f"{' or '.join(TAG_OVERRIDING_CLASSES)} with `overrides` naming every tagged "
                                    "passage and the reason saying why each tag grades nothing")
            elif overrides and not st.passages:
                problems.append(f"accepted {fid}: overrides {overrides}, but the bed manifest tags no passage for it")
            elif not st.failures and not st.passages:
                problems.append(f"accepted {fid} now has a passage, a read site and a path: remove it from the "
                                "accepted list")
            sets = bundle_sets(bundle, fid)
            if cls == BUNDLE_UNSET and sets:
                problems.append(f"accepted {fid} (bundle_unset): the lorem bundle sets it")
            if cls in (NO_PASSAGE_YET, EXERCISED_NOT_ASSERTED) and not sets:
                problems.append(f"accepted {fid} ({cls}): the lorem bundle does not set it (class bundle_unset)")
            if cls == NOT_A_LEVER:
                problems += not_a_lever_problems(fid, acc, slot_docs.get(fid, {}), own_read)
            if cls == NOT_ON_FLOW:
                step = acc.get("step", "")
                if not step:
                    problems.append(f"accepted {fid} (not_on_flow): name the step that reads it (`step`)")
                elif step in steps:
                    problems.append(f"accepted {fid} (not_on_flow): {step} is a step of the lorem flow")
                if has_path:
                    problems.append(f"accepted {fid} (not_on_flow): core reads it on the flow ({st.seams[:2]})")
            st.status = ACCEPTED
        elif st.failures:
            st.status = st.failures[0]
        elif fid in standing and standing[fid]["passage"] in st.passages:
            st.response = standing[fid]
            if fid in owed:
                problems.append(f"debt list: {fid} moves {standing[fid]['passage']}: remove it and lower `max`")
        elif fid in owed:
            st.status = DEBT
        else:
            st.failures.append(NOTHING_MOVES)
            st.status = NOTHING_MOVES
        if fid in owed and st.status not in (DEBT, COVERED):
            problems.append(f"debt list: {fid} is {st.status}, not a tagged field that is read on the flow")
        for s in seams:  # every on-flow read site is a mechanism; it is credited only through a field read there
            mechanisms.setdefault(s, set()).update(st.passages if st.status == COVERED and s in own_seams else ())
        out.append(st)
    behavioural = {f.field for f in out if f.behavioural}
    for fid in sorted(set(accepted) - set(slots)):
        problems.append(f"accepted {fid} is not a field of schema {version}")
    for f in out:
        if f.field in accepted and f.field not in behavioural:
            what = "a container" if f.status == CONTAINER else f"outside the engine ({f.why})"
            problems.append(f"accepted {f.field} is {what}: remove it from the accepted list")

    inputs = {"schema": surface_path.relative_to(blueprint_root).as_posix(),
              "bed_manifest": (bed / "manifest.json").relative_to(blueprint_root).as_posix(),
              "flow": Path(flow_path).name, "field_step_map": fsm_path.relative_to(core_root).as_posix(),
              "code_graph": f"{len(graph.nodes)} functions, {graph.edge_count} edges, sources {graph.digest()[:16]}"}
    return CoverageReport(schema_version=version, flow=flow_name_of(flow_path), fields=out,
                          mechanisms={k: sorted(v) for k, v in mechanisms.items()}, problems=problems, inputs=inputs)
