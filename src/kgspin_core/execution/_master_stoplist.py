"""The master-data STOPLIST, read by path and hash, applied as one view.

A stoplist is a versioned file beside the master pack, outside any bundle. Each
entry names one alias of one master (``{alias, kind, master_id, …}``); applying it
means the master records no longer answer at that alias. Core never carries a
stoplist entry in code: the file is an INPUT (``--master-stoplist <path>`` with
``--master-stoplist-sha256 <hex>``), loaded here, verified by its sha256 and
bound as the service ``master_stoplist``.

THE SCOPE RULE (ADR §4.3)
-------------------------
An entry suppresses the record found at ``normalize(alias)`` only when that
record's ``master_id`` (or ``id``) equals the entry's ``master_id``, and, when
the record carries a ``kind``, only when the kinds are equal. Nothing else is
touched: another master's record at the same spelling survives, the master's
other aliases survive, and no record is edited. A pack whose records carry no
``kind`` is matched on (alias, master_id) and the view says ``kind_unverified``
(a per-record ``kind`` makes the check exact).

ONE VIEW, EVERY READER (ADR §4.4)
-----------------------------------------
Every site that reads ``ctx.services["master_data"]`` reads the SAME filtered
mapping (:func:`view_for`), built once per (records object, stoplist sha256) and
cached by identity like ``alias_index_for`` (the held objects keep their ``id``
from being reused: an id-keyed cache trap). With no stoplist bound the reader gets the
records object itself, unchanged, and no event is written: the flag-off run is
the run it was before this module existed.

NAMED REFUSALS
--------------
``master_stoplist_hash_mismatch``, ``master_stoplist_malformed``,
``master_stoplist_stale`` (an entry that suppresses nothing, as the stoplist
builder refuses it), ``master_stoplist_domain_mismatch`` (the file's declared
``domain`` is not the bundle's), ``master_stoplist_conflict`` (the pack already
baked a DIFFERENT stoplist; the same one is ``already_applied_by_pack``, a
no-op) and ``master_stoplist_manifest_disagrees`` (the stoplist in force is not
the one the master snapshot's id was computed over; reported under
``contract_violation``, R54/R60).

ONE INTAKE, TWO CALLERS (R90, sprint adr108-master-data-layer-s2)
-----------------------------------------------------------------
:func:`check_intake` is the whole check, called by the extraction script and by
``replay.apply(master=…)`` alike, so a replay refuses what an extraction refuses.
A pack that already answers without the stoplist's records is ACCEPTED under one
of two dispositions, recorded as the event's ``reason_code``:
``already_applied_by_pack`` (the pack's own ``stoplist`` block names this
stoplist's sha) or ``already_applied_by_snapshot`` (the pack's ``master_version``
is the supplied manifest's recomputed id AND that manifest's ``stoplist_hash`` is
this stoplist's sha). Accepted never means unchecked: under either disposition
every entry is VERIFIED absent from the pack, and a record still answering at an
entry's (alias, master) is refused ``master_stoplist_conflict`` with detail
``pack_still_answers``. A pack naming no snapshot, or another one, is checked as
before (an entry that suppresses nothing is ``master_stoplist_stale``).

Core reads a stoplist's ``status`` (e.g. ``in-sample-derived;
promotion-blocked``) and records it; core is not the promotion gate and does not
refuse on it.

Pure and stdlib. No alias, master id or word of any domain lives here.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "MASTER_STOPLIST", "SERVICE_KEY", "SITES", "SITE_IDENTITY_SNAP", "SITE_EMBEDDED_MASTER",
    "SITE_DECORATION_CONTEXT", "HASH_MISMATCH", "MALFORMED", "STALE", "DOMAIN_MISMATCH",
    "CONFLICT", "MANIFEST_DISAGREES", "CONTRACT_VIOLATION", "ALREADY_APPLIED_BY_PACK",
    "ALREADY_APPLIED_BY_SNAPSHOT", "ALREADY_APPLIED", "PACK_STILL_ANSWERS", "KIND_UNVERIFIED",
    "MasterStoplistRefused", "StoplistEntry", "MasterStoplist",
    "StoplistView", "load_stoplist", "check_domain", "check_pack", "check_manifest",
    "build_view", "view_for", "event_inputs", "check_intake", "pack_master_version",
    "pack_meta_of",
]

#: the mechanism every site's per-document event is written under
MASTER_STOPLIST = "master_stoplist"
#: the run service holding the loaded :class:`MasterStoplist`
SERVICE_KEY = "master_stoplist"

#: the three readers of the master records
SITE_IDENTITY_SNAP = "identity_snap"
SITE_EMBEDDED_MASTER = "embedded_master"
SITE_DECORATION_CONTEXT = "decoration_context"
SITES = (SITE_DECORATION_CONTEXT, SITE_EMBEDDED_MASTER, SITE_IDENTITY_SNAP)

HASH_MISMATCH = "master_stoplist_hash_mismatch"
MALFORMED = "master_stoplist_malformed"
STALE = "master_stoplist_stale"
DOMAIN_MISMATCH = "master_stoplist_domain_mismatch"
CONFLICT = "master_stoplist_conflict"
MANIFEST_DISAGREES = "master_stoplist_manifest_disagrees"
#: the reason a manifest disagreement is reported under (interface R54/R60: no new reason)
CONTRACT_VIOLATION = "contract_violation"
ALREADY_APPLIED_BY_PACK = "already_applied_by_pack"
#: R90: the pack names the snapshot whose manifest's stoplist_hash is this stoplist's sha
ALREADY_APPLIED_BY_SNAPSHOT = "already_applied_by_snapshot"
ALREADY_APPLIED = (ALREADY_APPLIED_BY_PACK, ALREADY_APPLIED_BY_SNAPSHOT)
#: the ``master_stoplist_conflict`` detail for an accepted pack whose claim is false
PACK_STILL_ANSWERS = "pack_still_answers"
KIND_UNVERIFIED = "kind_unverified"

#: every entry field core requires; ``evidence`` / ``ruling`` / others are carried
ENTRY_FIELDS = ("alias", "kind", "master_id")

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class MasterStoplistRefused(ValueError):
    """A stoplist core will not apply. ``code`` is the named refusal; ``reason`` is
    the ledger/stderr reason (``contract_violation`` for a manifest disagreement)."""

    def __init__(self, code: str, detail: str, *, reason: Optional[str] = None) -> None:
        self.code = code
        self.reason = reason or code
        self.detail = detail
        super().__init__(f"{self.reason}: {code}: {detail}" if reason else f"{code}: {detail}")


@dataclass(frozen=True)
class StoplistEntry:
    alias: str
    kind: str
    master_id: str
    #: the entry as written (``evidence``, ``ruling`` …), carried, never interpreted
    extra: Mapping[str, Any] = field(default_factory=dict)

    def as_event(self) -> Dict[str, Any]:
        out = {"alias": self.alias, "kind": self.kind, "master_id": self.master_id}
        if self.extra.get("ruling"):
            out["ruling"] = self.extra["ruling"]
        return out


@dataclass(frozen=True)
class MasterStoplist:
    """One loaded, hash-verified stoplist, plus what the run's checks decided."""

    path: str
    sha256: str
    version: str
    entries: Tuple[StoplistEntry, ...]
    schema: Optional[str] = None
    #: the declared domain scope (absent = undeclared, recorded as such)
    domain: Optional[str] = None
    #: e.g. ``in-sample-derived; promotion-blocked`` — recorded, never enforced here
    status: Optional[str] = None
    #: ``already_applied_by_pack`` when the pack baked this same stoplist (a no-op)
    pack_disposition: Optional[str] = None
    #: the run's master version (the snapshot id), recorded on every event
    master_version: Optional[str] = None

    def with_(self, **kw: Any) -> "MasterStoplist":
        data = {k: getattr(self, k) for k in self.__dataclass_fields__}
        data.update(kw)
        return MasterStoplist(**data)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_stoplist(path: Any, sha256: str) -> MasterStoplist:
    """Load ``path``, verify its sha256 is ``sha256``, parse the entries.

    Refuses ``master_stoplist_hash_mismatch`` (the bytes are not the named file) and
    ``master_stoplist_malformed`` (unreadable, not JSON, no ``version``, no non-empty
    ``entries`` list, an entry missing ``alias``/``kind``/``master_id``, or a duplicate
    (alias, kind, master_id))."""
    p = Path(path)
    want = str(sha256 or "").strip().lower()
    if not _HEX64.match(want):
        raise MasterStoplistRefused(
            HASH_MISMATCH, f"--master-stoplist-sha256 {sha256!r} is not a 64-hex sha256")
    try:
        blob = p.read_bytes()
    except OSError as exc:
        raise MasterStoplistRefused(MALFORMED, f"{p}: cannot be read ({exc})") from None
    got = hashlib.sha256(blob).hexdigest()
    if got != want:
        raise MasterStoplistRefused(
            HASH_MISMATCH, f"{p}: sha256 is {got}, the run named {want}: these are not the "
                           f"same stoplist, and a stoplist is read only by its hash")
    try:
        doc = json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MasterStoplistRefused(MALFORMED, f"{p}: is not valid JSON ({exc})") from None
    if not isinstance(doc, dict):
        raise MasterStoplistRefused(MALFORMED, f"{p}: top level is {type(doc).__name__}, "
                                               f"expected an object with 'version' and 'entries'")
    version = doc.get("version")
    if not isinstance(version, str) or not version.strip():
        raise MasterStoplistRefused(MALFORMED, f"{p}: 'version' is missing or blank")
    raw = doc.get("entries")
    if not isinstance(raw, list) or not raw:
        raise MasterStoplistRefused(MALFORMED, f"{p}: 'entries' must be a non-empty list")
    entries: List[StoplistEntry] = []
    seen = set()
    for i, e in enumerate(raw):
        if not isinstance(e, dict) or any(not isinstance(e.get(k), str) or not e[k].strip()
                                          for k in ENTRY_FIELDS):
            raise MasterStoplistRefused(MALFORMED, f"{p}: entry {i} needs non-blank {ENTRY_FIELDS}")
        key = (e["alias"], e["kind"], e["master_id"])
        if key in seen:
            raise MasterStoplistRefused(MALFORMED, f"{p}: entry {i} repeats {key}")
        seen.add(key)
        entries.append(StoplistEntry(alias=e["alias"], kind=e["kind"], master_id=e["master_id"],
                                     extra={k: v for k, v in e.items() if k not in ENTRY_FIELDS}))
    domain = doc.get("domain")
    status = doc.get("status")
    return MasterStoplist(
        path=str(p.resolve()), sha256=got, version=version, entries=tuple(entries),
        schema=doc.get("schema") if isinstance(doc.get("schema"), str) else None,
        domain=domain if isinstance(domain, str) and domain.strip() else None,
        status=status if isinstance(status, str) and status.strip() else None)


def check_domain(stoplist: MasterStoplist, bundle_domain: Optional[str]) -> None:
    """A stoplist that DECLARES a domain applies only to a bundle of that domain."""
    if stoplist.domain and bundle_domain and stoplist.domain != bundle_domain:
        raise MasterStoplistRefused(
            DOMAIN_MISMATCH, f"{stoplist.path} declares domain {stoplist.domain!r}; the "
                             f"bundle's domain is {bundle_domain!r}")


def pack_stoplist_sha(pack_meta: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The sha256 of the stoplist a pack document says it baked in, or None."""
    block = (pack_meta or {}).get("stoplist")
    if isinstance(block, Mapping) and isinstance(block.get("sha256"), str):
        return block["sha256"].strip().lower() or None
    return None


def check_pack(stoplist: MasterStoplist, pack_meta: Optional[Mapping[str, Any]]) -> MasterStoplist:
    """Double application (risk R4): the same stoplist baked into the pack is a no-op
    (``already_applied_by_pack``); a different one is refused (``master_stoplist_conflict``)."""
    baked = pack_stoplist_sha(pack_meta)
    if baked is None:
        return stoplist
    if baked == stoplist.sha256:
        return stoplist.with_(pack_disposition=ALREADY_APPLIED_BY_PACK)
    raise MasterStoplistRefused(
        CONFLICT, f"the master pack already baked stoplist {baked}; the run supplied "
                  f"{stoplist.sha256} ({stoplist.path}). Two stoplists on one master is not "
                  f"a version anything records")


def check_manifest(stoplist: Optional[MasterStoplist], pack_meta: Optional[Mapping[str, Any]],
                   manifest_stoplist_hash: Optional[str]) -> None:
    """The stoplist in force (supplied, else baked into the pack) must be the one the
    master snapshot's id was computed over (``MasterSnapshot.stoplist_hash``, interface
    D1). Called only when a manifest was given. Reported as ``contract_violation``."""
    in_force = stoplist.sha256 if stoplist is not None else pack_stoplist_sha(pack_meta)
    want = (manifest_stoplist_hash or "").strip().lower() or None
    if in_force != want:
        raise MasterStoplistRefused(
            MANIFEST_DISAGREES,
            f"the master snapshot's stoplist_hash is {want}; the stoplist in force is "
            f"{in_force} — the master version would name a master this run is not reading",
            reason=CONTRACT_VIOLATION)


def pack_master_version(pack_meta: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The snapshot id a pack document says it was built from, or None."""
    mv = (pack_meta or {}).get("master_version")
    if not isinstance(mv, str):
        return None
    return mv.strip().lower() or None


def pack_meta_of(path: Any) -> Dict[str, Any]:
    """A master pack document's own top-level fields (never ``records``):
    ``master_version`` (the snapshot id it was built from, R68a), ``stoplist`` (the
    stoplist it baked in, R41) and ``schema``. A bare mapping of records has none."""
    if path is None:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "records" not in raw:
        return {}
    return {k: raw[k] for k in ("master_version", "stoplist", "schema") if k in raw}


def check_intake(stoplist: MasterStoplist, pack_meta: Optional[Mapping[str, Any]],
                 records: Mapping[str, Any], snapshot: Any,
                 normalize: Callable[[str], str], *, bundle_domain: Optional[str] = None,
                 master_version: Optional[str] = None) -> MasterStoplist:
    """The one stoplist intake (module doc, "ONE INTAKE, TWO CALLERS").

    ``snapshot`` is the loaded master manifest (anything with ``snapshot_id`` — the
    RECOMPUTED id — and ``stoplist_hash``), or None. Returns the stoplist with its
    disposition and ``master_version`` set; raises :class:`MasterStoplistRefused`."""
    if not records:
        raise MasterStoplistRefused(
            STALE, f"{stoplist.path}: no --master-data is bound, so every entry "
                   f"suppresses nothing")
    check_domain(stoplist, bundle_domain)
    stoplist = check_pack(stoplist, pack_meta)
    snap_id = getattr(snapshot, "snapshot_id", None) if snapshot is not None else None
    snap_sl = getattr(snapshot, "stoplist_hash", None) if snapshot is not None else None
    if (stoplist.pack_disposition is None and snap_id
            and pack_master_version(pack_meta) == str(snap_id).strip().lower()
            and (snap_sl or "").strip().lower() == stoplist.sha256):
        stoplist = stoplist.with_(pack_disposition=ALREADY_APPLIED_BY_SNAPSHOT)
    if snapshot is not None:
        check_manifest(stoplist, pack_meta, snap_sl)
    stoplist = stoplist.with_(master_version=master_version)
    if stoplist.pack_disposition in ALREADY_APPLIED:
        # accepted, and verified: the pack must not answer at any entry's (alias, master)
        probe = build_view(records, stoplist.with_(pack_disposition=None), normalize)
        if probe.suppressed:
            hits = sorted({(k, e.alias, e.master_id) for k, _rec, e in probe.suppressed})
            raise MasterStoplistRefused(
                CONFLICT, f"{PACK_STILL_ANSWERS}: the pack claims stoplist {stoplist.sha256} is "
                          f"applied ({stoplist.pack_disposition}) but {len(hits)} record(s) still "
                          f"answer at a stoplisted (alias, master): "
                          f"{[{'key': k, 'alias': a, 'master_id': m} for k, a, m in hits]}")
        return stoplist
    view = view_for(records, stoplist, normalize)
    if view.stale:
        raise MasterStoplistRefused(
            STALE, f"{len(view.stale)} entr(ies) of {stoplist.path} suppress nothing in the "
                   f"bound master pack: {[e.as_event() for e in view.stale]} — a stoplist never "
                   f"silently goes stale")
    return stoplist


@dataclass
class StoplistView:
    """The filtered records every reader sees, and what was suppressed to make them."""

    records: Mapping[str, Any]
    #: ``(alias key, record, entry)`` per suppressed record, in entry order
    suppressed: List[Tuple[str, Mapping[str, Any], StoplistEntry]]
    #: entries that matched nothing (the loader's caller refuses them as stale)
    stale: List[StoplistEntry]
    kind_unverified: bool
    stoplist: MasterStoplist
    #: a small alias index over the SUPPRESSED records only (built lazily by the caller)
    suppressed_index: Any = None


def _record_master(rec: Mapping[str, Any]) -> Optional[str]:
    mid = rec.get("master_id", rec.get("id"))
    return None if mid is None else str(mid)


def build_view(records: Mapping[str, Any], stoplist: MasterStoplist,
               normalize: Callable[[str], str]) -> StoplistView:
    """The view of ``records`` with every in-scope entry suppressed (module doc)."""
    if stoplist.pack_disposition in ALREADY_APPLIED:
        return StoplistView(records=records, suppressed=[], stale=[], kind_unverified=False,
                            stoplist=stoplist)
    wanted: Dict[str, List[StoplistEntry]] = {}
    for e in stoplist.entries:
        wanted.setdefault(normalize(e.alias), []).append(e)
    view: Dict[str, Any] = {}
    suppressed: List[Tuple[str, Mapping[str, Any], StoplistEntry]] = []
    hit_entries = set()
    kind_unverified = False
    for key, rec in dict(records or {}).items():
        entries = wanted.get(normalize(str(key))) if isinstance(rec, Mapping) else None
        match = None
        for e in entries or ():
            if _record_master(rec) != e.master_id:
                continue
            rkind = rec.get("kind")
            if rkind is not None and str(rkind) != e.kind:
                continue
            match = e
            if rkind is None:
                kind_unverified = True
            break
        if match is None:
            view[key] = rec
        else:
            suppressed.append((normalize(str(key)), rec, match))
            hit_entries.add((match.alias, match.kind, match.master_id))
    stale = [e for e in stoplist.entries if (e.alias, e.kind, e.master_id) not in hit_entries]
    return StoplistView(records=view, suppressed=suppressed, stale=stale,
                        kind_unverified=kind_unverified, stoplist=stoplist)


#: (records object, normalize, stoplist sha, view) — the objects are HELD so their
#: ids cannot be reused while the entry lives
_CACHE: List[Tuple[Any, Callable[[str], str], MasterStoplist, StoplistView]] = []
_CACHE_SIZE = 4


def view_for(records: Mapping[str, Any], stoplist: MasterStoplist,
             normalize: Callable[[str], str]) -> StoplistView:
    """The one view of ``records`` under ``stoplist``, built once per pair (by identity)."""
    for held, norm, sl, view in _CACHE:
        if held is records and norm is normalize and sl is stoplist:
            return view
    view = build_view(records, stoplist, normalize)
    _CACHE.insert(0, (records, normalize, stoplist, view))
    del _CACHE[_CACHE_SIZE:]
    return view


def event_inputs(view: StoplistView, site: str,
                 hits: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The per-document ``master_stoplist`` event's inputs at one site."""
    sl = view.stoplist
    out: Dict[str, Any] = {
        "site": site,
        "stoplist": {"path": sl.path, "sha256": sl.sha256, "version": sl.version,
                     "status": sl.status, "domain": sl.domain},
        "entries": [e.as_event() for e in sl.entries],
        "suppressed_records": len(view.suppressed),
        "suppressed_hits": [dict(h, site=site) for h in hits],
        "kind_check": KIND_UNVERIFIED if view.kind_unverified else "exact",
    }
    if sl.pack_disposition:
        out["reason_code"] = sl.pack_disposition
    else:
        out["reason_code"] = "stoplist_applied"
    if sl.master_version:
        out["master_version"] = sl.master_version
    return out
