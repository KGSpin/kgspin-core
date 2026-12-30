#!/usr/bin/env python3
"""Run a real document through a v6.3 flow. Outputs to disk.

    python scripts/spec/run_extract.py --doc NVDA --native <bundle.json> --flow-dir <flows folder> --out DIR

HOTFIX — THIS SCRIPT NO LONGER IMPORTS THE
LEGACY PATH, AND ``--native`` IS NOW REQUIRED.

It was DEAD AT IMPORT, and had been since ``e7a4f06``: line 18 read
``from kgspin_core.execution.extractor import ExtractionBundle`` at module
scope, and that legacy dispatch hub had been deleted. Every invocation, including
``--help`` and including every ``--native`` invocation that never wanted the
legacy shape, died with ``ModuleNotFoundError`` before parsing an argument. A
top-level import is not opt-in, so the surviving v6.3 arm was unreachable.

Reproduced at ``e7a4f06`` itself, so it is not a consequence of the cutover;
what the cutover removes is the legacy bundle dataclass module, which was the only
place the name could still have come from.

What went, and why the whole legacy arm went with the import:

  * ``ExtractionBundle.load(BUNDLE_DIR)`` — the type and the v0.2.x compiled
    format it read are deleted this sprint. There is nothing to load.
  * ``evidence_weights`` / ``producible_types`` — they mapped the R4 evidence
    families onto the LEGACY six-technique credibility matrix. On a v6.3
    artifact the weights are read directly (``bundle.ontology[<TYPE>].evidence_weights``
    is keyed by family), which is the arm that survives.
  * ``OntologyEligibility(children_by_parent={})`` — the legacy arm's empty
    ontology. A native run gets the real one from
    ``bundle.ontology.eligibility``.
  * the ``"legacy"`` / ``"legacy-translated"`` labels in the ledger header and
    the run summary. Nothing can produce a legacy run, so a field that could
    say so would be describing a state that no longer exists.

``--native`` is REQUIRED rather than defaulted to a path: a runner that picks a
bundle for you is how a sweep banks a cell against an artifact nobody named.
"""
from __future__ import annotations

import argparse
import hashlib, os, gzip, json, re, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# The data root (kgspin_core.data_root) is resolved before anything else is imported: when a data root was chosen
# explicitly, the model libraries' cache variables point under it, and those libraries read them once, at import.
from kgspin_core import data_root as _data_root                   # noqa: E402
if __name__ == "__main__":
    try:
        _data_root.export_env(os.environ, _data_root.prepare(_data_root.resolve()))
        _data_root.apply_library_cache_env()
    except _data_root.DataRootError as _exc:
        print(f"REFUSING TO START: {_exc}", file=sys.stderr)
        raise SystemExit(2)

from kgspin_core.algebra import Calibrator                       # noqa: E402
from kgspin_core.replay.relation_memo import (RELATION_MODEL_MEMO,  # noqa: E402
                                              RelationModelMemo)
from kgspin_core.replay.entity_memo import (ENTITY_MODEL_MEMO,  # noqa: E402
                                            EntityModelMemo)
from kgspin_core.capabilities.feature_knobs import feature_states  # noqa: E402
from kgspin_core.execution.extract_document import extract_document, run_triple  # noqa: E402
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS           # noqa: E402
from kgspin_core.flow.compiler import compile_flow_file          # noqa: E402
from kgspin_core.flow.document_names import aliases_of, shown           # noqa: E402
from kgspin_core.flow.executor import Executor                   # noqa: E402
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS       # noqa: E402
from kgspin_core.flow.native_genre import genre_digest            # noqa: E402
from kgspin_core.provenance.envelope import code_sha, source_digest  # noqa: E402
from kgspin_core.provenance.models_ran import difference_line, differences  # noqa: E402
from kgspin_core.provenance.ledger_contract import (               # noqa: E402
    digest_of_text, handshake_line, mint_header,
)


#: T5: the run services --run-services may carry (JSON values only)
RUN_SERVICE_KEYS = ("experiment_slots", "prose_selection_source", "prior_extraction_source")


class ReplayBackend:
    """Recorded replies by prompt sha256 (--replay). A prompt with no recorded reply RAISES, so the agentic
    step ledgers that call as failed: a replay never invents a reply and never reuses one for another prompt.

    ``provider`` and ``model`` are the ones the replies were saved with (the file's own keys of those names), and the
    run's record of the models that ran marks them as read from a saved record."""

    from_saved_record = True

    def __init__(self, responses: Dict[str, str], source: str = "", provider: str = "", model: str = "") -> None:
        self.responses, self.source, self.provider, self.model = dict(responses), source, provider, model

    @classmethod
    def from_file(cls, path: Path, provider: str = "", model: str = "") -> "ReplayBackend":
        """``provider`` and ``model`` (the run's options) stand in for what the file does not name; an option that
        names another than the file does is refused."""
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        rs = doc.get("responses") if isinstance(doc, dict) else None
        if not isinstance(rs, dict):
            raise SystemExit(f"REFUSING TO START: {path} carries no responses mapping")
        saved = {}
        for key, option in (("provider", provider), ("model", model)):
            saved[key] = str(doc.get(key) or option or "")
            if option and option != saved[key]:
                raise SystemExit(f"REFUSING TO START: --{key} {option} is not what the replies in {path} were saved "
                                 f"with ({key} {saved[key]})")
        return cls({str(k): str(v) for k, v in rs.items()}, source=str(path), **saved)

    def complete(self, prompt: str, **_kw: Any) -> Any:
        import hashlib as _h
        from types import SimpleNamespace
        key = _h.sha256(prompt.encode("utf-8")).hexdigest()
        if key not in self.responses:
            raise LookupError(f"replay: no recorded reply for prompt {key[:12]} ({self.source})")
        return SimpleNamespace(text=self.responses[key], tokens_used=0, prompt_tokens=0, completion_tokens=0,
                               model=self.model, served_provider=None, served_model=None)


def _bundle_digest(bundle) -> str:
    """The artifact's digest, for the five-part key.

    A ``NativeBundle`` computes it over its own canonical JSON, so this is one
    read. The fallback that minted a digest from a legacy bundle's version
    string went with the legacy arm (see the module docstring): there is no
    longer a bundle shape here that lacks a digest.
    """
    return bundle.compile_provenance.digest


def _flow_id(flow, path) -> str:
    """``<name>@<version>`` — the flow's own identity, not its file path.

    Two checkouts of one ratified flow are the same flow; two flows with the
    same name and different versions are not. A path answers neither question.
    """
    identity = getattr(flow, "identity", None) or {}
    name = identity.get("name") or getattr(flow, "name", "") or Path(path).stem
    return f"{name}@{identity.get('version', '(unversioned)')}"


class MalformedMasterData(ValueError):
    """A ``--master-data`` file this runner will not bind.

    Refused rather than degraded, for the reason the flag exists at all. The
    master-data step reads ``ctx.services["master_data"]`` and, when it is
    absent or empty, reports ``no_op`` — the honest outcome for a run that
    consulted no master data. A file that fails to load, or one whose records
    are the wrong shape, would reach that same ``no_op`` through a silent empty
    dict, and the two runs would be indistinguishable from the outside: the
    ledger would say "no master data was supplied" about a run that supplied
    some and lost it. That is the shape exactly, and it is why the
    fallback here is exit 2, never ``{}``.
    """


def _load_master_data(path: Path, calibrated: Iterable[str]) -> Tuple[Dict[str, dict], Dict[str, int]]:
    """The master-data service, read off disk for one run.

    The SERVICE is a separate system this engine does not host (``identity_snap``
    says so). What this runner binds is a fixture-sized stand-in for it: a
    mapping from a NORMALIZED surface to ``{id, type, source?, confidence?}``,
    which is the shape the step already reads.

    Two file layouts are accepted, because the producers write both: a document
    with a ``records`` mapping alongside its own provenance (the tuner's stub is
    this shape — ``artifact``, ``generator``, ``authority``, ``n_records``,
    ``records``, ``provenance``), or a bare top-level mapping of records. The
    ``records`` key wins when present; nothing else in the document is read.

    ``id`` and ``type`` are REQUIRED per record and validated here rather than
    at the read site. The step does ``hit["type"]`` and
    ``Derivation(..., detail={"record": hit.get("id")})``: a record missing
    ``type`` raises mid-document, and one missing ``id`` does NOT raise — it
    emits an evidence marker whose provenance is ``None``, which is a snap onto
    a record that cannot be named. Validating the whole file before the first
    document keeps both failures at second zero.

    An EMPTY mapping is refused for the same reason a malformed one is: zero
    records reaches the step as a falsy service and reports ``no_op``, so a
    stub that generated nothing would read as a run that was never given one.

    A RECORD OF AN UNCALIBRATED TYPE IS DROPPED, NOT REFUSED
    ------------------------------------------------------------------
 ``identity_snap`` emits an ``EvidenceMarker``
    carrying the record's declared ``type`` verbatim, and ``Calibrator.calibrate``
    refuses a marker whose type the bundle has no ``evidence_weights`` row for —
    with an exception, out of the middle of a document, killing the process and
    every document after it in a ``--scenario-dir`` sweep. Measured on the
    tuner's stub against ``financial-v6.3.3``: 15 of 192 records across 6 types.

    So ``calibrated`` — the bundle's ``evidence_weights`` keys — is checked HERE,
    before the first document, and a record naming a type outside it is DROPPED.
    Dropped rather than refused because calibratability is a property of the
    (bundle, file) PAIR, not of the file: refusing the pair would stop a stub
    that is good for 177 of its 192 records against a bundle it is 92%
    compatible with. The drop is defense-in-depth in the runner; constraining
    the producer is the tuner's, and the durable fix belongs in the master-data
    step, which owns the marker. All three are recorded in the issue tracker.

    The drops are RETURNED, not merely logged, so the caller can put the count
    in the run header and the ledger header. A silently smaller service is the
    same failure this flag's header line exists to prevent: 177 records reaching
    the step and 192 reaching it must not produce one record.

    Returns ``(records_to_bind, dropped_count_by_type)``.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise MalformedMasterData(f"--master-data {path}: cannot be read ({exc})")
    except json.JSONDecodeError as exc:
        raise MalformedMasterData(f"--master-data {path}: is not valid JSON ({exc})")
    if not isinstance(raw, dict):
        raise MalformedMasterData(
            f"--master-data {path}: top level is {type(raw).__name__}, expected an "
            f"object — either a document with a 'records' mapping or a bare "
            f"mapping of normalized surface -> record")
    records = raw.get("records", raw) if "records" in raw else raw
    if not isinstance(records, dict):
        raise MalformedMasterData(
            f"--master-data {path}: 'records' is {type(records).__name__}, expected an object")
    if not records:
        raise MalformedMasterData(
            f"--master-data {path}: contains 0 records. An empty service is not "
            f"bindable: it reaches the master-data step as a falsy value and "
            f"reports 'no_op', which is what a run given NO master data reports. "
            f"Two different runs must not produce one record")
    bad: List[str] = []
    for key, rec in records.items():
        if not isinstance(rec, dict):
            bad.append(f"{key!r}: {type(rec).__name__}, expected an object")
            continue
        for field in ("id", "type"):
            if not isinstance(rec.get(field), str) or not rec[field].strip():
                bad.append(f"{key!r}: {field!r} is missing or not a non-empty string")
        if len(bad) >= 10:
            break
    if bad:
        raise MalformedMasterData(
            f"--master-data {path}: {len(bad)} malformed record(s), first "
            f"{min(len(bad), 10)}:\n  " + "\n  ".join(bad[:10]))
    # drop, then refuse only if NOTHING survives.
    calibrated = set(calibrated)
    kept, dropped = {}, {}
    for key, rec in records.items():
        if rec["type"] in calibrated:
            kept[key] = rec
        else:
            dropped[rec["type"]] = dropped.get(rec["type"], 0) + 1
    if not kept:
        # Not a drop any more — an empty service, which is the case the
        # zero-record refusal above already covers and for the same reason. A
        # file whose every record was dropped would otherwise reach the step as
        # a falsy value and report `no_op`: a run that supplied master data and
        # lost all of it, recorded as a run that was never given any.
        raise MalformedMasterData(
            f"--master-data {path}: all {len(records)} record(s) name a type this "
            f"bundle does not calibrate ({_by_type(dropped)}), so nothing would be "
            f"bound. This bundle calibrates: {', '.join(sorted(calibrated)) or '(nothing)'}. "
            f"An empty service reports 'no_op', which is what a run given NO master "
            f"data reports — two different runs must not produce one record")
    return kept, dropped


def _master_pack_meta(path: Optional[Path]) -> Dict[str, Any]:
    """The master pack document's own top-level fields (never ``records``):
    ``master_version`` (the snapshot id the tuner built it from, R68a) and ``stoplist``
    (the stoplist it baked in, R41). A bare mapping of records has none. (R90: hoisted to
    ``_master_stoplist.pack_meta_of``, which ``replay.apply`` reads too.)"""
    from kgspin_core.execution._master_stoplist import pack_meta_of
    return pack_meta_of(path)


def _master_inputs(args: Any, md_path: Optional[Path], master_data: Mapping[str, Any],
                   bundle_domain: Optional[str]) -> Tuple[Optional[str], Any, Any]:
    """The run's master version and stoplist, checked before the
    first document. Returns ``(master_version, stoplist, snapshot)``; each may be None.

    Raises ``MasterVersionRefused`` (``master_version_invalid``; ``contract_violation``
    with ``master_snapshot_id_mismatch`` / ``master_version_disagrees``) or
    ``MasterStoplistRefused`` (``master_stoplist_*``; a manifest disagreement under
    ``contract_violation``). Core never computes a master version: absent both the
    pack's ``master_version`` and ``--master-snapshot``, the run has none."""
    from kgspin_core.execution import _master_stoplist as MSL
    from kgspin_core.flow.spine_bindings import _normalize as _norm
    from kgspin_core.provenance import master_version as MV
    if bool(args.master_stoplist) != bool(args.master_stoplist_sha256):
        raise MSL.MasterStoplistRefused(
            MSL.MALFORMED, "--master-stoplist and --master-stoplist-sha256 are given together "
                           "or not at all: a stoplist is read only by its path AND its hash")
    pack_meta = _master_pack_meta(md_path)
    snapshot = MV.load_master_snapshot(args.master_snapshot) if args.master_snapshot else None
    master_version = MV.resolve_master_version(pack_meta, snapshot)
    stoplist = None
    if args.master_stoplist:
        # R90: the one intake (`_master_stoplist.check_intake`), shared with replay.apply
        stoplist = MSL.check_intake(
            MSL.load_stoplist(args.master_stoplist, args.master_stoplist_sha256), pack_meta,
            master_data, snapshot, _norm, bundle_domain=bundle_domain,
            master_version=master_version)
    elif snapshot is not None:
        MSL.check_manifest(None, pack_meta, snapshot.stoplist_hash)
    return master_version, stoplist, snapshot


def _master_refused_line(exc: Exception) -> str:
    return f"REFUSING TO START: {exc}"


def _by_type(dropped: Dict[str, int]) -> str:
    """``TYPE×k``, sorted, for a header line and a warning that agree."""
    return ", ".join(f"{t}\u00d7{n}" for t, n in sorted(dropped.items()))


def _master_data_header(path, records, dropped=None) -> str:
    """The run header's master-data line. ``none`` is a VALUE, not an absence.

    A run with no ``--master-data`` and a run whose file bound 192 records look
    the same in every other line this runner prints, and the step's own
    ``no_op`` event is one record inside a 20k-line ledger. So the state is
    stated at run level, in the same place and the same shape both ways —
    printed here and stamped into the ledger header — because a reader can only
    tell two runs apart on a field that BOTH of them carry.

    A file whose records were partly DROPPED says so here too, with
    the count and the types: 177 records reaching the step and 192 reaching it
    are different runs, and the difference must be readable off the header
    rather than reconstructed from a stderr line that has scrolled away.
    """
    if not records:
        return "master_data: none"
    body = f"{len(records)} records"
    if dropped:
        body += f"; {sum(dropped.values())} dropped: {_by_type(dropped)}"
    return f"master_data: {path} ({body})"


EDGAR = REPO / "tests" / "fixtures" / "relhead" / "edgar3"
#: --out's default: a folder in the working directory, for a source checkout and an installed engine alike. When a
#: data root was set explicitly (flag, KGSPIN_DATA_ROOT, a config file), the default is
#: ``<data root>/kgspin-core/<namespace>/outputs`` instead (:func:`default_out`).
DEFAULT_OUT = Path("kgspin-out")


def default_out(res=None) -> Path:
    """--out when it is not given: under the data root when one was set explicitly, else ``./kgspin-out``."""
    r = res or _data_root.resolve()
    return _data_root.own_dir("outputs", r) if r.explicit else DEFAULT_OUT
#: --doc's default when neither --doc nor --path is given: a pinned test document (source checkouts that carry the
#: pinned manifest only). Given --path, the document label is the file's stem, so the outputs are named after it.
DEFAULT_DOC = "NVDA"


def load_doc(name: str) -> tuple[str, str]:
    if not (EDGAR / "manifest.json").is_file():
        raise SystemExit(f"--doc {name}: the pinned test documents are not in this tree; "
                         "pass the document with --path <file.txt> (and --main-entity, or --no-protagonist)")
    manifest = json.loads((EDGAR / "manifest.json").read_text())
    for entry in manifest["docs"]:
        if name.upper() in entry["doc_id"].upper():
            path = EDGAR / "docs" / f"edgar_{name.upper()}_{entry['doc_id'].split(':')[-1]}.txt.gz"
            return gzip.open(path, "rt", encoding="utf-8").read(), entry.get("main_entity", "")
    raise SystemExit(f"{name} not in the pinned manifest")


# `producible_types` and `evidence_weights` DELETED by the
# hotfix, with the legacy arm they served.
# Both existed to synthesise per-type weights for a bundle whose credibility
# matrix spoke the LEGACY six-technique vocabulary, mapping it onto the R4
# evidence families by hand and giving `master_data` a neutral 0.5 the ledger
# reported as a one-bin fallback. A v6.3 artifact declares `evidence_weights`
# keyed by family directly — `bundle.evidence_weights`, read at the call site —
# so the translation has no input and no consumer.


#: The refused-run CLASS (item 2). Exit status 4. Carried as `refusal_class`.
REGISTRANT_ABSENT = "registrant_absent"
#: ...and the two reasons a refusal of that class now names as its `reason_code`
#: (770 refusals of passages that NAME the
#: registrant read "absent"). Decided by the engine's own text matcher
#: (`flow/protagonist.find_in_text`: literal, word-bounded, normalized), with
#: no engine guard applied: the question is what the TEXT writes.
REGISTRANT_ABSENT_FROM_TEXT = "registrant_absent_from_text"
REGISTRANT_PRESENT_NOT_SEATED = "registrant_present_not_seated"


def registrant_refusal(text: str, main_entity: str, aliases=(), self_reference=()) -> dict:
    """The `run_refused` record of a run that never seated its declared registrant.

    The registrant is PRESENT in the text when the text writes a declared name
    OR one of the bundle's declared
    ``protagonist.self_reference`` tokens — the engine's two attesting sources.
    ``attested_by`` says which. Same matcher, no engine guard: the question is
    what the TEXT writes.
    """
    from kgspin_core.flow.protagonist import Declaration, find_in_text

    names = Declaration(name=main_entity, aliases=tuple(a for a in aliases if a)).names
    found = find_in_text(text, names)
    tokens = [str(t).strip() for t in (self_reference or ()) if str(t).strip()]
    refs = [] if found else find_in_text(text, tokens)
    if found:
        return {"reason_code": REGISTRANT_PRESENT_NOT_SEATED,
                "refusal_class": REGISTRANT_ABSENT,
                "attested_by": "name",
                "occurrences_in_text": len(found),
                "first_occurrence": [found[0].start, found[0].end],
                "reason": (f"main_entity {main_entity!r} was declared and the text WRITES "
                           f"it {len(found)} time(s) (first at {found[0].start}), but it "
                           f"never became a candidate: the engine did not seat it, so "
                           f"this graph is not a measurement")}
    if refs:
        return {"reason_code": REGISTRANT_PRESENT_NOT_SEATED,
                "refusal_class": REGISTRANT_ABSENT,
                "attested_by": "self_reference",
                "occurrences_in_text": 0,
                "self_reference_occurrences_in_text": len(refs),
                "first_occurrence": [refs[0].start, refs[0].end],
                "reason": (f"main_entity {main_entity!r} was declared; the text does not "
                           f"write it, but refers to it {len(refs)} time(s) by a declared "
                           f"self-reference token (first {refs[0].surface!r} at "
                           f"{refs[0].start}), and the engine did not seat it: every "
                           f"occurrence was refused by a guard (see the "
                           f"protagonist_declaration events), so this graph is not a "
                           f"measurement")}
    return {"reason_code": REGISTRANT_ABSENT_FROM_TEXT,
            "refusal_class": REGISTRANT_ABSENT,
            "occurrences_in_text": 0,
            "self_reference_occurrences_in_text": 0,
            "reason": (f"main_entity {main_entity!r} was declared and the text neither "
                       f"writes it (names tried: {list(names)}) nor refers to it by a "
                       f"declared self-reference token ({len(tokens)} declared): this graph "
                       f"of the document does not contain its registrant, so it is not a "
                       f"measurement")}

#: the run raised (a ContractBreach, or any exception) and wrote no
#: output graph for the document. Exit code 5, after one refusal line.
RUN_RAISED = "run_raised"
RUN_RAISED_RC = 5
#: A flow that calls an LLM the run does not name, or cannot use: refused before anything loads or is written.
PROVIDER_REFUSED_RC = 2


def _llm_services(args, replay_backend: Any) -> Dict[str, Any]:
    """The run services that name the LLM of the agentic steps: the provider and model of --provider and --model, the
    other slots of --model-slot, or the saved replies of --replay."""
    return {**({"llm_backend": replay_backend} if replay_backend is not None else {}),
            "llm_provider": args.provider or None,
            "llm_model": args.model or None,
            "llm_upstream": args.upstream or None,
            **({"llm_reasoning": args.reasoning} if args.reasoning else {}),
            "llm_model_slots": _model_slots(args.model_slot)}


def _llm_provider_refusal(args, flow, replay_backend: Any) -> Optional[str]:
    """One line when the flow calls an LLM that the run does not name or that cannot be used (no provider or model,
    an unknown provider, no key, or no client package); None otherwise. Checked before any model loads, so no
    traceback and no empty graph."""
    from kgspin_core.flow.agentic_bindings import LLM_STEPS, PRIMARY_SLOT, llm_refusal
    llm_steps = sorted({s.name for s in flow.steps if s.name in LLM_STEPS})
    refusal = llm_refusal(flow.steps, _llm_services(args, replay_backend))
    if llm_steps and replay_backend is not None and not (replay_backend.provider and replay_backend.model):
        refusal = (PRIMARY_SLOT, f"the replies in {replay_backend.source} do not name the provider and model they "
                                 f"were saved with")
    if refusal is None:
        return None
    slot, why = refusal
    fix = ("pass --provider and --model" if slot == PRIMARY_SLOT
           else f"pass --model-slot {slot}=PROVIDER:MODEL[@UPSTREAM]")
    return (f"REFUSED: --flow {args.flow} calls an LLM ({', '.join(llm_steps)}); {why}; {fix}. "
            f"No LLM call was made and nothing was written.")


def _normalizer_refused_line(exc) -> str:
    """The refusal a harness greps -- the code and the field."""
    return (f"REFUSED normalizer record: code={exc.code} field={exc.field}: {exc.detail}")


def _run_raised_line(doc_id: str, exc: BaseException, output: Path) -> str:
    """The ONE refusal line a raised run ends on: the error, and the missing graph."""
    first = (str(exc).strip().splitlines() or [""])[0][:300]
    where = (f"{output.name} at that path is from an EARLIER run, not this one"
             if output.exists() else f"no {output.name} was written")
    return (f"[REFUSED] {doc_id}: the run raised {type(exc).__name__}: {first} — "
            f"{where}; reason_code={RUN_RAISED}. NOT a measurement.")


def _report_run_raised(doc_id: str, exc: BaseException, output: Path) -> None:
    """stderr for a run that raised: the traceback, then the refusal line. A provider that cannot be used is a
    refusal, not a crash: its one line names the provider and the fix, with no traceback."""
    from kgspin_core.flow.agentic_bindings import ProviderUnbuildable
    if not isinstance(exc, ProviderUnbuildable):
        import traceback
        traceback.print_exception(exc)
    print(_run_raised_line(doc_id, exc, output), file=sys.stderr, flush=True)


def strong_core_metrics(state, main_entity: str) -> dict:
    """The question: *is the registrant the strong core of the graph?*

    Three measures, all read off the ledger and the ADMITTED graph rather than
    off intent:

    (a) mentions RESOLVED onto the protagonist — count and the surfaces, so the
        answer is inspectable rather than a number;
    (b) the share of admitted relationships with the protagonist as an endpoint —
        `protagonist_role` should make the registrant the subject or object of
        most of a 10-K's relations;
    (c) the protagonist's DEGREE RANK in the admitted graph. #1-hub-or-not is the
        answer; when it is not #1 the top three hubs are named, because "the
        registrant is not the core" is only useful if you can see what displaced it.
    """
    from kgspin_core.flow.spine_bindings import _normalize

    want = _normalize(main_entity) if main_entity else ""
    # the protagonist is the CANDIDATE the engine MARKED — a matched
    # candidate or a placeholder whose surface the text may not contain (a
    # placeholder no mention attests never reaches the wire) — and only failing
    # a mark, the first object whose surface is the declared name.
    protagonist = next(
        (o for o in state.get("entity_candidate") if o.attributes.get("is_protagonist")),
        None,
    ) or next(
        (o for o in state.objects.values()
         if want and _normalize(o.attributes["surface"]) == want
         and not o.attributes.get("placeholder")),   # an unattested placeholder is not a candidate
        None,
    )
    # Read the resolutions off the LEDGER, not off attribute scanning.
    #
    # The attribute form had a defect worth recording: it tested
    # ``resolves_to in ("protagonist", protagonist_object_id)``, and when the
    # protagonist was not found as a candidate that id was None — so every
    # UNRESOLVED candidate (resolves_to == None) matched. JNJ reported 1,741
    # "resolved mentions" including "UNITED STATES" and "SECURITIES AND EXCHANGE
    # COMMISSION". A metric that answers a question nobody asked, confidently.
    #
    # The ledger cannot make that mistake: a resolution is an EVENT, and an
    # event exists only if the mechanism fired.
    resolved = [
        {"surface": e["inputs"].get("surface") or e.get("object_id", ""),
         "via": "self_reference", "object_id": e.get("object_id")}
        for e in state.signal_ledger()["mechanism_events"]
        if e["mechanism"] == "self_reference_registration" and e["outcome"] == "resolved"
    ]

    rels = state.get("admitted_relationship")
    degree: dict = {}
    for r in rels:
        for endpoint in (r.get("subject"), r.get("object")):
            if endpoint:
                degree[endpoint] = degree.get(endpoint, 0) + 1
    ranked = sorted(degree.items(), key=lambda kv: (-kv[1], kv[0]))

    pid = getattr(protagonist, "object_id", None)
    touching = [r for r in rels if pid and pid in (r.get("subject"), r.get("object"))]
    rank = next((i + 1 for i, (k, _) in enumerate(ranked) if k == pid), None)

    return {
        "protagonist": main_entity or None,
        "protagonist_found_as_candidate": protagonist is not None,
        "a_resolved_mentions": {
            "count": len(resolved),
            "surfaces": [r["surface"] for r in resolved][:40],
            "by_route": {v: sum(1 for r in resolved if r["via"] == v)
                         for v in {r["via"] for r in resolved}},
            "source": "ledger mechanism_events (self_reference_registration)",
        },
        "b_relationship_share": {
            "admitted_relationships": len(rels),
            "with_protagonist_endpoint": len(touching),
            "share": round(len(touching) / len(rels), 3) if rels else None,
        },
        "c_degree_rank": {
            "protagonist_degree": degree.get(pid, 0),
            "rank": rank,
            "is_top_hub": rank == 1,
            "top_3_hubs": [{"object_id": k, "degree": v} for k, v in ranked[:3]],
        },
    }


def _model_slots(specs: List[str]) -> Dict[str, Dict[str, str]]:
    """``NAME=PROVIDER:MODEL[@UPSTREAM]`` -> ``{NAME: {provider, model, upstream}}``."""
    out: Dict[str, Dict[str, str]] = {}
    for spec in specs:
        name, _, rest = spec.partition("=")
        provider, _, model = rest.partition(":")
        model, _, upstream = model.partition("@")
        if not name or not provider or not model:
            raise SystemExit(f"--model-slot {spec!r}: expected NAME=PROVIDER:MODEL[@UPSTREAM]")
        out[name] = {"provider": provider, "model": model, "upstream": upstream}
    return out


def _ordinary_lexicon_service(args, bundle) -> tuple:
    """``({'ordinary_lexicon': lexicon} | {}, refusal line | None)``.

    Bound only when the artifact declares ``embedded_master_factors.tail_common_penalty``
    (domain or any genre): an artifact without it runs with the services unchanged, whatever
    ``--ordinary-lexicon`` says. Declared and no lexicon = refused before the first document."""
    from kgspin_core.execution._ordinary_lexicon import (
        SERVICE_KEY, LexiconRefused, OrdinaryLexicon)
    table = bundle.embedded_master_factors
    declared = table is not None and (
        table.domain.tail_common_penalty is not None
        or any("tail_common_penalty" in over for over in table.by_genre.values()))
    if not declared:
        if args.ordinary_lexicon is not None:
            print("[run] ordinary_lexicon: given, not read (the artifact declares no "
                  "embedded_master_factors.tail_common_penalty)")
        return {}, None
    if args.ordinary_lexicon is None:
        return {}, ("REFUSED: tail_lexicon_unavailable: the artifact declares "
                    "embedded_master_factors.tail_common_penalty and no --ordinary-lexicon was "
                    "given (the remainder is read with the lexicon of record)")
    try:
        lex = OrdinaryLexicon.load(args.ordinary_lexicon)
    except LexiconRefused as exc:
        return {}, f"REFUSED: ordinary_lexicon_refused: {exc}"
    print(f"[run] ordinary_lexicon: {lex.pin()} ({args.ordinary_lexicon})")
    return {SERVICE_KEY: lex}, None


def _relationship_fields_service(args, bundle) -> tuple:
    """``({'relationship_fields_data': data} | {}, refusal line | None)`` (EXPERIMENTAL, schema 6.3.49).

    Bound only when a predicate of the artifact declares relationship fields: an artifact without them runs with the
    services unchanged, whatever ``--relationship-fields-data`` says. Declared and no data = refused before the first
    document (core ships no word list and never reads a declared field as empty)."""
    from kgspin_core.relationship_fields import FieldsData, FieldsDataRefused, declared_fields
    from kgspin_core.relationship_fields.data import SERVICE_KEY
    declared = declared_fields(bundle)
    if not declared:
        if args.relationship_fields_data is not None:
            print("[run] relationship_fields_data: given, not read (the artifact declares no relationship field)")
        return {}, None
    if args.relationship_fields_data is None:
        return {}, ("REFUSED: relationship_fields_data_unavailable: the artifact declares relationship fields "
                    f"({sorted(declared)}) and no --relationship-fields-data was given")
    try:
        data = FieldsData.load(args.relationship_fields_data)
    except FieldsDataRefused as exc:
        return {}, f"REFUSED: relationship_fields_data_refused: {exc}"
    print(f"[run] relationship_fields_data: {data.pin()} ({args.relationship_fields_data})")
    return {SERVICE_KEY: data}, None


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default=None,
                    help="the document label: names the outputs (<doc>-output.json). Default: the --path file's "
                         f"stem; with no --path, the pinned test document {DEFAULT_DOC}")
    ap.add_argument("--path", type=Path, help="read the document from here instead of the pinned manifest")
    ap.add_argument("--native", type=Path, required=True,
                    help="REQUIRED: the v6.3 COMPILED bundle (artifact_format 2) to run against")
    ap.add_argument("--tag", default="", help="suffix for the output filenames")
    ap.add_argument("--main-entity", default="", help="the protagonist, for out-of-manifest probe docs")
    ap.add_argument("--main-entity-alias", action="append", default=[], metavar="NAME",
                    help="a further name of the protagonist (repeatable); opaque to core "
                         "beyond surface matching, carried to the output as protagonist_aliases")
    ap.add_argument("--main-entity-identity", default="",
                    help="the protagonist's opaque master id, carried to the output as identity")
    ap.add_argument("--no-protagonist", action="store_true",
                    help="run a document that genuinely HAS no registrant. Required to "
                         "run --path/--scenario-dir without --main-entity: "
                         "without it, an omitted protagonist is refused rather than run")
    ap.add_argument("--provider", default="",
                    help="the LLM provider of this run's agentic steps (openrouter|gemini|anthropic); required, with "
                         "--model, when the flow has one. No provider is picked by which key is set")
    ap.add_argument("--model", default="",
                    help="the provider's model id for this run's agentic steps; required with --provider")
    ap.add_argument("--upstream", default="",
                    help="agentic runs (openrouter): pin THIS run's calls to one upstream provider "
                         "(provider.order=[X], allow_fallbacks=false); absent = unpinned")
    ap.add_argument("--reasoning", choices=("off",), default=None,
                    help="agentic runs (openrouter): 'off' sends reasoning disabled for THIS run's calls "
                         "(service llm_reasoning, ledgered on the agentic_call event); absent = the provider's default")
    ap.add_argument("--model-slot", action="append", default=[], metavar="NAME=PROVIDER:MODEL[@UPSTREAM]",
                    help="agentic consensus runs: bind a NAMED model slot other than primary "
                         "(repeatable); primary is --provider/--model/--upstream")
    ap.add_argument("--allow-model-download", action="store_true",
                    help="permit a network fetch when a needed model is not in the local hub cache "
                         "(default: refuse and exit 2)")
    ap.add_argument("--genre", type=Path, default=None,
                    help="E8: the document's GENRE registry file (layout_signals); absent = no sections")
    ap.add_argument("--master-data", type=Path, default=None,
                    help="bind a MASTER-DATA service for this run: a JSON file mapping a "
                         "NORMALIZED surface to {id, type, source?, confidence?}, either "
                         "under a top-level 'records' key or as the whole document. "
                         "Absent = no service, and the master-data step reports no_op "
                         "(which the run header states either way)")
    ap.add_argument("--master-snapshot", type=Path, default=None,
                    help="a MasterSnapshot manifest naming the master this run "
                         "reads. Its id is recomputed (master_snapshot_id) and becomes the run's "
                         "master_version; it must equal the pack's own master_version when the "
                         "pack has one. Absent = the pack's master_version, else none")
    ap.add_argument("--master-stoplist", type=Path, default=None,
                    help="a versioned master-data stoplist, applied as one "
                         "filtered view at every master read. Requires --master-stoplist-sha256")
    ap.add_argument("--master-stoplist-sha256", default=None,
                    help="the sha256 the --master-stoplist file must have (read by path AND hash)")
    ap.add_argument("--ordinary-lexicon", type=Path, default=None,
                    help="the ordinary-word lexicon of record (a directory with "
                         "manifest.json + per-POS lemma/exception files, sha256-verified; the "
                         "lexicon alias.common is computed with). Required when the artifact "
                         "declares embedded_master_factors.tail_common_penalty; ignored otherwise")
    ap.add_argument("--relationship-fields-data", type=Path, default=None,
                    help="EXPERIMENTAL: the relationship-field data (a directory with manifest.json + fields.yaml, "
                         "sha256-verified). Required when a predicate of the artifact declares relationship fields; "
                         "ignored otherwise")
    ap.add_argument("--document-date", default=None,
                    help="EXPERIMENTAL: the document's own publication date: YYYY, YYYY-MM, YYYY-MM-DD, or a date and "
                         "time with its time zone. A tense read only from a date needs it; without it no such "
                         "tense is written. Recorded in the output (document.published) and, when it names a day "
                         "or an instant, on every fact of the extract document (document_time). Absent = unknown, "
                         "and nothing is written")
    ap.add_argument("--document-genre", default=None, metavar="WORD",
                    help="what sort of writing the document is, in the caller's own word (filing, news). Recorded in "
                         "the output (document.genre); no step reads it. --genre is another thing: the layout file")
    ap.add_argument("--extract-document", action="store_true",
                    help="also write <name>-extract.json: the run's graph with its text, evidence and decisions as "
                         "the ExtractDocument of kgspin-interface, for any program that takes extracts in. A run "
                         "that is refused or degraded writes none")
    ap.add_argument("--out", type=Path, default=None,
                    help="output folder (default: ./kgspin-out; <data root>/kgspin-core/<namespace>/outputs when "
                         "a data root is set)")
    ap.add_argument("--max-chars", type=int, default=0, help="truncate for a fast pass")
    ap.add_argument("--flow", default="fan_out_balanced",
                    help="ratified flow to run (fan_out_balanced | fan_out_deep | fan_out_rapid)")
    ap.add_argument("--flow-dir", type=Path, action="append", default=[],
                    help="REQUIRED: the folder holding <flow>.FLOW.yaml (kgspin-blueprint's "
                         "references/flows/); repeatable, searched in the order given")
    ap.add_argument("--log-level", default="default", choices=("default", "verbose"),
                    help="entry attribution: 'verbose' adds one "
                         "ledger record per BOUND and per REFUSED relationship edge, per "
                         "producer, carrying the trigger token, the sentence, the seat "
                         "resolution and the candidates that lost. OFF by default. The "
                         "-output.json is byte-identical either way; only "
                         "-ledger.jsonl grows")
    ap.add_argument("--scenario-dir", type=Path,
                    help="run EVERY *.txt in this directory through the flow in one "
                         "process (models loaded once); each file's stem is its doc id "
                         "and output stem, case kept (re-test curated beds, 2026-09-02)")
    ap.add_argument("--preprocessors", type=Path, default=None,
                    help="a JSON list of DocumentPlugin specs [{name, version}] "
                         "applied to every document BEFORE the flow, through core's "
                         "PreprocessorPipeline and PluginContext factory. Absent = no "
                         "chain, and the output is byte-identical to a run before the flag")
    ap.add_argument("--plugin-cache", type=Path, default=None,
                    help="local plugin cache for --preprocessors "
                         "({cache}/{name}/{version}/plugin.py); absent = the admin-backed default")
    ap.add_argument("--normalizer-record", type=Path, default=None,
                    help="the JSON record of the normalizer that produced "
                         "this document's text {name, version, engine, engine_version, "
                         "config_sha, output_sha, raw_sha}. Checked for shape and against the "
                         "digest of the extracted text, then stamped as `normalizer` in the "
                         "ledger header, the output and any state export. Absent = "
                         "{\"status\": \"unrecorded\"}; the graph is identical either way")
    # T5: an experiment runner's per-run inputs. Each is absent from every other run, which is then byte-identical.
    ap.add_argument("--run-services", type=Path, default=None,
                    help="a JSON object of extra RUN SERVICES, only the keys in RUN_SERVICE_KEYS (the experiment "
                         "slots with their firewall record, the A0 state-export path for select_prose, the A0 "
                         "extract path for agentic_correct); any other key is refused")
    ap.add_argument("--replay", type=Path, default=None,
                    help="recorded LLM replies {\"responses\": {<prompt sha256>: <reply text>}} served as the "
                         "llm_backend; a prompt with no recorded reply FAILS that call (ledgered), nothing invented. The "
                         "file's `provider` and `model` say which LLM the replies are of; --provider and --model do "
                         "when it does not")
    ap.add_argument("--dump-kind", action="append", default=[], metavar="KIND",
                    help="also write the run's <KIND> data (e.g. prose_selection, correction_record) to "
                         "<stem>-<KIND>.json")
    # a LIST OF DOCUMENTS in one process (models loaded once), each document's outputs
    # exactly those of its one-document run. See DOCS_KEYS and _docs_args.
    ap.add_argument("--docs", type=Path, default=None,
                    help="run a LIST of documents in one process, loading the bundle, flow, genre, services "
                         "and models once: a JSON list (or JSONL) of objects, one per document, whose keys are "
                         f"the per-document flags {list(DOCS_KEYS)} (underscored). A key an entry omits "
                         "takes this command line's value. Each document writes exactly the files its "
                         "one-document run (--doc/--path) writes, under its own --out. A document that fails "
                         "is reported and the next one runs; the exit status is non-zero if any failed")
    ap.add_argument("--docs-results", type=Path, default=None,
                    help="with --docs: also write the per-document exit status and wall time here (JSON)")
    args = ap.parse_args(argv)
    try:
        res = _data_root.prepare(_data_root.resolve())
    except _data_root.DataRootError as exc:
        print(f"REFUSING TO START: {exc}", file=sys.stderr)
        return 2
    print(_data_root.log_line(res), file=sys.stderr)
    if args.out is None:
        args.out = default_out(res)
    print(f"kgspin outputs: {args.out}", file=sys.stderr)
    args.data_root_record = _data_root.describe(res)
    if args.doc is None and args.docs is None:
        args.doc = args.path.stem if args.path else DEFAULT_DOC
    if args.docs is not None:
        return _main_docs(args)
    return _main(args)


#: the flags a --docs entry may set (everything else is the process's: the bundle,
#: flow, genre, master data, services and models are loaded once for every document). An entry key is the flag
#: name with underscores; a key not listed here REFUSES the run before any model loads.
DOCS_KEYS = ("doc", "path", "out", "tag", "main_entity", "main_entity_alias", "main_entity_identity",
                  "no_protagonist", "normalizer_record", "max_chars", "document_date", "document_genre")
_DOCS_PATHS = ("path", "out", "normalizer_record")


_DOCUMENT_DATE = re.compile(r"\d{4}(-\d{2}(-\d{2}(T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2}))?)?)?")


def _document_date_refusal(d: Any) -> Optional[str]:
    """Why this document's ``document_date`` is not a date the readers can compare, or None."""
    value = d.document_date
    if value is None:
        return None
    try:
        if not _DOCUMENT_DATE.fullmatch(value):
            raise ValueError(value)
        datetime.fromisoformat(value + "0001-01-01"[len(value):])
    except (TypeError, ValueError):
        return (f"REFUSING TO START: document date {value!r} of {d.doc or d.scenario_dir} is not YYYY, YYYY-MM, "
                "YYYY-MM-DD, or a date and time with its time zone")
    return None


class DocsRefused(ValueError):
    """A --docs manifest that cannot run: refused before any model loads (exit 2)."""


def _docs_entries(path: Path) -> List[Dict[str, Any]]:
    """The entries of a --docs: a JSON list of objects, or JSONL (one object per line)."""
    raw = path.read_text(encoding="utf-8")
    try:
        doc = json.loads(raw)
        entries = doc if isinstance(doc, list) else None
    except json.JSONDecodeError:
        entries = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not entries or not all(isinstance(e, dict) for e in entries):
        raise DocsRefused(f"REFUSING TO START: --docs {path} is not a non-empty list of objects")
    return entries


def _docs_args(args: Any, entries: List[Dict[str, Any]]) -> List[Any]:
    """One argument namespace per entry: this command line's, with the entry's per-document keys set."""
    import copy
    out = []
    for i, entry in enumerate(entries):
        bad = sorted(set(entry) - set(DOCS_KEYS))
        if bad:
            raise DocsRefused(f"REFUSING TO START: --docs entry {i} sets {bad}, which are not per-document "
                             f"flags ({list(DOCS_KEYS)})")
        if "doc" not in entry:
            raise DocsRefused(f"REFUSING TO START: --docs entry {i} names no doc (its id and output stem)")
        d = copy.copy(args)
        d.main_entity_alias = list(args.main_entity_alias)
        for k, v in entry.items():
            if k in _DOCS_PATHS and v is not None:
                v = Path(v)
            elif k == "main_entity_alias":
                v = [str(x) for x in (v or [])]
            setattr(d, k, v)
        d.docs = d.docs_results = None
        out.append(d)
    return out


def _main(args) -> int:
    """The one-document (--doc / --path) and --scenario-dir runs: what ``main`` always did."""
    ctx = _setup(args, [args])
    if isinstance(ctx, int):
        return ctx
    degraded_runs: List[str] = []
    registrant_absent_runs: List[str] = []
    for job in ctx["jobs"]:
        st = _run_doc(ctx, *job)
        if st["rc"] in (2, RUN_RAISED_RC):
            return st["rc"]
        if st["degraded"]:
            degraded_runs.append(job[2])
        if st["registrant_absent"]:
            registrant_absent_runs.append(st["registrant_absent"])
    return _finish(len(ctx["jobs"]), degraded_runs, registrant_absent_runs)


def _main_docs(args) -> int:
    """--docs: every entry's document in this one process, each written exactly as its one-document run.
    A document that refuses, raises, degrades or misses its registrant is reported with the rc its own run would
    have exited with, and the next document runs; the process exits with the most severe of them (5 raised,
    2 refused, 3 degraded, 4 registrant absent; the order a one-document run checks them in)."""
    if args.scenario_dir or args.path or args.normalizer_record is not None:
        print("REFUSING TO START: --docs names its documents itself; it cannot be combined with "
              "--scenario-dir, --path or --normalizer-record (set path / normalizer_record per entry)",
              file=sys.stderr)
        return 2
    try:
        docs = _docs_args(args, _docs_entries(args.docs))
    except (DocsRefused, json.JSONDecodeError, OSError) as exc:
        print(exc if isinstance(exc, DocsRefused) else f"REFUSING TO START: --docs {args.docs}: {exc}",
              file=sys.stderr)
        return 2
    t_setup = time.time()
    ctx = _setup(args, docs)
    if isinstance(ctx, int):
        return ctx
    setup_s = round(time.time() - t_setup, 1)
    degraded_runs: List[str] = []
    registrant_absent_runs: List[str] = []
    results: List[Dict[str, Any]] = []
    for job in ctx["jobs"]:
        d, doc_id = job[0], job[2]
        t0 = time.time()
        try:
            st = _run_doc(ctx, *job)
        except Exception as exc:        # a failure after the flow ran (writing its outputs) is that document's
            import traceback
            traceback.print_exc()
            print(_run_raised_line(doc_id, exc, d.out / f"{doc_id.lower()}{d.tag}-output.json"),
                  file=sys.stderr, flush=True)
            st = {"rc": RUN_RAISED_RC, "degraded": False, "registrant_absent": None}
        rc = st["rc"]
        if rc == 0 and st["degraded"]:
            rc = 3
            degraded_runs.append(doc_id)
        elif rc == 0 and st["registrant_absent"]:
            rc = 4
        if st["registrant_absent"]:
            registrant_absent_runs.append(st["registrant_absent"])
        results.append({"doc": doc_id, "out": str(d.out), "tag": d.tag, "rc": rc,
                        "wall_s": round(time.time() - t0, 1)})
        print(f"[docs] {len(results)}/{len(ctx['jobs'])} {doc_id}: rc={rc}", flush=True)
    rcs = {r["rc"] for r in results}
    final = next((c for c in (RUN_RAISED_RC, 2, 3, 4) if c in rcs), 0)
    if args.docs_results is not None:
        args.docs_results.parent.mkdir(parents=True, exist_ok=True)
        args.docs_results.write_text(json.dumps({"docs": str(args.docs), "setup_s": setup_s,
                                                 "rc": final, "documents": results,
                                                 "data_root": getattr(args, "data_root_record", None)},
                                                indent=1) + "\n")
    _finish(len(ctx["jobs"]), degraded_runs, registrant_absent_runs)
    return final


def _finish(n_jobs: int, degraded_runs: List[str], registrant_absent_runs: List[str]) -> int:
    """The end-of-process report and exit status of a run (degraded = 3, registrant absent = 4)."""
    from kgspin_core.tools.model_loading import load_attempts
    attempts = load_attempts()
    network_loads = [a for a in attempts if a.get("ok") and a.get("network")]
    if network_loads:
        print(f"[preflight] note: {len(network_loads)} model load(s) went to the network "
              f"({', '.join(sorted({a['model'] for a in network_loads}))})", file=sys.stderr)
    if degraded_runs:
        print(f"[DEGRADED] {len(degraded_runs)} of {n_jobs} run(s) degraded "
              f"({', '.join(degraded_runs)}); their output is NOT a measurement. "
              f"Load attempts: {json.dumps(attempts)[:400]}", file=sys.stderr)
        return 3
    if registrant_absent_runs:
        print(f"[REFUSED] {len(registrant_absent_runs)} of {n_jobs} run(s) never "
              f"seated the declared registrant ({', '.join(registrant_absent_runs)}); "
              f"refusal_class={REGISTRANT_ABSENT}, each with its reason_code "
              f"({REGISTRANT_ABSENT_FROM_TEXT} | {REGISTRANT_PRESENT_NOT_SEATED}). "
              f"Their output carries `run_refused` "
              f"and is NOT a measurement.", file=sys.stderr)
        return 4
    return 0


def _setup(args, docs: List[Any]):
    """Everything a run loads once, before its first document: a refusal returns its exit status (int); otherwise
    the context ``_run_doc`` reads, with ``jobs`` = ``(doc args, normalizer record, doc id, text, main entity)``.
    ``docs`` is ``[args]`` for a one-document or --scenario-dir run, one namespace per entry for --docs."""
    for d in docs:
        if refusal := _document_date_refusal(d):
            print(refusal, file=sys.stderr)
            return 2
    run_services, replay_backend = {}, None
    if args.run_services is not None:
        run_services = json.loads(args.run_services.read_text(encoding="utf-8"))
        bad = sorted(set(run_services) - set(RUN_SERVICE_KEYS)) if isinstance(run_services, dict) else ["<not a mapping>"]
        if bad:
            print(f"REFUSING TO START: --run-services keys {bad} are not run services this script passes "
                  f"({list(RUN_SERVICE_KEYS)})", file=sys.stderr)
            return 2
    if args.replay is not None:
        replay_backend = ReplayBackend.from_file(args.replay, args.provider, args.model)

    # a record is refused BY NAME before the extract slot or any
    # model is taken. It names ONE text, so it cannot cover a scenario directory.
    from kgspin_core.provenance.normalizer_record import (
        NormalizerRecordRefused, load_normalizer_record)
    normalizer_records: List[Any] = []
    for d in docs:
        normalizer_record = None
        if d.normalizer_record is not None:
            if d.scenario_dir:
                print("REFUSING TO START: --normalizer-record names one document's text and "
                      "cannot cover --scenario-dir", file=sys.stderr)
                return 2
            try:
                normalizer_record = load_normalizer_record(d.normalizer_record)
            except NormalizerRecordRefused as exc:
                print(_normalizer_refused_line(exc), file=sys.stderr)
                return 2
        normalizer_records.append(normalizer_record)

    # === MACHINE-WIDE EXTRACTION SEMAPHORE (item 0.5) ====
    # memory rule: every lane's extracts enter here; at most
    # KGSPIN_EXTRACT_MAX_CONCURRENT (default 2) run at once on this machine.
    # Waits (logged), never fails; the slot is held until this process exits.
    # ONE pool with the tuner:
    # the queue reads KGSPIN_EXTRACT_SLOT_LANE (else the doc label) and
    # KGSPIN_EXTRACT_SLOT_PRIORITY; a child of a slot holder (a tuner run_extract)
    # is covered and takes no second slot.
    from kgspin_core.tools.extract_slots import acquire_extract_slot
    _slot = acquire_extract_slot(label=str(getattr(docs[0], "doc", "") or getattr(docs[0], "path", "") or ""))  # noqa: F841

    # === AN OMITTED PROTAGONIST IS REFUSED, NOT RUN ===========
    #
    # The pinned-manifest arm (`--doc`) reads `main_entity` from the manifest.
    # The `--path` and `--scenario-dir` arms have no manifest, so `main_entity`
    # is whatever `--main-entity` said — and its default is the empty string.
    #
    # An empty protagonist does NOT fail. It runs, completes, writes a ledger
    # and an output, and produces a graph that is quietly much worse: the
    # registrant is never identified as a candidate, so every declared
    # self-reference ("we", "our", "the Company") resolves onto a synthetic id
    # no admitted entity carries, and the trigger's self-reference subject
    # synthesis — 29 seats on a held-out 10-K — cannot fire at all.
    #
    # MEASURED, 2026-09-08 (this is the whole of the defect): a held-out filing, `discovery_deep`
    # + trigger, core 153e856, financial-v6.3.3, sec_filing genre.
    #
    #     with --main-entity : 99 relationships, 35/87 gold facts, offers 21/59
    #     without            : 85 relationships, 15/87 gold facts, offers  1/59
    #
    # Those two runs are indistinguishable from the outside — same exit code,
    # same handshake, same shaped output — and the second was reported as an
    # ENGINE REGRESSION between two core shas, holding a downstream sprint,
    # until the two shas were re-run side by side and found identical. That is
    # this file's own stated discipline turned on itself: "a sweep must fail at
    # second zero rather than bank a cell that reads like a measurement".
    #
    # So it is refused, and `--no-protagonist` is the way to say a document
    # really has none. An opt-out flag rather than a warning, because the
    # warning would have scrolled past above 300 lines of GLiNER progress bars.
    for d in docs:
        if (d.path or d.scenario_dir) and not d.main_entity and not d.no_protagonist:
            _no_protagonist_refusal()
            return 2
    texts, unreadable = {}, []
    for f in (sorted(args.scenario_dir.glob("*.txt")) if args.scenario_dir else [d.path for d in docs if d.path]):
        try:
            texts[f] = f.read_text(encoding="utf-8-sig")          # a byte-order mark is not part of the text
        except UnicodeDecodeError as exc:
            unreadable.append(f"  {f}: byte {exc.start}")
    if unreadable:
        print("REFUSING TO START: not UTF-8 text; save it as UTF-8 and run again:\n" + "\n".join(unreadable),
              file=sys.stderr)
        return 2
    if args.scenario_dir:
        jobs = [(args, None, f.stem, text, args.main_entity) for f, text in texts.items()]
        if not jobs:
            raise SystemExit(f"no *.txt in {args.scenario_dir}")
    else:
        jobs = []
        for d, normalizer_record in zip(docs, normalizer_records):
            if d.path:
                text, main_entity = texts[d.path], d.main_entity
            else:
                text, main_entity = load_doc(d.doc)
            main_entity = d.main_entity or main_entity
            if d.max_chars:
                text = text[: d.max_chars]
            jobs.append((d, normalizer_record, d.doc, text, main_entity))
    ctx = _load_run_context(args, run_services, replay_backend)
    if isinstance(ctx, int):
        return ctx
    ctx["jobs"], ctx["slot"] = jobs, _slot
    return ctx


def _no_protagonist_refusal() -> None:
    """The refusal of a --path / --scenario-dir run that names no protagonist."""
    print(
        "REFUSING TO START: --path/--scenario-dir was given with no "
        "--main-entity, so this run would have NO PROTAGONIST.\n"
        "  It would not fail. It would complete and write a smaller, worse "
        "graph that reads exactly like a measurement: self-references "
        "resolve onto an id nothing carries, and the trigger's "
        "protagonist-subject synthesis cannot fire (measured on one filing: "
        "35/87 gold facts with the registrant, 15/87 without).\n"
        "  Pass --main-entity '<the registrant>', or --no-protagonist if "
        "this document genuinely has none.",
        file=sys.stderr)


def _load_run_context(args, run_services: Dict[str, Any], replay_backend: Any):
    """The document-independent half of a run, loaded ONCE per process: the bundle, the preprocessing chain, the
    flow, the genre, the master data and stoplist, the lexicon, and the model preflight (which loads the declared
    NER models). A refusal returns its exit status; otherwise the dict ``_run_doc`` reads."""
    # a pre-format-2 artifact is REFUSED at load — before the
    # first document, exit 2. Same discipline as the preflight below: a
    # sweep must fail at second zero rather than bank a cell that a run with NO
    # abbreviations produced and that reads like a measurement.
    from kgspin_core.flow.native_bundle import (MalformedArtifact,
                                                load_native_bundle)
    try:
        bundle = load_native_bundle(args.native)
    except MalformedArtifact as exc:
        print(str(exc), file=sys.stderr)
        return 2
    # cells may be float | {value,lineage} | {table:uri}
    weights = {name: spec.evidence_weights for name, spec in bundle.ontology.items()
               if spec.evidence_weights is not None}
    #: each type's fully-qualified YAML path, for the ledger keys the
    #: calibrator names
    type_paths = {name: spec.key_path for name, spec in bundle.ontology.items()}
    ontology = bundle.ontology.eligibility
    # the OPT-IN preprocessing chain. Resolved before the first
    # document (a spec that does not resolve refuses the run). The
    # specs come from the caller's file; the declared home of a document form's
    # chain is the GENRE (`ingest.plugins`, `build_pipeline_from_genre`) — the bundle `preprocessors` read is removed.
    pipeline = None
    if args.preprocessors:
        from kgspin_core.plugin_fetcher import AdminPluginFetcher
        from kgspin_core.preprocessing import build_pipeline_from_specs
        fetcher = (AdminPluginFetcher(admin_url=None, cache_dir=args.plugin_cache)
                   if args.plugin_cache else None)
        pipeline = build_pipeline_from_specs(
            json.loads(args.preprocessors.read_text()),
            label=f"{bundle.identity.domain}@{bundle.identity.domain_version}", fetcher=fetcher)
        print(f"[preprocessing] chain={[p.name + '@' + p.version for p in pipeline.plugins]}")
    # The flow is read from --flow-dir only (kgspin-blueprint's references/flows/); there is no fallback folder.
    if not args.flow_dir:
        print(f"REFUSING TO START: no --flow-dir. Pass --flow-dir <folder holding {args.flow}.FLOW.yaml> "
              f"(kgspin-blueprint's references/flows/).", file=sys.stderr)
        return 2
    _cand = next((d / f"{args.flow}.FLOW.yaml" for d in args.flow_dir
                  if (d / f"{args.flow}.FLOW.yaml").exists()), None)
    if _cand is None:
        raise SystemExit(f"no flow file for {args.flow!r}: no {args.flow}.FLOW.yaml in --flow-dir "
                         + ", ".join(str(d) for d in args.flow_dir))
    flow = compile_flow_file(_cand)
    refusal = _llm_provider_refusal(args, flow, replay_backend)
    if refusal:
        print(refusal, file=sys.stderr, flush=True)
        return PROVIDER_REFUSED_RC

    # F13 — the genre is a RUNTIME INPUT with a structure, a version and a
    # digest, loaded like the bundle and the flow rather than handed through a
    # service slot as a raw mapping. `MalformedGenre` is refused before the
    # first document, the same discipline `MalformedArtifact` keeps.
    genre = None
    if args.genre:
        from kgspin_core.flow.native_genre import MalformedGenre, load_native_genre
        try:
            genre = load_native_genre(args.genre)
        except MalformedGenre as exc:
            print(str(exc), file=sys.stderr)
            return 2

    # The MASTER-DATA service, loaded with the same discipline as the bundle and
    # the genre: refused before the first document, never degraded into an empty
    # dict. See `_load_master_data`.
    master_data: Dict[str, dict] = {}
    md_dropped: Dict[str, int] = {}
    md_path = None
    if args.master_data:
        # REALPATH (vp-eng MINOR). The path is stamped into the ledger header,
        # which is the field a reader joins two banked cells on. `../stub.json`
        # and a symlink into a sibling checkout are the SAME artifact and must
        # not read as two, and two different artifacts reached through one
        # relative path from two working directories must not read as one.
        # `Path.resolve()` is realpath: symlinks followed, absolute result.
        md_path = args.master_data.resolve()
        try:
            master_data, md_dropped = _load_master_data(md_path, weights)
        except MalformedMasterData as exc:
            print(str(exc), file=sys.stderr)
            return 2
        # A key that is not its own normalization can never match: the step
        # looks records up by `_normalize(surface)`. Such a record is not
        # malformed — it is UNREACHABLE, which reads downstream as master data
        # that had nothing to say about this document. Said out loud, not
        # refused: the key rule belongs to the file's producer, and a runner
        # that refused it would be legislating one.
        from kgspin_core.flow.spine_bindings import _normalize as _norm
        unreachable = [k for k in master_data if _norm(k) != k]
        if unreachable:
            print(f"[master-data] WARNING: {len(unreachable)} of {len(master_data)} key(s) are "
                  f"not their own normalization and can therefore never match "
                  f"(first: {unreachable[:3]}). The key rule is core's `_normalize`.",
                  file=sys.stderr)
        # the records naming a type this
        # bundle cannot calibrate have already been DROPPED by the loader. One
        # warning, before the models load, naming the types and the counts:
        # what was dropped is not visible in the run any other way, and a
        # smaller service that says nothing about being smaller is the failure
        # the header line exists to prevent.
        if md_dropped:
            _n = sum(md_dropped.values())
            print(f"[master-data] WARNING: {_n} record(s) DROPPED — their type is not "
                  f"calibrated by this bundle ({_by_type(md_dropped)}). Bound "
                  f"{len(master_data)} of {len(master_data) + _n}. Left in, each would have "
                  f"raised CalibrationError from the middle of the first document naming its "
                  f"surface, ending the run. This bundle calibrates: "
                  f"{', '.join(sorted(weights))}.", file=sys.stderr)
    md_header = _master_data_header(md_path, master_data, md_dropped)
    print(f"[run] {md_header}")
    # the master version and the stoplist, refused BY NAME before
    # the first document; neither changes a code path when absent.
    from kgspin_core.execution._master_stoplist import MasterStoplistRefused
    from kgspin_core.provenance.master_version import MasterVersionRefused
    try:
        master_version, master_stoplist, _snapshot = _master_inputs(
            args, md_path, master_data, bundle.identity.domain)
    except (MasterVersionRefused, MasterStoplistRefused) as exc:
        print(_master_refused_line(exc), file=sys.stderr)
        return 2
    print(f"[run] master_version: {master_version or 'none'}")
    if master_stoplist is not None:
        print(f"[run] master_stoplist: {master_stoplist.path} (sha256 {master_stoplist.sha256}, "
              f"{master_stoplist.version}, {len(master_stoplist.entries)} entries"
              + (f"; {master_stoplist.pack_disposition}" if master_stoplist.pack_disposition else "")
              + ")")
    #: the master services, bound only when present (absent = the services dict is unchanged)
    master_services: Dict[str, Any] = {}
    if master_version:
        master_services["master_version"] = master_version
    if master_stoplist is not None:
        master_services["master_stoplist"] = master_stoplist
    # the tail penalty's lexicon, refused BY NAME before the first document
    lexicon_services, lex_refusal = _ordinary_lexicon_service(args, bundle)
    if lex_refusal:
        print(lex_refusal, file=sys.stderr)
        return 2
    # the relationship-field data, refused BY NAME before the first document (experimental)
    field_services, fields_refusal = _relationship_fields_service(args, bundle)
    if fields_refusal:
        print(fields_refusal, file=sys.stderr)
        return 2
    lexicon_services = {**lexicon_services, **field_services}

    # PREFLIGHT: every model this flow needs must be resolvable from the
    # local hub cache BEFORE the first document. A sweep that would otherwise
    # produce degraded cells (a rate-limited load read as "no entities") fails
    # at second zero instead, naming what is missing. --allow-model-download
    # opts back into a network fetch for a first-time machine.
    from kgspin_core.tools.model_loading import download_hint, models_for_run, preflight_models
    needed = models_for_run(flow)
    rows = preflight_models(needed)
    for row in rows:
        print(f"[preflight] {row['kind']:<12} {row['name']:<45} "
              f"{'cached' if row['cached'] else 'NOT CACHED'}")
    missing = [r for r in rows if not r["cached"]]
    if missing and not args.allow_model_download:
        for r in missing:
            print(f"[preflight] FAIL {r['kind']} model {r['name']!r}"
                  f"{' at revision ' + r['revision'] if r.get('revision') else ''} is not in the local hub cache.\n"
                  f"            Pre-cache it (`{download_hint(r['name'], r.get('revision'))}`) or pass "
                  f"--allow-model-download to fetch it now. Refusing to start: a model that cannot "
                  f"load produces degraded output that reads like an empty document.",
                  file=sys.stderr)
        return 2

    # PACKAGED-MODEL PREFLIGHT. The flow names its spaCy models (no in-code default) and the bundle says what their
    # labels mean: every one is located, version- and hash-checked and loaded BEFORE the first document. An
    # uninstalled model, a pin mismatch or a malformed label block exits 2 at second zero, naming what is wrong.
    from kgspin_core.execution.ner_models import (NerModelRefusal, fetch_archive, model_sets, needs_archive,
                                                  preload_model_set)
    try:
        checked: set = set()
        for model_set in model_sets(flow, bundle):
            # An installer that records no hash (uv) leaves the load to check the model against a kept copy of the
            # pinned archive; with --allow-model-download that copy is fetched here, and its sha256 checked, first.
            for _m in model_set.models:
                if args.allow_model_download and _m.ref not in checked and needs_archive(_m):
                    print(f"[preflight] ner_model    {_m.ref:<45} fetching the pinned archive "
                          f"to check the installed files against it")
                    fetch_archive(_m)
            for ev in preload_model_set(model_set):
                ref = f"{ev['name']}@{ev['version']}"
                if ref not in checked:
                    print(f"[preflight] ner_model    {ref:<45} {ev['outcome']} ({ev['role']}, "
                          f"{ev['duration_ms']} ms)")
                checked.add(ref)
    except NerModelRefusal as exc:
        print(f"[preflight] FAIL {exc}", file=sys.stderr)
        return 2

    return {"bundle": bundle, "bundle_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(),
            "weights": weights, "type_paths": type_paths, "ontology": ontology,
            "pipeline": pipeline, "flow_path": _cand, "flow": flow, "genre": genre,
            "master_data": master_data, "md_header": md_header, "master_version": master_version,
            "master_stoplist": master_stoplist, "master_services": master_services,
            "lexicon_services": lexicon_services,
            "run_services": run_services, "replay_backend": replay_backend}


def _run_doc(ctx: Dict[str, Any], args: Any, normalizer_record: Any, doc_id: str, text: str,
             main_entity: str) -> Dict[str, Any]:
    """ONE document through the run's flow, its outputs written under ``args.out`` exactly as a one-document run
    writes them (``args`` is the document's namespace). Returns ``{rc, degraded, registrant_absent}``: rc 2 (its
    normalizer record refused) or RUN_RAISED_RC (the flow raised), else 0 with the two failure marks."""
    from kgspin_core.provenance.normalizer_record import NormalizerRecordRefused, normalizer_stamp
    bundle, weights, type_paths, ontology = ctx["bundle"], ctx["weights"], ctx["type_paths"], ctx["ontology"]
    pipeline, _cand, flow, genre = ctx["pipeline"], ctx["flow_path"], ctx["flow"], ctx["genre"]
    master_data, md_header, master_version = ctx["master_data"], ctx["md_header"], ctx["master_version"]
    master_stoplist, master_services = ctx["master_stoplist"], ctx["master_services"]
    lexicon_services = ctx["lexicon_services"]
    run_services, replay_backend = ctx["run_services"], ctx["replay_backend"]
    #: Item 2: a run given a
    #: `--main-entity` whose registrant never became a candidate produced a graph
    #: of the filing WITHOUT its registrant, and used to exit 0 with every other
    #: signal healthy — six fan-out cells of one filing were banked that way. It is a
    #: FAILED run: its output is written (with a `run_refused` marker, so it can
    #: be read) and the process exits non-zero.
    degraded, registrant_absent = False, None
    preprocessing = None
    if pipeline is not None:
        from kgspin_core.preprocessing import build_preprocessor_context
        context = build_preprocessor_context(
            artifact=bundle, main_entity=main_entity, source_document=doc_id,
            document_metadata={"mime_type": "text/plain", "source_url": f"doc:{doc_id}"},
        )
        raw_digest = digest_of_text(text)
        text = pipeline.run_on_bytes(text.encode("utf-8"), context)
        preprocessing = {"plugins": [f"{p.name}@{p.version}" for p in pipeline.plugins],
                         "context_flow": context.flow.model_dump(),
                         "text_digest_before": raw_digest,
                         "text_digest_after": digest_of_text(text)}
    # the record's output_sha must be the digest of the text
    # the flow is about to extract (after --max-chars and --preprocessors).
    try:
        normalizer = normalizer_stamp(normalizer_record, text)
    except NormalizerRecordRefused as exc:
        print(_normalizer_refused_line(exc), file=sys.stderr)
        return {"rc": 2, "degraded": False, "registrant_absent": None}
    started_at, started, cpu = datetime.now(timezone.utc), time.perf_counter(), time.process_time()
    # STATE EXPORT:
    # OFF unless KGSPIN_STATE_EXPORT is set; off, no checkpoint is passed and
    # the run is the run it was before the hook existed.
    _export_kw = {}
    _export_dir = os.environ.get("KGSPIN_STATE_EXPORT", "").strip()
    if _export_dir:
        from kgspin_core.flow import state_export as _SE
        _data_root.make_dir(args.out)
        _xdir = args.out if _export_dir in ("1", "beside") else Path(_export_dir)
        _data_root.make_dir(_xdir)
        _stem = f"{doc_id if args.scenario_dir else doc_id.lower()}{args.tag}"
        _export_services = {"main_entity": main_entity,
                            "main_entity_aliases": list(args.main_entity_alias),
                            "main_entity_identity": args.main_entity_identity or None,
                            "genre": genre, "master_data": master_data,
                            **master_services,
                            "doc_id": (f"scenario:{doc_id}" if args.scenario_dir
                                       else f"edgar:{doc_id.upper()}")}
        # KGSPIN_STATE_EXPORT_BOUNDARY may name several cuts
        # (comma-separated); one cut keeps the legacy `-state.json.gz` name,
        # several write `-state.<boundary>.json.gz` each. A cut this flow does
        # not have is skipped and said. Each export is keyed by the compiled
        # bundle's upstream fields (identity.cut_key).
        _names = []
        for _n in _SE.boundary_names():
            try:
                _SE.boundary_index(flow, _n)
                _names.append(_n)
            except _SE.StateExportError as _exc:
                print(f"[state-export] skipped: {_exc}", file=sys.stderr)
        _paths = ({_names[0]: _xdir / f"{_stem}-state.json.gz"} if len(_names) == 1 else
                  {_n: _xdir / f"{_stem}-state.{_n}.json.gz" for _n in _names})
        _export_kw["checkpoint"] = _SE.checkpoint_writers(
            _paths, flow,
            bundle_identity={"digest": _bundle_digest(bundle), "domain": bundle.identity.domain,
                             "schema_version": bundle.identity.bundle_schema_version},
            services=_export_services,
            doc={"doc": doc_id, "doc_digest": digest_of_text(text),
                 "flow_path": str(_cand), "bundle_path": str(args.native)},
            bundle_data=json.loads(args.native.read_text(encoding="utf-8")))
    _stem_out = args.out / f"{doc_id if args.scenario_dir else doc_id.lower()}{args.tag}-output.json"
    try:
        state = Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
            flow, text, ontology=ontology,
            log_level=args.log_level,
            normalizer_record=normalizer_record,
            **_export_kw,
            services={
                "bundle": bundle,
                # NativeGenre presents `layout_signals` under the same key the
                # spine's genre helpers already read, so those helpers keep ONE
                # reading of the structure rather than gaining a second.
                # D6 reads `evidence_weights.<T>.<family>.normalization` out
                # of the weights themselves (AMENDMENT-2 §5), so there is
                # nothing extra to inject here — the cell travels with the
                # weight it multiplies.
                "calibrator": Calibrator(weights, type_paths=type_paths),
                "main_entity": main_entity,
                # opaque run inputs, passed through (flow/protagonist.py)
                "main_entity_aliases": list(args.main_entity_alias),
                "main_entity_identity": args.main_entity_identity or None,
                "genre": genre,
                # Absent flag -> `{}`, which is falsy, so `ctx.services.get(
                # "master_data") or {}` at the read site behaves exactly as it
                # did when the key was not set at all: the step reports no_op.
                "master_data": master_data,
                # the master version and stoplist, only when given
                **master_services,
                # only when the artifact declares the tail penalty
                **lexicon_services,
                **({"document_time": args.document_date} if args.document_date else {}),
                # T5: absent unless the runner passes them
                **run_services,
                **_llm_services(args, replay_backend),
                # an EXPORTING run records every relation-model
                # window, so a replay before the relation-model step is served
                # them; a run that exports nothing binds none (unchanged path)
                **({RELATION_MODEL_MEMO: RelationModelMemo()} if _export_kw else {}),
                # ... and every entity-model CHUNK, so a
                # text_delta replay re-runs the models only on the chunks an edit touched
                **({ENTITY_MODEL_MEMO: EntityModelMemo()} if _export_kw else {}),
                "doc_id": (f"scenario:{doc_id}" if args.scenario_dir else f"edgar:{doc_id.upper()}"),
            },
        )
    except Exception as exc:
        # a dead run is a FAILED run. The traceback is for the
        # reader; the last line is the refusal a harness greps, and the
        # exit code is the signal one that only reads rc gets.
        _report_run_raised(doc_id, exc, _stem_out)
        return {"rc": RUN_RAISED_RC, "degraded": False, "registrant_absent": None}
    elapsed, cpu = time.perf_counter() - started, time.process_time() - cpu

    _data_root.make_dir(args.out)
    stem = f"{doc_id if args.scenario_dir else doc_id.lower()}{args.tag}"
    # the files of one name are of one run: an earlier run's extract document does not stay beside this run's files
    (args.out / f"{stem}-extract.json").unlink(missing_ok=True)
    ledger = state.signal_ledger()
    # the models that answered, and how they differ from the bundle's tuning record: reported, never a refusal
    models_ran = state.models_ran.records
    model_differences = differences(models_ran, bundle.compile_provenance.tuned_with, flow.name)
    # JSONL, not one JSON blob. A 20k-event ledger from a full 10-K exceeded an
    # 8MB cap and was truncated MID-STRING, producing a file that parsed as
    # nothing — a ledger that cannot be read is not a ledger. One record per
    # line is streamable and cannot be half-written.
    with (args.out / f"{stem}-ledger.jsonl").open("w") as fh:
        attributions = ledger["attributions"]
        # LEDGER CONTRACT 1.3 (F14). The header carries the run's FIVE-PART
        # IDENTITY — doc, bundle, genre, flow, engine — because the whole
        # point of the design note's five-part key is a query: *any change
        # footprints to the documents it touched*. `mint_header` REFUSES a
        # header missing one, so this cannot silently write a 1.2 header
        # with a 1.3 stamp on it.
        #
        # It also keeps the four verbose keys, which record THAT A LEVEL
        # WAS SET at every level: without them "this document produced no
        # attributions" and "this run was never asked for any" are the same
        # empty stream.
        header = mint_header(
            doc=doc_id,
            doc_digest=digest_of_text(text),
            bundle_digest=_bundle_digest(bundle),
            genre_digest=genre_digest(genre),
            flow_id=_flow_id(flow, _cand),
            engine_sha=code_sha(),
            verdicts=len(ledger["verdicts"]),
            events=len(ledger["mechanism_events"]),
            # `master_data` is stamped on EVERY header, both arms, carrying
            # "none" when no service was bound. A key present only on the
            # bound arm would make its absence ambiguous with a ledger
            # written before the flag existed.
            extra={"schema_version": bundle.identity.bundle_schema_version,
                   # beside engine_sha, never instead of it: a tree with no
                   # .git reads engine_sha=unknown
                   "source_digest": source_digest(),
                   "master_data": md_header.split(": ", 1)[1],
                   "log_level": attributions["log_level"],
                   "attribution_cap": attributions["cap"],
                   "attributions": attributions["recorded"],
                   "attributions_dropped": attributions["dropped"],
                   "attributions_truncated_by": attributions["truncated_by"],
                   # (contract §2): which
                   # feature knobs and bundle modes this run had ON, so an
                   # ablation run's ledger is self-describing.
                   "features": feature_states(flow, bundle),
                   # which processed text this graph came from
                   "normalizer": normalizer,
                   "models_ran": models_ran,
                   "model_differences": model_differences,
                   # the master version (omitted when none) and
                   # the stoplist read (omitted when none) — additive keys
                   **({"master_version": master_version} if master_version else {}),
                   **({"master_stoplist": {"path": master_stoplist.path,
                                           "sha256": master_stoplist.sha256,
                                           "version": master_stoplist.version,
                                           **({"disposition": master_stoplist.pack_disposition}
                                              if master_stoplist.pack_disposition else {})}}
                      if master_stoplist is not None else {})},
        )
        fh.write(json.dumps(header, allow_nan=False) + "\n")
        for oid, arr in ledger["marker_arrays"].items():
            fh.write(json.dumps({"_record": "markers", "object_id": oid, "markers": arr}, allow_nan=False) + "\n")
        for oid, v in ledger["verdicts"].items():
            fh.write(json.dumps({"_record": "verdict", "object_id": oid, "verdict": v}, allow_nan=False) + "\n")
        for e in ledger["mechanism_events"]:
            fh.write(json.dumps({"_record": "event", **e}, allow_nan=False) + "\n")
        # the decision records' dependent-events lists, by the address each
        # decision_payload's chain_digest names
        for key, chain in (ledger.get("decision_chains") or {}).items():
            fh.write(json.dumps({"_record": "decision_chain", "sha256": key, "chain": chain},
                                allow_nan=False) + "\n")
        # The per-step budget (executor trace): one record per step, so a
        # perf cell reads its numbers off the same file as everything else.
        for t in state.ledger:
            if isinstance(t, dict) and "elapsed_ms" in t:
                fh.write(json.dumps({"_record": "step", **t}, allow_nan=False) + "\n")
        # ENTRY ATTRIBUTION, last: the stream is empty at default level, so
        # a default-level ledger is byte-identical to one written before
        # this sprint except for the four header keys above.
        for a in attributions["records"]:
            fh.write(json.dumps({"_record": "attribution", **a}, allow_nan=False) + "\n")
        # PART 5, after everything else (R10 completion): what the
        # silent / count-only mechanisms withheld, one record per (step, mechanism). Last,
        # so every line above is exactly the line an engine before the amendment wrote;
        # the parity judge admits this class only with --allow-suppression-record.
        for r in ledger.get("suppression_records") or ():
            fh.write(json.dumps({"_record": "suppression_record", **r}, allow_nan=False) + "\n")
    # F13's HANDSHAKE, printed from the SAME header the ledger carries — a
    # handshake computed separately could agree with nothing.
    print(f"[handshake] {handshake_line(header)}")
    strong_core = strong_core_metrics(state, main_entity)
    aliases = aliases_of(state.get("entity_candidate"))
    source = {k: v for k, v in (("published", args.document_date), ("genre", args.document_genre)) if v}
    output = {
        # which models made this graph (and that a machine did), travelling with the graph
        "provenance": {"models_ran": models_ran,
                       "model_differences": model_differences,
                       "automated_extraction": True,
                       # omitted when the run has no master version
                       **({"master_version": master_version} if master_version else {})},
        "step_budget_s": {t["step"]: round(t["elapsed_ms"] / 1000.0, 2)
                          for t in state.ledger if isinstance(t, dict) and "elapsed_ms" in t},
        "strong_core": strong_core,
        "doc": doc_id, "bundle": f"native-{bundle.identity.bundle_schema_version or 'v6.3'}",
        "bundle_path": str(args.native),
        # the hash of the bundle FILE; the ledger's bundle_digest is of the bundle without the compiler's notes
        "bundle_sha256": ctx["bundle_sha256"],
        "flow": args.flow, "flow_path": str(_cand),
        "flow_sha256": hashlib.sha256(_cand.read_bytes()).hexdigest()[:16],
        "normalizer": normalizer,
        "main_entity": main_entity, "chars": len(text),
        # what the caller says of the document, as given; what was not given is not here
        **({"document": source} if source else {}),
        "started_at": started_at.isoformat(), "finished_at": (started_at + timedelta(seconds=elapsed)).isoformat(),
        "elapsed_s": round(elapsed, 3), "cpu_s": round(cpu, 3),
        "candidates": len(state.objects),
        "admitted_entities": [
            {**shown(o), "span": o.attributes.get("span"),
             # the identity an edge's endpoint names, so a reader maps an edge back to the
             # admitted surface instead of the id's normalized key
             "object_id": o.object_id,
             "verdict": o.verdict.state_label if o.verdict else None,
             # the entity's other spellings in this document (document_name_matching). Absent when it has none.
             **({"aliases": aliases[o.object_id]} if o.object_id in aliases else {}),
             # input offsets of the entity's sentence and,
             # inside it, of its surface. Absent when not placed.
             **({"evidence_offsets": o.attributes["evidence_offsets"]}
                if o.attributes.get("evidence_offsets") else {}),
             # the admitting event and the fields it read
             **({"rule_provenance": o.attributes["rule_provenance"]}
                if o.attributes.get("rule_provenance") else {}),
             # source-link ADR decisions 2/8: the LinkDecision summary and its
             # sidecar payload (mention occurrences in input offsets)
             **{k: o.attributes[k] for k in ("decision", "decision_payload")
                if o.attributes.get(k)}}
            for o in state.get("admitted_entity")
        ],
        "relationships": state.get("admitted_relationship"),
        "mechanism_events": len(ledger["mechanism_events"]),
    }
    # the protagonist's output fields (flow/protagonist.py `stamp`), and
    # the run-level resolution event, so a placeholder anchor is visible here.
    _prot = next((o for o in state.get("admitted_entity")
                  if o.attributes.get("is_protagonist")), None)
    _res = next((e for e in ledger["mechanism_events"]
                 if e["mechanism"] == "protagonist_resolution"), None)
    output["protagonist"] = {
        "resolution": (_res or {}).get("inputs", {}).get("reason_code"),
        "admitted": _prot is not None,
        **({k: _prot.attributes.get(k) for k in
            ("surface", "protagonist", "placeholder", "identity", "protagonist_aliases")}
           | {"object_id": _prot.object_id} if _prot is not None else {}),
    }
    # allow_nan=False: a non-finite float anywhere in a producer record is a
    # DEFECT that fails the write loudly, never a silently-written Infinity.
    if preprocessing is not None:     # absent key when no chain: plain runs unchanged
        output["preprocessing"] = preprocessing
    if main_entity and not strong_core["protagonist_found_as_candidate"]:
        output["run_refused"] = registrant_refusal(
            text, main_entity, args.main_entity_alias,
            self_reference=bundle.protagonist.self_reference or ())
        registrant_absent = f"{doc_id}:{output['run_refused']['reason_code']}"
    # a run whose detectors degraded is a FAILED run, not a zero
    # measurement. Said in its output and per document here, and the process fails at the end, so a
    # sweep cannot bank an empty cell that a model outage produced.
    # keyed on the FAMILY STATE the engine
    # emits (`family_state: DEGRADED`, one summary per family), never on the
    # removed `degraded` input the per-chunk refusal did not carry.
    from kgspin_core.execution._family_liveness import degraded_events
    degraded = [e["reason"] for e in degraded_events(ledger["mechanism_events"])]
    if degraded:
        output["run_degraded"] = degraded
    (args.out / f"{stem}-output.json").write_text(json.dumps(output, indent=1, allow_nan=False))
    # EXPERIMENTAL: the mentions record, its own file (never part of the graph), only when the bundle switches it on
    if getattr(state, "mentions_record", None) is not None:
        (args.out / f"{stem}-mentions.json").write_text(
            json.dumps(state.mentions_record, indent=1, allow_nan=False, ensure_ascii=False))
    for kind in args.dump_kind:
        rows = list(state.get(kind)) if state.has(kind) else []
        (args.out / f"{stem}-{kind}.json").write_text(json.dumps(rows, indent=1, default=str))
    print(f"{doc_id}: {len(text)} chars, {elapsed:.1f}s, {len(state.objects)} candidates, "
          f"{len(output['admitted_entities'])} admitted, {len(output['relationships'])} rels, "
          f"{output['mechanism_events']} events -> {args.out}")
    print(f"{doc_id}: {difference_line(model_differences)}")
    if args.log_level != "default":
        _a = ledger["attributions"]
        print(f"[log-level={args.log_level}] {_a['recorded']} attribution record(s), "
              f"{_a['dropped']} dropped against a cap of {_a['cap']} record(s) / "
              f"{_a['byte_budget']} bytes"
              + (f"; TRUNCATED BY {_a['truncated_by']}" if _a["truncated_by"] else ""))
    for reason in degraded:
        print(f"[DEGRADED] {doc_id}: {reason}", file=sys.stderr)
    if args.extract_document and not degraded and not registrant_absent:
        path = args.out / f"{stem}-extract.json"
        try:
            path.write_text(extract_document(
                state, doc_id=doc_id, text=text, triple=run_triple(header), bundle=bundle,
                master_version=master_version,
                # a year or a month names no day, and none is made up
                document_time=args.document_date if len(args.document_date or "") >= 10 else None,
            ).model_dump_json(indent=1), encoding="utf-8")
        except Exception as exc:
            _report_run_raised(doc_id, exc, path)
            return {"rc": RUN_RAISED_RC, "degraded": False, "registrant_absent": None}

    return {"rc": 0, "degraded": bool(degraded), "registrant_absent": registrant_absent}


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
