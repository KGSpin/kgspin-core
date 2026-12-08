"""LEDGER CONTRACT 1.3 — the five-part identity, and inputs instead of prose.

row **F14**. Two obligations, both stated as
code here rather than as a convention a writer is trusted to follow:

1. **The header carries the run's identity, all five fields.**
   ``doc_digest, bundle_digest, genre_digest, flow_id, engine_sha``. The
   design note calls this the five-part key, and its purpose is a query: *any
   change footprints to the documents it touched*. A header missing one field
   answers that query with a smaller, confident number — so a missing field is
   a REFUSAL here, never a ``None``.

2. **A mechanism event that consumed a bundle or a policy input says which
   input, and what value it used.** ``bundle_key`` (a domain artifact key path)
   or ``policy_key`` (a flow step's ``policy`` entry) plus ``value_used``.
   Before 1.3 a threshold reached the ledger inside the ``reason`` prose —
   *"floor is 3"* — which reads perfectly and cannot be joined, filtered or
   diffed. A tuning run asking "which documents did the COMPANY floor move?" had to
   parse English.

WHY A VERSION, AND WHY REFUSING IS THE POINT
--------------------------------------------
``CONTRACT_VERSION`` is stamped on every header. A reader constructed for one
version REFUSES a ledger written to another rather than parsing it best-effort:
a 1.2 reader that skipped the fields it did not know would report a 1.3 run's
numbers as if they were 1.2's, which is the failure family this whole contract
exists to prevent. The refusal is symmetric and both directions are tested
(AC-3): a 1.2 reader refuses a 1.3 header, and a 1.3 reader refuses a header
missing any identity field.

**This module is core's.** A consumer's own
``entry_attribution/ledger_contract.py`` is a DIFFERENT contract with its own
version line (``ea-ledger-contract/*``) describing the RECORD KINDS that package
indexes; it is not edited here and its 1.2/1.3 readers keep working on
the ledgers they were built for; adopting 1.3 there is that
package's own change. The two version strings are deliberately namespaced
(``kgspin-ledger/`` vs ``ea-ledger-contract/``) so nothing can mistake one for
the other.

DATA CLASSIFICATION (vp-security, on the spec)
----------------------------------------------
* the four digests and ``flow_id`` / ``engine_sha`` — **non-sensitive**: they
  are hashes and identifiers of ARTIFACTS and CODE, not of content. The
  ``doc_digest`` is a one-way hash of the document and is the only field
  derived from customer text; it carries no recoverable content.
* ``value_used`` — **customer-owned configuration**: the domain artifact's own
  tokens and thresholds, or a flow step's declared policy value. Never document
  text. Sites that would otherwise put a matched SURFACE in ``value_used`` put
  it in the event's existing ``reason``/``surface`` fields, which the run's
  verbosity level already bounds.
* artifact signing and ledger tamper-evidence are a security follow-on
  (``SEC-ARTIFACT-SIGNING``), NOT this contract: a digest states identity, it
  does not attest authorship.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping, Optional

__all__ = [
    "CONTRACT_VERSION",
    "CONTRACT_1_2",
    "CONTRACT_1_3",
    "IDENTITY_FIELDS",
    "INPUT_PROVENANCE_KEYS",
    "LedgerContractDrift",
    "LedgerReader",
    "digest_of_text",
    "digest_of_mapping",
    "mint_header",
    "validate_header",
    "input_provenance",
    "READS_KEY",
    "read_keys",
]

#: The shape this module writes and reads.
#:
#: ``1.3`` (2026-09-07, SPEC-feature-parity-v632 F14) — the header gained the
#: five identity fields and mechanism events gained structured
#: ``bundle_key``/``policy_key`` + ``value_used``. The bump is REQUIRED rather
#: than conventional: at 1.2 the identity fields do not exist, so a 1.2 reader
#: handed a 1.3 ledger would answer every provenance question with "absent"
#: while parsing cleanly.
#:
#: ``1.4`` (2026-10-10, read-key instrumentation)
#: — mechanism events gain the DECLARED field ``inputs.reads``: the extra
#: bundle fields a decision consulted beside its one home, each a
#: ``{bundle_key, value_used}`` (see :data:`READS_KEY`). Bumped rather than added
#: as an implicit optional ("explicit beats an implicit optional"): a 1.3 reader
#: that read only the top-level key would report a decision's reads as the
#: subset it recognised. The header shape is unchanged from 1.3.
CONTRACT_VERSION = "kgspin-ledger/1.4"

#: The shape before ``inputs.reads``. Kept as a REAL reader, because ledgers of
#: record written at 1.3 (every run before 2026-10-10) must stay readable by name.
CONTRACT_1_3 = "kgspin-ledger/1.3"

#: The shape core wrote BEFORE this sprint: ``doc``, ``verdicts``, ``events``
#: and (at verbose) the five attribution keys. Named so the 1.2 reader in this
#: module is the real thing rather than a mock written for its own test.
CONTRACT_1_2 = "kgspin-ledger/1.2"

#: The five-part key. ORDER IS THE DESIGN NOTE'S ORDER and is kept so a header
#: reads the same everywhere it is printed.
IDENTITY_FIELDS: tuple = (
    "doc_digest", "bundle_digest", "genre_digest", "flow_id", "engine_sha",
)

#: The keys that make an event's input provenance STRUCTURED. Exactly one of
#: the two key fields is used per event: ``bundle_key`` for a domain artifact
#: key path (``ontology.COMPANY.confidence_floor``), ``policy_key`` for a flow
#: step's policy entry (``scan_relationship_signals.policy.window_tokens``).
INPUT_PROVENANCE_KEYS: tuple = ("bundle_key", "policy_key", "value_used")

#: Header keys a 1.2 ledger carries. A 1.3 header is a SUPERSET, which is why
#: the version stamp — not the key set — is what tells the two apart.
_HEADER_1_2: tuple = ("doc", "verdicts", "events")


class LedgerContractDrift(ValueError):
    """A ledger record does not match the contract the reader was built for.

    Raised rather than defaulted, everywhere. The whole value of a versioned
    contract is that a reader which cannot understand a file says so instead of
    reporting the subset it recognises as the whole.
    """


def digest_of_text(text: str) -> str:
    """sha256 of a document's text. One-way; the header carries no content."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def digest_of_mapping(data: Optional[Mapping[str, Any]]) -> str:
    """sha256 over canonical JSON — the shared canonical-JSON digest formula, verbatim.

    ``None`` (no genre declared, no artifact supplied) digests to the empty
    string rather than to the digest of ``{}``: "there was no genre" and "the
    genre was empty" are different runs and a reader must be able to tell them
    apart. The five-part key is still complete — the field is present and its
    value states absence.
    """
    if data is None:
        return ""
    canonical = json.dumps(dict(data), sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def input_provenance(*, bundle_key: Optional[str] = None,
                     policy_key: Optional[str] = None,
                     value_used: Any = None) -> dict:
    """The structured-input fields for one mechanism event.

    Exactly one of ``bundle_key`` / ``policy_key`` — an input is either the
    domain's or the pipeline's, never both, because the placement rule
    (SPEC §A) gives every field exactly one home and a value claiming two homes
    is the conflict that rule exists to refuse.
    """
    if (bundle_key is None) == (policy_key is None):
        raise LedgerContractDrift(
            "an event's structured input names exactly one of bundle_key "
            "(the domain artifact's key path) or policy_key (a flow step's "
            "policy entry). Naming both would claim one value has two homes, "
            "which the placement rule refuses; naming neither leaves the "
            "threshold in the prose, which is what contract 1.3 replaces."
        )
    out: dict = {"value_used": value_used}
    if bundle_key is not None:
        out["bundle_key"] = str(bundle_key)
    else:
        out["policy_key"] = str(policy_key)
    return out


#: The key an event's ``inputs`` carries its ADDITIONAL bundle reads under
#: (read-key instrumentation).
#:
#: ``input_provenance`` gives an event ONE home, and that rule stays: the
#: top-level ``bundle_key`` is the leaf whose CONTENT decided the event. But a
#: decision often consults more than one TUNABLE field — the licensing window
#: refuses on ``inversion_cues`` only because ``enabled`` armed it and only
#: inside ``cue_window_tokens`` — and a field the decision consulted but the
#: event does not name is a field the exercise gate cannot see (rubric v22: 63
#: candidates reported INSTRUMENT-BLIND-SUSPECT for exactly that reason). So the
#: other reads travel beside the home, each with its own ``value_used``, on the
#: SAME record: the record's outcome is the outcome of the decision the field
#: took part in, which is what makes a read ``fired`` or only ``entered``.
#:
#: Stamped ONLY where the value participates in a conditional or a computation
#: that can alter output — never at a getter.
READS_KEY = "reads"


def read_keys(*pairs: Any) -> dict:
    """``{"reads": [{"bundle_key": k, "value_used": v}, ...]}`` for an event.

    ``pairs`` are ``(bundle_key, value_used)`` tuples; a ``None`` key is
    skipped so a caller can pass a read that did not happen on this branch.
    Returns ``{}`` when nothing is left — an event with no extra read carries
    no empty list.
    """
    reads = [{"bundle_key": str(k), "value_used": v} for k, v in pairs if k]
    return {READS_KEY: reads} if reads else {}


def mint_header(
    *,
    doc: str,
    doc_digest: str,
    bundle_digest: str,
    genre_digest: str,
    flow_id: str,
    engine_sha: str,
    verdicts: int,
    events: int,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Build a header at the current contract (1.4; the header shape is 1.3's). Validated before it is returned.

    Every identity field is REQUIRED as a keyword, so a caller cannot forget
    one — and :func:`validate_header` then refuses an empty ``flow_id`` or
    ``engine_sha`` for the same reason. ``genre_digest`` is the one field
    allowed to be the empty string: a run with no genre declared is a real run,
    and ``""`` states that, where absence of the key would only hide it.
    """
    header = {
        "_record": "header",
        "contract": CONTRACT_VERSION,
        "doc": doc,
        "doc_digest": doc_digest,
        "bundle_digest": bundle_digest,
        "genre_digest": genre_digest,
        "flow_id": flow_id,
        "engine_sha": engine_sha,
        "verdicts": int(verdicts),
        "events": int(events),
    }
    header.update(dict(extra or {}))
    validate_header(header)
    return header


def validate_header(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """Refuse a header that is not a complete contract-1.3 header."""
    return LedgerReader(CONTRACT_VERSION).header(record)


def handshake_line(header: Mapping[str, Any]) -> str:
    """The one-line run identity, in the order the design note prints it.

    F13's acceptance signal. Printed by the entrypoint and asserted by the ACTS
    probes, from the SAME header the ledger carries — a handshake computed
    separately could agree with nothing.
    """
    return (
        f"schema_version={header.get('schema_version', '')} "
        f"bundle_digest={header.get('bundle_digest', '')} "
        f"genre_digest={header.get('genre_digest', '')} "
        f"flow_id={header.get('flow_id', '')} "
        f"engine_sha={header.get('engine_sha', '')}"
    )


class LedgerReader:
    """A reader built for ONE contract version, which refuses every other.

    Constructed with the version the CALLER understands, not with the version
    of the file: that is what makes the refusal meaningful. A reader that took
    the file's own word for it would understand everything and check nothing.
    """

    def __init__(self, version: str = CONTRACT_VERSION) -> None:
        if version not in (CONTRACT_VERSION, CONTRACT_1_3, CONTRACT_1_2):
            raise LedgerContractDrift(
                f"no reader exists for {version!r}; this module implements "
                f"{CONTRACT_1_2!r}, {CONTRACT_1_3!r} and {CONTRACT_VERSION!r}"
            )
        self.version = version

    # -- the header -------------------------------------------------------
    def header(self, record: Mapping[str, Any]) -> Mapping[str, Any]:
        if not isinstance(record, Mapping):
            raise LedgerContractDrift(
                f"a ledger header is a mapping; got {type(record).__name__}"
            )
        if record.get("_record") != "header":
            raise LedgerContractDrift(
                f"expected the header record, got _record="
                f"{record.get('_record')!r}"
            )
        declared = record.get("contract", CONTRACT_1_2)
        if declared != self.version:
            raise LedgerContractDrift(
                f"this reader is built for {self.version!r} and the ledger "
                f"declares {declared!r}. Refusing rather than parsing: a "
                f"reader that skipped the fields it does not know would report "
                f"the subset it recognises as the whole run, and the numbers "
                f"would look right."
            )
        missing = [k for k in _HEADER_1_2 if k not in record]
        if self.version in (CONTRACT_VERSION, CONTRACT_1_3):
            missing += [k for k in IDENTITY_FIELDS if k not in record]
        if missing:
            raise LedgerContractDrift(
                f"header is missing {missing!r} for contract {self.version!r}. "
                f"The five-part identity exists to make a change footprint to "
                f"the documents it touched; a header short one field answers "
                f"that query with a smaller, confident number."
            )
        if self.version in (CONTRACT_VERSION, CONTRACT_1_3):
            for field in ("doc_digest", "bundle_digest", "flow_id", "engine_sha"):
                if not str(record.get(field) or "").strip():
                    raise LedgerContractDrift(
                        f"header field {field!r} is empty. Only genre_digest "
                        f"may be empty, and it means 'no genre was declared' — "
                        f"a statement, not an omission."
                    )
        return record

    # -- events -----------------------------------------------------------
    def event(self, record: Mapping[str, Any]) -> Mapping[str, Any]:
        """Assert one mechanism-event record against this contract.

        At 1.3, an event whose ``inputs`` name a ``bundle_key`` or a
        ``policy_key`` must also carry ``value_used`` — a key with no value is
        a citation without a quotation. At 1.4 each ``inputs.reads`` entry obeys
        the same rule, and ``reads`` is a list.
        """
        inputs = record.get("inputs") or {}
        if not isinstance(inputs, Mapping):
            raise LedgerContractDrift(
                f"event {record.get('mechanism')!r} carries non-mapping inputs"
            )
        if self.version not in (CONTRACT_VERSION, CONTRACT_1_3):
            return record
        keyed = [k for k in ("bundle_key", "policy_key") if k in inputs]
        if len(keyed) > 1:
            raise LedgerContractDrift(
                f"event {record.get('mechanism')!r} names both bundle_key and "
                f"policy_key; the placement rule gives every field one home"
            )
        if keyed and "value_used" not in inputs:
            raise LedgerContractDrift(
                f"event {record.get('mechanism')!r} names {keyed[0]}="
                f"{inputs[keyed[0]]!r} but no value_used. Contract 1.3 makes "
                f"thresholds INPUTS rather than prose; a key with no value is "
                f"a citation without a quotation."
            )
        if self.version == CONTRACT_1_3:
            return record
        if READS_KEY in inputs and not isinstance(inputs[READS_KEY], list):
            raise LedgerContractDrift(
                f"event {record.get('mechanism')!r} carries {READS_KEY!r} that is "
                f"not a list; contract 1.4 declares it a list of reads"
            )
        for read in inputs.get(READS_KEY) or ():
            if (not isinstance(read, Mapping) or not read.get("bundle_key")
                    or "value_used" not in read):
                raise LedgerContractDrift(
                    f"event {record.get('mechanism')!r} carries a {READS_KEY!r} "
                    f"entry {read!r} that is not a bundle_key with its "
                    f"value_used; an extra read follows the same rule as the "
                    f"event's own key"
                )
        return record

    def records(self, records: Iterable[Mapping[str, Any]]) -> list:
        """Validate a whole ledger: the header first, then every event."""
        out = []
        seen_header = False
        for record in records:
            if record.get("_record") == "header":
                self.header(record)
                seen_header = True
            elif record.get("_record") == "event":
                self.event(record)
            out.append(record)
        if not seen_header:
            raise LedgerContractDrift(
                "the ledger carries no header record, so nothing states which "
                "contract it was written to, which document it is about, or "
                "which artifacts produced it"
            )
        return out
