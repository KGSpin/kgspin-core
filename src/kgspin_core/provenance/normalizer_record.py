"""The NORMALIZER STAMP: which processed text a graph or a state export came from.

Core extracts only
processed text. The raw → text step (a named, versioned normalizer) runs in the
acquisition layer, which hands core a NORMALIZER RECORD beside the text:

    {"name", "version", "engine", "engine_version",
     "config_sha", "output_sha", "raw_sha"}            -- every value a string

Core does not interpret the fields. It checks only their SHAPE (a JSON object,
every required key present, every required value a non-empty string) and one
fact it can see for itself: ``output_sha`` is the sha256 (lowercase hex, over
the UTF-8 bytes; :func:`digest_of_text`) of the text core actually extracted.
Core keeps NO list of allowed names, versions or engines: which normalizers
exist is the acquisition layer's registry, never core's.

The stamp is ``{"status": "recorded", **record}`` when a record is given and
``{"status": "unrecorded"}`` when none is (never fabricated). Every refusal is a
:class:`NormalizerRecordRefused` carrying a ``code`` and the offending ``field``:

* ``normalizer_record_malformed``     -- not a JSON object; a required key
  missing; a required value not a non-empty string; an unreadable file;
* ``normalizer_output_sha_mismatch``  -- ``output_sha`` is not the digest of the
  extracted text (the text and the record disagree);
* ``normalizer_resume_mismatch``      -- a resume was handed a record other than
  the one its state export carries.

This module imports nothing outside the standard library and
:mod:`kgspin_core.provenance.ledger_contract`: a caller hands it a JSON path or
a plain mapping, never a type from the acquisition layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from kgspin_core.provenance.ledger_contract import digest_of_text

__all__ = [
    "NORMALIZER_RECORD_KEYS", "NormalizerRecordRefused",
    "NORMALIZER_RECORD_MALFORMED", "NORMALIZER_OUTPUT_SHA_MISMATCH",
    "NORMALIZER_RESUME_MISMATCH", "RECORDED", "UNRECORDED",
    "load_normalizer_record", "normalizer_stamp", "unrecorded", "carry_on_resume",
]

#: the record's required keys, in the order the stamp writes them
NORMALIZER_RECORD_KEYS = ("name", "version", "engine", "engine_version",
                          "config_sha", "output_sha", "raw_sha")

NORMALIZER_RECORD_MALFORMED = "normalizer_record_malformed"
NORMALIZER_OUTPUT_SHA_MISMATCH = "normalizer_output_sha_mismatch"
NORMALIZER_RESUME_MISMATCH = "normalizer_resume_mismatch"

RECORDED = "recorded"
UNRECORDED = "unrecorded"

RecordInput = Union[str, Path, Mapping[str, Any], None]


class NormalizerRecordRefused(ValueError):
    """A normalizer record core will not stamp, by ``code`` and ``field``."""

    def __init__(self, code: str, field: str, detail: str) -> None:
        self.code = code
        self.field = field
        self.detail = detail
        super().__init__(f"{code}: field {field!r}: {detail}")


def unrecorded() -> Dict[str, str]:
    """The stamp of a run handed no record. A value, not an absence."""
    return {"status": UNRECORDED}


def load_normalizer_record(record: RecordInput) -> Optional[Dict[str, Any]]:
    """The record as a plain dict, structurally validated; ``None`` for ``None``.

    ``record`` is a path to a JSON file or a mapping. Keys beyond the required
    ones are carried unchanged and not read (the record is the acquisition
    layer's; an additive field there needs no change here)."""
    if record is None:
        return None
    if isinstance(record, (str, Path)):
        try:
            record = json.loads(Path(record).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise NormalizerRecordRefused(
                NORMALIZER_RECORD_MALFORMED, "(file)",
                f"cannot read a JSON record from {str(record)!r}: {exc}") from None
    if not isinstance(record, Mapping):
        raise NormalizerRecordRefused(
            NORMALIZER_RECORD_MALFORMED, "(record)",
            f"a normalizer record is a JSON object, not a {type(record).__name__}")
    if "status" in record:
        raise NormalizerRecordRefused(
            NORMALIZER_RECORD_MALFORMED, "status",
            "'status' is written by the stamp, never by the record")
    for key in NORMALIZER_RECORD_KEYS:
        if key not in record:
            raise NormalizerRecordRefused(
                NORMALIZER_RECORD_MALFORMED, key, "required key missing")
        value = record[key]
        if not isinstance(value, str) or not value:
            raise NormalizerRecordRefused(
                NORMALIZER_RECORD_MALFORMED, key,
                f"must be a non-empty string, got {type(value).__name__} {value!r}")
    try:
        json.dumps(dict(record), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise NormalizerRecordRefused(
            NORMALIZER_RECORD_MALFORMED, "(record)",
            f"the record is not plain JSON: {exc}") from None
    return {**{k: record[k] for k in NORMALIZER_RECORD_KEYS},
            **{k: v for k, v in record.items() if k not in NORMALIZER_RECORD_KEYS}}


def normalizer_stamp(record: RecordInput, text: Any) -> Dict[str, Any]:
    """The header stamp for ``text`` extracted under ``record``.

    No record -> ``{"status": "unrecorded"}``. A record whose ``output_sha`` is
    not the digest of ``text`` is refused: the text and the record disagree."""
    rec = load_normalizer_record(record)
    if rec is None:
        return unrecorded()
    if not isinstance(text, str):
        raise NormalizerRecordRefused(
            NORMALIZER_OUTPUT_SHA_MISMATCH, "output_sha",
            f"the document is a {type(text).__name__}, not text; a record's output_sha "
            f"names a text")
    actual = digest_of_text(text)
    if rec["output_sha"] != actual:
        raise NormalizerRecordRefused(
            NORMALIZER_OUTPUT_SHA_MISMATCH, "output_sha",
            f"the record says {rec['output_sha']!r} and the text core extracted digests "
            f"to {actual!r} (sha256, lowercase hex, UTF-8): the text and the record disagree")
    return {"status": RECORDED, **rec}


def carry_on_resume(exported: Optional[Mapping[str, Any]],
                    record: RecordInput = None) -> Dict[str, Any]:
    """The stamp a resume carries: the export's, unchanged.

    ``exported`` is the export's ``identity.normalizer`` (absent on an export
    written before the stamp existed, which reads as unrecorded). A ``record``
    handed to the resume must be the one the export carries, or it is refused;
    an unrecorded export accepts no record (core cannot verify it after the fact)."""
    carried = dict(exported) if exported else unrecorded()
    rec = load_normalizer_record(record)
    if rec is None:
        return carried
    given = {"status": RECORDED, **rec}
    if given != carried:
        differ = (["status"] if carried.get("status") != RECORDED else
                  [k for k in sorted(set(given) | set(carried)) if given.get(k) != carried.get(k)])
        raise NormalizerRecordRefused(
            NORMALIZER_RESUME_MISMATCH, ",".join(differ),
            f"the state export carries normalizer {_label(carried)} and the resume was "
            f"handed {_label(given)}; a resume continues the export's text, never another")
    return carried


def _label(stamp: Mapping[str, Any]) -> str:
    if stamp.get("status") != RECORDED:
        return f"status={stamp.get('status')!r}"
    return (f"{stamp.get('name')}@{stamp.get('version')} via "
            f"{stamp.get('engine')}@{stamp.get('engine_version')} "
            f"(config_sha {str(stamp.get('config_sha'))[:12]}, "
            f"output_sha {str(stamp.get('output_sha'))[:12]}, "
            f"raw_sha {str(stamp.get('raw_sha'))[:12]})")
