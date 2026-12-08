"""Output-schema compliance of an extraction reply — the refusal / repair seam.

A model that does not follow the output structure the
prompt stated (the D-2 finding: a deepseek arm returned no parseable ``updated_entity_map``
on any of 29 chunks and zero relationships) used to yield an empty extraction that read
downstream like a document with nothing in it. This module decides, from the reply text and
the STRUCTURE THE PROMPT STATED (never a model-specific rule), whether a reply complies; the
engine (``flow/agentic_bindings._run_pass``) then makes ONE repair attempt with the template's
``schema_repair`` section and, when that fails too, ledgers a refusal with a reason code from
the closed roster :data:`kgspin_core.capabilities.vocabularies.OUTPUT_SCHEMA_REASON_CODES`.

A key is STATED when it is one of the parser's core keys (``entities``, ``relationships``,
``updated_entity_map``) and the stated structure shows it as a non-empty list — so an
entities-only pass (``"relationships": []``) does not state relationships, and a prompt that
asked for no entity map does not state one. ``unlisted_relations`` (open world) is never stated:
it is an extra the model may have nothing for. The CALLER decides which stated keys are REQUIRED
(the engine requires none of an inline flow template, whose own words decide what a pass returns).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from kgspin_core.capabilities.vocabularies import REPLY_KEYS_MISSING, REPLY_NOT_A_JSON_OBJECT

__all__ = ["CORE_KEYS", "Violation", "required_keys", "check_reply"]

#: The top-level keys a stated structure can make required (the parser's core contract).
CORE_KEYS: Tuple[str, ...] = ("entities", "relationships", "updated_entity_map")


@dataclass(frozen=True)
class Violation:
    """What a reply got wrong: a reason code and the required keys it did not carry."""

    code: str
    missing: Tuple[str, ...]


def required_keys(stated_schema: Optional[str]) -> Tuple[str, ...]:
    """The core keys the stated structure (a JSON document) shows as non-empty lists, in
    :data:`CORE_KEYS` order; ``()`` when no structure was stated or it is not a mapping."""
    if not stated_schema:
        return ()
    try:
        doc = json.loads(stated_schema)
    except (TypeError, ValueError):
        return ()
    if not isinstance(doc, dict):
        return ()
    return tuple(k for k in CORE_KEYS if isinstance(doc.get(k), list) and doc[k])


def _top_level_object(text: str) -> Optional[dict]:
    from kgspin_core.execution._agentic_helpers import clean_json
    raw = clean_json(text or "")
    try:
        doc: Any = json.loads(raw)
    except (TypeError, ValueError):
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            doc = json.loads(m.group(0)) if m else None
        except (TypeError, ValueError):
            doc = None
    return doc if isinstance(doc, dict) else None


def check_reply(text: str, required: Tuple[str, ...],
                stated: Optional[Tuple[str, ...]] = None) -> Optional[Violation]:
    """``None`` when the reply is one JSON object carrying every ``required`` key (each a
    list); else the :class:`Violation`.

    The reply is read the way the engine's parser reads it (fenced JSON cleaned, else the
    first ``{...}`` span). A reply that is not one JSON object always violates, and its
    ``missing`` names the ``stated`` keys (default: ``required``) — what the repair restates.
    """
    doc = _top_level_object(text)
    if doc is None:
        return Violation(REPLY_NOT_A_JSON_OBJECT, tuple(stated if stated is not None else required))
    missing = tuple(k for k in required if not isinstance(doc.get(k), list))
    return Violation(REPLY_KEYS_MISSING, missing) if missing else None
