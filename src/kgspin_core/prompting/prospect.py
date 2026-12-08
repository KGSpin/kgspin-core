"""The ``prospect`` task: one extracted relation in, search queries out.

An agent reads a relation seed (its endpoints, their types, the predicate, the
sentence it came from and its date window), the bundle's definitions of that
predicate and those types, the target corpus's record and, when given, the
TARGET domain's types and relationships, and writes the searches that find
documents about the relation. Choosing specific terms that loom is a judgement
call, so it is the agent's; this module only supplies the inputs and holds the
reply to its contract.

It renders through THE renderer (:func:`kgspin_core.prompting.render.render`)
with the ONE template's ``prospect`` sections; nothing here carries prompt text.

The target corpus is a caller's record: a name and a description (from a genre
record, :func:`target_from_genre`) plus the toggles that corpus sets, e.g.
``include_relation_phrase``. The engine names no corpus and branches on none.

:func:`parse_prospect_reply` REFUSES a reply that breaks the contract, naming
the field: a malformed reply reads downstream as searches nobody wrote.
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

from kgspin_core.prompting import blocks
from kgspin_core.prompting.fields import PromptFields
from kgspin_core.prompting.render import RenderedPrompt, render
from kgspin_core.prompting.schemas import PROSPECT_KEYS, PROSPECT_QUERY_KEYS, SPECIFICITY
from kgspin_core.prompting.slots import PromptRefused, validate_toggles
from kgspin_core.prompting.templates import Template

__all__ = ["ProspectSeed", "ProspectTarget", "ProspectQuery", "ProspectReply", "ProspectReplyRefused",
           "PROSPECT_TOGGLES", "target_from_genre", "target_domain_block", "prospect_values",
           "render_prospect", "parse_prospect_reply"]

#: The toggles a target corpus's record may set.
PROSPECT_TOGGLES = frozenset({"max_queries", "prefer_named_endpoints", "include_relation_phrase"})


class ProspectReplyRefused(PromptRefused):
    """A prospect reply broke its contract; the message names the field."""


def _iso(value: Any, where: str) -> _dt.date:
    try:
        return _dt.date.fromisoformat(str(value))
    except (TypeError, ValueError) as exc:
        raise PromptRefused(f"{where} must be an ISO date YYYY-MM-DD, got {value!r}") from exc


@dataclass(frozen=True)
class ProspectSeed:
    """One extracted relation, as the prospect task reads it."""

    subject: str
    subject_type: str
    predicate: str
    object: str
    object_type: str
    evidence: str
    window_start: str
    window_end: str

    def __post_init__(self) -> None:
        missing = [k for k in self.__dataclass_fields__ if not str(getattr(self, k) or "").strip()]
        if missing:
            raise PromptRefused(f"a prospect seed needs {missing}; a seed missing them cannot be "
                                f"searched for honestly")
        start, end = _iso(self.window_start, "window_start"), _iso(self.window_end, "window_end")
        if start > end:
            raise PromptRefused(f"a prospect seed's window starts after it ends "
                                f"({self.window_start} > {self.window_end})")


@dataclass(frozen=True)
class ProspectTarget:
    """The corpus a search is written for: its record's name and description,
    and the toggles that corpus sets (its caller's configuration)."""

    corpus: str
    description: str
    toggles: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [k for k in ("corpus", "description") if not str(getattr(self, k) or "").strip()]
        if missing:
            raise PromptRefused(f"a prospect target needs {missing} (from its genre record)")
        unknown = sorted(set(self.toggles) - PROSPECT_TOGGLES)
        if unknown:
            raise PromptRefused(f"a prospect target may set only {sorted(PROSPECT_TOGGLES)}; got {unknown}")
        validate_toggles(self.toggles, where=f"prospect target {self.corpus!r}")


def target_from_genre(genre: Any, *, toggles: Optional[Mapping[str, Any]] = None,
                      corpus: Optional[str] = None) -> ProspectTarget:
    """A :class:`ProspectTarget` from a genre record (a
    :class:`~kgspin_core.flow.native_genre.NativeGenre` or its mapping):
    ``identity.name`` and ``identity.description``. ``corpus`` names the target
    when the caller's corpus name differs from the genre's; ``toggles`` are the
    caller's settings for that corpus. A record without them REFUSES by name."""
    raw = genre.as_service() if hasattr(genre, "as_service") else genre
    identity = (raw or {}).get("identity") if isinstance(raw, Mapping) else None
    if not isinstance(identity, Mapping):
        raise PromptRefused("the genre record has no identity block (identity.name, identity.description)")
    name, description = str(identity.get("name") or ""), str(identity.get("description") or "")
    missing = [f"identity.{k}" for k, v in (("name", name), ("description", description)) if not v.strip()]
    if missing:
        raise PromptRefused(f"the genre record declares no {missing}")
    return ProspectTarget(corpus=corpus or name, description=description.strip(), toggles=dict(toggles or {}))


def target_domain_block(target: PromptFields, *, definitions: bool = True) -> str:
    """The target domain's types and relationships, in the shared block formats."""
    return ("Entity types:\n" + blocks.type_definitions_block(target, definitions=definitions)
            + "\nRelationships:\n" + blocks.relationship_definitions_block(target))


def prospect_values(seed: ProspectSeed, target: ProspectTarget,
                    target_fields: Optional[PromptFields] = None, *, type_definitions: bool = True) -> Dict[str, str]:
    """The per-call slots of one prospect prompt."""
    return {"subject": seed.subject, "subject_type": seed.subject_type, "predicate": seed.predicate,
            "object": seed.object, "object_type": seed.object_type, "seed_evidence": seed.evidence,
            "window_start": seed.window_start, "window_end": seed.window_end,
            "target_corpus": target.corpus, "target_corpus_description": target.description,
            "target_domain_block": (target_domain_block(target_fields, definitions=type_definitions)
                                    if target_fields is not None else "")}


def render_prospect(template: Template, fields: PromptFields, seed: ProspectSeed, target: ProspectTarget,
                    *, target_fields: Optional[PromptFields] = None,
                    toggles: Optional[Mapping[str, Any]] = None) -> RenderedPrompt:
    """Render the ``prospect`` task. Toggles apply in order: the task's
    defaults, the target corpus's, then ``toggles``."""
    merged = {**dict(target.toggles), **dict(toggles or {})}
    return render(template, fields, task="prospect", toggles=merged or None,
                  values=prospect_values(seed, target, target_fields,
                                         type_definitions=merged.get("type_definitions") is not False))


@dataclass(frozen=True)
class ProspectQuery:
    text: str
    rationale: str
    terms: Tuple[str, ...]
    window_start: str
    window_end: str
    target_corpus: str
    specificity: str

    def to_dict(self) -> Dict[str, Any]:
        return {"text": self.text, "rationale": self.rationale, "terms": list(self.terms),
                "window": {"start": self.window_start, "end": self.window_end},
                "target_corpus": self.target_corpus, "specificity": self.specificity}


@dataclass(frozen=True)
class ProspectReply:
    queries: Tuple[ProspectQuery, ...]
    skip: bool
    skip_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {"queries": [q.to_dict() for q in self.queries], "skip": self.skip, "skip_reason": self.skip_reason}


def _refuse(message: str) -> ProspectReplyRefused:
    return ProspectReplyRefused(f"prospect reply refused: {message}")


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _refuse(f"{where} must be non-empty text, got {value!r}")
    return value.strip()


def parse_prospect_reply(reply: Any, *, seed: ProspectSeed, target: ProspectTarget,
                         max_queries: int) -> ProspectReply:
    """Hold a model's reply to the prospect contract, or REFUSE naming the field.

    ``reply`` is the reply text (JSON) or its parsed object. A skip carries a
    reason and no queries; otherwise 1..``max_queries`` queries, each with its
    text, rationale, terms, a window inside the seed's window, the target
    corpus's name exactly, and a specificity of ``named`` or ``category``.
    Keys beyond the contract are ignored.
    """
    if isinstance(reply, str):
        try:
            doc = json.loads(reply)
        except ValueError as exc:
            raise _refuse(f"not JSON ({exc})") from exc
    else:
        doc = reply
    if not isinstance(doc, Mapping):
        raise _refuse(f"must be one JSON object, got {type(doc).__name__}")
    missing = [k for k in PROSPECT_KEYS if k not in doc]
    if missing:
        raise _refuse(f"missing {missing}")
    skip, reason, raw_queries = doc["skip"], doc["skip_reason"], doc["queries"]
    if not isinstance(skip, bool):
        raise _refuse(f"skip must be true or false, got {skip!r}")
    if not isinstance(reason, str):
        raise _refuse(f"skip_reason must be text, got {reason!r}")
    if not isinstance(raw_queries, list):
        raise _refuse(f"queries must be a list, got {type(raw_queries).__name__}")
    if skip:
        if raw_queries:
            raise _refuse(f"skip is true but {len(raw_queries)} queries were returned")
        return ProspectReply(queries=(), skip=True, skip_reason=_text(reason, "skip_reason (with skip true)"))
    if not raw_queries:
        raise _refuse("skip is false and no queries were returned")
    if len(raw_queries) > max_queries:
        raise _refuse(f"{len(raw_queries)} queries returned; max_queries is {max_queries}")
    lo, hi = _dt.date.fromisoformat(seed.window_start), _dt.date.fromisoformat(seed.window_end)
    queries = []
    for n, q in enumerate(raw_queries):
        at = f"queries[{n}]"
        if not isinstance(q, Mapping):
            raise _refuse(f"{at} must be an object")
        missing = [k for k in PROSPECT_QUERY_KEYS if k not in q]
        if missing:
            raise _refuse(f"{at} missing {missing}")
        terms = q["terms"]
        if not isinstance(terms, list) or not terms or not all(isinstance(t, str) and t.strip() for t in terms):
            raise _refuse(f"{at}.terms must be a non-empty list of non-empty text, got {terms!r}")
        window = q["window"]
        if not isinstance(window, Mapping) or "start" not in window or "end" not in window:
            raise _refuse(f"{at}.window must be {{start, end}}, got {window!r}")
        try:
            start = _iso(window["start"], f"{at}.window.start")
            end = _iso(window["end"], f"{at}.window.end")
        except PromptRefused as exc:
            raise _refuse(str(exc)) from exc
        if not (lo <= start <= end <= hi):
            raise _refuse(f"{at}.window {window['start']}..{window['end']} is not inside the seed's "
                          f"window {seed.window_start}..{seed.window_end}")
        if q["target_corpus"] != target.corpus:
            raise _refuse(f"{at}.target_corpus {q['target_corpus']!r} is not the target {target.corpus!r}")
        if q["specificity"] not in SPECIFICITY:
            raise _refuse(f"{at}.specificity must be one of {list(SPECIFICITY)}, got {q['specificity']!r}")
        queries.append(ProspectQuery(text=_text(q["text"], f"{at}.text"),
                                     rationale=_text(q["rationale"], f"{at}.rationale"),
                                     terms=tuple(t.strip() for t in terms), window_start=start.isoformat(),
                                     window_end=end.isoformat(), target_corpus=target.corpus,
                                     specificity=q["specificity"]))
    if reason.strip():
        raise _refuse(f"skip is false but skip_reason is set ({reason!r})")
    return ProspectReply(queries=tuple(queries), skip=False, skip_reason="")
