"""The agentic producer's hook for relationship fields (EXPERIMENTAL): the request, the answer's parsing, its checks.

An agentic producer (a language model) fills the same entries the deterministic readers write: the same
``RelationshipFieldEntry`` shape, with ``by`` naming the producer. This module builds the request for one stating
sentence, parses the producer's answer and checks it before anything is written. It calls no model itself: a
producer is any callable ``request -> answer text``, handed in by the caller.

THE CHECKS (every answer, before anything is written; none of them touches an edge):

1. A field the bundle does not declare for the relationship is dropped (``undeclared``).
2. ``raw`` must occur in the edge's own located sentence, exactly once; its span comes from that location, never from
   the producer (``raw_not_in_sentence``, ``raw_ambiguous``).
3. ``value`` must have the field's shape (the interface's value shapes); otherwise the entry is kept ``unparsed``
   with its raw text (``kept_unparsed``). A ``version`` or ``title`` value not written inside ``raw`` is kept the same
   way.
4. An edge with no located sentence gets no request and no field (``sentence_unlocated``).
5. An answer that is not JSON of the declared shape writes nothing (``answer_malformed``).

THE ENTRY POINT, to run over the lorem passages (no model is called unless a backend is named)::

    python -m kgspin_core.relationship_fields.agentic --outputs <lorem run folder> \\
        --bundle <lorem.compiled.json> --relationship-fields-data <dir> \\
        [--backend <name> --model <id>] [--write <folder>]

It reads every ``<doc>-output.json`` under ``--outputs`` (a deterministic lorem run, so both paths read the same
sentences), builds one request per admitted edge of a predicate that declares fields, and, with ``--backend``, asks
that backend (``kgspin_core.agents.backends.create_backend``) and checks its answers. Without ``--backend`` it prints
the requests and stops (a dry run).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from kgspin_interface.relationship_fields import (
    FIELD_NAMES, FIELD_VALUE_SHAPES, REL_FIELDS_SCHEMA_REF, RelationshipFieldEntry)

from kgspin_core.relationship_fields.data import FieldsData
from kgspin_core.relationship_fields.fillers import StatingSentence

__all__ = ["REQUEST_FORMAT", "PROMPT_KEYS", "build_request", "render_prompt", "parse_answer", "fill_with_producer",
           "AgenticResult", "main"]

REQUEST_FORMAT = "kgspin.rel_fields.request.v0-experimental"

#: the keys the request text needs from the data file's ``agentic_prompt`` block
PROMPT_KEYS = ("instruction", "field_guide", "answer_shape", "rules")


def _prompt(prompt: Mapping[str, Any]) -> Mapping[str, Any]:
    missing = [k for k in PROMPT_KEYS if not prompt.get(k)]
    if missing:
        raise ValueError(f"the field data's agentic_prompt has no {missing}: the request text is data, never written "
                         "here")
    return prompt


def build_request(sentence: StatingSentence, *, subject: str, obj: str, declared: Sequence[str],
                  prompt: Mapping[str, Any]) -> Dict[str, Any]:
    """The request for one stating sentence: the edge, the sentence, the declared fields with their guide, the
    answer shape and the rules the answer is checked against. ``prompt`` is the data file's ``agentic_prompt``."""
    p = _prompt(prompt)
    fields = [f for f in FIELD_NAMES if f in set(declared)]
    return {
        "format": REQUEST_FORMAT, "schema_ref": REL_FIELDS_SCHEMA_REF,
        "relationship": {"subject": subject, "predicate": sentence.predicate, "object": obj},
        "sentence": sentence.text,
        "fields": {f: p["field_guide"][f] for f in fields},
        "answer_shape": p["answer_shape"],
        "rules": list(p["rules"]),
    }


def render_prompt(request: Mapping[str, Any], prompt: Mapping[str, Any]) -> str:
    """The request as one prompt text: the data's instruction, then the request JSON."""
    return str(_prompt(prompt)["instruction"]).rstrip() + "\n" + json.dumps(request, indent=1, ensure_ascii=False)


@dataclass
class AgenticResult:
    entries: List[RelationshipFieldEntry] = field(default_factory=list)
    dropped: Dict[str, int] = field(default_factory=dict)

    def drop(self, why: str) -> None:
        self.dropped[why] = self.dropped.get(why, 0) + 1


def _shaped(field_name: str, value: Any) -> bool:
    try:
        FIELD_VALUE_SHAPES[field_name].validate_python(value)
        return True
    except ValueError:
        return False


def parse_answer(answer: str, sentence: StatingSentence, *, declared: Mapping[str, bool], by: str) -> AgenticResult:
    """The checked entries of one answer (module docstring, checks 1-3 and 5). ``declared``: field -> experimental
    marker for the relationship; ``by``: the producer's name, written on every entry."""
    result = AgenticResult()
    try:
        items = json.loads(answer).get("fields")
        if not isinstance(items, list):
            raise ValueError("no `fields` list")
    except (ValueError, AttributeError):
        result.drop("answer_malformed")
        return result
    for item in items:
        if not isinstance(item, Mapping) or not isinstance(item.get("raw"), str) or not item.get("raw"):
            result.drop("answer_malformed")
            continue
        name, raw = str(item.get("field")), item["raw"]
        if name not in declared:
            result.drop("undeclared")
            continue
        at = sentence.text.find(raw)
        if at < 0:
            result.drop("raw_not_in_sentence")
            continue
        if sentence.text.find(raw, at + 1) >= 0:
            result.drop("raw_ambiguous")
            continue
        value = item.get("value")
        base = {"field": name, "raw": raw, "by": by, "experimental": declared[name],
                "span": {"char_start": sentence.start + at, "char_end": sentence.start + at + len(raw)}}
        try:
            if value is None or not _shaped(name, value):
                raise ValueError("shape")
            entry = RelationshipFieldEntry.model_validate({**base, "value": value, "status": "parsed"})
        except ValueError:
            entry = RelationshipFieldEntry.model_validate({**base, "status": "unparsed"})
            result.drop("kept_unparsed")
        if entry in result.entries:
            continue
        result.entries.append(entry)
    result.entries.sort(key=RelationshipFieldEntry.sort_key)
    return result


Producer = Callable[[Mapping[str, Any]], str]


def fill_with_producer(sentence: Optional[StatingSentence], *, subject: str, obj: str,
                       declared: Mapping[str, bool], producer: Producer, by: str,
                       prompt: Mapping[str, Any]) -> AgenticResult:
    """One edge through a producer: no located sentence, no request (check 4); else the request, the answer, the
    checks."""
    if sentence is None or not declared:
        result = AgenticResult()
        if declared:
            result.drop("sentence_unlocated")
        return result
    request = build_request(sentence, subject=subject, obj=obj, declared=list(declared), prompt=prompt)
    return parse_answer(producer(request), sentence, declared=declared, by=by)


def backend_producer(backend: str, prompt: Mapping[str, Any], **kwargs: Any) -> Producer:
    """A producer over one of core's model backends. Calling it calls the model: never used by the tests."""
    from kgspin_core.agents.backends import create_backend
    model = create_backend(backend, **kwargs)

    def produce(request: Mapping[str, Any]) -> str:
        reply = model.complete(render_prompt(request, prompt))
        return str(getattr(reply, "text", reply))
    return produce


def _rows(outputs: Path) -> List[tuple]:
    out = []
    for path in sorted(outputs.rglob("*-output.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        text_path = path.parent.parent / "in" / (path.name[:-len("-output.json")] + ".txt")
        record = text_path.read_text(encoding="utf-8") if text_path.is_file() else None
        for rel in doc.get("relationships") or ():
            out.append((path.name[:-len("-output.json")], rel, record))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    from kgspin_core.flow.native_bundle import load_native_bundle
    from kgspin_core.relationship_fields.declared import declared_fields
    from kgspin_core.relationship_fields.stamp import stating_sentence

    ap = argparse.ArgumentParser(prog="python -m kgspin_core.relationship_fields.agentic",
                                 description="Relationship fields through an agentic producer (experimental).")
    ap.add_argument("--outputs", type=Path, required=True, help="a lorem run's folder (its batch-*/in and out)")
    ap.add_argument("--bundle", type=Path, required=True, help="the compiled bundle the run used")
    ap.add_argument("--relationship-fields-data", type=Path, required=True,
                    help="the relationship-field data directory (its agentic_prompt block is the request text)")
    ap.add_argument("--backend", default=None, help="a core model backend; omitted = a dry run (requests only)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--by", default=None, help="the producer name written on each entry (default backend/model)")
    ap.add_argument("--write", type=Path, default=None, help="write each document's entries as JSON here")
    a = ap.parse_args(argv)
    declared = declared_fields(load_native_bundle(a.bundle))
    prompt = FieldsData.load(a.relationship_fields_data).prompt
    producer = (backend_producer(a.backend, prompt, **({"model": a.model} if a.model else {}))
                if a.backend else None)
    by = a.by or f"{a.backend}/{a.model or 'default'}"
    written: Dict[str, List[Dict[str, Any]]] = {}
    for doc, rel, record in _rows(a.outputs):
        fields = declared.get(str(rel.get("predicate")))
        if not fields:
            continue
        sentence = stating_sentence(rel, record) if record is not None else None
        if producer is None:
            if sentence is not None:
                request = build_request(sentence, subject=rel["subject"], obj=rel["object"],
                                        declared=list(fields), prompt=prompt)
                print(json.dumps({"doc": doc, "request": request}, ensure_ascii=False))
            continue
        result = fill_with_producer(sentence, subject=rel["subject"], obj=rel["object"], declared=fields,
                                    producer=producer, by=by, prompt=prompt)
        written.setdefault(doc, []).append({"subject": rel["subject"], "predicate": rel["predicate"],
                                            "object": rel["object"], "dropped": result.dropped,
                                            "fields": [e.model_dump(mode="json") for e in result.entries]})
    if a.write and written:
        a.write.mkdir(parents=True, exist_ok=True)
        for doc, rows in written.items():
            (a.write / f"{doc}-agentic-fields.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
