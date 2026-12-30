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
4. A value must be the sentence's own, read from its own ``raw``. ``raw`` may not hold both the subject's and the
   object's names: it is the phrase that writes the value, never the whole stated relationship
   (``raw_holds_the_relationship``). A ``when`` value's every date (year, month and day) and an ``amount``'s number
   and currency must be ones the deterministic readers (``fillers.discover_when``, ``fillers.discover_amount``) read
   from the sentence inside ``raw``'s span; a date may be written at a coarser precision than the one read, never a
   finer one (``value_not_in_raw``).
5. An edge with no located sentence gets no request and no field (``sentence_unlocated``). The sentence is the one the
   deterministic step located for the edge (``stamp.stating_sentence``: the whole layout sentence the edge was formed
   in, never its evidence quote, which is cut at a fixed length), read from that run's record (the
   ``relationship_fields`` event's ``sentence_span``); an edge the record gives no sentence gets no request.
6. An answer that is not JSON of the declared shape writes nothing (``answer_malformed``). The answer is read the way
   the engine's other agentic replies are read (``kgspin_core.prompting.compliance``: fenced JSON cleaned, else the
   first ``{...}`` span), so a model that writes words around its JSON is still read.

THE ENTRY POINT, to run over the lorem passages (no model is called unless a backend is named)::

    python -m kgspin_core.relationship_fields.agentic --outputs <lorem run folder> \\
        --bundle <lorem.compiled.json> --relationship-fields-data <dir> \\
        [--backend <name> --model <id> --backend-options <JSON>] [--write <folder>]

It reads every ``<doc>-output.json`` under ``--outputs`` (a deterministic lorem run, so both paths read the same
sentences) with the run record beside it (``<doc>-ledger.jsonl``, which names each edge's stating sentence), builds one
request per admitted edge of a predicate that declares fields, and, with ``--backend``, asks
that backend (``kgspin_core.agents.backends.create_backend``) and checks its answers. ``--backend-options`` is a JSON
object handed to the backend's constructor as it is (for an OpenAI-compatible router: ``base_url``, ``api_key_env``,
``provider_routing``). Without ``--backend`` it prints the requests and stops (a dry run).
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

from kgspin_core.execution._agentic_helpers import reply_object
from kgspin_core.relationship_fields.data import FieldsData
from kgspin_core.relationship_fields.fillers import StatingSentence, discover_amount, discover_when

__all__ = ["REQUEST_FORMAT", "PROMPT_KEYS", "build_request", "render_prompt", "parse_answer", "fill_with_producer",
           "AgenticResult", "located_sentences", "run_outputs", "main"]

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


def _dates(value: Mapping[str, Any]) -> List[str]:
    return [str(v) for v in value.values() if isinstance(v, str)]


def unsupported(name: str, value: Any, at: int, raw: str, sentence: StatingSentence, data: FieldsData
                ) -> Optional[str]:
    """Check 4 for one shaped value whose ``raw`` stands at sentence offset ``at``: the reason it is dropped, or
    ``None``."""
    start, end = sentence.start + at, sentence.start + at + len(raw)
    if all(span is not None and span[0] >= start and span[1] <= end for span in (sentence.subject, sentence.object)):
        return "raw_holds_the_relationship"

    def inside(c: Any) -> bool:
        return c.value is not None and c.start >= at and c.end <= at + len(raw)
    if name == "when":
        read = [d for c in discover_when(sentence.text, data) if inside(c) for d in _dates(c.value)]
        if not all(any(r == d or r.startswith(d + "-") for r in read) for d in _dates(value)):
            return "value_not_in_raw"
    elif name == "amount":
        if not any(c.value.get("value") == value.get("value") and c.value.get("currency") == value.get("currency")
                   for c in discover_amount(sentence.text, data) if inside(c)):
            return "value_not_in_raw"
    return None


def parse_answer(answer: str, sentence: StatingSentence, *, declared: Mapping[str, bool], by: str,
                 data: FieldsData) -> AgenticResult:
    """The checked entries of one answer (module docstring, checks 1-4 and 6). ``declared``: field -> experimental
    marker for the relationship; ``by``: the producer's name, written on every entry; ``data``: the field data whose
    readers check a value against its ``raw``."""
    result = AgenticResult()
    doc = reply_object(answer)
    items = doc.get("fields") if doc is not None else None
    if not isinstance(items, list):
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
        shaped = value is not None and _shaped(name, value)
        why = unsupported(name, value, at, raw, sentence, data) if shaped else None
        if why is not None:
            result.drop(why)
            continue
        try:
            if not shaped:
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
                       prompt: Mapping[str, Any], data: FieldsData) -> AgenticResult:
    """One edge through a producer: no located sentence, no request (check 5); else the request, the answer, the
    checks."""
    if sentence is None or not declared:
        result = AgenticResult()
        if declared:
            result.drop("sentence_unlocated")
        return result
    request = build_request(sentence, subject=subject, obj=obj, declared=list(declared), prompt=prompt)
    return parse_answer(producer(request), sentence, declared=declared, by=by, data=data)


def backend_producer(backend: str, prompt: Mapping[str, Any], **kwargs: Any) -> Producer:
    """A producer over one of core's model backends. Calling it calls the model: never used by the tests."""
    from kgspin_core.agents.backends import create_backend
    model = create_backend(backend, **kwargs)

    def produce(request: Mapping[str, Any]) -> str:
        reply = model.complete(render_prompt(request, prompt))
        return str(getattr(reply, "text", reply))
    return produce


def located_sentences(ledger: Path) -> Dict[tuple, Optional[List[int]]]:
    """``(predicate, subject, object) -> sentence_span`` (document offsets) of every edge the deterministic step read,
    from its run record; ``None`` for an edge it located no sentence for. An edge the record does not name is absent."""
    out: Dict[tuple, Optional[List[int]]] = {}
    if not ledger.is_file():
        return out
    with ledger.open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            inputs = event.get("inputs") or {}
            if event.get("mechanism") != "relationship_fields" or "predicate" not in inputs:
                continue
            key = (inputs.get("predicate"), inputs.get("subject"), inputs.get("object"))
            out[key] = inputs.get("sentence_span") if event.get("reason_code") == "fields_read" else None
    return out


def _rows(outputs: Path) -> List[tuple]:
    out = []
    for path in sorted(outputs.rglob("*-output.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        name = path.name[:-len("-output.json")]
        text_path = path.parent.parent / "in" / (name + ".txt")
        record = text_path.read_text(encoding="utf-8") if text_path.is_file() else None
        spans = located_sentences(path.with_name(name + "-ledger.jsonl"))
        for rel in doc.get("relationships") or ():
            out.append((name, rel, record, spans.get((rel.get("predicate"), rel.get("subject"), rel.get("object")))))
    return out


def run_outputs(outputs: Path, *, declared: Mapping[str, Mapping[str, bool]], data: FieldsData,
                producer: Optional[Producer], by: str) -> tuple:
    """``(requests, written)`` over a deterministic run's folder: every request built (one per admitted edge of a
    predicate that declares fields and whose stating sentence the run located), and, with a ``producer``, each
    document's checked entries per edge."""
    from kgspin_core.relationship_fields.stamp import sentence_of_span

    prompt = data.prompt
    requests: List[Dict[str, Any]] = []
    written: Dict[str, List[Dict[str, Any]]] = {}
    for doc, rel, record, span in _rows(outputs):
        fields = declared.get(str(rel.get("predicate")))
        if not fields:
            continue
        sentence = sentence_of_span(rel, record, span) if record is not None else None
        if sentence is not None:
            requests.append({"doc": doc, "request": build_request(
                sentence, subject=rel["subject"], obj=rel["object"], declared=list(fields), prompt=prompt)})
        if producer is None:
            continue
        result = fill_with_producer(sentence, subject=rel["subject"], obj=rel["object"], declared=fields,
                                    producer=producer, by=by, prompt=prompt, data=data)
        written.setdefault(doc, []).append({"subject": rel["subject"], "predicate": rel["predicate"],
                                            "object": rel["object"], "dropped": result.dropped,
                                            "fields": [e.model_dump(mode="json") for e in result.entries]})
    return requests, written


def main(argv: Optional[Sequence[str]] = None) -> int:
    from kgspin_core.flow.native_bundle import load_native_bundle
    from kgspin_core.relationship_fields.declared import declared_fields

    ap = argparse.ArgumentParser(prog="python -m kgspin_core.relationship_fields.agentic",
                                 description="Relationship fields through an agentic producer (experimental).")
    ap.add_argument("--outputs", type=Path, required=True,
                    help="a deterministic lorem run's folder (its batch-*/in and out, with each document's ledger)")
    ap.add_argument("--bundle", type=Path, required=True, help="the compiled bundle the run used")
    ap.add_argument("--relationship-fields-data", type=Path, required=True,
                    help="the relationship-field data directory (its agentic_prompt block is the request text)")
    ap.add_argument("--backend", default=None, help="a core model backend; omitted = a dry run (requests only)")
    ap.add_argument("--model", default=None, help="the backend's model id; required with --backend")
    ap.add_argument("--backend-options", type=json.loads, default={},
                    help="a JSON object passed to the backend's constructor (e.g. base_url, api_key_env, "
                         "provider_routing)")
    ap.add_argument("--by", default=None, help="the producer name written on each entry (default backend/model)")
    ap.add_argument("--write", type=Path, default=None, help="write each document's entries as JSON here")
    a = ap.parse_args(argv)
    if a.backend and not a.model:
        ap.error("--backend needs --model: no backend has a model of its own")
    declared = declared_fields(load_native_bundle(a.bundle))
    data = FieldsData.load(a.relationship_fields_data)
    producer = (backend_producer(a.backend, data.prompt, **{**a.backend_options, "model": a.model})
                if a.backend else None)
    requests, written = run_outputs(a.outputs, declared=declared, data=data, producer=producer,
                                    by=a.by or f"{a.backend}/{a.model}")
    if producer is None:
        for request in requests:
            print(json.dumps(request, ensure_ascii=False))
    if a.write and written:
        a.write.mkdir(parents=True, exist_ok=True)
        for doc, rows in written.items():
            (a.write / f"{doc}-agentic-fields.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
