"""The extract-side records ``bind_master`` reads, so binding never reads prose (§1.4).

Pure ADDITIONS to the extract output, read
off a finished run's ``FlowState`` — no flow step, no change to any existing field:

* ``entity_mentions`` — every recorded occurrence of every admitted entity (the admit
  stage's ``decision_payload.occurrences``, already in input offsets) plus its
  projected mentions mapped through the same layout -> input map, each with the surface
  as written there;
* ``structured_fields`` — the caller's document-metadata identifiers, copied verbatim;
* ``identifier_matches`` — the genre-declared identifier shapes found in the input
  text, with offsets (the shapes are data: ``identifier_shapes`` of the genre);
* ``declared_attributes`` — the named attributes the extraction recorded on an entity;
* ``hierarchy_seats`` — each admitted edge of a declared hierarchy predicate with its
  parent seat.

The text scan for identifier shapes happens HERE, at extract time, over the same input
the run read; binding later pairs a match with a mention by offsets alone.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kgspin_interface.master_binding import (
    BindingExport,
    DeclaredAttribute,
    IdentifierMatch,
    Mention,
)

__all__ = ["IdentifierShape", "MalformedIdentifierShape", "identifier_shapes_of",
           "find_identifier_matches", "binding_export", "attach_binding_export"]


class MalformedIdentifierShape(ValueError):
    """A declared identifier shape core cannot compile. Refused before any document."""


class IdentifierShape:
    """One declared shape: ``{id, key_kind, pattern}``. The pattern's ``value`` group
    (else group 1) is the key; an optional ``qualifier`` group is its qualifier."""

    __slots__ = ("id", "key_kind", "pattern")

    def __init__(self, spec: Mapping[str, Any]) -> None:
        if not isinstance(spec, Mapping):
            raise MalformedIdentifierShape(
                f"an identifier shape is {{id, key_kind, pattern}}; got {type(spec).__name__} {spec!r}")
        sid, kind, pat = (str(spec.get(k) or "") for k in ("id", "key_kind", "pattern"))
        if not sid.strip() or not kind.strip() or not pat:
            raise MalformedIdentifierShape(
                f"an identifier shape is {{id, key_kind, pattern}}; got {dict(spec)!r}")
        try:
            self.pattern = re.compile(pat)
        except re.error as exc:
            raise MalformedIdentifierShape(f"shape {sid}: pattern does not compile: {exc}") \
                from None
        if "value" not in self.pattern.groupindex and self.pattern.groups < 1:
            raise MalformedIdentifierShape(f"shape {sid}: the pattern captures no value")
        self.id, self.key_kind = sid, kind


def identifier_shapes_of(genre: Any) -> Tuple[IdentifierShape, ...]:
    """The shapes a genre declares (``identifier_shapes:``). Accepts a
    ``NativeGenre``, a plain genre mapping, a list of shape mappings, or None (no shapes)."""
    if genre is None:
        return ()
    if hasattr(genre, "identifier_shapes"):
        raw = genre.identifier_shapes
    elif isinstance(genre, Mapping):
        raw = genre.get("identifier_shapes") or ()
    else:
        raw = genre
    return tuple(s if isinstance(s, IdentifierShape) else IdentifierShape(s) for s in raw)


def find_identifier_matches(text: str, shapes: Sequence[IdentifierShape]
                            ) -> List[IdentifierMatch]:
    """Every match of every shape in ``text``, in (start, end, shape id) order. The
    recorded span is the VALUE's span when the pattern captures one."""
    out: List[IdentifierMatch] = []
    for shape in shapes:
        group: Any = "value" if "value" in shape.pattern.groupindex else 1
        for m in shape.pattern.finditer(text):
            value = m.group(group)
            if not value:
                continue
            q = m.group("qualifier") if "qualifier" in shape.pattern.groupindex else None
            out.append(IdentifierMatch(shape_id=shape.id, key_kind=shape.key_kind,
                                       value=value, qualifier=q or None,
                                       char_start=m.start(group), char_end=m.end(group)))
    out.sort(key=lambda x: (x.char_start, x.char_end, x.shape_id))
    return out


def _occurrence_mentions(obj: Any, record: str, offset_map: Any) -> List[Mention]:
    from kgspin_core.execution._mention_projection import projected_spans

    spans = set()
    payload = obj.attributes.get("decision_payload") or {}
    for occ in payload.get("occurrences") or ():
        try:
            spans.add((int(occ["start"]), int(occ["end"])))
        except (KeyError, TypeError, ValueError):
            continue
    for a, b in projected_spans(obj.attributes):
        mapped = offset_map.to_input(a, b)
        if mapped is not None:
            spans.add((int(mapped[0]), int(mapped[1])))
    out = []
    for s, e in sorted(spans):
        if 0 <= s < e <= len(record) and record[s:e].strip():
            out.append(Mention(surface=record[s:e], char_start=s, char_end=e))
    return out


def binding_export(state: Any, *, structured_fields: Optional[Mapping[str, Any]] = None,
                   identifier_shapes: Any = None,
                   declared_attribute_names: Iterable[str] = (),
                   hierarchy: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The §1.4 export of a finished run, as a ``BindingExport`` JSON mapping.

    ``identifier_shapes`` is a genre (or its shape list); ``hierarchy`` maps a predicate
    to its parent seat (``hierarchy_of(compiled)``: the compiled artifact's declaration, rule 7). Absent inputs are recorded under
    ``evidence_absent``, never guessed.
    """
    from kgspin_core.execution._evidence_offsets import LayoutOffsetMap

    layout = state.one("layout_document") if state.has("layout_document") else {}
    record = str((layout or {}).get("record") or "")
    offset_map = LayoutOffsetMap((layout or {}).get("inserted_blocks") or ())
    absent: List[str] = []
    if not record:
        absent.append("mentions")
    mentions: Dict[str, Tuple[Mention, ...]] = {}
    attrs: List[DeclaredAttribute] = []
    names = tuple(declared_attribute_names)
    for obj in state.get("admitted_entity"):
        oid = str(obj.object_id)
        if record:
            mentions[oid] = tuple(_occurrence_mentions(obj, record, offset_map))
        for n in names:
            v = obj.attributes.get(n)
            if isinstance(v, str) and v.strip():
                attrs.append(DeclaredAttribute(entity_id=oid, name=n, value=v))
    shapes = identifier_shapes_of(identifier_shapes)
    if identifier_shapes is None:
        absent.append("identifier_shapes")
    matches = find_identifier_matches(record, shapes) if record else []
    if structured_fields is None:
        absent.append("structured_fields")
    seats = []
    for rel in state.get("admitted_relationship"):
        pred = str(rel.get("predicate") or "")
        seat = (hierarchy or {}).get(pred)
        if seat:
            seats.append({"subject": str(rel.get("subject")), "predicate": pred,
                          "object": str(rel.get("object")), "parent_seat": str(seat)})
    out = BindingExport(
        entity_mentions=mentions,
        structured_fields={str(k): str(v) for k, v in (structured_fields or {}).items()},
        identifier_matches=tuple(matches), declared_attributes=tuple(attrs),
        hierarchy_seats=tuple(seats), evidence_absent=tuple(absent))
    return out.model_dump(mode="json", exclude_none=True)


def attach_binding_export(kg: Mapping[str, Any], export: Mapping[str, Any]) -> Dict[str, Any]:
    """The kg-dict with the export folded in: each entity gains ``mentions`` (by its
    ``id``) and the document gains the export's top-level fields. Every existing field
    is unchanged; the input is not mutated."""
    out = copy.deepcopy(dict(kg))
    ex = BindingExport.model_validate(export).model_dump(mode="json", exclude_none=True)
    by_id = ex.get("entity_mentions") or {}
    ents = []
    for e in out.get("entities") or ():
        e = dict(e)
        ms = by_id.get(str(e.get("id") or ""))
        if ms:
            e["mentions"] = ms
        ents.append(e)
    if "entities" in out:
        out["entities"] = ents
    for k in ("structured_fields", "identifier_matches", "declared_attributes",
              "hierarchy_seats"):
        out[k] = ex.get(k, [] if k != "structured_fields" else {})
    out["binding_evidence_absent"] = ex.get("evidence_absent", [])
    return out
