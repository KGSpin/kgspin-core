"""Section-class dispatch (D0; the structural route).

A genre may declare, per ``layout_signals.<SECTION>``, a structural ``section_class`` and optional
``sub_regions``, plus a top-level ``section_classes`` map ``class -> {route}`` (genre schema 6.3,
additive; blueprint A0 consumer memo). This module resolves every LINE of the text of record to
``(section, sub-region label, class, route)`` by the rule of record, blueprint
``scripts/v63/section_classes.py::classify_lines``, with one difference: the section a line lies in
is CORE's own (``_stamp_sections``' named regions, which honour ``extraction_start_signal``), passed
in by the caller. So D0 adds classes to core's regions and never moves one.

The rule:

1. **Incorporation**, resolved first over the whole document. For each section with ``sub_regions``,
   each ``incorporated_by_reference`` record in list order: the ``referring_section``'s lines
   (narrowed by ``referring_heading`` when set), each pattern run line by line; a captured ``label``
   takes the referring section's class. The first record wins.
2. **Sub-regions.** In a section with ``sub_regions``, a non-heading line ``heading_pattern`` matches
   opens one, but only if the next non-empty line matches ``next_line_pattern`` when that is declared.
   Otherwise a line ``inline_heading_pattern`` matches opens one. It runs to the next opener or the
   section's end. Text before the first opener keeps the section's own class.
3. **Precedence** for a sub-region's class: incorporated > ``class_by_label`` > ``default_class``.
4. **Route** = ``section_classes[class].route``, or ``default`` when absent. **Absent = prose.**
5. **Index-scoped label forms**. ``index_heading_pattern``
   / ``index_inline_heading_pattern`` are ALTERNATE label forms accepted only inside an INDEX BLOCK. The block
   opens at a line of the section (its heading line included) that an ``index_open_patterns`` entry matches,
   and it closes at the section's end, at a later heading line that opens no block, or at the first opening
   whose label, read as a number, is LOWER than the block's previous one (an index ascends; a descent ends
   it). An alternate form below the sequence opens nothing. ``next_line_pattern`` confirms the alternate
   heading form as it confirms ``heading_pattern``.

Every ``sub_regions`` key and every ``incorporated_by_reference`` key is one this module reads; any other key is
REFUSED at the run's start, so a declared feature can never be silently inert. The two index refusals
are the reference's: ``index_open_patterns`` that is not a non-empty list of regex strings, and an index label
form without ``index_open_patterns`` (or the reverse).

A genre that declares none of ``section_class`` / ``sub_regions`` / ``section_classes`` has no plan
(:func:`plan_of` returns ``None``): the caller does nothing, and the run is byte-identical.

DOMAIN BOUNDARY (vp-eng MAJOR; AC18). Core consumes only the generic route vocabulary below, which is
the ENGINE's (a route names an engine path). Section names, labels, patterns and heading text are
genre data: opaque strings echoed into events, never a constant or a branch condition here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["ROUTES", "ABSENT_CLASS", "ABSENT_ROUTE", "SectionDispatchPlan", "LineClass",
           "SectionDispatchError", "plan_of", "classify_lines"]

#: The engine's route vocabulary: each names an engine path, never a flow. CLOSED. A genre value
#: outside it is refused.
ROUTES: Tuple[str, ...] = ("default", "table", "key_value", "skip", "signature")
ABSENT_CLASS = "prose"
ABSENT_ROUTE = "default"
_LABEL = "label"
#: every ``sub_regions`` key this module reads (blueprint ``section_classes.SUB_FIELDS``); any other is refused
SUB_FIELDS: Tuple[str, ...] = ("heading_pattern", "next_line_pattern", "inline_heading_pattern", "class_by_label",
                               "default_class", "incorporated_by_reference", "index_open_patterns",
                               "index_heading_pattern", "index_inline_heading_pattern")
INDEX_LABEL_FIELDS: Tuple[str, ...] = ("index_heading_pattern", "index_inline_heading_pattern")
#: every ``incorporated_by_reference`` record key this module reads
INC_FIELDS: Tuple[str, ...] = ("referring_section", "referring_heading", "patterns")


class SectionDispatchError(ValueError):
    """A genre section-class declaration core cannot act on (refused at the run's start)."""


@dataclass(frozen=True)
class _Sub:
    heading: "re.Pattern[str]"
    confirm: Optional["re.Pattern[str]"]
    inline: Optional["re.Pattern[str]"]
    class_by_label: Mapping[str, str]
    default_class: str
    incorporation: Tuple[Tuple[str, Optional["re.Pattern[str]"], Tuple["re.Pattern[str]", ...]], ...]
    index_open: Tuple["re.Pattern[str]", ...] = ()
    index_heading: Optional["re.Pattern[str]"] = None
    index_inline: Optional["re.Pattern[str]"] = None


@dataclass(frozen=True)
class SectionDispatchPlan:
    section_class: Mapping[str, str]                 # section -> declared class (absent -> prose)
    routes: Mapping[str, str]                        # class -> route (absent -> default)
    subs: Mapping[str, _Sub] = field(default_factory=dict)

    def route(self, cls: str) -> str:
        return self.routes.get(cls, ABSENT_ROUTE)

    def class_of(self, section: str) -> str:
        return self.section_class.get(section, ABSENT_CLASS) if section else ABSENT_CLASS


@dataclass(frozen=True)
class LineClass:
    start: int          # document offset of the line's first character
    end: int            # offset of its newline (or the text end)
    section: str
    label: str          # the open sub-region's label ('' outside one)
    cls: str
    route: str
    opened: bool        # the line opened a sub-region


def _compile(pattern: Any, where: str, *, label: bool) -> "re.Pattern[str]":
    try:
        rx = re.compile(str(pattern))
    except re.error as exc:
        raise SectionDispatchError(f"{where}: pattern does not compile: {exc}") from None
    if label and _LABEL not in rx.groupindex:
        raise SectionDispatchError(f"{where}: pattern has no (?P<label>…) group")
    return rx


def plan_of(genre: Any) -> Optional[SectionDispatchPlan]:
    """The genre's dispatch plan, or ``None`` when it declares no section class at all."""
    if not isinstance(genre, Mapping):
        return None
    signals = genre.get("layout_signals") if isinstance(genre.get("layout_signals"), Mapping) else {}
    top = genre.get("section_classes")
    declared = isinstance(top, Mapping) and bool(top)
    section_class: Dict[str, str] = {}
    subs: Dict[str, _Sub] = {}
    for name, spec in (signals or {}).items():
        if not isinstance(spec, Mapping):
            continue
        if spec.get("section_class") is not None:
            section_class[str(name)] = str(spec["section_class"])
            declared = True
        sub = spec.get("sub_regions")
        if isinstance(sub, Mapping):
            declared = True
            where = f"layout_signals.{name}.sub_regions"
            unknown = sorted(str(k) for k in sub if k not in SUB_FIELDS)
            if unknown:
                raise SectionDispatchError(f"{where}: key(s) {unknown} are not read by the engine (it reads "
                                           f"{list(SUB_FIELDS)}); refused rather than left inert")
            if "default_class" not in sub or "heading_pattern" not in sub:
                raise SectionDispatchError(f"{where}: heading_pattern and default_class are required")
            opens = sub.get("index_open_patterns")
            alts = [f for f in INDEX_LABEL_FIELDS if sub.get(f) is not None]
            if opens is not None and (not isinstance(opens, (list, tuple)) or not opens
                                      or not all(isinstance(x, str) and x for x in opens)):
                raise SectionDispatchError(f"{where}.index_open_patterns: must be a non-empty list of regex strings "
                                           f"(genre.sub_regions.index_open_patterns_invalid)")
            if bool(alts) != (opens is not None):
                raise SectionDispatchError(f"{where}: an index label form ({', '.join(INDEX_LABEL_FIELDS)}) and "
                                           f"index_open_patterns are declared together or not at all "
                                           f"(genre.sub_regions.index_scope_incomplete)")
            inc = []
            for i, rec in enumerate(sub.get("incorporated_by_reference") or ()):
                rw = f"{where}.incorporated_by_reference[{i}]"
                bad = sorted(str(k) for k in (rec if isinstance(rec, Mapping) else {}) if k not in INC_FIELDS)
                if not isinstance(rec, Mapping) or bad:
                    raise SectionDispatchError(f"{rw}: key(s) {bad or rec!r} are not read by the engine (it reads "
                                               f"{list(INC_FIELDS)}); refused rather than left inert")
                inc.append((str(rec["referring_section"]),
                            _compile(rec["referring_heading"], rw, label=False)
                            if rec.get("referring_heading") else None,
                            tuple(_compile(p, rw, label=True) for p in rec.get("patterns") or ())))
            subs[str(name)] = _Sub(
                heading=_compile(sub["heading_pattern"], where, label=True),
                confirm=(_compile(sub["next_line_pattern"], where, label=False)
                         if sub.get("next_line_pattern") else None),
                inline=(_compile(sub["inline_heading_pattern"], where, label=True)
                        if sub.get("inline_heading_pattern") else None),
                class_by_label={str(k): str(v) for k, v in (sub.get("class_by_label") or {}).items()},
                default_class=str(sub["default_class"]),
                incorporation=tuple(inc),
                index_open=tuple(_compile(x, f"{where}.index_open_patterns[{j}]", label=False)
                                 for j, x in enumerate(opens or ())),
                index_heading=(_compile(sub["index_heading_pattern"], f"{where}.index_heading_pattern", label=True)
                               if sub.get("index_heading_pattern") is not None else None),
                index_inline=(_compile(sub["index_inline_heading_pattern"], f"{where}.index_inline_heading_pattern",
                                       label=True)
                              if sub.get("index_inline_heading_pattern") is not None else None))
    if not declared:
        return None
    routes: Dict[str, str] = {}
    for cls, entry in (top or {}).items():
        route = entry.get("route") if isinstance(entry, Mapping) else None
        if route is None:
            continue
        if str(route) not in ROUTES:
            raise SectionDispatchError(
                f"section_classes.{cls}.route {route!r} is not an engine route {list(ROUTES)}")
        routes[str(cls)] = str(route)
    return SectionDispatchPlan(section_class=section_class, routes=routes, subs=subs)


def _number(label: str) -> Optional[int]:
    """A label read as a number for the index's ascending order; a non-numeric label takes no part in it
    (the reference reads every label with ``int``; the genre of record's labels are all digits)."""
    return int(label) if label.isdigit() else None


def _strip(raw: str) -> str:
    return raw.lstrip("#").strip()


def classify_lines(text: str, plan: SectionDispatchPlan, section_at: Sequence[str],
                   heading_at: Sequence[bool]) -> List[LineClass]:
    """Every line of ``text`` classed. ``section_at[i]`` / ``heading_at[i]`` are core's section for
    line ``i`` and whether a declared heading pattern opened it (``_stamp_sections``)."""
    raw_lines = text.split("\n")
    if len(section_at) != len(raw_lines) or len(heading_at) != len(raw_lines):
        raise ValueError("section_at / heading_at must have one entry per line")
    stripped = [_strip(r) for r in raw_lines]
    # 1. incorporation, first record wins
    incorporated: Dict[str, Dict[str, str]] = {}
    for section, sub in plan.subs.items():
        labels: Dict[str, str] = {}
        for ref, narrow, patterns in sub.incorporation:
            ref_cls = plan.class_of(ref)
            inside = narrow is None
            for i, line in enumerate(stripped):
                if narrow is not None and heading_at[i]:
                    inside = bool(narrow.search(line))
                if section_at[i] != ref or not inside or not line:
                    continue
                for p in patterns:
                    for m in p.finditer(line):
                        labels.setdefault(m.group(_LABEL), ref_cls)
        incorporated[section] = labels
    # the next non-empty line after each line
    nxt = [""] * len(raw_lines)
    following = ""
    for i in range(len(raw_lines) - 1, -1, -1):
        nxt[i] = following
        if raw_lines[i].strip():
            following = stripped[i]
    out: List[LineClass] = []
    pos = 0
    label, label_section = "", ""
    in_index, last = False, -1      # the INDEX BLOCK (p2-b8) and the last label opened in it
    for i, raw in enumerate(raw_lines):
        section, line = section_at[i], stripped[i]
        if section != label_section:
            in_index, last = False, -1
        if heading_at[i] or section != label_section:
            label, label_section = "", section
        opened = False
        sub = plan.subs.get(section)
        if sub is not None and line and sub.index_open:
            if any(o.search(line) for o in sub.index_open):
                in_index, last = True, -1
            elif heading_at[i]:
                in_index = False
        if sub is not None and line and not heading_at[i]:

            def confirmed(rx, heading_form: bool):
                found = rx.search(line) if rx is not None else None
                if found and heading_form and sub.confirm is not None and not sub.confirm.search(nxt[i]):
                    return None
                return found

            m = confirmed(sub.heading, True) or confirmed(sub.inline, False)
            if m is not None:
                n = _number(m.group(_LABEL))
                if in_index and n is not None and n < last:
                    in_index = False                     # the ascending list has ended
                elif in_index and n is not None:
                    last = n
            elif in_index:
                m = confirmed(sub.index_heading, True) or confirmed(sub.index_inline, False)
                if m is not None:
                    n = _number(m.group(_LABEL))
                    if n is not None and n < last:
                        in_index, m = False, None        # an alternate form below the sequence is not a row
                    elif n is not None:
                        last = n
            if m:
                label, opened = m.group(_LABEL), True
        if label and sub is not None:
            cls = incorporated.get(section, {}).get(label) or sub.class_by_label.get(label, sub.default_class)
        else:
            cls = plan.class_of(section)
        out.append(LineClass(pos, pos + len(raw), section, label, cls, plan.route(cls), opened))
        pos += len(raw) + 1
    return out
