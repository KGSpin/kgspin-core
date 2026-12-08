"""The versioned template files, and the ONE loader that reads them.

Template TEXT lives beside this module as ``<id>.v<N>.yaml``: it is generic mechanism
with no domain words, so it belongs with the renderer that owns it. Domain
meaning (definitions, examples, persona) stays in the bundle.

A template file declares:

``id`` / ``version``
    Must match the file name. A template is referenced as ``<id>`` (its highest
    version) or ``<id>@<version>``.
``tasks``
    ``<task>: {region, output, defaults}`` — the tasks it renders, the
    placeholder region each renders in (the F4 asymmetric rule applies per
    task), the output-schema family, and the toggle defaults for that task.
``trust_boundary``
    ``{open, close}`` — the delimiters an untrusted slot is wrapped in when the
    ``trust_boundary`` toggle is on. ``{slot}`` in them names the slot.
``self_reference_type``
    The entity_type a self-reference member is emitted under in ``emit`` mode.
``sections``
    Ordered. Each: ``id``, ``tasks`` (default: every extraction task), ``when``
    (toggle conditions), ``joiner`` (text placed before it; default a blank
    line) and ``text``. ``when`` maps a toggle to a value or a list of values;
    ``present`` / ``absent`` name slots whose value must be non-empty / empty;
    ``positive`` names an integer toggle that must be above zero.

Each loaded template carries the sha256 of its file bytes. The rendered prompt
names ``id``, ``version`` and that sha in the run ledger.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import yaml

from kgspin_core.flow import placeholders as _ph
from kgspin_core.prompting.slots import TASKS, TOGGLES, PromptRefused, validate_toggles

__all__ = ["TRANSITION_TEMPLATE", "INLINE_DEFAULT_PROFILE", "Template", "Section", "Profile", "TEMPLATE_DIR",
           "load_template", "available_templates", "is_template_ref"]

TEMPLATE_DIR = Path(__file__).resolve().parent

#: The shared template whose task defaults (toggles, chunk settings) an INLINE
#: flow template runs under during the transition window.
TRANSITION_TEMPLATE = "agentic"
#: The profile an INLINE flow template runs under when its step names none
#: (consensus-flow amendment 2, Part 0): main
#: a65a214a1's inline path, reproduced exactly, so merging the shared module is
#: neutral for today's inline flows.
INLINE_DEFAULT_PROFILE = "main_inline"
#: The keys a ``pre_module`` format block must declare.
_PRE_MODULE_FORMAT_KEYS = ("type_line", "relationship_line", "definition", "seat_joiner", "any_seat",
                           "entity_map_source")
_FILE_RE = re.compile(r"^([a-z][a-z0-9_]*)\.v([0-9]+)\.yaml$")
_REF_RE = re.compile(r"^([a-z][a-z0-9_]*)(?:@([0-9]+))?$")
_OUTPUTS = ("extraction", "grading", "prospecting", "correction")
_WHEN_KEYS = {"present", "absent", "positive"}


@dataclass(frozen=True)
class Section:
    id: str
    tasks: Tuple[str, ...]
    when: Mapping[str, Any]
    text: str
    joiner: str
    slots: Tuple[str, ...]
    layout: str = "sections"


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    tasks: Tuple[str, ...]
    toggles: Mapping[str, Any]


@dataclass(frozen=True)
class TaskSpec:
    region: str
    output: str
    defaults: Mapping[str, Any]


@dataclass(frozen=True)
class Template:
    id: str
    version: int
    sha256: str
    path: str
    description: str
    tasks: Mapping[str, TaskSpec]
    sections: Tuple[Section, ...]
    trust_open: str
    trust_close: str
    self_reference_type: str
    extra: Mapping[str, Any] = field(default_factory=dict)
    formats: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    profiles: Mapping[str, Profile] = field(default_factory=dict)
    #: ``experimental: true`` in the file: the version is
    #: loadable only by its pinned ``<id>@<version>``; a bare ``<id>`` never resolves to it.
    experimental: bool = False

    @property
    def ref(self) -> str:
        return f"{self.id}@{self.version}"

    def stamp(self) -> Dict[str, Any]:
        return {"template_id": self.id, "template_version": self.version, "template_sha256": self.sha256}


def _as_list(value: Any) -> List[Any]:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _parse(path: Path) -> Template:
    raw_bytes = path.read_bytes()
    where = f"prompt template {path.name}"
    m = _FILE_RE.match(path.name)
    if not m:
        raise PromptRefused(f"{where}: file name must be <id>.v<N>.yaml")
    doc = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(doc, Mapping):
        raise PromptRefused(f"{where}: must be a mapping")
    if doc.get("id") != m.group(1) or doc.get("version") != int(m.group(2)):
        raise PromptRefused(f"{where}: id/version {doc.get('id')!r}/{doc.get('version')!r} "
                            f"do not match the file name")
    tasks: Dict[str, TaskSpec] = {}
    for name, spec in (doc.get("tasks") or {}).items():
        if name not in TASKS:
            raise PromptRefused(f"{where}: task {name!r} is not one of {list(TASKS)}")
        region, output = spec.get("region"), spec.get("output")
        if region not in _ph.REGIONS or output not in _OUTPUTS:
            raise PromptRefused(f"{where}: task {name!r} needs region in {list(_ph.REGIONS)} "
                                f"and output in {list(_OUTPUTS)}")
        defaults = dict(spec.get("defaults") or {})
        validate_toggles(defaults, where=f"{where}: tasks.{name}.defaults")
        tasks[name] = TaskSpec(region=region, output=output, defaults=defaults)
    if not tasks:
        raise PromptRefused(f"{where}: declares no tasks")
    # a section names no tasks = every task that EXTRACTS (extraction region and output); a task
    # with another output in the extraction region (correct, agentic@4) lists its sections by name
    extraction_tasks = tuple(t for t, s in tasks.items() if s.region == _ph.EXTRACTION and s.output == "extraction")
    sections: List[Section] = []
    seen = set()
    for raw in doc.get("sections") or ():
        sid = raw.get("id")
        if not sid or sid in seen:
            raise PromptRefused(f"{where}: every section needs a unique id (got {sid!r})")
        seen.add(sid)
        at = f"{where}: section {sid!r}"
        stasks = tuple(_as_list(raw.get("tasks", list(extraction_tasks))))
        unknown = [t for t in stasks if t not in tasks]
        if unknown:
            raise PromptRefused(f"{at}: names task(s) {unknown} the template does not declare")
        when = dict(raw.get("when") or {})
        for key, value in when.items():
            if key in _WHEN_KEYS:
                for slot in _as_list(value):
                    if key == "positive":
                        if TOGGLES.get(slot) is None or TOGGLES[slot].kind != "int":
                            raise PromptRefused(f"{at}: positive: {slot!r} is not an integer toggle")
                    elif slot not in _ph.PLACEHOLDERS:
                        raise PromptRefused(f"{at}: {key}: {slot!r} is not a declared slot")
            elif key not in TOGGLES:
                raise PromptRefused(f"{at}: when: {key!r} is neither a toggle nor one of {sorted(_WHEN_KEYS)}")
        text = raw.get("text")
        if not isinstance(text, str) or not text:
            raise PromptRefused(f"{at}: text must be a non-empty string")
        used = _ph.extract_placeholders(text)
        for slot in used:
            if slot not in _ph.PLACEHOLDERS:
                raise PromptRefused(f"{at}: undeclared placeholder {{{slot}}} — the slot vocabulary is "
                                    f"declared once, in flow/placeholders.py")
            if slot in _ph.EXPERIMENT_ONLY_SLOTS:
                # Only in a section gated on the slot's
                # experiment-only toggle, which the flow compiler admits under flows/experiments/ only
                from kgspin_core.prompting.slots import EXPERIMENT_SLOT_TOGGLE
                gate = EXPERIMENT_SLOT_TOGGLE.get(slot)
                if gate is None or when.get(gate) is not True:
                    raise PromptRefused(f"{at}: placeholder {{{slot}}} is experiment-only; a package template may "
                                        f"name it only in a section gated "
                                        f"`when: {{{gate}: true}}`")
            for task in stasks:
                visible = _ph.regions_visible_to(tasks[task].region)
                if _ph.region_of(slot) not in visible:
                    raise PromptRefused(
                        f"{at}: placeholder {{{slot}}} belongs to the {_ph.region_of(slot)!r} region; "
                        f"task {task!r} renders in {tasks[task].region!r} and may use {sorted(visible)} "
                        f"only (F4, the asymmetric rule)")
        try:
            text.format_map({s: "" for s in used})
        except (KeyError, ValueError, IndexError) as exc:
            raise PromptRefused(f"{at}: text is not a valid template ({exc}); a literal brace is "
                                f"written doubled") from exc
        layout = str(raw.get("layout", "sections"))
        if layout not in TOGGLES["layout"].values:
            raise PromptRefused(f"{at}: layout {layout!r} is not one of {list(TOGGLES['layout'].values)}")
        sections.append(Section(id=sid, tasks=stasks, when=when, text=text,
                                joiner=str(raw.get("joiner", "\n\n")), slots=used, layout=layout))
    tb = doc.get("trust_boundary") or {}
    if not tb.get("open") or not tb.get("close"):
        raise PromptRefused(f"{where}: trust_boundary needs open and close delimiters")
    for task in tasks:
        if not any(task in s.tasks for s in sections):
            raise PromptRefused(f"{where}: task {task!r} is declared but no section renders for it")
    formats = _parse_formats(doc.get("formats"), where)
    profiles = _parse_profiles(doc.get("profiles"), tasks, formats, sections, where)
    return Template(
        id=doc["id"], version=int(doc["version"]), sha256=hashlib.sha256(raw_bytes).hexdigest(),
        path=str(path), description=str(doc.get("description") or "").strip(), tasks=tasks,
        sections=tuple(sections), trust_open=str(tb["open"]), trust_close=str(tb["close"]),
        self_reference_type=str(doc.get("self_reference_type") or ""),
        experimental=doc.get("experimental") is True,
        formats=formats, profiles=profiles)


def _parse_formats(raw: Any, where: str) -> Mapping[str, Mapping[str, Any]]:
    out: Dict[str, Mapping[str, Any]] = {}
    for name, block in (raw or {}).items():
        at = f"{where}: formats.{name}"
        if name not in TOGGLES["slot_format"].values or name == "blocks":
            raise PromptRefused(f"{at}: a format block is named by a non-default slot_format value "
                                f"({[v for v in TOGGLES['slot_format'].values if v != 'blocks']})")
        if not isinstance(block, Mapping):
            raise PromptRefused(f"{at}: must be a mapping")
        missing = [k for k in _PRE_MODULE_FORMAT_KEYS if k not in block]
        if missing:
            raise PromptRefused(f"{at}: missing {missing}")
        source = block["entity_map_source"]
        if not isinstance(source, Mapping) or set(source) != {"model", "derived"}:
            raise PromptRefused(f"{at}: entity_map_source needs exactly the keys model and derived")
        out[name] = dict(block)
    return out


def _parse_profiles(raw: Any, tasks: Mapping[str, "TaskSpec"], formats: Mapping[str, Any],
                    sections: List[Section], where: str) -> Mapping[str, Profile]:
    out: Dict[str, Profile] = {}
    for name, block in (raw or {}).items():
        at = f"{where}: profiles.{name}"
        if not isinstance(block, Mapping) or not isinstance(block.get("toggles"), Mapping):
            raise PromptRefused(f"{at}: needs a toggles: mapping")
        ptasks = tuple(_as_list(block.get("tasks") or list(tasks)))
        unknown = [t for t in ptasks if t not in tasks]
        if unknown:
            raise PromptRefused(f"{at}: names task(s) {unknown} the template does not declare")
        toggles = dict(block["toggles"])
        validate_toggles(toggles, where=at)
        fmt = toggles.get("slot_format", "blocks")
        if fmt != "blocks" and fmt not in formats:
            raise PromptRefused(f"{at}: slot_format {fmt!r} has no formats.{fmt} block")
        layout = toggles.get("layout", "sections")
        for task in ptasks:
            if not any(task in s.tasks and s.layout == layout for s in sections):
                raise PromptRefused(f"{at}: layout {layout!r} renders no section for task {task!r}")
        out[name] = Profile(name=name, description=str(block.get("description") or "").strip(),
                            tasks=ptasks, toggles=toggles)
    return out


def available_templates(directory: Path = TEMPLATE_DIR) -> Dict[str, List[int]]:
    """``{id: [versions]}`` of the template files on disk."""
    out: Dict[str, List[int]] = {}
    for path in sorted(directory.glob("*.yaml")):
        m = _FILE_RE.match(path.name)
        if m:
            out.setdefault(m.group(1), []).append(int(m.group(2)))
    return {k: sorted(v) for k, v in out.items()}


def is_template_ref(ref: str, directory: Path = TEMPLATE_DIR) -> bool:
    m = _REF_RE.match(str(ref or ""))
    if not m:
        return False
    versions = available_templates(directory).get(m.group(1))
    return bool(versions) and (m.group(2) is None or int(m.group(2)) in versions)


@lru_cache(maxsize=None)
def _load(path: str, mtime_ns: int) -> Template:  # noqa: ARG001 — mtime_ns is the lru_cache key: an edited file reloads
    return _parse(Path(path))


def load_template(ref: str, directory: Path = TEMPLATE_DIR) -> Template:
    """The template ``<id>`` (highest non-experimental version) or ``<id>@<version>``. Refuses by name.

    A version whose file declares ``experimental: true`` is reached only by its pinned reference,
    so adding one moves no caller that names the bare id."""
    m = _REF_RE.match(str(ref or ""))
    if not m:
        raise PromptRefused(f"template reference {ref!r} must be <id> or <id>@<version>")
    versions = available_templates(directory).get(m.group(1))
    if not versions:
        raise PromptRefused(f"no prompt template {m.group(1)!r} in {directory} "
                            f"(available: {sorted(available_templates(directory))})")
    if m.group(2):
        version = int(m.group(2))
        if version not in versions:
            raise PromptRefused(f"prompt template {m.group(1)!r} has no version {version} (has {versions})")
        path = directory / f"{m.group(1)}.v{version}.yaml"
        return _load(str(path), path.stat().st_mtime_ns)
    for version in reversed(versions):
        path = directory / f"{m.group(1)}.v{version}.yaml"
        tpl = _load(str(path), path.stat().st_mtime_ns)
        if not tpl.experimental:
            return tpl
    raise PromptRefused(f"prompt template {m.group(1)!r} has only experimental versions {versions}; "
                        f"name one as {m.group(1)}@<version>")
