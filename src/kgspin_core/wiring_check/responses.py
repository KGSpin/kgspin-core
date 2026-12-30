"""Does any passage's graph move when a field's value changes? Measured, one value at a time.

A field is proven by one passage: with the bundle as the bed writes it the passage has one graph, and with one value of
the field changed, and nothing else, it has another. :func:`measure` looks for such a passage among those the bed
manifest tags with the field, and writes what it found to ``tests/wiring_check/field-responses.json``: the passage, the
flow, the setting, the value the bed writes, the other value and what moved. :func:`stale` is the static half: a record
stands only while the bed still writes that value and the passage still has that text. The passages run in this process,
on the extractor the lorem runner uses (``scripts/spec/run_extract.py``), and every bundle is loaded under
:mod:`.reads`, so a run also records the keys the engine asked for.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from .bed import BedError, LoremBed, Passage, flow_name_of, merge_overlay
from .graph import MENTIONS_KEY, GraphDiff, canonical_graph, diff_graphs
from .reads import Reads, recording
from .runner import variant_bundle

RESPONSES_FORMAT = "kgspin-field-responses/1"
#: what moved, the stronger kind first: a fact of the graph, or only a number in it
FACTS, NUMBERS = "facts", "numbers"
#: a written value longer than this is recorded by its hash
_LONG = 120
#: other values tried of one setting on one passage
_VALUES = 10

Setting = Tuple[Any, ...]


# -- where a field stands ----------------------------------------------------------------------------------------------

def _names(node: Any, part: str) -> List[Any]:
    if isinstance(node, list):
        return list(range(len(node)))
    if not isinstance(node, Mapping):
        return []
    return [k for k in node if not str(k).endswith(("__origins", "__removed"))] if part.startswith("<") else (
        [part] if part in node else [])


def settings_of(slot: str, doc: Mapping[str, Any]) -> List[Setting]:
    """Every place a bundle source writes the field ``slot``, as keys and list positions."""
    out: List[Setting] = [()]
    for part in slot.split("/"):
        nxt: List[Setting] = []
        for at in out:
            node = value_at(doc, at)
            if isinstance(node, list):              # an entry's own setting: each entry of the list
                nxt += [(*at, i, part) for i, item in enumerate(node) if isinstance(item, Mapping) and part in item]
            else:
                nxt += [(*at, name) for name in _names(node, part)]
        out = nxt
    if slot.startswith("ontology/<SPACY_TYPE>/<DOMAIN_TYPE>"):
        out = [at for at in out if str(at[2]).isupper()]
    return out


def value_at(doc: Any, at: Setting) -> Any:
    for key in at:
        doc = doc[key]
    return doc


def in_compiled(at: Setting) -> Optional[Setting]:
    """The same place in the compiled bundle, or None for a setting the compiler folds into others (a parent label's
    lists): that one is changed in the source and compiled."""
    if at[0] == "vocabulary":
        return ("list_fields", *at[1:])
    if at[0] == "ontology" and at[1] != "suppress":
        if not (len(at) > 3 and str(at[2]).isupper()):
            return None
        if at[3] == "evidence_weights":
            return ("evidence_weights", at[2], *at[4:])
        return ("ontology", "effective_lists", *at[2:])
    return at


# -- other values ------------------------------------------------------------------------------------------------------

def other_values(value: Any, declared: str) -> Iterator[Any]:
    """Values a field could have instead, the ones likeliest to matter first. ``declared`` is the schema's type text; a
    value the engine or the compiler refuses is passed over by the caller."""
    if isinstance(value, bool):
        yield not value
    elif isinstance(value, (int, float)):
        whole = isinstance(value, int) or "integer" in declared
        span = re.search(r"float (-?[\d.]+)-([\d.]+)", declared)       # its own two ends before anything else
        ends = (float(span[1]), float(span[2])) if span else ()
        for new in ((0, 1, 2, value + 1, value * 4 + 4) if whole else
                    dict.fromkeys((*ends, 0.0, 1.0, value / 2, 0.99, value * 2, 5.0, -1.0))):
            if new != value:
                yield new
    elif isinstance(value, str):
        for word in _words(declared):
            if word != value:
                yield word
        yield f"{value} qzx"
    elif isinstance(value, list) and value:
        yield []
        for word in _words(declared):
            if [word] != value:
                yield [word]
        if len(value) > 1:
            for i in range(min(len(value), 8)):
                yield value[:i] + value[i + 1:]
    elif isinstance(value, dict) and value:
        if "value" in value:
            for new in other_values(value["value"], declared):
                yield {**value, "value": new}
            return
        if all(isinstance(v, float) for v in value.values()):          # a map of numbers: all of them at once first
            yield from ({k: new for k in value} for new in (1.0, 0.0))
        for key, inner in value.items():
            for new in other_values(inner, declared):
                yield {**value, key: new}
        yield {}


def _words(declared: str) -> List[str]:
    found = re.search(r"enum ([\w ./|-]+)", declared)
    return [w.strip() for w in found[1].split("|") if w.strip()] if found else []


# -- running -----------------------------------------------------------------------------------------------------------

class Bench:
    """Passages run one at a time in this process, on bundles changed in memory."""

    def __init__(self, bed: LoremBed, core_root: Path, work: Path, *, ordinary_lexicon: Optional[Path],
                 relationship_fields_data: Optional[Path]) -> None:
        import yaml
        os.environ.setdefault("KGSPIN_INFERENCE_BACKEND", "torch-cpu")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        self.bed, self.work = bed, Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.reads = Reads()
        self.runs = 0
        self._sources: Dict[Optional[str], Dict[str, Any]] = {}
        self._compiled: Dict[Optional[str], Dict[str, Any]] = {}
        self._graphs: Dict[Tuple[str, str], Optional[Dict[str, Any]]] = {}
        self._yaml = yaml
        self._more = [a for flag, path in (("--ordinary-lexicon", ordinary_lexicon),
                                           ("--relationship-fields-data", relationship_fields_data))
                      if path for a in (flag, str(path))]
        spec = importlib.util.spec_from_file_location("kgspin_run_extract", Path(core_root) / "scripts/spec/run_extract.py")
        self._extract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self._extract)
        # one machine-wide extract slot for the whole of this process, not one a passage
        from kgspin_core.tools import extract_slots
        self._slot = extract_slots.acquire_extract_slot(label="field-responses")
        extract_slots.acquire_extract_slot = lambda **_kw: self._slot

    def source(self, variant: Optional[str]) -> Dict[str, Any]:
        if variant not in self._sources:
            self._sources[variant] = bundle_source(self.bed, variant)
        return self._sources[variant]

    def compiled(self, variant: Optional[str]) -> Dict[str, Any]:
        if variant not in self._compiled:
            path = variant_bundle(self.bed, variant, self.work, python=sys.executable) if variant else self.bed.compiled
            self._compiled[variant] = json.loads(Path(path).read_text(encoding="utf-8"))
        return self._compiled[variant]

    def changed(self, variant: Optional[str], at: Setting, value: Any) -> Optional[Dict[str, Any]]:
        """The compiled bundle with one setting changed, or None where the compiler refuses the value."""
        where = in_compiled(at)
        if where is not None and self._same_shape(variant, at, where):
            return _replaced(self.compiled(variant), where, value)
        source, out = self.work / "changed.yaml", self.work / "changed.compiled.json"
        out.unlink(missing_ok=True)
        source.write_text(self._yaml.safe_dump(_replaced(self.source(variant), at, value), sort_keys=False,
                                               allow_unicode=True), encoding="utf-8")
        root, engine = self.bed.blueprint_root, Path(__file__).resolve().parents[2]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root / "src"), str(root), str(engine)]))
        subprocess.run([sys.executable, "-m", "kgspin_blueprint", "compile", "--instance", str(source), "--output",
                        str(out)], cwd=str(root), env=env, capture_output=True, text=True, check=False)
        return json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None

    def _same_shape(self, variant: Optional[str], at: Setting, where: Setting) -> bool:
        """Does the compiled bundle write this setting as its source does? Where not, the value is compiled."""
        try:
            made = value_at(self.compiled(variant), where)
        except (KeyError, IndexError, TypeError):
            return False
        return isinstance(made, Mapping) == isinstance(value_at(self.source(variant), at), Mapping)

    def graph(self, p: Passage, flow: Path, bundle: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """The passage's graph on this bundle, or None where the run is refused."""
        self.runs += 1
        native, text, out = self.work / "bundle.json", self.work / "in" / f"{p.id}.txt", self.work / "out"
        native.write_text(json.dumps(bundle), encoding="utf-8")
        for folder in (text.parent, out):
            folder.mkdir(exist_ok=True)
            for old in folder.iterdir():
                old.unlink()
        text.write_text(p.text, encoding="utf-8")
        argv = ["--scenario-dir", str(text.parent), "--native", str(native), "--flow", flow_name_of(flow), "--flow-dir",
                str(flow.parent), "--genre", str(self.bed.genre_file(p.genre)), "--master-data",
                str(self.bed.master_data), "--out", str(out), *self._more,
                *(["--main-entity", p.main_entity] if p.main_entity else ["--no-protagonist"]),
                *(x for alias in p.main_entity_aliases for x in ("--main-entity-alias", alias)),
                *(["--document-date", p.document_date] if p.document_date else [])]
        with open(self.work / "run.log", "w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                with recording(self.reads):
                    self._extract.main(argv)
            except (Exception, SystemExit) as exc:      # a value no reader can take ends its run, not the measurement
                print(f"{type(exc).__name__}: {exc}")
                return None
        made = out / f"{p.id}-output.json"
        if not made.is_file():
            return None
        doc = json.loads(made.read_text(encoding="utf-8"))
        if doc.get("run_refused"):
            return None
        mentions = out / f"{p.id}-mentions.json"
        if mentions.is_file():
            doc[MENTIONS_KEY] = json.loads(mentions.read_text(encoding="utf-8"))
        return canonical_graph(doc)

    def written_graph(self, p: Passage, flow: Path) -> Optional[Dict[str, Any]]:
        key = (p.id, flow.name)
        if key not in self._graphs:
            self._graphs[key] = self.graph(p, flow, self.compiled(p.bundle_variant))
        return self._graphs[key]


def bundle_source(bed: LoremBed, variant: Optional[str]) -> Dict[str, Any]:
    """The bed's bundle source, with a variant's overlay merged on."""
    import yaml
    base = yaml.load(bed.instance.read_text(encoding="utf-8"), getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    return merge_overlay(base, yaml.safe_load(bed.variant(variant).read_text(encoding="utf-8")) or {}) if variant else base


def _replaced(node: Any, at: Setting, value: Any) -> Any:
    """``node`` with the value at ``at`` changed; everything off the way is shared, nothing is altered."""
    if not at:
        return copy.deepcopy(value)
    out = list(node) if isinstance(node, list) else dict(node)
    out[at[0]] = _replaced(node[at[0]], at[1:], value)
    if isinstance(out, dict):                       # the compiler's record of a list that is no longer that list
        out.pop(f"{at[0]}__origins", None), out.pop(f"{at[0]}__removed", None)
    return out


def _moved(d: GraphDiff) -> Optional[str]:
    if d.empty:
        return None
    if d.added_entities or d.removed_entities or d.added_relationships or d.removed_relationships or \
            d.added_mentions or d.removed_mentions:
        return FACTS
    if any(a["type"] != b["type"] or a.get("aliases") != b.get("aliases") for a, b in d.changed_entities) or \
            any(a.get("fields") != b.get("fields") for a, b in d.changed_relationships):
        return FACTS
    return NUMBERS


# -- the measurement ---------------------------------------------------------------------------------------------------

def tagged_passages(slot: str, manifest: Mapping[str, Any]) -> List[str]:
    """The passages the manifest tags with the field, one of each concrete setting in turn."""
    lists = [list(e.get("passages") or ()) for e in (manifest.get("fields") or {}).values()
             if (e or {}).get("slot") == slot and e.get("status") == "TAGGED"]
    out: List[str] = []
    for i in range(max(map(len, lists), default=0)):
        out += [ids[i] for ids in lists if i < len(ids) and ids[i] not in out]
    return out


def measure(bench: Bench, slots: Mapping[str, str], flows: Sequence[Path], *, tries: int = 60,
            say=lambda _line: None) -> Dict[str, Dict[str, Any]]:
    """For each field of ``slots`` (field -> the schema's type text) one passage that responds to it, a fact that moves
    before a number that does. ``tries`` bounds the values tried on one field; one the engine refuses is not counted."""
    out: Dict[str, Dict[str, Any]] = {}
    for slot, declared in slots.items():
        started, first, tried, best = time.time(), bench.runs, 0, None
        for p, flow, at, old, new in _attempts(bench, slot, declared, flows):
            if tried >= tries:
                break
            before = bench.written_graph(p, flow)
            bundle = bench.changed(p.bundle_variant, at, new) if before is not None else None
            after = bench.graph(p, flow, bundle) if bundle is not None else None
            if after is None:
                continue
            tried += 1
            moved = _moved(d := diff_graphs(before, after))
            if moved is None or (best and best["moved"] == moved):
                continue
            best = {"passage": p.id, "flow": flow_name_of(flow), "setting": ".".join(map(str, at)),
                    "written": _recorded(old), "changed_to": _recorded(new), "moved": moved,
                    "text": _digest(p.text), "difference": [line[:160] for line in d.lines()[:2]]}
            if moved == FACTS:
                break
        say(f"{slot}: {best['moved'] + ' on ' + best['passage'] if best else 'nothing moved'} "
            f"({bench.runs - first} runs, {time.time() - started:.0f} s)")
        if best:
            out[slot] = best
    return out


def _attempts(bench: Bench, slot: str, declared: str, flows: Sequence[Path]):
    by_id = {p.id: p for p in bench.bed.passages}
    tagged = [by_id[i] for i in tagged_passages(slot, bench.bed.manifest) if i in by_id]
    for nth in range(_VALUES):                       # the first value on every passage, then a different one on each
        for flow in flows:
            for i, p in enumerate(tagged):
                its = bench.bed.flow_variant(p.flow_variant) if p.flow_variant else None
                if its and flow is not flows[0]:
                    continue
                source = bench.source(p.bundle_variant)
                everywhere, named = settings_of(slot, source), {re.sub(r"\[\d+\]", "", f) for f in p.fields}
                tagged_at = [at for at in everywhere if _as_fields(at) & named]
                answer = json.dumps(p.ideal)         # else where the passage's own types and relationships write it
                places = tagged_at or [at for at in everywhere if any(f'"{k}"' in answer for k in at)] or everywhere[:4]
                for at in places:
                    old = value_at(source, at)
                    values = list(other_values(old, declared))
                    if nth < len(values):
                        yield p, its or flow, at, old, values[0 if nth == 0 else 1 + (nth - 1 + i) % (len(values) - 1)]


def _as_fields(at: Setting) -> Set[str]:
    """The setting as a passage's ``fields`` may name it: by its source path or its compiled one, no list positions."""
    return {".".join(str(k) for k in path if not isinstance(k, int)) for path in (at, in_compiled(at) or at)}


def _digest(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _recorded(value: Any) -> Any:
    return value if len(json.dumps(value, ensure_ascii=False)) <= _LONG else _digest(value)


# -- the static half ---------------------------------------------------------------------------------------------------

def load_responses(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise BedError(f"no record of field responses at {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != RESPONSES_FORMAT:
        raise BedError(f"the field responses {path} are format {doc.get('format')!r}, not {RESPONSES_FORMAT}")
    return doc


def stale(record: Mapping[str, Any], bed: LoremBed, sources: Dict[Optional[str], Any]) -> Optional[str]:
    """Why a record no longer stands, or None."""
    p = next((p for p in bed.passages if p.id == record["passage"]), None)
    if p is None:
        return f"the bed has no passage {record['passage']}"
    if _digest(p.text) != record["text"]:
        return f"the text of {p.id} changed"
    if p.bundle_variant not in sources:
        sources[p.bundle_variant] = bundle_source(bed, p.bundle_variant)
    try:
        now = value_at(sources[p.bundle_variant], tuple(_keys(sources[p.bundle_variant], record["setting"])))
    except (KeyError, IndexError, TypeError):
        return f"{p.id} runs on a bundle that does not write {record['setting']}"
    return None if _recorded(now) == record["written"] else f"{record['setting']} is no longer {record['written']!r}"


def _keys(doc: Any, setting: str) -> Iterable[Any]:
    for part in setting.split("."):
        key = int(part) if isinstance(doc, list) else part
        doc = doc[key]
        yield key


def write_responses(path: Path, *, schema_version: str, found: Mapping[str, Any], reads: Reads) -> None:
    path.write_text(json.dumps({
        "format": RESPONSES_FORMAT, "schema_version": schema_version,
        "_why": "Written by `python -m kgspin_core.wiring_check responses`. Each field was changed alone, from `written` to "
                "`changed_to`, and the passage's graph moved.",
        "undeclared_reads": sorted("/".join(p) for p in reads.undeclared),
        "reads": sorted("/".join(p) for p in reads.declared),
        "fields": dict(sorted(found.items()))}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
