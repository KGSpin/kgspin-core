"""The surface run: the run-scoped binding and the adapters over the surface primitives.

The executor binds the run with :func:`bind` from the compiled flow and the bundle; :func:`active` returns the bound
:class:`SurfaceRun` (folds, linguistic pack), or ``None`` outside a run. Each adapter translates its caller's arguments
to a surface primitive and the result back, so the caller holds no surface class.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.surface.folds import FoldSet
from kgspin_core.surface.refusal import record_swallow


@dataclass
class SurfaceCache:
    """Per-run memo: every distinct sentence is parsed once, indexed once and scanned once per
    compiled pattern set; a later query on it is a lookup (window queries inside an index are binary searches).
    ``stats`` counts builds and hits so a test can hold the "never twice" line."""
    docs: Dict[str, Any] = field(default_factory=dict)
    indexes: Dict[str, Any] = field(default_factory=dict)
    matches: Dict[Tuple[int, str], list] = field(default_factory=dict)
    compiled: Dict[Tuple[Tuple[str, str], ...], Tuple[Any, list]] = field(default_factory=dict)  # groups, entries
    clauses: Dict[str, List[Tuple[int, int]]] = field(default_factory=dict)
    stats: Dict[str, int] = field(default_factory=lambda: dict.fromkeys(
        ("parse", "index", "scan", "compile", "hit"), 0))
    #: The run's declared-mark pattern (``spine_bindings._mark_pattern``), compiled on first use
    #: (``mark_re_built``).
    mark_re: Any = None
    mark_re_built: bool = False


@dataclass(frozen=True)
class SurfaceRun:
    """One run's surface settings:

    * ``cue_folds`` — predicate -> its ``relationships.<P>.cue_fold``; a predicate not listed matches ``exact``;
    * ``index_folds`` — their union, in fold order: the kinds each token is indexed under (R2) and the parser
      choice (R4). A wider index changes no exact lookup; each compiled cue group scans only its own kinds."""
    pack: Mapping[str, Any]
    cue_folds: Mapping[str, FoldSet] = field(default_factory=dict)
    cache: SurfaceCache = field(default_factory=SurfaceCache, compare=False, repr=False)

    @property
    def index_folds(self) -> FoldSet:
        return FoldSet.union(self.cue_folds.values())

    def cue_fold(self, predicate: str) -> FoldSet:
        return self.cue_folds.get(predicate) or FoldSet()


_RUN: ContextVar[Optional[SurfaceRun]] = ContextVar("kgspin_surface_run", default=None)


def _pack_of(bundle: Any) -> Mapping[str, Any]:
    """The surface layer's pack: the bundle's flat word lists, plus the parsed ``corporate_legal_forms`` matcher
    under its name (``surface/legal_forms.legal_forms_of`` reads it), read through the list-field view
    (``flow/list_fields.ListFieldsView.surface_pack``, reader ``surface``). ``company_cue_words`` is deliberately
    NOT handed over: a cue word never folds, cuts or keeps a period. A bundle with no lists (a unit double) has no
    pack."""
    try:
        lists = bundle.lists
    except AttributeError:
        return {}
    return lists.surface_pack()


def _cue_folds_of(bundle: Any) -> Dict[str, FoldSet]:
    """predicate -> its declared cue fold, for the predicates that fold beyond ``exact``."""
    try:
        rels = bundle.relationships
        out = {name: FoldSet(tuple(rels[name].cue_fold)) for name in rels}
    except AttributeError:
        return {}
    return {name: fs for name, fs in out.items() if fs.kinds != FoldSet().kinds}


@contextmanager
def bind(services: Optional[Mapping[str, Any]]) -> Iterator[None]:
    """Bind the run's surface settings for the block."""
    bundle = (services or {}).get("bundle")
    run = SurfaceRun(_pack_of(bundle), _cue_folds_of(bundle))
    token = _RUN.set(run)
    try:
        yield
    finally:
        _RUN.reset(token)


def active() -> Optional[SurfaceRun]:
    """The bound run, or ``None`` outside one."""
    return _RUN.get()


def bound() -> SurfaceRun:
    """The bound run; refused outside one."""
    run = _RUN.get()
    if run is None:
        raise RuntimeError("no surface run is bound (surface/dispatch.bind): the completion walk reads the run's pack")
    return run


def _tokenizer() -> Any:
    """The engine's tokenizer-only pipeline for sentence-scoped indexes (no parse: SpanBounds and lists read
    token edges and norm/lower folds). Without a spaCy model no surface can be indexed: recorded, then raised."""
    from kgspin_core.utils.nlp import get_nlp_tokenizer
    try:
        return get_nlp_tokenizer()
    except OSError as exc:
        record_swallow("surface.dispatch.tokenizer", exc)
        raise


def _parser(run: SurfaceRun) -> Any:
    """The full parser when some predicate's cue fold declares ``lemma`` (a lemma fold needs lemmas), the tokenizer
    otherwise. Tokens are the same either way; only ``Token.lemma`` differs, and only a ``lemma`` cue group reads it
    (C1). Without the full model a lemma fold falls back to the casefolded written form (``folds.fold``) — recorded."""
    if run.index_folds.has("lemma"):
        from kgspin_core.utils.nlp import get_nlp_full
        try:
            return get_nlp_full()
        except OSError as exc:
            record_swallow("surface.dispatch.parser", exc)
    return _tokenizer()


def _hit(run: SurfaceRun) -> None:
    run.cache.stats["hit"] += 1


def parsed(text: str, run: SurfaceRun) -> Any:
    """The sentence's spaCy Doc from the run's parser, parsed once per run."""
    doc = run.cache.docs.get(text)
    if doc is None:
        doc = run.cache.docs[text] = _parser(run)(text)
        run.cache.stats["parse"] += 1
    else:
        _hit(run)
    return doc


def index_of(text: str, run: SurfaceRun) -> Any:
    """The sentence's SurfaceIndex, built once per run from its one parse (lemmas only when ``lemma`` is declared;
    SpanBounds and lists read token edges and lower/norm folds, so every adapter shares this one index)."""
    from kgspin_core.surface.index import SurfaceIndex
    index = run.cache.indexes.get(text)
    if index is not None:
        _hit(run)
        return index
    layout = {"text": text, "sentences": [{"text": text, "start": 0, "end": len(text), "section_shape": "prose",
                                           "section_title": ""}]}
    index = run.cache.indexes[text] = SurfaceIndex.build(layout, None, run.pack, run.index_folds,
                                                         parse=lambda t: parsed(t, run))
    run.cache.stats["index"] += 1
    return index


def compile_anchor_keywords(run: SurfaceRun, keywords: Sequence[Tuple[str, str, Any]],
                            cue_folds: Optional[Mapping[str, Sequence[str]]] = None) -> Tuple[Any, list]:
    """B2 tries over the anchor scan's own keyword entries ``(keyword, predicate, config)``.

    The entries are the plain scan's already-filtered keyword map and phrase table, so both match exactly the same
    declarations (stopword drops included); only the fold changes, and it is each entry's PREDICATE's
    cue fold. Entries are grouped by that fold set, one compiled trie set per group, each pattern keeping its GLOBAL
    entry index (``relationships.<n>.anchors[0]`` indexes ``entries``). Returns ``(groups, entries)``.

    ``cue_folds`` is the anchor scan's own read of ``relationships.<P>.cue_fold`` (predicate -> kinds); it must
    equal the fold ``bind`` built the run's index with, or the index would lack the group's postings."""
    from kgspin_core.surface.matcher import compile_patterns
    entries = list(keywords)
    key = tuple((kw, pred) for kw, pred, _c in entries)
    if key in run.cache.compiled:
        _hit(run)
        return run.cache.compiled[key]
    by_fold: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for n, (kw, pred, _c) in enumerate(entries):
        kinds = run.cue_fold(pred).kinds
        if cue_folds is not None and FoldSet(tuple(cue_folds.get(pred) or ())).kinds != kinds:
            raise RuntimeError(f"relationships.{pred}.cue_fold read by the anchor scan "
                               f"({list(cue_folds.get(pred) or ())}) is not the fold the surface run was bound with "
                               f"({list(kinds)}); the scan and the run must see one bundle")
        by_fold.setdefault(kinds, {})[str(n)] = {"anchors": [kw]}
    groups = []
    for kinds in sorted(by_fold):                # deterministic group order; the merge order is fixed anyway
        fs = FoldSet(kinds)
        groups.append(compile_patterns({"relationships": by_fold[kinds]}, run.pack, fs,
                                       nlp=_parser(run) if fs.has("lemma") else None))
        run.cache.stats["compile"] += 1
    run.cache.compiled[key] = (tuple(groups), entries)
    return run.cache.compiled[key]


def anchor_matches(run: SurfaceRun, text: str, compiled: Any, entries: list
                      ) -> List[Tuple[int, int, str, str, Any, str]]:
    """``(start, end, keyword, predicate, config, fold_used)`` for every anchor match in one sentence.

    Each cue-fold group is scanned on the sentence's one index, and the groups' matches are merged into the ONE
    order a single compile produces: ``(start, end, pattern id)``, the pattern id carrying the
    global entry index, so a run with one group is unchanged and interleaving groups cannot reorder hits."""
    from kgspin_core.surface.matcher import Matcher
    key = (id(compiled), text)
    if key in run.cache.matches:
        _hit(run)
        return run.cache.matches[key]
    index = index_of(text, run)
    found = [m for group in compiled for m in Matcher(index, group).scan()]
    found.sort(key=lambda m: (m.start, m.end, m.pattern_id))
    out = []
    for m in found:
        kw, pred, cfg = entries[int(m.pattern_id.split(".")[1])]
        out.append((m.start, m.end, kw, pred, cfg, m.fold_used))
    run.cache.stats["scan"] += 1
    run.cache.matches[key] = out
    return out


def complete_span(run: SurfaceRun, surface: str, source_text: str, *, anchor: Optional[Tuple[int, int]],
                     occurrences: Any, designators: Any, siblings: Any, max_added_tokens: int,
                     detail: Optional[Dict[str, Any]] = None,
                     refused: Any = (),
                     ) -> Tuple[str, Optional[str], Optional[str]]:
    """The completion walk: ``(completed surface, stopped_by, stopped_at)``.

    Each occurrence of ``surface`` in the evidence sentence (only the verified anchor when the caller has one) is
    born on SurfaceIndex token edges and completed through declared designators only, at most ``max_added_tokens``
    tokens past the born span. An occurrence offers a candidate when it extends (its
    completed text) or when a sibling claim stopped it before it extended (the surface itself); one candidate is the
    result, two or more keep the surface (``ambiguous``), none keeps it with the first occurrence's cut. The completed
    text starts where the occurrence starts, so a token birth snapped away (a glued "•" bullet) is never lost from
    the name; the result is always the surface itself or a verbatim substring of
    ``source_text``.

    A ``detail`` dict, when given, receives ``stop_reason`` (the SpanBounds cut reason — every
    ``CUT_REASONS`` member and ``boundary:<cls>`` — the birth refusal's, ``empty_after_snap``, or ``ambiguous``;
    ``extended`` is not a reason, the cut always names why the walk stopped), ``marked_span`` (the occurrence
    read, the born span only when the source text there is not ``surface``; ``None`` when ambiguous) and
    ``extended_span`` (occurrence start .. completed end, ``None`` when nothing extended), indexing
    ``source_text``. The return value is unchanged.

    ``refused``: the words the walk never crosses (R3: the pack's ``function_words``), checked before a designator:
    a legal-form key that is also a function word ("is", from an alias "IS") never
    extends a name across the verb."""
    from kgspin_core.surface.bounds import AMBIGUOUS, NOT_IN_SOURCE, BoundsPolicy, Refusal, SpanBounds
    out = detail if detail is not None else {}
    spots = [anchor] if anchor is not None else list(occurrences or ())
    if not spots:
        out.update(stop_reason=NOT_IN_SOURCE, marked_span=None, extended_span=None)
        return surface, None, None
    index = index_of(source_text, run)
    bounds = SpanBounds(index, run.pack, BoundsPolicy(max_added_tokens=max_added_tokens,
                                                      designators=tuple(designators or ()),
                                                      refused_suffixes=tuple(refused or ())))
    sibs = list(siblings or ())
    reads = []                          # (result, detail, candidate or None), one per occurrence
    for start, end in spots:
        born = bounds.birth(start, end)
        if isinstance(born, Refusal):
            reads.append(((surface, None, None), dict(stop_reason=born.reason, marked_span=(int(start), int(end)),
                                                      extended_span=None), None))
            continue
        done, cut = bounds.complete(born, siblings=sibs)
        extended = done.end > end
        completed = source_text[start:done.end] if extended else surface
        # The occurrence read, not the born span. Birth snaps inward to whole tokens, so a name ending
        # before an abbreviation's period ("Quorvex Corp" in "Quorvex Corp. in 2021", "Corp." one token) is born as
        # "Quorvex" and the record would hold no span reading the unextended name.
        marked = (start, end) if source_text[start:end] == surface else (born.start, born.end)
        rec = dict(stop_reason=cut.reason, marked_span=(int(marked[0]), int(marked[1])),
                   extended_span=(int(start), int(done.end)) if extended else None)
        if cut.reason == "sibling_entity":
            tok = index.token_at(cut.at) if cut.at is not None else None
            result = (completed, "sibling_entity", tok.text if tok is not None else None)
        else:
            result = (completed, None, None)
        reads.append((result, rec, completed if extended or cut.reason == "sibling_entity" else None))
    candidates = list(dict.fromkeys(c for _r, _d, c in reads if c is not None))
    if len(candidates) > 1:
        by = next((r for r, _d, _c in reads if r[1] is not None), (surface, None, None))
        out.update(stop_reason=AMBIGUOUS, marked_span=None, extended_span=None)
        return surface, by[1], by[2]
    chosen = next((x for x in reads if x[2] is not None), reads[0])
    out.update(chosen[1])
    return chosen[0]


def list_unit(run: SurfaceRun, sentence_text: str, sentence_index: int, sentence_start: int,
                 occurrences: Sequence[Tuple[int, int, Any]], head_span: Tuple[int, int],
                 delimiters: Sequence[str] = ()) -> Optional[Tuple[str, List[Tuple[int, int, Any, str]]]]:
    """The list holding a head object, for one sentence.

    ``occurrences`` are the caller's own ``(start, end, obj)`` candidates, SENTENCE-relative. Returns the
    unit holding ``head_span`` as ``(list_id, members)`` — ``list_id`` in the engine's one spelling with DOCUMENT
    offsets, ``members`` as ``(start, end, obj, gap)`` sentence-relative in text order, ``gap`` being the text
    that joined each member to the previous one — or ``None`` when no recognised list holds the head.
    ``delimiters``: the predicate's declared word separators, read beside the pack's ``list_delimiters``."""
    from kgspin_core.execution._co_member import list_id_key
    from kgspin_core.surface.lists import recognise_lists
    index = index_of(sentence_text, run)
    units = recognise_lists(index, run.pack, [(a, b, o) for a, b, o in occurrences],
                            excluded_spans=clause_spans(sentence_text, run), delimiters=delimiters).units
    unit = next((u for u in units if any(m.start == head_span[0] for m in u.members)), None)
    if unit is None:
        return None
    lo, hi = unit.head_span
    out, prev_end = [], None
    for m in unit.members:
        out.append((m.start, m.end, m.payload, sentence_text[prev_end:m.start].strip() if prev_end is not None
                    else ""))
        prev_end = m.end
    return list_id_key(sentence_index, sentence_start + lo, sentence_start + hi, unit.separator_class), out


def clause_spans(text: str, run: SurfaceRun) -> List[Tuple[int, int]]:
    """Character spans of the relative clauses in ``text``, from the parse: the subtree of each token with a `relative_clause` label (the
    commas around it are punctuation in the list gap). Once per sentence per run; the run's own parse when it is
    the full parser (``lemma`` declared). Without the full parser there are none (recorded)."""
    if text in run.cache.clauses:
        _hit(run)
        return run.cache.clauses[text]
    from kgspin_core.utils.nlp import get_nlp_full
    try:
        doc = parsed(text, run) if run.index_folds.has("lemma") else get_nlp_full()(text)
    except OSError as exc:
        record_swallow("surface.dispatch.clause_spans", exc)
        run.cache.clauses[text] = []
        return []
    from kgspin_core.surface.parser_facts import active
    labels = active(reader="surface.dispatch.clause_spans").dep["relative_clause"]
    out = []
    for tok in doc:
        if tok.dep_ in labels:
            sub = list(tok.subtree)
            out.append((sub[0].idx, sub[-1].idx + len(sub[-1].text)))
    run.cache.clauses[text] = out
    return out
