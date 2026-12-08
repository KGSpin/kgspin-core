"""Anchor scanning for the Emergent Extraction Strategy.

Wave E carve (2026-04-22): relocated from ``fan_out.py`` per the
Wave B blueprint. Scans sentences for relationship predicate anchors
(keyword path) and
builds the deterministic anchor registry from the bundle's type
hierarchy.

Public surface is preserved via re-export from
``kgspin_core.execution.fan_out``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ._anchor_reachability import phrase_scan_enabled
from .anchor_head_gate import ANCHOR_SIGNAL_STRENGTH_KEY
from ._fan_out_types import AnchorHit, AnchorScannerConfig
from .embeddings import EmbeddingEngine
from kgspin_core.surface import dispatch as _surface


#: The pack block the scanner's stopword filter reads, whole.
STOPWORD_BLOCK = "function_words"

#: BUG-987: the ``clause_punctuation`` group (language pack) that cuts a sentence into clauses. A phrase anchor
#: written again in a LATER clause is a new trigger with its own subject, never a repeat of the first.
CLAUSE_CUT_GROUP = "clause_cut"


def _clause_cut_chars() -> str:
    """The run's clause-cut characters (``clause_punctuation.clause_cut``). The scanner also runs outside a run (a
    library caller, a test double with no pack bound); with no pack bound it holds no clause punctuation, so a
    sentence is one clause - the scanner's behaviour before BUG-987. A bound pack without the group is refused by
    name (``ParserFactsRefusal``): core holds no fallback literal."""
    from kgspin_core.surface.parser_facts import ParserFactsRefusal, active
    try:
        facts = active(reader="anchor_scanner: clause of a repeated phrase anchor")
    except ParserFactsRefusal:
        return ""
    return facts.punct[CLAUSE_CUT_GROUP]


def _clause_of(text: str, at: int, cut: str) -> int:
    """How many clause-cut characters stand before ``at`` in ``text``: the clause index of a position."""
    return sum(1 for ch in text[:max(0, at)] if ch in cut) if cut else 0


def anchor_stopwords(bundle: Any) -> frozenset:
    """The words a declared WHOLE anchor keyword may not be: the artifact's ``function_words`` block, read
    whole and lower-cased. A bundle without the block is refused by name (``PackBlockMissing``), never read empty."""
    words = bundle.lists.require(STOPWORD_BLOCK, reader="anchor_scanner")
    return frozenset(w.strip().lower() for w in words)


def build_anchor_keyword_map(
    anchor_scan: Optional[Dict[str, Any]],
    stopwords: frozenset = frozenset(),
) -> Dict[str, List[Tuple[str, Dict[str, Any]]]]:
    """Build the reverse map ``keyword.lower() -> [(rel_type, config), ...]``.

    R7/R11 consolidation: this is the
    SINGLE source for the relationship anchor keyword-map, called by BOTH
    pipeline paths:

    * the discovery path (``kg_orchestrator._get_anchor_keyword_map`` →
      ``Stitcher.extract_relationships_anchors``, which matches on spaCy
      ``token.lemma_``), and
    * the fan_out path (``_scan_for_anchors``, which matches on raw token
      split).

    The two paths previously built this map inline and had DRIFTED on exactly
    one axis: the fan_out path filtered a stopword set out of the keyword map
    while the discovery path did not. That difference is
    LIVE behaviour — the financial bundle's enabled anchors include the
    stopword keywords ``is`` (holds_position_at), ``include`` (offers) and
    ``with`` (competes_with) — so it is preserved as the explicit ``stopwords``
    parameter rather than silently unified to one behaviour. Discovery passes
    ``frozenset()`` (no filter); fan_out passes
    :func:`anchor_stopwords` (the pack's ``function_words`` block, read whole).

    Per-entry ``enabled`` is strict-deny.
    Only ``enabled is True`` runs; ``None``/absent and ``False`` both skip.
    The per-entry ``config`` dict (incl. ``confidence``) is
    carried through unchanged so each call site reads the bundle-declared
    value with no fallback.
    """
    keyword_map: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for rel_type, config in (anchor_scan or {}).items():
        if config.get("enabled") is not True:
            continue
        for keyword in config.get("keywords", []):
            kw_lower = str(keyword).lower()
            if kw_lower in stopwords:
                continue
            # A joined-cue declaration (``-x`` / ``x-``) has ONE
            # meaning, the affix one, and lives in the affix table only.
            if joined_cue_form(kw_lower) is not None:
                continue
            keyword_map.setdefault(kw_lower, []).append((rel_type, config))
    return keyword_map


# ── Joined cues ─────────────────────────────────────────────────────────
#
# A cue WRITTEN ONTO an endpoint — ``<X>-based``, ``<X>-powered`` — is one
# whitespace token, so neither the token map (whole cleaned tokens) nor the
# phrase table (whitespace runs) can ever see it. The declaration names the
# side the endpoint stands on by where the joiner is written:
#
#   * a LEADING joiner (``-based``) is a SUFFIX cue: it matches the tail of a
#     token after a joiner, and the token's head before the joiner is the
#     endpoint surface;
#   * a TRAILING joiner (``pre-``) is a PREFIX cue: it matches the start of a
#     token up to a joiner, and the tail after it is the endpoint surface.
#
# The anchor span is the CUE characters only (the recorded span points
# at the match); the endpoint part of the token is a candidate surface, never
# part of the anchor. The cue is compared case-folded, on the token as the
# strip set already cleaned it.
#
# The joiner set is the hyphen and nothing else: the linguistic pack (v6.6.0)
# names no compound joiners, and a set spelled here beyond what the pack or the
# scanner already reads would be invented vocabulary.

#: Characters that join a cue onto an endpoint inside one token.
JOINED_CUE_JOINERS: Tuple[str, ...] = ("-",)

#: The ``match_source`` of a hit formed by a joined cue.
MATCH_SOURCE_AFFIX = "keyword_affix"

SUFFIX_CUE = "suffix"
PREFIX_CUE = "prefix"


def joined_cue_form(keyword: str) -> Optional[Tuple[str, str, str]]:
    """``(side, joiner, cue)`` when ``keyword`` declares a joined cue, else ``None``.

    Well-formed only: one edge carries a joiner, the other does not, the cue
    holds no whitespace and no joiner-only text. A keyword with joiners on
    BOTH edges, or nothing but joiners, is not a joined cue — the load-time
    reachability guard (``_anchor_reachability``) names those as unreachable.
    """
    kw = str(keyword).strip().lower()
    if not kw or any(c.isspace() for c in kw):
        return None
    lead = next((j for j in JOINED_CUE_JOINERS if kw.startswith(j)), None)
    trail = next((j for j in JOINED_CUE_JOINERS if kw.endswith(j)), None)
    if (lead is None) == (trail is None):
        return None
    if lead is not None:
        side, joiner, cue = SUFFIX_CUE, lead, kw[len(lead):]
    else:
        side, joiner, cue = PREFIX_CUE, trail, kw[:-len(trail)]
    if not any(c.isalnum() for c in cue):
        return None
    return side, joiner, cue


# side -> declared lower-cased form (joiner included) -> [(rel_type, config), ...]
AffixTable = Dict[str, Dict[str, List[Tuple[str, Dict[str, Any]]]]]


def build_anchor_affix_table(
    anchor_scan: Optional[Dict[str, Any]],
    stopwords: frozenset = frozenset(),
) -> AffixTable:
    """Every enabled joined-cue declaration, by side. Empty when a bundle
    declares none — and then the scan does no affix work at all (parity)."""
    table: AffixTable = {}
    for rel_type, config in (anchor_scan or {}).items():
        if config.get("enabled") is not True:
            continue
        for keyword in config.get("keywords", []):
            kw_lower = str(keyword).strip().lower()
            if kw_lower in stopwords:
                continue
            form = joined_cue_form(kw_lower)
            if form is None:
                continue
            table.setdefault(form[0], {}).setdefault(kw_lower, []).append(
                (rel_type, config))
    return table


def joined_cue_matches(
    clean_token: str, table: AffixTable,
) -> List[Tuple[str, int, int, str, Dict[str, Any]]]:
    """``[(declared_form, cue_start, cue_end, rel_type, config)]`` for one
    cleaned token. Offsets are WITHIN the token; the endpoint side of the
    joiner must hold a word character, so a bare ``-based`` (no endpoint) and a
    token with no joiner (``database``) never match."""
    out: List[Tuple[str, int, int, str, Dict[str, Any]]] = []
    n = len(clean_token)
    for k, ch in enumerate(clean_token):
        if ch not in JOINED_CUE_JOINERS:
            continue
        head, tail = clean_token[:k], clean_token[k + 1:]
        if any(c.isalnum() for c in head):
            form = clean_token[k:]
            for rel_type, config in table.get(SUFFIX_CUE, {}).get(form, ()):
                out.append((form, k + 1, n, rel_type, config))
        if any(c.isalnum() for c in tail):
            form = clean_token[:k + 1]
            for rel_type, config in table.get(PREFIX_CUE, {}).get(form, ()):
                out.append((form, 0, k, rel_type, config))
    return out


def stopword_anchor_tokens(anchor_scan: Optional[Dict[str, Any]], stopwords: frozenset) -> List[Tuple[str, str]]:
    """``[(predicate, token)]`` for every declared keyword the stopword filter drops.

    The drop is silent at map build; this is the read the load-time
    warning makes, from the same set (:func:`anchor_stopwords`), so the two can never disagree.
    """
    out: List[Tuple[str, str]] = []
    for rel_type, config in sorted((anchor_scan or {}).items()):
        for keyword in (config or {}).get("keywords", []) or ():
            if str(keyword).strip().lower() in stopwords:
                out.append((rel_type, str(keyword)))
    return out


# ── Multi-word anchor phrase table (F2-core) ───────────────────────────
#
# Without this table, fan-out's Path 2 matched single
# tokens only, so bundle keywords like ``a treatment for`` / ``is
# indicated for`` could never anchor (RCA-2 S1 drop point). The phrase
# table indexes multi-word keywords by FIRST token; the per-sentence scan
# stays O(sentence): one pass over the cleaned tokens, a dict probe per
# position, and a bounded tuple comparison only on first-token hits — no
# per-keyword rescans.
#
# vp-eng Major Vigilance (binding): the table is pre-built ONCE per
# bundle load via the ``id(bundle)``-keyed module cache below (the same
# memoization pattern as ``type_scorer._keyword_type_index_cache`` —
# see ``entity_detection/cache_prewarm.py``), never per sentence or per
# candidate.

# first_token -> [(phrase_tokens, phrase_text, rel_type, config), ...]
PhraseTable = Dict[str, List[Tuple[Tuple[str, ...], str, str, Dict[str, Any]]]]

_TOKEN_STRIP_CHARS = ".,;:!?\"'()[]"

_phrase_table_cache: Dict[int, PhraseTable] = {}


def build_anchor_phrase_table(
    anchor_scan: Optional[Dict[str, Any]],
    stopwords: frozenset = frozenset(),
) -> PhraseTable:
    """Build the multi-word keyword phrase table.

    Only keywords containing whitespace land here — single-token keywords
    stay on the existing ``build_anchor_keyword_map`` path, so behavior is
    byte-identical when a bundle declares no multi-word keywords (parity).
    Phrase tokens are cleaned with the same strip set Path 2 applies to
    sentence tokens so the two tokenizations can never drift. The
    whole-keyword stopword filter matches ``build_anchor_keyword_map``'s
    rule (exact-string membership); multi-word phrases are by construction
    never in the single-token stopword set, which is the stopword filter's
    design intent — generic single tokens are suppressed, multi-word forms
    are the sanctioned alternative.
    """
    table: PhraseTable = {}
    for rel_type, config in (anchor_scan or {}).items():
        if config.get("enabled") is not True:
            continue
        for keyword in config.get("keywords", []):
            kw_lower = str(keyword).lower().strip()
            if kw_lower in stopwords:
                continue
            tokens = tuple(
                t.strip(_TOKEN_STRIP_CHARS) for t in kw_lower.split()
            )
            tokens = tuple(t for t in tokens if t)
            if len(tokens) < 2:
                continue
            table.setdefault(tokens[0], []).append(
                (tokens, kw_lower, rel_type, config)
            )
    return table



def _anchor_scan(bundle: Any) -> Dict[str, Dict[str, Any]]:
    """Every predicate as the anchor scanner reads it:
    ``{predicate: bundle.relationships[predicate].anchor_scan}``, in artifact order."""
    return {name: rel.anchor_scan for name, rel in bundle.relationships.items()}

def _cue_fold(bundle: Any) -> Dict[str, Any]:
    """``{predicate: bundle.relationships[predicate].cue_fold}`` — each predicate's anchor fold under surface v2."""
    return {name: rel.cue_fold for name, rel in bundle.relationships.items()}

def get_anchor_phrase_table(bundle: Any) -> PhraseTable:
    """Return the per-bundle phrase table, building it at most once per
    bundle load (``id(bundle)``-keyed memoization).

    Unlike the sibling ``id(bundle)`` caches, the entry is EVICTED when
    the bundle is garbage-collected (``weakref.finalize``): a later
    bundle can legitimately reuse the dead bundle's ``id`` and must not
    inherit its phrase table. A non-weakref-able bundle is not cached at
    all (correctness over memoization)."""
    import weakref

    key = id(bundle)
    cached = _phrase_table_cache.get(key)
    if cached is None:
        cached = build_anchor_phrase_table(
            _anchor_scan(bundle),
            stopwords=anchor_stopwords(bundle),
        )
        try:
            weakref.finalize(bundle, _phrase_table_cache.pop, key, None)
        except TypeError:
            return cached
        _phrase_table_cache[key] = cached
    return cached


def _scan_for_anchors(
    sentences: List[Dict[str, Any]],
    bundle: Any,
    embedding_engine: Optional[EmbeddingEngine] = None,  # noqa: ARG001  # positional slot kept: callers pass it positionally
    config: Optional[AnchorScannerConfig] = None,
) -> List[AnchorHit]:
    """Scan sentences for relationship predicate anchors.

    ONE path: scan tokens for anchor keywords from each predicate's
    ``relationships.<REL_NAME>.anchors`` (``RelationshipView.anchor_scan``).

    There used to be a second, centroid-similarity path. It was disabled in
    the stopword hardening below (it fired 4-5 predicates on the same sentence and set
    anchor_span to the whole sentence, bypassing the SVO ordering filter) and
    REMOVED later with the rest of the
    mechanism. ``embedding_engine`` is still accepted because callers pass it
    positionally; nothing here reads it.

    Stopword hardening that remains:
      - Generic stopword keywords (e.g. 'with', 'in', 'on', 'at', 'by', 'of',
        'for', 'from', 'include', 'part') are filtered out of the keyword_map
        because they fire on every sentence and produce nonsense anchors.
        Predicates that rely on these tokens should use multi-word phrases
        (e.g. 'competes with') instead.
    """
    if config is None:
        config = AnchorScannerConfig()

    hits: List[AnchorHit] = []

    # Build keyword map via the single shared builder (R7/R11). EVERY path
    # filters the stopword set: this scan and the phrase
    # table both pass :func:`anchor_stopwords` (the pack's ``function_words``; the comment here
    # once said the discovery path passed none; it did not). A
    # declared WHOLE keyword in the set is dropped; a multi-word phrase
    # containing a stopword ("is a subsidiary of") is kept. The dropped
    # declarations are warned at bundle load (``stopword_anchor_tokens``).
    #
    # Relationship/predicate anchors live in domain bundles only.
    # Common YAML (``en-linguistic-v1.yaml``) does NOT contain
    # predicate_anchors: relationships are never universal across domains, and
    # unioning universal prose anchors with bundle-local ones was tried and
    # broke a fan-out self-reference signal.
    _stopwords = anchor_stopwords(bundle)
    keyword_map = build_anchor_keyword_map(
        _anchor_scan(bundle),
        stopwords=_stopwords,
    )

    # F2-core: multi-word keywords —
    # pre-built once per bundle load.
    #
    # WHO GETS THE PHRASE TABLE —
    # ONE function decides, ``_anchor_reachability.phrase_scan_enabled``:
    #
    #   * the v6.3 NATIVE loader: ALWAYS. The toggle this branch was born
    #     behind (`entity_constraints.precision_pass.anchor_phrase_scan_enabled`,
    #     default OFF for parity) has no legal home in the v6.3.1 schema, and
    #     it is deliberately not given one — "an opt-in that leaves 33 declared
    #     anchors across 6 predicates silently dead is the
    #     failure-that-reports-success class, not a feature". On the shipped
    #     financial artifact those 33 include every anchor of
    #     `is_subsidiary_of` and all 14 `holds_position_at` C-suite titles.
    #   * the LEGACY v0.2.x loader: the declared opt-in, unchanged and still
    #     default OFF, so no legacy bundle's behaviour moves.
    #
    # The decision lives in that one function, not here, because the load-time
    # reachability guard reads it too. Two copies is how a guard drifts away
    # from the behaviour it guards.
    phrase_table = (
        get_anchor_phrase_table(bundle) if phrase_scan_enabled(bundle) else {}
    )
    # Joined cues (``-based``). Empty unless the bundle declares one,
    # and an empty table skips the per-token joiner probe entirely.
    affix_table = build_anchor_affix_table(
        _anchor_scan(bundle),
        stopwords=_stopwords,
    )

    # Under ``surface: v2`` the same declared keywords are also matched by the compiled
    # Matcher on SurfaceIndex token folds — a match the v1 lower-cased token compare missed (a lemma or norm
    # variant) adds a hit. Under v1 nothing below runs.
    _v2 = _surface.active()
    _v2_compiled = None
    if _v2 is not None:
        _v2_compiled = _surface.compile_anchor_keywords(_v2, [
            *((kw, rel, cfg) for kw, pairs in keyword_map.items() for rel, cfg in pairs),
            *((ptext, rel, cfg) for cands in phrase_table.values() for _pt, ptext, rel, cfg in cands),
        ], cue_folds=_cue_fold(bundle))

    _cut = _clause_cut_chars() if (phrase_table or _v2_compiled is not None) else ""
    for sent in sentences:
        text = sent["text"]
        sent_idx = sent["index"]
        chunk_id = sent.get("chunk_id", "")
        char_offset = sent.get("char_offset", 0)
        #  Section context from DocumentParser
        _sec_id = sent.get("section_id", "default")
        _sec_title = sent.get("section_title", "")

        # --- Keyword matching ---
        text_lower = text.lower()
        tokens = text_lower.split()
        # Tokens are cleaned ONCE per sentence and shared by the
        # single-token and phrase branches (identical strip set).
        clean_tokens = [t.strip(_TOKEN_STRIP_CHARS) for t in tokens]
        # REAL token offsets, computed once in the same single pass.
        #
        # ``anchor_start`` used to be ``text_lower.find(clean_token)``: the
        # FIRST substring occurrence anywhere in the sentence. The firing
        # decision was already correct here (``clean_token in keyword_map`` over
        # split tokens IS a boundary test) but the POSITION it recorded was not:
        # for "the board is chaired by ..." the token "is" reports the "is"
        # inside "th-IS" if one occurs earlier, and every consumer of the span —
        # SVO ordering, the negation window's span-disjointness check, the
        # attribution record's ``trigger_span`` — reads that wrong offset.
        #
        # A recorded span that does not point at the match is the same defect
        # class as a recorded ``match`` mode that was not used: the instrument
        # describing something the mechanism did not do.
        _tok_start: List[int] = []
        _scan = 0
        for _raw in tokens:
            _at = text_lower.find(_raw, _scan)
            _tok_start.append(_at)
            _scan = _at + len(_raw)

        def _span_of(index: int) -> Tuple[int, int]:
            """(start, end) of the CLEANED token at ``index``, in sentence chars."""
            raw = tokens[index]
            lead = len(raw) - len(raw.lstrip(_TOKEN_STRIP_CHARS))
            start = _tok_start[index] + lead
            return start, start + len(clean_tokens[index])
        for i, clean_token in enumerate(clean_tokens):
            if clean_token in keyword_map:
                for rel_type, rel_config in keyword_map[clean_token]:
                    # Anchor position within the sentence (M-86-2), from the
                    # token that ACTUALLY matched — see _span_of above.
                    anchor_start, anchor_end = _span_of(i)
                    # The bundle's own spelling for this keyword. The map is
                    # keyed on ``keyword.lower()``, so the declared casing is
                    # only recoverable from the config that carried it.
                    _declared = next(
                        (str(k) for k in (rel_config.get("keywords") or ())
                         if str(k).lower() == clean_token),
                        clean_token,
                    )

                    hits.append(AnchorHit(
                        sentence_text=text,
                        sentence_index=sent_idx,
                        chunk_id=chunk_id,
                        predicate=rel_type,
                        similarity=0.0,
                        threshold_used=0.0,
                        anchor_span=clean_token,
                        match_source="keyword",
                        char_offset=char_offset,
                        # Read confidence from the
                        # bundle entry, no fallback. The sibling
                        # path in stitcher.py reads the same field
                        # — the prior 0.5 here vs 0.80 there is
                        # exactly the kind of "two defaults for one
                        # field" divergence the no-fallback rule forbids.
                        confidence=float(rel_config[ANCHOR_SIGNAL_STRENGTH_KEY]),
                        anchor_start=anchor_start if anchor_start >= 0 else 0,
                        anchor_end=anchor_end,
                        section_id=_sec_id,
                        section_title=_sec_title,
                        # Provenance, unfolded and kept apart:
                        # what the BUNDLE declares vs what the
                        # DOCUMENT says. ``anchor_span`` above stays folded and
                        # unchanged because three sites match on it.
                        declared_token=_declared,
                        matched_surface=text[anchor_start:anchor_end],
                    ))

        # --- Path 2a': joined cues ---
        # The same cleaned token, probed at each joiner it holds. The span is
        # the CUE characters only; the endpoint before (suffix cue) or after
        # (prefix cue) the joiner stays a candidate surface.
        if affix_table:
            for i, clean_token in enumerate(clean_tokens):
                if not any(j in clean_token for j in JOINED_CUE_JOINERS):
                    continue
                tok_start, _ = _span_of(i)
                for form, c0, c1, rel_type, rel_config in joined_cue_matches(
                        clean_token, affix_table):
                    anchor_start, anchor_end = tok_start + c0, tok_start + c1
                    hits.append(AnchorHit(
                        sentence_text=text,
                        sentence_index=sent_idx,
                        chunk_id=chunk_id,
                        predicate=rel_type,
                        similarity=0.0,
                        threshold_used=0.0,
                        anchor_span=clean_token[c0:c1],
                        match_source=MATCH_SOURCE_AFFIX,
                        char_offset=char_offset,
                        confidence=float(rel_config[ANCHOR_SIGNAL_STRENGTH_KEY]),
                        anchor_start=anchor_start if anchor_start >= 0 else 0,
                        anchor_end=anchor_end,
                        section_id=_sec_id,
                        section_title=_sec_title,
                        # The declared form carries the joiner (``-based``):
                        # it is the BUNDLE's spelling, and the key ``bind``
                        # lookups use; the surface is the document's cue.
                        declared_token=next(
                            (str(k) for k in (rel_config.get("keywords") or ())
                             if str(k).strip().lower() == form),
                            form,
                        ),
                        matched_surface=text[anchor_start:anchor_end],
                    ))

        # --- Path 2b: multi-word keyword (phrase) matching (F2-core) ---
        # Single pass over the SAME cleaned tokens: a dict probe per
        # position; on a first-token hit, a bounded tuple comparison
        # against the candidate phrases. O(sentence) — no per-keyword
        # rescans (vp-eng Major Vigilance, binding).
        if phrase_table:
            n_tokens = len(clean_tokens)
            for i, clean_token in enumerate(clean_tokens):
                candidates = phrase_table.get(clean_token)
                if not candidates:
                    continue
                for phrase_tokens, phrase_text, rel_type, rel_config in candidates:
                    plen = len(phrase_tokens)
                    if i + plen > n_tokens:
                        continue
                    if tuple(clean_tokens[i:i + plen]) != phrase_tokens:
                        continue
                    # The run's REAL span, from the tokens that
                    # matched. ``text_lower.find(phrase_text)`` found the first
                    # occurrence of the phrase ANYWHERE, and its documented
                    # fallback ("tokens matched across punctuation the verbatim
                    # find can't see") fired whenever the phrase was separated
                    # by punctuation — which is precisely when the two
                    # positions differ. The token run needs no search: it is
                    # already located.
                    anchor_start, _ = _span_of(i)
                    _, anchor_end = _span_of(i + plen - 1)
                    # One hit per (sentence, predicate, phrase, CLAUSE): a repeat
                    # inside one clause adds no information, but a repeat in a
                    # later clause (past the pack's clause_cut) is that clause's
                    # own trigger (BUG-987: "A competes with B; C competes with D")
                    _cl = _clause_of(text, anchor_start, _cut)
                    duplicate = any(
                        h.sentence_index == sent_idx
                        and h.predicate == rel_type
                        and h.anchor_span == phrase_text
                        and _clause_of(text, h.anchor_start, _cut) == _cl
                        for h in hits
                    )
                    if duplicate:
                        continue
                    hits.append(AnchorHit(
                        sentence_text=text,
                        sentence_index=sent_idx,
                        chunk_id=chunk_id,
                        predicate=rel_type,
                        similarity=0.0,
                        threshold_used=0.0,
                        anchor_span=phrase_text,
                        match_source="keyword",
                        char_offset=char_offset,
                        # Bundle-declared confidence,
                        # no fallback — same field the single-token
                        # branch reads.
                        confidence=float(rel_config[ANCHOR_SIGNAL_STRENGTH_KEY]),
                        anchor_start=anchor_start if anchor_start >= 0 else 0,
                        anchor_end=anchor_end,
                        section_id=_sec_id,
                        section_title=_sec_title,
                        # Provenance. The phrase branch
                        # already held the BUNDLE's text in ``phrase_text`` —
                        # lower-cased — while the single-token branch held the
                        # DOCUMENT's. Both are now stated rather than inferred.
                        declared_token=next(
                            (str(k) for k in (rel_config.get("keywords") or ())
                             if str(k).lower().strip() == phrase_text),
                            phrase_text,
                        ),
                        matched_surface=text[anchor_start:anchor_end],
                    ))

        if _v2_compiled is not None:
            for a0, a1, kw, rel_type, rel_config, _fold in _surface.anchor_matches_v2(_v2, text, *_v2_compiled):
                # a repeat of the same keyword counts as a duplicate only inside one clause (BUG-987)
                if any(h.sentence_index == sent_idx and h.predicate == rel_type
                       and (h.anchor_start < a1 and a0 < h.anchor_end
                            or h.anchor_span == kw and _clause_of(text, h.anchor_start, _cut) == _clause_of(text, a0, _cut))
                       for h in hits):
                    continue
                hits.append(AnchorHit(
                    sentence_text=text,
                    sentence_index=sent_idx,
                    chunk_id=chunk_id,
                    predicate=rel_type,
                    similarity=0.0,
                    threshold_used=0.0,
                    anchor_span=kw,
                    match_source="keyword",
                    char_offset=char_offset,
                    confidence=float(rel_config[ANCHOR_SIGNAL_STRENGTH_KEY]),
                    anchor_start=a0,
                    anchor_end=a1,
                    section_id=_sec_id,
                    section_title=_sec_title,
                    declared_token=next(
                        (str(k) for k in (rel_config.get("keywords") or ())
                         if str(k).lower().strip() == kw),
                        kw,
                    ),
                    matched_surface=text[a0:a1],
                ))

    hits.sort(key=lambda h: (h.sentence_index, -h.similarity))
    return hits


@dataclass
class DeterministicAnchor:
    """A high-confidence lexical anchor from the bundle type hierarchy ()."""
    pattern: str           # The anchor pattern (e.g., "®", "Inc.", "Mr.")
    pattern_lower: str     # Lowercased for case-insensitive matching
    direction: str         # "prefix" or "suffix"
    implied_type: str      # The entity type this anchor implies (e.g., "BRANDED_PRODUCT")
    strip: bool            # True = remove anchor from entity name (decorator), False = keep (constituent)


#: The bundle key carrying per-type anchor patterns. Renamed from
#: ``deterministic_anchors`` by a rename so the
#: field, the credibility pool family (``semantic_anchor``) and the typing
#: ledger all use ONE name. Declared as a constant so the read site and the
#: contract test cannot drift apart.
import logging


logger = logging.getLogger(__name__)

#: The anchor entry's ASSIGNED strength (v5 naming wave). Applies to entity AND
#: relationship anchors alike: the fleet-wide rule reserves ``confidence`` for
#: estimates the engine produced, and an author-set dial is not one.
#:
#: IMPORTED, never redefined. This module previously carried its own copy of the
#: literal, and the two definitions are exactly how a half-rename ships: both
#: spellings import cleanly, and the disagreement surfaces only at runtime on
#: whichever path reads the other module's copy. One definition, one rename.

SEMANTIC_ANCHORS_KEY = "semantic_anchors"

#: The pre-rename spelling. Read by NOTHING — it exists so a bundle still
#: carrying it is DETECTED and reported, not silently ignored.
#:
#: A clean break is not the same as a silent break. Dropping the old key with no
#: announcement would create a fresh silent-degrade site of exactly the kind
#: WS-B-beta-1's B5 work spent a sprint removing: the bundle would contribute
#: zero anchors, every downstream count would move, and nothing would say why.
LEGACY_ANCHORS_KEY = "deterministic_anchors"


# `_build_deterministic_anchor_registry` STOOD HERE and is REMOVED
# (docs/refactor/naming-parity/entity_constraints.types.md): callerless since the
# legacy extractors went, and its reads (`entity_constraints.types_hierarchy` /
# `entity_constraints.types`) name a block no v6.3 artifact carries. Anchor
# typing on v6.3 is the `evidence_anchors` step over `ontology.<TYPE>.anchors`.


__all__ = [
    "DeterministicAnchor",
    "STOPWORD_BLOCK",
    "anchor_stopwords",
    "build_anchor_affix_table",
    "build_anchor_keyword_map",
    "build_anchor_phrase_table",
    "JOINED_CUE_JOINERS",
    "joined_cue_form",
    "joined_cue_matches",
    "MATCH_SOURCE_AFFIX",
    "get_anchor_phrase_table",
    "LEGACY_ANCHORS_KEY",
    "ANCHOR_SIGNAL_STRENGTH_KEY",
    "SEMANTIC_ANCHORS_KEY",
    "_scan_for_anchors",
]
