"""The CUE SET and the SPAN CLAIM — rel-first formation, with no vocabulary.

WHAT THIS REPLACES, AND WHY A SUM RATHER THAN A PHRASE
--------------------------------------------------------
A relationship anchor has been an exact trigger PHRASE plus a syntactic walk
from that phrase. Measured on five real filings, that shape cost 63 of 92
adjudicated product edges: 37 of the misses were colon lists whose lead-in was
some OTHER wording of the same idea, and the mirror defect seated geography in
the object seat because the walk lands on a syntactic head rather than on a
typed thing. Every wording variant needed its own entry, and the entry that
matched sprayed 76% noise on the sentences it happened to hit.

The alternative is the stated requirement, verbatim in substance: *"weight multiple
anchors as a means not exact phrase so product and include are 2 anchors that
together regardless of order in the same sentence seem like high confidence"*.
So a predicate may declare a CUE SET — tokens with weights and a threshold —
and a sentence whose present cues sum to the threshold CLAIMS the span for that
predicate. Order-free, each declared cue counted once, no phrase to miss.

EVERY TOKEN, WEIGHT AND THRESHOLD IS THE ARTIFACT'S
-----------------------------------------------------
This module holds no cue, no weight, no threshold and no type name. It holds
the SCORING RULE and the SHAPE TESTS, which are orthography and arithmetic and
true of every domain. An artifact that declares no ``cues`` block compiles to
``None`` here, every caller's guard reads false, and the engine forms exactly
the edges it formed before the block existed (AC-6 arm C).

THE SHAPE TESTS ARE ORTHOGRAPHY, NOT VOCABULARY
-------------------------------------------------
``is_proper_noun_shaped`` asks whether a surface CARRIES A NAME: a capitalised
run, or an ALL-CAPS token of at least three letters. That is design rule 3
— *"all caps is probably an indicator or proper noun which should already be
flagged as a potential ent in any span"* — and it is the only thing standing
between the object seat and the common-noun heads ("lenses", "services",
"patents") the syntactic walk used to seat. It is a property of writing
systems, not of finance.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

from kgspin_core.execution._word_edges import lower_in_place, search_stem
from kgspin_core.surface.patterns import active_block, matches

__all__ = [
    "AMBIGUOUS_TYPE_SIGNATURE",
    "HEAD_NOT_NAME_SHAPED",
    "HEAD_NO_REMAINDER",
    "HEAD_POSSESSIVE_CLITIC",
    "HeadRun",
    "cue_scan_residue",
    "mask_spans",
    "BIND_NOT_ADMITTED",
    "CueHit",
    "CueScore",
    "CueSet",
    "CueToken",
    "OBJECT_SEAT_TYPED_OFFERINGS",
    "SPAN_CLAIM_MECHANISM",
    "SPAN_MEMBER_BIRTH",
    "TYPE_SIGNATURE_MECHANISM",
    "compile_cue_block",
    "is_proper_noun_shaped",
    "master_head_run",
    "possessive_after",
    "proper_noun_runs",
    "score_sentence",
]

#: The mechanism names this sprint adds to the closed R10 roster. Declared here
#: rather than inline at the ``_mark`` call sites so the roster, the capability
#: declaration and the emitter cannot spell one of them differently — the
#: failure mode ``mechanisms.py``'s own docstring names ("a probe goes green the
#: day someone renames the mechanism it was watching").
SPAN_CLAIM_MECHANISM = "offers_span_claim"
TYPE_SIGNATURE_MECHANISM = "type_signature"

#: AMENDMENT-3. A candidate SYNTHESISED inside a claimed span
#: because it is proper-noun-shaped and no detector born it. The value is the
#: candidate's ``birth`` attribute and the ledger's reason code.
SPAN_MEMBER_BIRTH = "span_member"

#: Load-time refusal reason codes (T2 and T4). Both are contract-1.3
#: ``reason_code`` values and both name a state the artifact is in, never a
#: document.
AMBIGUOUS_TYPE_SIGNATURE = "ambiguous_type_signature"
BIND_NOT_ADMITTED = "bind_not_admitted_for_cue_predicate"

#: The ``formation.object_seat`` word that arms the typed-offering seat. The
#: other declared word is the pre-sprint rule and arms nothing.
OBJECT_SEAT_TYPED_OFFERINGS = "typed_offerings_in_span"

#: Load-time refusal reason code: a cue block on a predicate that arms neither seat that
#: scores a cue vector.
CUE_BLOCK_UNREAD = "cue_block_unread_by_any_flow"

#: The ONLY two formation switches under which a cue vector is scored: the
#: ent-first type signature (``extract_relationships_trigger`` — the signature
#: and list-unit arms) and the rel-first claimed-span seat (``claim_spans``).
#: Every scoring read is gated by one of them on the PREDICATE, so a predicate
#: arming neither has a ``threshold`` and ``tokens[].weight`` no flow can read,
#: whatever flow it runs on.
CUE_SCORING_FORMATIONS = ("type_signature", "object_seat")


def unread_cue_blocks(bundle: Any) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    """``((predicate, cue tokens), ...)`` — every cue block no flow can score.

    Decided from the artifact alone: the switches are per predicate, so no
    flow composition can make these blocks read. Pure; the loader refuses on a
    non-empty answer and the blueprint compiler may call it before it writes.
    """
    from kgspin_core.execution._native_formation import formation_enabled

    out = []
    for name in sorted(bundle.relationships):
        cue_set = bundle.relationships[name].cues
        if cue_set is None:
            continue
        if any(formation_enabled(bundle, name, f) for f in CUE_SCORING_FORMATIONS):
            continue
        out.append((str(name), tuple(t.token for t in cue_set.tokens)))
    return tuple(out)

#: Held row C8a/C8b: which token is written as a name is the language
#: pack's `proper_noun_patterns`, read whole through the run's binding (`surface/patterns.active_block`). The capital
#: tests and the all-capitals letter count (`>= 3`) that lived here are gone; the count is removed, as F1 §8 ruled.
_PROPER_NOUN_BLOCK = "proper_noun_patterns"

#: The possessive clitics a self-reference can carry. ASCII and typographic
#: apostrophe, and the bare trailing apostrophe English plurals take. This is
#: punctuation, not vocabulary: no word of any domain appears in it.
# A written possessive is the pack's `possessive_clitics` (``_possessive()``)


def _possessive() -> Any:
    from kgspin_core.surface.parser_facts import active
    return active(reader="execution._cue_claim").clitic_any

#: A word boundary that does not treat a trailing morpheme as a new word — the
#: stemming rule below is a PREFIX match at a word boundary, so "product"
#: reaches "products" and "include" reaches "includes"/"including" without this
#: module ever learning an English suffix list.
_WORD = re.compile(r"[A-Za-z0-9]+")

#: Trimmed from a token's edges before the shape test. Punctuation and the
#: brand marks — everything a writer puts AROUND a name.
_EDGE_PUNCT = " \t\r\n.,;:!?()[]{}\"'\u2018\u2019\u201c\u201d\u00ae\u2122\u2120\u00a9*\u2020\u2021"



@dataclass(frozen=True)
class CueToken:
    """One declared cue: the token, whether it stems, and its weight."""

    token: str
    weight: float
    stem: bool = False

    @property
    def key(self) -> str:
        """The identity a cue is counted ONCE under, per sentence."""
        return self.token.lower()


@dataclass(frozen=True)
class CueSet:
    """A predicate's declared cue vector and the threshold it must reach."""

    threshold: float
    tokens: Tuple[CueToken, ...]

    @property
    def maximum(self) -> float:
        """The vector's theoretical maximum sum.

        The design's §4 invalidity trigger reads this: a run reporting a cue
        sum above it has a measurement defect, not a better model, and the
        quantity has to be computable from the declaration alone for that check
        to mean anything.
        """
        return round(sum(t.weight for t in self.tokens), 6)


@dataclass(frozen=True)
class CueHit:
    """One cue that was present, which SPELLING of it matched, and where."""

    token: str
    weight: float
    at: int
    #: The alternative that actually matched. A cue may name more than one
    #: spelling of itself (``®|™``), and the mark that also declares
    #: ``use: trigger`` must not then be summed a SECOND time under its own
    #: entry — it is one declaration wearing two hats, not two pieces of
    #: evidence. This is what the de-duplication in ``score_sentence`` keys on.
    spelling: str = ""


@dataclass(frozen=True)
class CueScore:
    """What one sentence scored against one cue set."""

    total: float
    hits: Tuple[CueHit, ...]
    threshold: float
    #: The theoretical maximum of everything that could have been summed on
    #: THIS sentence — the declared vector plus any trigger-use mark not
    #: already spelled in it. The design's §4 invalidity trigger reads it, so
    #: it must come from the same sources the sum does or the check is
    #: comparing a number against a different number's bound.
    maximum: float = 0.0
    #: D3 — the spans BLANKED before the
    #: scan: every detected candidate span the caller passed, and every
    #: proper-noun run in the sentence. Carried so the ledger can show WHAT the
    #: cue was not allowed to be read in; a cue sum with no record of its
    #: residue cannot be told apart from one scored on the raw sentence.
    masked: Tuple[Tuple[int, int], ...] = ()

    @property
    def claimed(self) -> bool:
        return self.total >= self.threshold

    @property
    def first_cue_at(self) -> Optional[int]:
        return min((h.at for h in self.hits), default=None)

    def ledger(self) -> dict:
        return {
            "cues": [h.token for h in self.hits],
            "cue_sum": round(self.total, 6),
            "threshold": round(self.threshold, 6),
            # D3. The demo signal names this field: a reader comparing a run
            # against the 2026-09-12 arms has to be able to see that the GS
            # "Global Banking & Markets" sentence now scores its cue on a
            # residue with that name blanked out of it.
            "masked_spans": [list(s) for s in self.masked],
        }


def _number(raw: Any, where: str, field: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"{where}.{field} is {raw!r}, which is not a number. A cue weight "
            f"that cannot be summed would make the claim silently unreachable "
            f"— the declared-and-inert class this repo refuses at load."
        ) from None
    if not (0.0 <= value <= 100.0):
        raise ValueError(
            f"{where}.{field} is {value!r}, outside [0, 100]. A negative weight "
            f"would let one cue CANCEL another, which is not what a sum of "
            f"present cues means."
        )
    return value


def _threshold(raw: Any, where: str) -> float:
    """A cue block's threshold: a number above 0 and at most 100, the same upper bound as a weight.

    A number written as a string ("0.5") is read as that number, as a weight is. A boolean is refused: ``True`` reads
    as 1.0 in Python, but it is not a threshold anyone wrote on purpose."""
    field = f"{where}.threshold"
    if isinstance(raw, bool):
        raise ValueError(f"{field} is {raw!r}, a boolean. The threshold must be a number above 0.")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{field} is {raw!r}, which is not a number. The threshold must be a number above 0.") from None
    if math.isnan(value):
        raise ValueError(f"{field} is nan, which is not a number. The threshold must be a number above 0.")
    if value <= 0.0:
        raise ValueError(
            f"{field} is {value!r}. A sentence carrying no cue at all sums to 0 and reaches a threshold of 0, so "
            f"every sentence would be claimed; the threshold must be above 0."
        )
    if value > 100.0:
        raise ValueError(f"{field} is {value!r}, above 100. The threshold must be above 0 and at most 100.")
    return value


def compile_cue_block(raw: Any, *, where: str,
                      resolve_ref: Optional[Any] = None) -> Optional[CueSet]:
    """Compile ``relationships.<REL>.cues``, or ``None`` when it is absent.

    ABSENT ⇒ ``None`` ⇒ the predicate forms exactly as it did before this
    sprint. Every OTHER malformed shape RAISES, at load, where the artifact is
    seen whole and the refusal can name the entry: a cue block that parsed but
    scored nothing would leave the predicate looking armed and forming no edge,
    which is indistinguishable from a document that says nothing.

    ``resolve_ref(path) -> Sequence[str]`` resolves a ``{ref, weight}`` entry —
    R1. The brand mark used to reach the cue
    vector through a PRIVILEGE: an ``anchors[]`` entry declaring
    ``use: [assert, trigger]`` with a ``trigger`` sub-block, read by
    a view of its own (removed in schema 6.3.40). R1 retracts the privilege and the
    mark becomes an ORDINARY cue token — but its spellings still live in ONE
    place, the pack's ``brand_symbols``, so the entry names that block by
    reference rather than copying the glyphs into the relationship. Every glyph
    the block lists is then treated identically, which is what a service mark (℠, SM)
    needs and what a copied list could never promise.

    A ref resolves to ONE cue carrying every spelling as an alternation, not to
    one cue per glyph: it is one declaration and it is counted once, so a
    sentence writing both ``®`` and ``™`` does not sum the mark's weight twice.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{where} is {type(raw).__name__}, not a block with `threshold` "
            f"and `tokens`."
        )
    unknown = sorted(set(map(str, raw)) - {"threshold", "tokens"})
    if unknown:
        raise ValueError(
            f"{where} declares {unknown}, which the cue block does not carry. "
            f"An unrecognised key would parse, arm nothing and never announce "
            f"itself."
        )
    if "threshold" not in raw:
        raise ValueError(
            f"{where} declares no `threshold`. Core holds none: a threshold "
            f"chosen by the engine is a tuning decision with no home, and this "
            f"one is the tuning lever."
        )
    threshold = _threshold(raw.get("threshold"), where)
    entries = raw.get("tokens")
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise ValueError(f"{where}.tokens is not a list of cue entries.")
    tokens: list = []
    seen: set = set()
    for position, entry in enumerate(entries):
        at = f"{where}.tokens[{position}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{at} is not a mapping with `token` and `weight`.")
        extra = sorted(set(map(str, entry)) - {"token", "weight", "stem", "ref"})
        if extra:
            raise ValueError(
                f"{at} declares {extra}; a cue entry carries `token` (or "
                f"`ref`), `weight` and optionally `stem`."
            )
        if "ref" in entry and "token" in entry:
            raise ValueError(
                f"{at} declares BOTH `ref` and `token`. A ref names the "
                f"vocabulary block the spellings live in and a token spells "
                f"one out; carrying both is two answers to which is "
                f"authoritative, and the wrong one would be silent."
            )
        if "ref" in entry:
            token = _resolve_cue_ref(entry.get("ref"), at, resolve_ref)
        else:
            token = str(entry.get("token") or "").strip()
        if not token:
            raise ValueError(f"{at}.token is empty.")
        key = token.lower()
        if key in seen:
            raise ValueError(
                f"{at} declares {token!r}, which an earlier entry of {where} "
                f"already declares. Each cue is counted ONCE per sentence, so "
                f"two entries for one token cannot both be honoured and which "
                f"weight applied would depend on authoring order."
            )
        seen.add(key)
        stem = entry.get("stem", False)
        if not isinstance(stem, bool):
            raise ValueError(f"{at}.stem is {stem!r}; it is a boolean.")
        tokens.append(CueToken(token=token,
                               weight=_number(entry.get("weight"), at, "weight"),
                               stem=stem))
    if not tokens:
        raise ValueError(
            f"{where} declares a threshold and NO tokens, so no sentence can "
            f"ever reach it. An unreachable claim is the inert declaration "
            f"this refusal exists to catch."
        )
    return CueSet(threshold=threshold, tokens=tuple(tokens))


#: The one ref namespace a cue entry may name.  ``linguistic/vocabulary/<block>``
#: is the same address the ontology anchors already use for their ``source``,
#: so the two spellings of "these glyphs come from the pack" cannot diverge.
_CUE_REF_PREFIX = "linguistic/vocabulary/"


def _resolve_cue_ref(ref: Any, at: str, resolve_ref: Optional[Any]) -> str:
    """A ``{ref: linguistic/vocabulary/<block>}`` cue, as one alternation (R1).

    REFUSES rather than degrades, at load, on all four ways it can go wrong: a
    namespace core does not serve, a caller with no resolver, an empty block,
    and a block whose entries carry the alternation character. Each of them
    would otherwise produce a cue vector that parses, arms and scores nothing —
    the exact silent-absence class the block's own refusals exist to prevent,
    and the class this whole sprint is an RCA of.
    """
    path = str(ref or "").strip()
    if not path.startswith(_CUE_REF_PREFIX):
        raise ValueError(
            f"{at}.ref is {path!r}; a cue ref names a linguistic-pack "
            f"vocabulary block as {_CUE_REF_PREFIX}<block>."
        )
    block = path[len(_CUE_REF_PREFIX):].strip("/")
    if resolve_ref is None:
        raise ValueError(
            f"{at} declares a ref and this caller supplies no resolver, so "
            f"the block cannot be read. A ref compiled to nothing would arm "
            f"the predicate and score nothing."
        )
    values = [str(v).strip() for v in (resolve_ref(block) or ()) if str(v).strip()]
    if not values:
        raise ValueError(
            f"{at}.ref names the pack block {block!r}, which this artifact's "
            f"linguistic pack does not declare (or declares empty). The cue "
            f"would contribute nothing and the predicate would still read as "
            f"though the mark were a cue."
        )
    bad = sorted(v for v in values if "|" in v)
    if bad:
        raise ValueError(
            f"{at}.ref names the pack block {block!r}, whose entries {bad} "
            f"carry the alternation character '|'. A ref is compiled INTO an "
            f"alternation, so an entry containing one would split into "
            f"spellings the pack never declared."
        )
    # Sorted, so the compiled cue is a function of the block's CONTENT and not
    # of its authoring order — two packs listing the same glyphs compile to the
    # same cue, and a diff of two artifacts says so.
    return "|".join(sorted(set(values)))


def _alternatives(token: str) -> Tuple[str, ...]:
    """A declared cue's alternatives.

    The design writes one cue as ``®|™`` — the mark, as a cue, spelled as the
    same alternation the entry that ASSERTS it carries. Splitting on the pipe
    is the whole of it: the engine learns no symbol, only that a declared cue
    may name more than one spelling of itself.
    """
    parts = [p.strip() for p in token.split("|")]
    return tuple(p for p in parts if p)


def _find(low: str, needle: str, *, stem: bool) -> int:
    """Where ``needle`` occurs in a lower-cased sentence, or -1.

    NOT ``str.find``. A cue is a WORD, and a substring test wearing a word
    boundary's clothes is a defect fixed twice
    already: "line" inside "airline" is not the cue "line". A needle with no
    word characters at all (the mark) is matched as a plain substring, because
    a boundary is not a thing punctuation has.

    THE STEM RULE, AND WHY IT IS A PREFIX WITH NO TAIL BUDGET
    -----------------------------------------------------------
    ``stem: true`` means the cue matches a word it BEGINS. Two arms:

      * the cue is a word-initial prefix — "product" reaches "products" and
        "production"; "commercial" reaches "commercialization";
      * the cue MINUS a final vowel is a word-initial prefix — "include"
        reaches "including", where the suffix elides the silent vowel.

    There is no cap on how far past the cue a match may run, and an earlier
    draft that had one is why this note exists: any cap is a judgement about
    how long an ENGLISH suffix is, made in the engine, and it got "including"
    wrong in one direction and "commercialization" wrong in the other. A cue
    that over-reaches is a CONTENT problem with a content fix — drop ``stem``,
    or declare a narrower token — and the token list is the tuning surface.
    What the engine owes is a bounded, stated rule, and "the cue starts the
    word" is one. It is also strictly safer than what it replaces: the
    unstemmed cue is a whole word, and no arm here matches mid-word.
    """
    if not _WORD.search(needle):
        return low.find(needle)
    if stem:
        # the one stem rule the evidence validator and the provenance also read (``_word_edges.search_stem``)
        m = search_stem(low, needle)
        return m.start() if m is not None else -1
    at = 0
    while True:
        at = low.find(needle, at)
        if at < 0:
            return -1
        end = at + len(needle)
        if (at == 0 or not low[at - 1].isalnum()) and (end >= len(low) or not low[end].isalnum()):
            return at
        at += 1


def mask_spans(text: str, spans: Iterable[Tuple[int, int]]) -> str:
    """Blank ``spans`` in ``text``, PRESERVING EVERY OFFSET (D3).

    Replaced with spaces rather than removed: every cue hit's ``at`` is an
    offset into the sentence and every caller downstream cuts the document with
    them, so a mask that shortened the string would move every span after it.
    """
    if not spans:
        return text
    out = list(text)
    length = len(out)
    for start, end in spans:
        a, b = max(0, int(start)), min(length, int(end))
        for i in range(a, b):
            if not out[i].isspace():
                out[i] = " "
    return "".join(out)


def cue_scan_residue(text: str, *, entity_spans: Iterable[Tuple[int, int]] = (),
                     ) -> Tuple[str, Tuple[Tuple[int, int], ...]]:
    """The part of a sentence a cue may be READ IN, and what was masked (D3).

    A CUE IS A WORD THE AUTHOR USED TO SAY SOMETHING ABOUT THE RELATIONSHIP.
    A word inside a NAME is not that word — it is a syllable of a proper noun
    that happens to be spelled the same — and scoring it makes the cue vector
    an accident of what the entities are called. Two measured cases, one from
    each arm of the 2026-09-12 confirmation:

      * GS shipped ``Global Banking & Markets --offers--> Equities`` on a cue
        that fired on ``markets`` INSIDE the segment's own proper noun;
      * MSFT treatment scored ``commercial`` on a sentence where the token
        occurs only inside ``Office Commercial`` and ``Windows Commercial``.

    Both masked here: (a) every detected candidate span the caller passes, and
    (b) every ``proper_noun_runs`` span in the sentence. (b) is why the
    residue is honest on a sentence whose names no detector born — the case
    ``claim_spans`` exists for — and (a) is why it is honest when a detector
    born a name that is not proper-noun shaped.

    OFFSETS ARE PRESERVED (see ``mask_spans``), so a cue hit's ``at`` still
    cuts the sentence and the caller's spans are unmoved.
    """
    runs = tuple((a, b) for a, b, _surface in proper_noun_runs(text))
    spans = tuple(sorted({*((int(a), int(b)) for a, b in entity_spans), *runs}))
    return mask_spans(text, spans), spans


def score_sentence(cue_set: CueSet, text: str, *,
                   extra: Iterable[Tuple[str, float, int]] = (),
                   entity_spans: Iterable[Tuple[int, int]] = (),
                   mask: bool = True) -> CueScore:
    """Sum the declared cues PRESENT in one sentence. One pass, each cue once.

    Complexity is ``O(|cues| × |sentence|)`` and independent of how many
    candidates the sentence holds — the sprint's stated bound (AMENDMENT-1 §3):
    no candidate is rescanned per cue. ``entity_spans`` is the candidate index
    the caller ALREADY BUILT, handed in rather than rebuilt.

    ``extra`` carries cues the caller derived from somewhere other than the cue
    block — the ontology anchor entries declaring ``use: [assert, trigger]``,
    which are the stated rule's "the mark is a rel anchor too". They are summed on the
    same terms and counted once under the same key.

    ``mask`` is D3 and defaults ON: cues are scored on the RESIDUE left after
    entity spans and proper-noun runs are blanked, because a cue token inside a
    name is not a rel signal (see ``cue_scan_residue``). ``mask=False`` exists
    for the unit tests that measure the SCORING RULE — the arithmetic of a cue
    vector — on synthetic strings that are nothing but cues.
    """
    masked: Tuple[Tuple[int, int], ...] = ()
    if mask:
        text, masked = cue_scan_residue(text, entity_spans=entity_spans)
    low = lower_in_place(text)
    hits: dict = {}
    spellings: set = set()
    declared_spellings = {s.lower() for cue in cue_set.tokens
                          for s in _alternatives(cue.token)}
    for cue in cue_set.tokens:
        # every alternative is looked for: the cue stands at the EARLIEST of them, not at the first one declared
        for spelling in _alternatives(cue.token):
            at = _find(low, lower_in_place(spelling), stem=cue.stem)
            if at >= 0:
                prior = hits.get(cue.key)
                if prior is None or at < prior.at:
                    hits[cue.key] = CueHit(token=cue.token, weight=cue.weight,
                                           at=at, spelling=spelling)
                spellings.add(spelling.lower())
    extra_max = 0.0
    for token, weight, at in extra:
        key = str(token).lower()
        # ONE DECLARATION, ONE WEIGHT. The mark is declared on ONE ontology
        # entry carrying `use: [assert, trigger]`, and the cue vector names the
        # same glyphs through a ref. Summing both would count one piece of
        # evidence twice and push the sentence over a threshold the domain set
        # against a single count — and it would put the sum above the vector's
        # own maximum, which is one of the design's INVALIDITY triggers.
        if key in hits or key in spellings or key in declared_spellings:
            continue
        extra_max += float(weight)
        hits[key] = CueHit(token=str(token), weight=float(weight), at=int(at),
                           spelling=str(token))
    ordered = tuple(sorted(hits.values(), key=lambda h: (h.at, h.token)))
    return CueScore(total=round(sum(h.weight for h in ordered), 6),
                    hits=ordered, threshold=cue_set.threshold,
                    maximum=round(cue_set.maximum + extra_max, 6),
                    masked=masked)


def is_proper_noun_shaped(surface: str) -> bool:
    """Does this surface CARRY A NAME? (Design rule 3.)

    True when any token is written as a name under the language pack's
    ``proper_noun_patterns`` (read whole; held row C8). False for a common-noun
    head ("lenses", "services", "patents"), which is the class the syntactic
    object walk used to seat and the one this test exists to keep out of the
    seat.

    A sentence-initial capital is NOT special-cased, and that is deliberate:
    the caller seats only candidates, and a candidate whose whole surface is
    one sentence-initial common noun is refused by the type rules before this
    test is reached. Building a first-word exception here would need a
    sentence, which this test does not have and should not take.
    """
    text = str(surface or "").strip()
    if not text:
        return False
    block = active_block(_PROPER_NOUN_BLOCK, reader="is_proper_noun_shaped")
    for raw in text.split():
        # THE TEST READS THE TOKEN'S CORE. A filing writes "Mac®" and "AirPods®"
        # and the mark is punctuation the writer put AROUND a name — measured:
        # with the raw token tested, this refused `Mac®`, `macOS®`, `iPad®`,
        # `AirPods®`, `Beats®`, `HomePod®` and `Safari®` on one filing, which
        # is every marked product the sentence named. Found by the AMENDMENT-3
        # re-diagnosis; the same defect `proper_noun_runs` already fixed one
        # level down, and it was latent here because the rel-first seat used to
        # admit a marked surface outright, ahead of this shape test. R1
        # retracted that route, so this test
        # is now on the path for a marked surface too — which is why the
        # token's CORE, not the raw token, has to be what it reads.
        token = raw.strip(_EDGE_PUNCT)
        if not any(c.isalpha() for c in token):
            continue
        # The block read WHOLE: a token matching any enabled entry is written as a name (today's entries: its first
        # letter is a capital; a capital after its first character, "iPad", "macOS"). An internal capital is a name
        # and no common noun has one; that is now the pack's entry, not code.
        if matches(block, token):
            return True
    return False


def possessive_after(text: str, end: int) -> Optional[str]:
    """The possessive clitic standing immediately after ``text[:end]``, or None.

    ``formation.possessive_is_rel_marker``: on a resolved self-reference, the
    possessive marks the RELATIONSHIP and is never part of an entity surface —
    design rule 1, *"the company should be slugged as the self ref then
    the possessive is the rel marker not the ent marker"*. The caller records
    what this returns and seats the referent, never the clitic.
    """
    match = _possessive().match(text[end:end + 3])
    return match.group(0) if match else None


def proper_noun_runs(text: str, *, skip: Sequence[Tuple[int, int]] = ()
                     ) -> Tuple[Tuple[int, int, str], ...]:
    """Every maximal PROPER-NOUN RUN in one sentence, with its offsets.

    AMENDMENT-3 §1, and it is the fan-out description made mechanical:
    *"the span is identified as offers via any mark in the span then the ents
    are discovered as proper nouns with typing which may or may not need the
    mark."* Once a span is claimed, the members are whatever in it is SHAPED
    LIKE A NAME.

    A run is a maximal sequence of ADJACENT name-shaped tokens. It ends at the
    first token that is not name-shaped — which is every lower-case word, so
    coordinators and common nouns break a run without this module knowing one —
    and at a token that carries a trailing separator mark, which is what keeps
    a comma-joined list from fusing into one name:

        "AirPods®, AirPods Pro®, AirPods Max® and Beats® products"
         └run 1──┘  └── run 2 ──┘  └── run 3 ──┘     └run 4┘

    Four runs, and the connective, the comma and the trailing common noun are
    all handled by the SHAPE test rather than by a word list. That is the whole
    reason this can live in core: "and" is not excluded because it is English,
    it is excluded because it is not capitalised.

    ``skip`` is the spans of candidates that already exist. A run overlapping
    one is not returned: birth is the FLOOR under detection, never a second
    opinion about it.
    """
    # A PARENTHESISED GLOSS IS A BOUNDARY, and blanking it is the precedent
    # `_list_member_birth` already set for the same reason (alternative
    # E). Without this, a bracketed abbreviation FUSES the names on either side
    # of it: measured on a real filing, "The European Union (EU) Digital
    # Markets Act (DMA)" came out as ONE 48-character run, which is then born
    # as a candidate no detector shares a surface with and no verdict can ever
    # reach. Offsets are preserved, so every span below still cuts the
    # document.
    text = _blank_brackets(text)
    spans: list = []
    run: list = []

    def close() -> None:
        if not run:
            return
        start, end = run[0][0], run[-1][1]
        surface = _trim_edges(text, start, end)
        if surface is not None:
            spans.append(surface)
        run.clear()

    previous_end = -1
    for start, end in _tokens_with_offsets(text):
        # A GAP WIDER THAN ONE SPACE CLOSES THE RUN. Names are separated by
        # single spaces; anything wider is a boundary the layout put there — a
        # blanked bracket, a line break, a table cell. Without this the
        # blanking above only HIDES the gloss and the names on either side of
        # it still fuse, which is the same defect one step later.
        if previous_end >= 0 and start - previous_end > 1:
            close()
        previous_end = end
        token = text[start:end]
        # THE SHAPE TEST READS THE TOKEN'S CORE, not the raw token. A filing
        # writes "AirPods®," and the mark and the comma are punctuation the
        # writer put around a name, not part of one — testing the raw token
        # fails every marked product in the very sentences this mechanism
        # exists to read, which is how this was found.
        core = token.strip(_EDGE_PUNCT)
        if not core or not is_proper_noun_shaped(core):
            close()
            continue
        run.append((start, end))
        # A trailing separator CLOSES the run: the writer put a boundary there
        # and a name does not span one.
        if token.rstrip()[-1:] in _RUN_SEPARATORS:
            close()
    close()

    # THE SENTENCE-INITIAL CAPITAL IS NOT EVIDENCE OF A NAME, and this is the
    # one place the shape test needs a sentence to decide. Every writing system
    # that capitalises also capitalises the first word of a sentence, so a
    # SINGLE capitalised token there ("Our …", "Internal …", "Wearables …")
    # carries no evidence at all and birthing it would put a common noun in the
    # graph. Two things still survive the rule and both are real evidence:
    # a MULTI-token run (a common noun does not continue into a second capital)
    # and an ALL-CAPS token (nothing capitalises a whole word by position).
    first = next((i for i, ch in enumerate(text) if not ch.isspace()), 0)
    kept = [r for r in spans
            if not (r[0] == first and " " not in r[2] and not r[2].isupper())]
    blocked = tuple((int(a), int(b)) for a, b in skip)
    return tuple(r for r in kept
                 if not any(r[0] < b and a < r[1] for a, b in blocked))


#: Characters that CLOSE a proper-noun run when they end a token. Punctuation,
#: not vocabulary: a comma, a semicolon, a colon and a slash are boundaries in
#: every writing system that uses them.
_RUN_SEPARATORS = frozenset(",;:/")

#: ITEM 1 (batch 3): a model/part code — capital letters and digits, optionally
#: hyphenated, no lower case ("A320", "GB200", "F-16", "L40S"). Moved here from
#: ``flow/spine_bindings.py`` so the master-head run and
#: the detector-birth refusal read ONE pattern; ``_detector_birth_refusal``
#: imports it back.
_MODEL_CODE = re.compile(r"[A-Z]{1,4}-?[0-9]+[A-Z0-9]*")

#: The sentence-terminal marks that close a master-head run when they end a
#: token. Punctuation; the run never crosses a sentence end.
_SENTENCE_END = frozenset(".!?")

#: The refusal reason codes of :func:`master_head_run` (D14(e)).
#: ``possessive_clitic`` — the head carries a clitic and stays in self-reference
#: mode; ``no_remainder`` — nothing name-shaped continues the head (legal-name
#: residue under longest-alias is this case).
HEAD_POSSESSIVE_CLITIC = "possessive_clitic"
HEAD_NO_REMAINDER = "no_remainder"
#: The head as WRITTEN is not name-shaped: a master alias that is also an
#: ordinary lower-case word ("<alias> the ...") matched token-for-token under
#: the identity rule, which folds case. A name heads a proper-noun run only when
#: it is itself written as a name.
HEAD_NOT_NAME_SHAPED = "head_not_name_shaped"

#: Closing brackets: a token ending in one closes a master-head run (the
#: bracket's content was the gloss, the run was inside it).
_CLOSERS = frozenset(")]}\u201d")


@dataclass(frozen=True)
class HeadRun:
    """A master head and the proper-noun run it heads, in sentence offsets.

    ``start``/``end``/``surface`` are the WHOLE run (head included), trimmed as
    :func:`proper_noun_runs` trims; ``head_end`` is where the head stops, so
    ``(start, head_end)`` is the master sub-span.
    """

    start: int
    end: int
    surface: str
    head_end: int


def master_head_run(text: str, head_start: int, head_end: int
                    ) -> Tuple[Optional[HeadRun], Optional[str]]:
    """The proper-noun run a MASTER HEAD at ``text[head_start:head_end]`` heads.

    D14(e): a second entry point beside
    :func:`proper_noun_runs`, which stays byte-identical for its callers. The
    caller has already matched a master alias at the head, token-bounded; this
    function only decides how far the run continues. Returns ``(run, None)`` or
    ``(None, reason_code)``.

    After the head the run continues over a token that is

    * name-shaped (:func:`is_proper_noun_shaped`: "Hopper", "Cortex-A72",
      "RTX3090", "7702P"), or
    * a model code (``_MODEL_CODE``: "H100", "V100", "G80" — one or two
      capitals, which the three-letter all-caps arm cannot see), or
    * a bare numeral DIRECTLY after a name-shaped continuation token ("Zen 2",
      "EPYC 7502"). Not after the head itself: a mastered name followed by a
      number is a year or a count as often as a model ("<Head> 2023 results").

    It stops at a lower-case word, at a token ending in a separator or a
    sentence mark (that token is kept), at a bracket (blanked, offsets kept), at
    any gap that is not exactly one space (a line break, a tab, a wider gap: a
    layout or cell boundary) and at the end of the
    text. A continuation token carrying a possessive clitic is kept without the
    clitic and closes the run.

    A head whose first token is not WRITTEN name-shaped never fires
    (``head_not_name_shaped``: the identity rule folds case, so a master alias
    that is also an ordinary word matches its lower-case occurrences). A head
    IMMEDIATELY followed by a possessive clitic never fires
    (``possessive_clitic``: "<Head>'s <Product>" is self-reference mode). A
    head nothing continues never fires (``no_remainder``).
    """
    # Only what FOLLOWS the head is blanked: a head written inside a bracket
    # ("(<Head> <Model> with ...)") still heads its run, and a bracket opening
    # after the head is a boundary the run never crosses.
    text = text[:head_end] + _blank_brackets(text[head_end:])
    first = text[head_start:head_end].split()[:1]
    if not first or not is_proper_noun_shaped(first[0].strip(_EDGE_PUNCT)):
        return None, HEAD_NOT_NAME_SHAPED
    if possessive_after(text, head_end) is not None:
        return None, HEAD_POSSESSIVE_CLITIC
    head_token = text[head_start:head_end].rstrip()
    if head_token[-1:] in _RUN_SEPARATORS or head_token[-1:] in _SENTENCE_END:
        return None, HEAD_NO_REMAINDER
    end = None
    previous_end = head_end
    previous_named = False
    for start, tok_end in _tokens_with_offsets(text[head_end:]):
        start, tok_end = start + head_end, tok_end + head_end
        # ONE SPACE JOINS A NAME. Anything else between the tokens — two
        # spaces, a line break, a tab — is a boundary the layout put there (a
        # cell, a line, a blanked bracket).
        if text[previous_end:start] != " ":
            break
        token = text[start:tok_end]
        core = token.strip(_EDGE_PUNCT)
        clitic = _possessive().search(core)
        if clitic is not None and clitic.end() == len(core):
            core = core[:clitic.start()]
        if not core:
            break
        named = is_proper_noun_shaped(core) or bool(_MODEL_CODE.fullmatch(core))
        numeral = core.isdigit() and previous_named
        if not (named or numeral):
            break
        end = start + token.find(core) + len(core)
        previous_end, previous_named = tok_end, named
        if (clitic is not None
                or token.rstrip()[-1:] in _RUN_SEPARATORS | _SENTENCE_END | _CLOSERS):
            break
    if end is None:
        return None, HEAD_NO_REMAINDER
    trimmed = _trim_edges(text, head_start, end)
    if trimmed is None:
        return None, HEAD_NO_REMAINDER
    return HeadRun(start=trimmed[0], end=trimmed[1], surface=trimmed[2],
                   head_end=head_end), None



def _tokens_with_offsets(text: str):
    """``(start, end)`` of every whitespace-delimited token."""
    at = 0
    length = len(text)
    while at < length:
        while at < length and text[at].isspace():
            at += 1
        start = at
        while at < length and not text[at].isspace():
            at += 1
        if at > start:
            yield start, at


def _trim_edges(text: str, start: int, end: int):
    """``(start, end, surface)`` with non-alphanumeric edges trimmed, or None.

    The mark goes with the trim, and deliberately: a surface born here is the
    NAME, and the artifact already declares the mark `surface: strip`. Keeping
    it would make this seam's spelling of a product differ from every other
    producer's and split the identity in two.
    """
    while start < end and not text[start].isalnum():
        start += 1
    while end > start and not text[end - 1].isalnum():
        end -= 1
    surface = text[start:end]
    if len(surface) < 2 or not any(c.isalpha() for c in surface):
        return None
    return (start, end, surface)


#: Bracket pairs whose CONTENT is a gloss rather than part of the name beside
#: it. Punctuation, and the same set `_list_member_birth` blanks.
_BRACKETS = (("(", ")"), ("[", "]"), ("{", "}"), ("\u201c", "\u201d"))


def _blank_brackets(text: str) -> str:
    """``text`` with bracketed content replaced by spaces — offsets preserved.

    An unbalanced open runs to the end, which is the conservative reading: a
    span that opens a bracket and never closes it has lost its closing
    delimiter somewhere, and everything after the open is gloss.
    """
    out = list(text)
    for open_ch, close_ch in _BRACKETS:
        depth = 0
        for index, ch in enumerate(out):
            if ch == open_ch:
                depth += 1
                out[index] = " "
            elif ch == close_ch and depth:
                depth -= 1
                out[index] = " "
            elif depth:
                out[index] = " "
    return "".join(out)
