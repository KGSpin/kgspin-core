"""``relationships.<REL>.anchors[].bind``: the SYNTACTIC CONSTRAINT.

THE GAP THIS CLOSES
-----------------------------------------------------------------
Legacy bound its relationship triggers with dependency patterns —
``subject_patterns: {dep: nsubj_via_head_verb} / {dep: appos, position: left}``,
``object_patterns: {dep: prep, prep_token: of} / {dep: appos, position:
right}`` — and the v6.3 schema KILLED both fields (schema 6.3.5)
while keeping the trigger tokens. The measured consequence: a bare token
sprayed **76% noise** in the first tuning round, and tuning could not fix it
because *there was no slot for the constraint*. The word was never the problem.

This module is that slot's mechanism. An anchor entry carrying a ``bind`` forms
an edge ONLY where the declared construction holds; an entry with no ``bind``
is untouched, which is the sprint's regression control — **absent ⇒
unconstrained ⇒ byte-identical**, and it holds structurally rather than by
promise, because every function here returns early on a ``None`` spec.

PORT, NOT REWRITE
-------------------
The dependency walk is ``execution/stitcher.walk_anchor_subject`` /
``walk_anchor_object`` — the legacy anchor-head dep-walk — **consumed
unchanged**, exactly as ``relationship_dep_matcher`` consumes it and for the
same stated reason (its guardrail #3: "by CONSUMING the existing … NOT a
fork"). The legacy L-module file itself stays off every flow; what is ported is
the WALK, and the pattern dicts fed to it are the legacy ``subject_patterns`` /
``object_patterns`` shape verbatim.

The walk needs the span it found, not only its text, because a seat is filled by
an EXISTING CANDIDATE and candidates are located by offset. The legacy signature
returns ``span.text``. Rather than fork the function to return a span — which is
the one thing the guardrail forbids — the ``noun_phrase_fn`` this module passes
in RECORDS every span it is asked about, and the caller matches the returned
text back to the recorded span. The walker is untouched; the instrumentation is
entirely on our side of its interface.

NO DOMAIN CONTENT (kickoff BLOCKER-2)
---------------------------------------
Nothing here knows a predicate name, a type name, a trigger token, or a line of
any filing. The CLOSED KIND VOCABULARY and the walk patterns are read from
``capabilities/vocabularies.ANCHOR_BIND_KINDS`` — the registry declaration —
and the only string literals in this file are dependency labels supplied by
that declaration and Unicode character-class tests. Which words are separators
is the predicate's own ``formation.enumeration`` policy; which rows are list
rows is decided from the document's own layout markers by
``str.isalnum``, so not even a bullet character is spelled here.

THE THREE STRUCTURAL KINDS NEED NO PARSE
------------------------------------------
``protagonist``, ``colon_list`` and ``enumeration`` are decided from the
registrant, the document's layout and the candidate occurrence index. A bind
naming only those never loads spaCy — which is why arming the mechanism on a
colon-list domain costs no parser, and why the control run's timing does not
move either.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.capabilities.vocabularies import (
    ANCHOR_BIND_FLAGS,
    ANCHOR_BIND_KINDS,
    ANCHOR_BIND_SEATS,
    assert_bind_kind,
)

#: The mark ``resume_from_state(unit_context=)`` puts
#: on a layout sentence outside the unit (text blanked same-length, index and
#: offsets kept). Readers that walk sentences BY POSITION step over it.
UNIT_MASKED = "unit_masked"

__all__ = [
    "BindSpec",
    "BIND_BUNDLE_KEY",
    "bind_bundle_key",
    "bind_for_hit",
    "compile_bind_block",
    "colon_list_rows",
    "needs_parse",
    "role_weight_declared",
    "walk_seat",
]

#: The contract-1.3 ``bundle_key`` prefix every event from this mechanism
#: carries: a read with no key is a read nobody can audit.
BIND_BUNDLE_KEY = "relationships.{predicate}.anchors[].bind"


def bind_bundle_key(predicate: Optional[str], leaf: str = "") -> str:
    """The ``bundle_key`` for one bind read, optionally naming a leaf field."""
    if not predicate:
        # A whole-artifact statement (no anchor declares a bind; the parse is
        # unavailable): it names the SECTION, never a template.
        return "relationships"
    base = BIND_BUNDLE_KEY.format(predicate=predicate)
    return f"{base}.{leaf}" if leaf else base


@dataclass(frozen=True)
class BindSpec:
    """One anchor entry's compiled ``bind`` block.

    ``subject`` / ``object`` are the declared kinds IN THE AUTHORED ORDER. Order
    is meaning: the kinds are tried in turn and the first that holds fills the
    seat, so a domain that writes ``[appos_right, prep_of]`` is saying which
    reading of an ambiguous sentence it prefers. An EMPTY tuple is "this seat is
    unconstrained" — the rule before binds existed, kept per seat so a
    domain can constrain the object without also constraining the subject.
    """

    subject: Tuple[str, ...] = ()
    object: Tuple[str, ...] = ()
    role_types: bool = False

    @property
    def kinds(self) -> Tuple[str, ...]:
        return tuple(self.subject) + tuple(self.object)


def compile_bind_block(block: Any, *, where: str) -> Optional[BindSpec]:
    """Validate and compile one authored ``bind`` block.

    Raises ``ValueError`` naming ``where`` on anything the closed vocabulary
    does not recognise. The refusal belongs at LOAD, where the artifact is seen
    whole — an unrecognised kind read as "unarmed" would leave the anchor
    forming every edge it forms unconstrained, and that is the 76%-spray result
    the constraint exists to remove. A failure wearing the costume of recall is
    the one failure this repo will not ship.
    """
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise ValueError(
            f"{where} must be a mapping of seat -> [kind, ...]; got "
            f"{type(block).__name__}"
        )
    seats: Dict[str, Tuple[str, ...]] = {}
    flags: Dict[str, Any] = {}
    for field, raw in block.items():
        name = str(field)
        if name in ANCHOR_BIND_FLAGS:
            want = ANCHOR_BIND_FLAGS[name]
            if not isinstance(raw, want):
                raise ValueError(
                    f"{where}.{name} must be {want.__name__}, got {raw!r}"
                )
            flags[name] = raw
            continue
        if name not in ANCHOR_BIND_SEATS:
            raise ValueError(
                f"{where}.{name} is neither a seat {list(ANCHOR_BIND_SEATS)} "
                f"nor a flag {sorted(ANCHOR_BIND_FLAGS)}. An unrecognised key "
                f"would parse, constrain nothing and never announce itself."
            )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            raise ValueError(
                f"{where}.{name} must be a LIST of kinds (any-of, in "
                f"preference order); got {raw!r}"
            )
        seats[name] = tuple(
            assert_bind_kind(name, str(kind)) for kind in raw
        )
    return BindSpec(subject=seats.get("subject", ()),
                    object=seats.get("object", ()),
                    role_types=bool(flags.get("role_types", False)))


def bind_for_hit(table: Mapping[str, Mapping[str, BindSpec]],
                 predicate: str, declared_token: str) -> Optional[BindSpec]:
    """The bind for the anchor ENTRY this hit's declared token came from.

    Keyed on the token because ``bind`` sits on the anchor ENTRY, not on the
    predicate: "offers" and "products include" are different constructions of
    the same relation and a predicate-wide bind could only ever be right for
    one of them. ``declared_token`` is the BUNDLE's own spelling, which the
    scanner already carries on every hit for exactly this class of lookup.
    """
    per_token = table.get(predicate)
    if not per_token:
        return None
    return per_token.get(str(declared_token).strip().lower())


def needs_parse(spec: Optional[BindSpec]) -> bool:
    """Does this bind require a dependency parse at all?

    The question is asked once per hit and answered from the declaration, so a
    document whose binds are all structural never touches a parser.
    """
    if spec is None:
        return False
    return any(ANCHOR_BIND_KINDS[k].pattern for k in spec.kinds
               if k in ANCHOR_BIND_KINDS)


# ---------------------------------------------------------------------------
# The dependency walk — the legacy functions, consumed
# ---------------------------------------------------------------------------

def _anchor_token(doc: Any, start: int, end: int) -> Optional[Any]:
    """The syntactic ROOT of the anchor span.

    A multi-token anchor has one token the others hang from, and that is the
    token the legacy walk anchors on: for a nominal anchor it is the head noun,
    for a verbal one the verb. Taking the span's root asks the parse rather than
    guessing by position, which is what lets one code path serve both without
    knowing which kind of phrase the domain wrote.
    """
    span = doc.char_span(start, end, alignment_mode="expand")
    if span is None or len(span) == 0:
        return None
    return span.root


def _prep_governor(doc: Any, start: int, end: int, prep_token: str) -> Optional[Any]:
    """The anchor-span token that GOVERNS the span's
    trailing preposition, for a ``prep_<x>`` walk.

    A copular anchor ("is a subsidiary of") has the verb as its span root, and
    the of-phrase hangs from the nominal ("subsidiary", ``attr``), not from the
    verb, so a walk from the root never reaches the object. The walk instead
    starts at the head of the LAST token in the span that the parse labels
    a preposition with the kind's own preposition, when that head is itself inside
    the span. The token is asked of the parse, never chosen by position. A span
    whose preposition hangs outside it, or that holds none ("acquired"), keeps
    the root: ``None`` here, and the caller walks from the root as before.
    """
    span = doc.char_span(start, end, alignment_mode="expand")
    if span is None or len(span) == 0:
        return None
    from kgspin_core.surface.parser_facts import active
    labels = active(reader="execution._anchor_bind").dep["preposition"]
    preps = [t for t in span if t.dep_ in labels and t.text.lower() == prep_token]
    if not preps:
        return None
    head = preps[-1].head
    if head is preps[-1] or not (span.start <= head.i < span.end):
        return None
    return head


def walk_seat(kind: str, doc: Any, anchor_span: Tuple[int, int]
              ) -> Optional[Tuple[int, int]]:
    """Run one PARSED kind's legacy walk; return its SENTENCE-RELATIVE span.

    ``None`` for a structural kind (nothing to walk), for an anchor the parse
    cannot locate, and for a walk that found nothing — three different reasons
    the caller distinguishes by asking the declaration, not by inspecting this
    return.
    """
    from kgspin_core.execution.stitcher import (
        walk_anchor_object, walk_anchor_subject,
    )

    spec = ANCHOR_BIND_KINDS.get(kind)
    if spec is None or not spec.pattern:
        return None
    if doc is None:
        # The parse was unavailable (a guarded spaCy call site returns
        # nothing rather than crashing the document). A parsed kind then finds
        # nothing, which is the correct answer — and the CALLER, not this
        # function, is where the ledger says the model was the reason.
        return None
    token = _anchor_token(doc, int(anchor_span[0]), int(anchor_span[1]))
    if token is None:
        return None
    if spec.walk == "object" and spec.pattern.get("dep") == "prep" \
            and spec.pattern.get("prep_token"):
        token = _prep_governor(doc, int(anchor_span[0]), int(anchor_span[1]),
                               str(spec.pattern["prep_token"])) or token

    # The legacy walker returns ``span.text``. Recording every span the walker
    # asks about, then matching the returned text back, keeps the walker itself
    # untouched — see the module docstring. ``noun_phrase_fn`` is the walker's
    # own injection point, so this is its interface being used, not bypassed.
    seen: List[Any] = []

    def noun_phrase(tok: Any) -> Any:
        span = _noun_phrase(tok)
        if span is not None:
            seen.append(span)
        return span

    if spec.walk == "subject":
        text = walk_anchor_subject(token, {"subject_patterns": [dict(spec.pattern)]},
                                   noun_phrase)
    else:
        text = walk_anchor_object(token, {"object_patterns": [dict(spec.pattern)]},
                                  noun_phrase)
    if not text:
        return None
    for span in reversed(seen):
        if span.text == text:
            return (span.start_char, span.end_char)
    return None


def _noun_phrase(token: Any) -> Any:
    """The token's noun phrase — its own subtree, trimmed to the nominal head.

    The legacy walkers take this as an injected function precisely because the
    phrase rule is the caller's. spaCy's ``noun_chunks`` is consulted first (it
    is the parse's own answer and stops at the clause boundary); the subtree is
    the fallback for a head no chunk covers.
    """
    doc = token.doc
    for chunk in doc.noun_chunks:
        if chunk.start <= token.i < chunk.end:
            return chunk
    left = min((t.i for t in token.subtree), default=token.i)
    right = max((t.i for t in token.subtree), default=token.i)
    return doc[left:right + 1]


# ---------------------------------------------------------------------------
# The structural kinds
# ---------------------------------------------------------------------------

def _is_list_row(text: str) -> bool:
    """Does this row carry a LAYOUT LIST MARKER?

    Decided from the document's own shape with ``str.isalnum`` and nothing
    else: a row opening on a non-alphanumeric character is a bullet, a dash, a
    numbered marker's punctuation — a marker — and a row opening on a letter or
    a digit is prose. No bullet character is spelled anywhere in this engine,
    which is the point: a filing that bullets with a character nobody here
    thought of is read correctly anyway.
    """
    stripped = text.lstrip()
    return bool(stripped) and not stripped[0].isalnum()


def _row_region(text: str) -> int:
    """Where a labelled list row's OBJECTS begin.

    "◦Category: Item one, Item two" labels its row and the objects follow the
    label's colon; "◦Item one" does not. Returning an offset rather than a
    substring keeps every position the caller computes in the row's own
    coordinates. (The illustration is deliberately generic: this repo is
    domain-agnostic and a real product name here would be one consumer's
    instance data living in engine source.)
    """
    at = text.find(":")
    return at + 1 if at >= 0 else 0


def colon_list_rows(sentences: Sequence[Mapping[str, Any]], trigger_index: int,
                    anchor_end: int, max_rows: int
                    ) -> List[Tuple[Mapping[str, Any], int]]:
    """The layout rows the anchor's colon opened, each with its object offset.

    The gate is the SAME one the pre-existing ``colon_list_continuation`` knob
    applies — the trigger sentence, after the anchor, ends in a colon — so the
    two agree about what a colon-list is. What differs is what happens next:
    the knob takes the FIRST row that yields an object and stops, and this
    returns the WHOLE ROW SET, because the RCA's ~40 legacy edges are one claim
    per row and stopping at the first is where 39 of them were lost.

    The walk ends at the first row that is not a list row (prose closes a list),
    at the end of the document, or at ``max_rows`` — the capability's accepted
    ``colon_list_max_rows`` constant, passed in rather than read here so the one
    home for it stays the capability declaration.
    """
    trigger = sentences[trigger_index]
    tail = str(trigger.get("text", ""))[int(anchor_end):].rstrip()
    if not tail.endswith(":"):
        return []
    rows: List[Tuple[Mapping[str, Any], int]] = []
    for idx in range(trigger_index + 1,
                     min(trigger_index + 1 + int(max_rows), len(sentences))):
        row = sentences[idx]
        if row.get(UNIT_MASKED):
            # A sentence outside a unit is MASKED in place
            # (index and offsets kept, text blanked); it is not a row of the
            # list and does not end it -- the walk steps over it, so the rows a
            # unit keeps are the rows the full run would have read
            continue
        text = str(row.get("text", ""))
        if not _is_list_row(text):
            break
        rows.append((row, _row_region(text)))
    return rows


def role_weight_declared(bundle: Any, type_name: str, family: str) -> bool:
    """Does the ARTIFACT declare an evidence weight for (type, role)?

    CORE HOLDS NO WEIGHT (kickoff MINOR-3). The compiler fills the schema's
    default; an artifact without the key is the pre-``bind`` behaviour and the
    vote is REFUSED with the key named, never emitted at a number nobody chose.
    Asking BEFORE emitting also keeps a missing weight from becoming a
    ``CalibrationError`` mid-document: calibration fails loudly on an
    undeclared (type, family), which is right for a marker that should not
    exist and wrong as a way to discover the artifact is old.
    """
    # A DIRECT read: an absent attribute RAISES
    # (tests/architecture/test_no_defaulted_bundle_reads_20260908). Every
    # `NativeBundle` has `ontology` — a type may declare no cells — so an
    # AttributeError here means the caller handed this seam something that is
    # not a compiled v6.3 artifact, and stopping is the cutover's stated
    # posture. What is genuinely optional is the (type, role) CELL, and that is
    # what the two `.get`s below answer for.
    spec = bundle.ontology.get(type_name)
    per_type = spec.evidence_weights if spec is not None else None
    return isinstance(per_type, Mapping) and per_type.get(family) is not None
