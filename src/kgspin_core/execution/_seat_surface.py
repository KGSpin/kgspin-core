"""Is this SURFACE an instance at all, or is it the artifact's own cue?

Authority: a qualitative review whose noise
census on the five 10-K graphs is five classes, three of which are one defect
wearing three faces:

* ``chief accounting officer``, ``chairman``, ``chief risk officer``,
  ``principal financial officer``, ``principal accounting officer``,
  ``named executive officers`` seated as OFFICERS;
* an officer seated on ``board of directors`` — a BODY rather than a company;
* ``inc`` and ``llc`` seated as COMPANIES — the edge the delta read as an
  ``'' | acquired | …`` empty subject, because the scorer strips exactly the
  tokens these surfaces consist of.

THE ONE THING THEY HAVE IN COMMON, and it is not a word list
--------------------------------------------------------------
Each of those surfaces is made **entirely of the artifact's own declaration
about some OTHER surface.** ``ontology.<T>.anchors`` with ``position:
adjacent`` is the domain saying "this token stands NEXT TO a name of type T";
``surface: strip`` is the domain saying "this token DECORATES a name and is not
part of it". A candidate that is nothing but such tokens is the cue itself —
the engine reading the domain's signpost as the thing it points at.

So the instrument is not a stoplist and could not be one: it is a READ of what
the artifact already declares, applied to the candidate's own surface. Core
contributes the SHAPE (which token position is the head; what counts as a
content token) and not one word. An artifact declaring no ``adjacent`` entry
and no ``strip`` entry makes every function here answer "no" on every surface,
which is the byte-identical case.

WHY THE HEAD, AND NOT "EVERY TOKEN"
-------------------------------------
``chief accounting officer`` is not made only of declared tokens — ``chief``
and ``accounting`` are modifiers the artifact never names, and a rule that
required every token to be declared would refuse none of the six. What it IS,
is a phrase whose HEAD is an office title: English puts the head noun of a
nominal last, and modifiers in front of it. ``Board of Directors`` is the same
shape with a genitive complement, and its head under the same reading is
``Directors`` — which is why one rule answers 2(d) as well as 3.

The head rule also states, precisely, what it does NOT do. A company name
ending in ``Inc.``, in ``Bank`` or in ``Company`` ends in a token the artifact
declares — but declares as ``position: trailing``, which is the domain saying
the token is PART OF the name. Reading only ``adjacent`` entries is what
separates "the word next to the name" from "the last word of the name", and it
is the whole safety argument: a rule that read every declared anchor would
refuse every company in the bed.

WHAT THIS DELIBERATELY LEAVES
-------------------------------
``Executive Committee`` (three edges on one filing of the bed) is a BODY noun whose head
``committee`` the artifact declares only in ``COMPANY``'s compositional
stoplist. Extending the head rule to stoplist tokens would refuse
any company whose name ENDS in ``company`` — same list — so it is not taken, and
the residue is reported as a shortfall with this sentence as its mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from kgspin_core.surface.legal_forms import BLOCK as _LEGAL_BLOCK, CUE_BLOCK as _CUE_BLOCK

__all__ = [
    "ADORNMENT_ONLY",
    "NO_NAME_TOKEN",
    "SeatSurfaceLexicon",
    "adornment_only",
    "lexicon_from_types",
    "role_head",
]

#: Reason code for a surface whose HEAD is a declared ``adjacent`` anchor.
NO_NAME_TOKEN = "no_name_token"

#: Reason code for a surface that is nothing but declared ``strip`` adornment.
ADORNMENT_ONLY = "adornment_only"

#: Characters trimmed from a token before it is compared with a declared one.
#: Punctuation only — ``Inc.`` and ``Inc`` are the same token, and ``Valdane``
#: and ``Valdane,`` are too.
_TRIM = " \t\r\n.,;:()[]{}'\"`" + "‘’“”"


@dataclass(frozen=True)
class SeatSurfaceLexicon:
    """What the ARTIFACT declared, reduced to the two questions asked here.

    ``adjacent`` maps a declared token's HEAD word to the type(s) that declared
    it ``position: adjacent``. The head word rather than the whole phrase
    because a multi-word declaration such as ``chief financial officer`` makes
    the same claim about ``officer`` that the one-word entry does: the phrase
    stands next to a name, so its own head noun is an office word.

    ``strip`` is the flat set of tokens some type declares ``surface: strip``.

    Both default EMPTY, and every function below answers "no" on an empty
    lexicon. That is the unarmed case and it is exact.
    """

    adjacent: Mapping[str, Tuple[str, ...]] = None  # type: ignore[assignment]
    strip: FrozenSet[str] = frozenset()
    #: The pack's ``function_words``: a word of this class inside a
    #: surface opens a complement (``<office> of <complement>``), so the head is
    #: the last token BEFORE it. Never arms the gate on its own (``__bool__``).
    complement_openers: FrozenSet[str] = frozenset()
    #: The pack's legal forms, as the one matcher (``LegalForms``). A legal
    #: form is decoration only as a WHOLE TRAILING RUN after a name (E1's designation), never word by word: a form's
    #: single tokens ("brunswick" from "New Brunswick limited liability partnership") are no decoration on their own.
    legal: Any = None

    def __post_init__(self) -> None:
        if self.adjacent is None:
            object.__setattr__(self, "adjacent", {})

    def __bool__(self) -> bool:
        return bool(self.adjacent or self.strip or self.legal)


def _norm(token: str) -> str:
    return str(token).strip(_TRIM).lower()


def _fold(token: str) -> Tuple[str, ...]:
    """A token and its singular, so ``officers`` answers for ``officer``.

    Plural folding only — no stemmer. ``directors`` and ``officers`` are the
    two forms the delta's population actually carries, and a stemmer here would
    start making claims about words nobody declared.
    """
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return (token, token[:-1])
    return (token,)


def _tokens(surface: str) -> List[str]:
    return [t for t in (_norm(w) for w in str(surface).split()) if t]


#: The lists whose anchor entries never enter ``strip``: the legal forms arrive as the block itself
#: (``legal_forms=``), and cue words (``company_cue_words``) never strip. Which list an entry came from is told by
#: CONTENT (``compile.anchor_lists``, BUG-967), so an inline bundle (``source: literal``) answers as a referencing one.

_NOT_STRIPPED_FROM_ANCHOR = (_LEGAL_BLOCK, _CUE_BLOCK)


def _legal_matcher(legal_forms: Any) -> Any:
    """The legal forms as the one matcher: a ``LegalForms`` as given, or (a literal in a unit test) its spellings,
    each read as one entry; nothing given = no legal forms."""
    from kgspin_core.surface.legal_forms import LegalFormEntry, LegalForms
    if isinstance(legal_forms, LegalForms):
        return legal_forms if legal_forms else None
    spellings = [s for s in (legal_forms or ()) if isinstance(s, str) and s.strip()]
    return LegalForms([LegalFormEntry(form=s) for s in spellings]) if spellings else None


def lexicon_from_types(types: Mapping[str, Any],
                       function_words: Any = (), legal_forms: Any = ()) -> SeatSurfaceLexicon:
    """Read the two declarations out of ``ontology.<T>`` (``effective_lists``).

    Takes the ``types`` mapping the anchor-assert seam already has in hand —
    one read, at the one place the artifact's ontology is already open — so
    this module never touches a bundle and can be exercised on a literal.
    """
    adjacent: Dict[str, List[str]] = {}
    strip: set = set()
    from kgspin_core.compile.anchor_lists import anchor_lists, legal_form_spellings
    legal = _legal_matcher(legal_forms)
    # the candidate lists an anchor entry is told against, by value (a cue list has no field: told by name only)
    candidates = {_LEGAL_BLOCK: legal_form_spellings(legal)} if legal is not None else {}
    for type_name, spec in (types or {}).items():
        if not isinstance(spec, Mapping):
            continue
        for entry in (spec.get("anchors") or ()):
            if not isinstance(entry, Mapping):
                continue
            tokens = entry.get("tokens")
            tokens = [tokens] if isinstance(tokens, str) else list(tokens or ())
            position = str(entry.get("position", "")).strip().lower()
            # BUG-967: an inline bundle writes its legal-form anchor `source: literal`; the source test alone let
            # every word of every spelling in ("finance" from "Housing Finance Company")
            stripping = (str(entry.get("surface", "")).strip().lower() == "strip"
                         and not anchor_lists(entry, candidates) & set(_NOT_STRIPPED_FROM_ANCHOR))
            for raw in tokens:
                if not isinstance(raw, str):
                    continue
                words = _tokens(raw)
                if not words:
                    continue
                if stripping:
                    strip.update(words)
                if position == "adjacent":
                    head = words[-1]
                    bucket = adjacent.setdefault(head, [])
                    if type_name not in bucket:
                        bucket.append(str(type_name))
    return SeatSurfaceLexicon(
        adjacent={k: tuple(v) for k, v in adjacent.items()},
        strip=frozenset(strip),
        legal=legal,
        complement_openers=frozenset(
            t for t in (_norm(w) for w in (function_words or ()) if isinstance(w, str)) if t),
    )


def _head_positions(words: List[str], openers: FrozenSet[str]) -> List[int]:
    """Where the HEAD may sit: before a complement, then the last token.

    English puts the head of ``<office> of <complement>`` BEFORE the
    complement: ``senior vice president of software engineering`` has head
    ``president``; reading the last token reads the complement
    (``engineering``). The complement opener is any word of the pack's
    ``function_words`` that is not LEADING the surface ("the president" opens
    nothing). The last token is ALSO read, so ``board of directors`` keeps the
    answer it had: this only adds heads, it never removes one.
    """
    positions: List[int] = []
    if openers:
        lead = 0
        while lead < len(words) and words[lead] in openers:
            lead += 1
        for i in range(lead + 1, len(words)):
            if words[i] in openers:
                if words[i - 1] not in openers:
                    positions.append(i - 1)
                break
    if len(words) - 1 not in positions:
        positions.append(len(words) - 1)
    return positions


def role_head(surface: str, lexicon: SeatSurfaceLexicon
              ) -> Optional[Tuple[str, Tuple[str, ...]]]:
    """``(head token, the types that declared it)`` when the surface IS a role.

    ``None`` — the answer for almost every candidate — when the surface's head
    is not a token any type declared ``position: adjacent``, and always when
    the artifact declares no such entry.
    """
    if not lexicon.adjacent:
        return None
    words = _tokens(surface)
    if not words:
        return None
    for at in _head_positions(words, lexicon.complement_openers):
        for form in _fold(words[at]):
            owners = lexicon.adjacent.get(form)
            if owners:
                return (words[at], owners)
    return None


def adornment_only(surface: str, lexicon: SeatSurfaceLexicon) -> bool:
    """Is every content token of this surface declared ``surface: strip``?

    ``Inc.`` and ``LLC`` answer yes; a NAME plus one of those answers no,
    because the name is not declared anywhere. This is the "empty seat" of the delta's
    fourth noise class, stated as what it actually is: a name that consists of
    nothing but the decoration a name carries.
    """
    if not (lexicon.strip or lexicon.legal):
        return False
    raw = str(surface).split()
    if lexicon.legal:
        # The legal forms leave as the designation that FOLLOWS a name, the
        # longest trailing run(s) (``LegalForms.designation_at_end``), never word by word. A surface that is NOTHING
        # but a legal form ("Inc.", "LLC") is decoration with the name gone. (Under E1's one key nothing general
        # separates a company written as a form's spelling, "ABC" = "A.B.C.", from "Inc."; that cost is named, and its
        # remedy is pack content: the F8 tuning warning.)
        end = lexicon.legal.designation_at_end(raw)
        if raw and end == 0:
            return True
        raw = raw[:end]
    words = _tokens(" ".join(raw))
    if not words or not lexicon.strip:
        return False
    return all(any(f in lexicon.strip for f in _fold(w)) for w in words)
