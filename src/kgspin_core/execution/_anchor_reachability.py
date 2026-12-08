"""Reachability of DECLARED relationship anchors.

## The defect

``anchor_scanner._scan_for_anchors`` has two matching paths. The single-token
path probes ``build_anchor_keyword_map``, which is keyed on the WHOLE anchor
string — so a multi-word anchor is a key no single sentence token can equal.
The multi-word path, ``build_anchor_phrase_table``, existed but was gated
behind an opt-in.

The shipped financial v6.3.1 artifact declares 33 multi-word relationship
anchors across 6 predicates — including every one of ``is_subsidiary_of``'s
five, four of ``competes_with``'s five, and all 14 of
``holds_position_at``'s C-suite titles — and no opt-in. ``is_subsidiary_of``
could not fire on any document, in any flow, ever, and nothing said so. The
bundle read as fully configured, and the ledger recorded no refusal, because a
lever that is never consulted can never refuse.

## The decision

The opt-in was ``entity_constraints.precision_pass.anchor_phrase_scan_enabled``,
born default-OFF for parity. The
ratified v6.3.1 schema declares no ``entity_constraints`` at all, so the flag
has **no legal home in a v6.3 instance**, and it was not given one:

> "On the native (v6.3) path a declared anchor containing whitespace is ALWAYS
> phrase-scanned; single-token anchors keep the token path. The toggle stays
> v0.2.x-only (legacy loader), where it was born. … an opt-in that leaves 33
> declared anchors across 6 predicates silently dead is the
> failure-that-reports-success class, not a feature."

So :func:`phrase_scan_enabled` is the whole of that split, in one place: the
v6.3 loader always phrase-scans; the legacy loader keeps reading its flag,
untouched and default-OFF.

## What the load-time guard is still for

Making the phrase path unconditional retires "multi-word" as an unreachable
shape. It does not retire the CLASS. An anchor can still be written in a form
the scanner's own tokenisation can never produce — and that is what
:func:`unreachable_anchors` refuses at load, in the shape
``_predicate_exclusion``'s unknown-predicate refusal established: name the
bundle key path, name what makes it unreachable, exit 2. **A declared lever
that cannot act is a malformed bundle, not a silent no-op.**

The scanner cleans a sentence into tokens by ``text.lower().split()`` and then
``str.strip(TOKEN_STRIP_CHARS)``. So a cleaned token, by construction: holds no
whitespace, carries no leading or trailing terminal punctuation, and is not
empty where it matters. An anchor is reachable iff it survives one of the two
paths against tokens of that shape — and the shapes that survive NEITHER are
authoring mistakes with no other symptom.

A third path is the JOINED CUE: an anchor written with a joiner at
one edge (``-x`` suffix cue, ``x-`` prefix cue) is matched against the part of a
cleaned token on the far side of a joiner. Such an anchor is decided by that
path alone (:func:`_joined_cue_reason`): accepted when well-formed, named as
unreachable when its cue is empty, both edges carry a joiner, or it carries
whitespace or terminal punctuation a cleaned token never has.

## Domain-agnostic

No predicate, token, vocabulary or domain is named here. The predicates and
their anchors arrive from the artifact; the strip set is the scanner's own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Mapping, Optional, Tuple

__all__ = [
    "UnreachableAnchor",
    "clean_tokens",
    "phrase_scan_enabled",
    "unreachable_anchors",
]

def phrase_scan_enabled(bundle: Any) -> bool:  # noqa: ARG001 - the decision is the engine's
    """Does this bundle's scan reach multi-word anchors? **Always**.

    The v6.3 native loader always scans phrases; the legacy v0.2.x opt-in
    (``entity_constraints.precision_pass.anchor_phrase_scan_enabled``) and its
    read are REMOVED — intent record
    ``docs/refactor/unserved-keys/entity_constraints.md``. Kept as the ONE
    function the scanner and the load-time reachability guard both ask, so the
    two cannot drift.
    """
    return True


def _strip_chars() -> str:
    """The scanner's own strip set, imported rather than restated.

    Two spellings of "what a token is" is how a guard and the thing it guards
    come apart. Imported inside the function because ``anchor_scanner`` imports
    this module at load.
    """
    from kgspin_core.execution.anchor_scanner import _TOKEN_STRIP_CHARS

    return _TOKEN_STRIP_CHARS


def clean_tokens(anchor: str) -> Tuple[str, ...]:
    """An anchor as the scanner's phrase builder cleans it.

    ``build_anchor_phrase_table`` verbatim: lower-cased, outer whitespace
    dropped, split on whitespace, each token stripped of terminal punctuation,
    empties discarded.
    """
    strip = _strip_chars()
    return tuple(t for t in (part.strip(strip)
                             for part in anchor.lower().strip().split()) if t)


@dataclass(frozen=True)
class UnreachableAnchor:
    """One declared anchor token that no scan can ever match."""

    #: ``relationships.offers.anchors[0]`` — the ENTRY, not the token index: an
    #: entry is what an author edits, and the token is quoted beside it.
    key_path: str
    predicate: str
    token: str
    reason: str

    @property
    def line(self) -> str:
        return f'{self.key_path} "{self.token}" — anchor unreachable: {self.reason}'


def _unreachable_reason(token: str) -> Optional[str]:
    """Why the scanner can never match ``token``, or ``None`` if it can.

    Two paths, and an anchor need only survive one:

    * the PHRASE path takes any anchor cleaning to two or more tokens, and
      compares that tuple against a run of cleaned sentence tokens;
    * the TOKEN path compares ``anchor.lower()`` — not stripped, not trimmed —
      against ONE cleaned sentence token.

    A cleaned sentence token holds no whitespace, carries no terminal
    punctuation, and the map is keyed on the raw lower-cased anchor. Everything
    below follows from those three facts and nothing else.
    """
    lowered = token.lower()
    cleaned = clean_tokens(token)
    if len(cleaned) >= 2:
        return None                       # the phrase path reaches it
    joined = _joined_cue_reason(lowered)
    if joined != _NOT_JOINED:
        return joined                     # the affix path decides
    strip = _strip_chars()
    if not cleaned:
        return (f"it is empty once terminal punctuation ({strip!r}) and "
                f"whitespace are stripped, so it cleans to no tokens at all — "
                f"the phrase table needs two and the token path has nothing to "
                f"compare")
    if lowered == cleaned[0]:
        return None                       # the token path reaches it
    if lowered.strip() != lowered:
        return (f"the token path is keyed on the anchor VERBATIM ({lowered!r}, "
                f"outer whitespace included) and compares it against cleaned "
                f"sentence tokens, which have none — trim it to {cleaned[0]!r}")
    if len(lowered.split()) > 1:
        return (f"it cleans to the single token {cleaned[0]!r}, which is too "
                f"short for the phrase table (two or more), while the token "
                f"path compares WHOLE cleaned tokens — so the other words can "
                f"never be part of a match")
    return (f"cleaned sentence tokens never carry terminal punctuation "
            f"({strip!r}), so no token can equal {lowered!r}; as written it "
            f"reaches neither path — declare it as {cleaned[0]!r}")


#: ``_joined_cue_reason``'s answer for a token that does not touch a joiner at
#: its edge — the token and phrase rules then decide, unchanged.
_NOT_JOINED = "not-joined"


def _joined_cue_reason(lowered: str) -> Optional[str]:
    """For an anchor written with a joiner at an edge: ``None`` when
    the affix path reaches it, the reason when it cannot, ``_NOT_JOINED`` when
    the anchor has no edge joiner and the other two paths decide.

    The affix path compares the declared form against the tail (``-x``) or head
    (``x-``) of a CLEANED sentence token, cut at a joiner. So a joined cue is
    unreachable when its cue part is empty of word characters, when both edges
    carry a joiner (a cue names ONE side of its endpoint), or when the edge
    away from the joiner carries terminal punctuation the cleaned token never
    has.
    """
    from kgspin_core.execution.anchor_scanner import (JOINED_CUE_JOINERS,
                                                      joined_cue_form)

    stripped = lowered.strip()
    if not any(stripped.startswith(j) or stripped.endswith(j)
               for j in JOINED_CUE_JOINERS):
        return _NOT_JOINED
    if stripped != lowered:
        return (f"a joined cue is matched against the inside of a cleaned token, "
                f"which holds no whitespace — trim it to {stripped!r}")
    strip = _strip_chars()
    inner = stripped.strip(strip)
    if inner != stripped and joined_cue_form(inner) is not None:
        return (f"cleaned sentence tokens never carry terminal punctuation "
                f"({strip!r}), so no token's joined part can equal {lowered!r}; "
                f"declare it as {inner!r}")
    form = joined_cue_form(stripped)
    if form is not None:
        return None
    joiners = "".join(JOINED_CUE_JOINERS)
    if not any(c.isalnum() for c in stripped):
        return (f"it is a joiner ({joiners!r}) with no cue text, so the affix "
                f"path has nothing to compare and a cleaned token never equals it")
    return (f"it carries a joiner ({joiners!r}) on BOTH edges; a joined cue names "
            f"one side — a leading joiner ('-x') is a suffix cue, a trailing one "
            f"('x-') a prefix cue — so neither the affix path nor the token path "
            f"can match it")


def _entry_tokens(entry: Any) -> List[str]:
    """The tokens of one anchor entry, under the bare-string sugar."""
    if isinstance(entry, str):
        return [entry]
    if not isinstance(entry, Mapping):
        return []
    tokens = entry.get("tokens")
    if isinstance(tokens, str):
        return [tokens]
    return [t for t in (tokens or ()) if isinstance(t, str)]


def unreachable_anchors(
    relationships: Optional[Mapping[str, Any]],
) -> Tuple[UnreachableAnchor, ...]:
    """Every declared relationship anchor no scan on this bundle can match.

    Empty for every artifact compiled to date — which is the point of checking
    it at load rather than discovering it from a predicate that quietly never
    fires.
    """
    found: List[UnreachableAnchor] = []
    for name, spec in (relationships or {}).items():
        if not isinstance(spec, Mapping):
            continue
        entries: Iterable[Any] = spec.get("anchors") or ()
        for index, entry in enumerate(entries):
            for token in _entry_tokens(entry):
                reason = _unreachable_reason(token)
                if reason is None:
                    continue
                found.append(UnreachableAnchor(
                    key_path=f"relationships.{name}.anchors[{index}]",
                    predicate=str(name), token=token, reason=reason,
                ))
    return tuple(found)
