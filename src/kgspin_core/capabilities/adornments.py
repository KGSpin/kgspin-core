"""What an entry of a bundle's token lists may write, and what a bundle writes once for a whole kind of list.

An entry is a token group and the keys that say what THAT group does: where an anchor stands (``position``), whether its
token stays in the name (``surface``), whether it closes a name (``role``), whether it proposes one (``birth``), how far
a negation cue reaches (``window``).

How a token is compared with the text is no entry's own. The bundle's ``entry_matching`` block says it once for each
kind of list (:data:`ENTRY_MATCHING`): ``match``, ``case``, and for negation cues ``position``. A type's stoplist says
how an entry meets a name by the group it stands in (:data:`STOPLIST_GROUPS`).

Nothing here is a default. Every line of the block is written in the bundle; one that is missing is refused at load
(``capabilities/required_settings``), and so is a key an entry may not write (:func:`validate_entry`).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

__all__ = [
    "MATCH_MODES",
    "CASE_MODES",
    "ASSERT_POSITIONS",
    "NEGATION_POSITIONS",
    "SURFACES",
    "ROLES",
    "ENTRY_MATCHING",
    "STOPLIST_GROUPS",
    "ENTRY_KEYS",
    "LIST_KIND",
    "normalize_entry",
    "validate_entry",
    "validate_entry_matching",
    "joined",
    "joined_stoplist",
    "AnchorEntryError",
]


class AnchorEntryError(ValueError):
    """An entry, or a line of the ``entry_matching`` block, that no reader can use."""


#: Where an anchor's token stands relative to the name.
ASSERT_POSITIONS: Tuple[str, ...] = ("leading", "trailing", "adjacent")
#: Which side of the anchor a negation cue stands on. Not the anchor's words: "preceding" and "leading" are two relations.
NEGATION_POSITIONS: Tuple[str, ...] = ("preceding", "following")
#: What becomes of the matched token: ``strip`` takes it, and its separators, off the name. Left out, it stays.
SURFACES: Tuple[str, ...] = ("strip",)
ROLES: Tuple[str, ...] = ("delimiter",)

MATCH_MODES: Mapping[str, str] = {
    "word_boundary": "The token is one or more whole words of the name.",
    "exact": "The token is the whole name.",
    "whole_surface": "The token is the whole name.",
    "compositional": "The token is a part of a longer name; on a list that suppresses, evidence that can be outvoted.",
}

CASE_MODES: Mapping[str, str] = {
    "sensitive": "Capitals count: the token is compared as written.",
    "insensitive": "Capitals are ignored.",
    "positional": (
        "Capitals count only where the language does not force them (not at a sentence start, in a heading, a table cell "
        "or a Title-Case line): a stoplisted word written with a capital in mid-sentence is let through, and an anchor "
        "or a keyword counts only there."
    ),
}

_NAME_MATCH = ("word_boundary", "exact", "compositional")
_CASE = tuple(CASE_MODES)

#: The ``entry_matching`` block: each kind of list, the lines it writes, and their legal values. Every line is required.
ENTRY_MATCHING: Mapping[str, Mapping[str, Tuple[str, ...]]] = {
    "type_anchors": {"match": _NAME_MATCH, "case": _CASE},
    "keywords": {"match": _NAME_MATCH, "case": _CASE},
    "stoplist": {"case": _CASE},
    "suppress": {"match": ("whole_surface", "compositional"), "case": _CASE},
    # a self-reference is searched in running text and in names, where no reader has a sentence position
    "self_reference": {"case": ("sensitive", "insensitive")},
    "negation": {"position": NEGATION_POSITIONS},
}

#: A type's stoplist: what an entry's token must be of a name for the entry to hold. ``whole_surface``: all of it, and the
#: name is refused. ``compositional``: some words of it, and the name is held back by evidence that can be outvoted.
#: ``last_word``: its last word or words, and the name cannot be of THIS type (it may be of another).
STOPLIST_GROUPS: Tuple[str, ...] = ("whole_surface", "compositional", "last_word")

#: What an entry of each kind of list may write beside its ``tokens``, with the legal values (None: checked by its own
#: rule below or by its own reader).
ENTRY_KEYS: Mapping[str, Mapping[str, Optional[Tuple[Any, ...]]]] = {
    "type_anchors": {"position": ASSERT_POSITIONS, "surface": SURFACES, "role": ROLES, "birth": (True, False),
                     "birth_max_tokens": None, "use": ("assert",), "assert": None},
    "relationship_anchors": {"bind": None},
    "keywords": {},
    "stoplist": {},
    "suppress": {},
    "self_reference": {},
    "negation": {"window": None},
}

#: a type's list -> its line of the ``entry_matching`` block
LIST_KIND: Mapping[str, str] = {"anchors": "type_anchors", "keywords": "keywords", "negation": "negation"}


def normalize_entry(entry: Any) -> Dict[str, Any]:
    """The entry as a mapping: a bare string is an entry of that one token (``"Foo" == {tokens: ["Foo"]}``)."""
    if isinstance(entry, str):
        return {"tokens": [entry]}
    if isinstance(entry, Mapping):
        return dict(entry)
    raise AnchorEntryError(f"a token-list entry is a bare string or a mapping, got {type(entry).__name__}")


def validate_entry(kind: str, entry: Any) -> Dict[str, Any]:
    """The entry as a mapping, or :class:`AnchorEntryError` naming the key or the value it may not write."""
    out, legal = normalize_entry(entry), ENTRY_KEYS[kind]
    for key, value in out.items():
        if key in ("tokens", "source"):         # `source`: where the compiler took the tokens from
            continue
        if key not in legal:
            said = f" The list writes it once: entry_matching.{kind}.{key}." \
                if key in ENTRY_MATCHING.get(kind, ()) else ""
            raise AnchorEntryError(f"an entry of this list may not write {key!r} "
                                   f"(it may write: {', '.join(('tokens', *legal))}).{said}")
        values = legal[key]
        if values is not None and not any(value is v or (isinstance(value, str) and value == v) for v in values):
            raise AnchorEntryError(f"{key}: {value!r} is not one of {', '.join(map(str, values))}")
    position = out.get("position")
    if out.get("surface") == "strip" and position not in ("leading", "trailing"):
        raise AnchorEntryError(f"surface: strip takes the token off the side `position` names (leading or trailing); "
                               f"position: {position!r} names no side")
    if out.get("birth") and position not in ("leading", "trailing"):
        raise AnchorEntryError(f"birth: true reads the run on the side `position` names (trailing: the run before the "
                               f"anchor; leading: the run after it); position: {position!r} names no side")
    bound = out.get("birth_max_tokens")
    if out.get("birth") and bound is None:
        raise AnchorEntryError("birth: true with no birth_max_tokens: the entry writes how long a run it may propose (a "
                               "whole number of tokens, 1..6)")
    if bound is not None and "birth" not in out:
        raise AnchorEntryError("birth_max_tokens bounds the run `birth` proposes, and `birth` is not written")
    if bound is not None and (isinstance(bound, bool) or not isinstance(bound, int) or not 1 <= bound <= 6):
        raise AnchorEntryError(f"birth_max_tokens: {bound!r} must be an integer 1..6")
    if kind == "negation":
        window = out.get("window")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise AnchorEntryError(f"window: {window!r} must be a positive integer count of tokens")
    return out


def validate_entry_matching(block: Mapping[str, Any], *, last_word: bool = False) -> None:
    """Every written value of the ``entry_matching`` block is one its reader knows. ``last_word``: some type's stoplist
    has an entry in that group. A missing line is ``required_settings``' to refuse."""
    for kind, lines in ENTRY_MATCHING.items():
        for key, legal in lines.items():
            value = (block.get(kind) or {}).get(key)
            if value not in legal:
                raise AnchorEntryError(f"entry_matching.{kind}.{key} is {value!r}; it is one of {', '.join(legal)}")
    if last_word and block["stoplist"]["case"] == "positional":
        raise AnchorEntryError("entry_matching.stoplist.case is 'positional' and a stoplist has a `last_word` group: a "
                               "word inside a name says nothing by its capital (use insensitive or sensitive)")


def joined(entries: Iterable[Any], matching: Mapping[str, str]) -> List[Dict[str, Any]]:
    """Each entry with what the bundle writes for its kind of list beside it: one mapping per entry, for its readers."""
    return [{**normalize_entry(entry), **matching} for entry in entries]


def joined_stoplist(groups: Mapping[str, Any], matching: Mapping[str, str]) -> List[Dict[str, Any]]:
    """A type's stoplist as one list, each entry with its group as ``match`` and the stoplists' ``case``."""
    return [entry for group in STOPLIST_GROUPS for entry in joined(groups[group], {**matching, "match": group})]
