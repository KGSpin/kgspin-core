"""Test helper — FLEET-ADR-110 `corporate_legal_forms` entries for literal packs and unit doubles.

Builds entries in blueprint's contract shape (`kgspin-blueprint` 9123d38a `contract-core-tuner.md` §4), one per
:func:`form_key` (the one legal-form rule, CEO 2026-11-13 E1: no per-entry case). Tests that used the retired blocks
`corporate_suffixes` / `corporate_legal_suffixes` re-pin onto this (RE-PINNED (ADR-110 …)).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from kgspin_core.surface.legal_forms import form_key


def legal_block(*forms: str) -> List[Dict[str, Any]]:
    """One enabled entry per key (first spelling wins), in the order given."""
    seen: Dict[str, Dict[str, Any]] = {}
    for f in forms:
        k = form_key(f)
        if k and k not in seen:
            seen[k] = {"form": f, "enabled": True, "aliases": [], "elf_codes": [], "languages": ["en"],
                       "jurisdictions": [], "source": ["test"], "source_kind": "published", "override": False}
    return list(seen.values())


#: The retired block names, spelled once, for re-pinning literal packs built from a pre-ADR-110 vocabulary.
_RETIRED = ("corporate_suffixes", "corporate_legal_suffixes")


def pack_from_legacy(vocab: Dict[str, Any]) -> Dict[str, Any]:
    """A literal pack read from a pre-ADR-110 vocabulary (e.g. a vendored fixture before its T7 migration): the two
    retired blocks become one ``corporate_legal_forms`` block (fold), every other block unchanged."""
    out = {k: v for k, v in vocab.items() if k not in _RETIRED}
    forms: List[str] = []
    for block in _RETIRED:
        vals = vocab.get(block) or ()
        forms += list(vals.get("values") or ()) if isinstance(vals, dict) else list(vals)
    if forms:
        out["corporate_legal_forms"] = one_block(legal_block(*forms), out.get("company_cue_words") or (),
                                                 out.get("function_words") or ())
    return out


#: The words fields surface v2 requires at bind (``flow/list_fields.LIST_FIELDS``, reader ``surface_v2``), declared
#: EMPTY for a literal pack double that does not supply them: the pack-shape view read an absent block as ``[]``; the
#: declared shape refuses an absent field where a reader reads it, so the double declares them (``[]`` reads empty).
SURFACE_WORDS_EMPTY = ("function_words", "abbreviations", "honorifics", "list_delimiters", "brand_symbols")


def declared_empty(pack: Dict[str, Any], names: Any = SURFACE_WORDS_EMPTY) -> Dict[str, Any]:
    """``pack`` with every field of ``names`` it does not supply declared ``[]`` (its own values win)."""
    return {**{n: [] for n in names}, **pack}


def one_block(entries: List[Dict[str, Any]], *others: Any) -> List[Dict[str, Any]]:
    """R5 as blueprint's generator applies it (rulings F7a.6): a legal-form entry with a spelling whose
    key equals a member of another block (``company_cue_words``, ``function_words``) is DISABLED ("a word is in one
    block only"). A pre-ADR-110 suffix list folded beside a format-4 pack (``pack_from_legacy``) meets the loader's
    refusal (n) otherwise. No word is written here: both sides are the caller's blocks."""
    from kgspin_core.surface.legal_forms import form_key
    taken = {form_key(w) for block in others for w in (block or ()) if isinstance(w, str) and form_key(w)}
    return [dict(e, enabled=False) if any(form_key(x) in taken for x in [e.get("form", "")] + list(e.get("aliases") or ()))
            else e for e in entries]


def gate_forms():
    """The disjointness gate's legal forms for unit tests: the LEGAL-FORM values of the retired 21-word
    `_CORP_SUFFIXES` literal (its `company` is a cue word and `holdings`/`holding`/`group` are in no block, so they
    are not here), all `fold` — the gate's behaviour on today's inputs, read through the one matcher."""
    from kgspin_core.surface.legal_forms import LegalForms
    return LegalForms.from_block(
        legal_block("Inc", "Incorporated", "Corp", "Corporation", "Co", "Ltd", "Limited", "PLC", "LLC", "LP",
                    "LLP", "AG", "SA", "SE", "NV", "SpA", "GmbH"),
        {"position": "end_of_name", "final_period": "optional"})



#: Blueprint's public 2Wiki example bundle (compiled, sha-pinned; ``tests/_round.py`` domain ``twowiki``), whose list
#: fields carry the flat blocks the vocabulary-review readers read (function_words, list_delimiters,
#: definite_determiners, brand_symbols). Test doubles take their blocks from it, so no test writes a word list of its
#: own (item 11; vocabulary review rule 3).
PACK_SOURCE = Path(__file__).resolve().parent / "fixtures" / "round" / "twowiki" / "bundle.json"
#: Blueprint's format-4 contract fixture (copied verbatim, sha-pinned in the loader test): its legal-form and cue-word
#: blocks are the shared double's.
CONTRACT_SAMPLE = Path(__file__).resolve().parent / "fixtures" / "adr110" / "compiled-linguistic-packs-sample.json"


def pack_blocks(*names: str) -> Dict[str, List[str]]:
    """``{block: values}`` for each named block of :data:`PACK_SOURCE`'s list fields, in block order. A name the
    fixture does not carry raises ``KeyError`` (a test never reads an absent block as empty)."""
    from tests._round import round_bundle
    vocab = round_bundle("twowiki")["list_fields"]
    return {n: [str(v) for v in vocab[n]] for n in names}


def compiled_with_blocks(compiled_path: Path, *names: str) -> Dict[str, Any]:
    """A declared-shape compiled bundle (``list_fields``, schema 6.3.48) holding the legal-form list of a pack-shape
    contract fixture (its entries are the field's value) plus the named words fields from :data:`PACK_SOURCE`. For a
    reader outside a flow (the disjointness gate, ``eval_disjointness_normalize``)."""
    import copy
    import json
    c = copy.deepcopy(json.loads(Path(compiled_path).read_text(encoding="utf-8")))
    vocab = c["linguistic_packs"]["vocabulary"]
    lists: Dict[str, Any] = {"corporate_legal_forms": vocab["corporate_legal_forms"], **pack_blocks(*names)}
    return {"artifact_format": 4, "bundle_schema_version": "6.3.48",
            "identity": {**dict(c.get("identity") or {}), "bundle_schema_version": "6.3.48"},
            "list_fields": lists}


def with_legal_forms(bundle: Any, legal_forms: Any) -> Any:
    """``bundle`` (a loaded ``NativeBundle``) reading ``legal_forms`` as its ``corporate_legal_forms`` list field: what
    a load of an artifact carrying that list gives every legal-form reader (FLEET-ADR-114: they read
    ``bundle.lists``)."""
    import dataclasses
    from kgspin_core.flow.list_fields import ListFieldsView
    bundle._lists = ListFieldsView(dataclasses.replace(bundle._lists._read, legal_forms=legal_forms))
    return bundle
