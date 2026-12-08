"""FLEET-ADR-110 (T4) — one legal-form list, static.

1. No `src` file names `corporate_suffixes` / `corporate_legal_suffixes` except the refusal messages and the declared
   transitional lines T11 deletes (each listed below with its reason).
2. Every legal-form reader module reads the list through `surface/legal_forms.py` (directly, or through the parsed
   `identity.linguistic_pack.legal_forms` / the strip-set builders that read it).
3. `company_cue_words` is named only where it is refused, skipped or typed: never by a fold, cut, period or strip reader.
4. Every `surface: strip` selection is one of the examined sites (a new one must be routed and listed).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "kgspin_core"
RETIRED = re.compile(r"corporate_(legal_)?suffixes")

#: file -> why the retired names may appear there (and which lines T11 deletes)
RETIRED_ALLOWED = {
    "surface/legal_forms.py": "RETIRED_BLOCKS: the refusal (f) list",
}
#: single lines elsewhere, matched by a fragment, each deleted at T11 with the bridge
RETIRED_LINES = {
    "flow/spine_bindings.py": ("_LEGACY_LEGAL_ANCHOR_BLOCK = ",),
    "execution/_seat_surface.py": ('"corporate_legal_suffixes")  # ADR-110 T11 deletes',),
}

READERS = {
    "execution/signature_blocks.py",       # R1/R2
    "surface/folds.py",                    # R3/R4
    "surface/cuts.py",                     # R5
    "surface/dispatch.py",                 # R6
    "flow/spine_bindings.py",              # R8-R12, S1-S10
    "execution/anchor_match.py",           # R11 (case: sensitive)
}

CUE_ALLOWED = {
    "surface/legal_forms.py",              # CUE_BLOCK constant
    "surface/dispatch.py",                 # REMOVED from the surface pack
    "flow/spine_bindings.py",              # skipped by the strip-set builder
    "execution/_seat_surface.py",          # skipped by the seat lexicon
    "flow/native_bundle.py",               # the view accessor (typing)
    "flow/list_fields.py",                 # FLEET-ADR-114: the RETIRED list, with its code proof
    "capabilities/mechanisms.py",          # anchor_assert DECLARES requires_pack_block: company_cue_words (T5)
    "execution/eval_disjointness_normalize.py",  # cue_words_from_compiled: the public typing-side read (b7-core)
}

STRIP_SELECTIONS = {
    ("execution/_seat_surface.py", "stripping = ("),            # S2 seat lexicon: legal/cue sources skipped
    ("flow/spine_bindings.py", 'if str(entry.get("surface", "")).lower() != "strip":'),  # _strip_anchor_tokens
    ("flow/spine_bindings.py", "or str(eff.get(\"surface\", \"\")).lower() != \"strip\":"),  # delimiter marks: _mark_leaves_born_name (i8)
    ("flow/spine_bindings.py", "reads_pre_strip = "),          # which surface an anchor is matched against
    ("flow/spine_bindings.py", "and str(entry.get(\"surface\", \"\")).lower() == \"strip\""),  # ledger key types
}
#: refusal (k) (`flow/list_fields.check_anchors`; the pack-shape loader went with the shape, P3) tests `surface in ("strip", "replace")`, a membership test the pattern
#: above does not match; it is pinned by the loader's own unit tests (one per surface value).


def _files():
    for p in sorted(SRC.rglob("*.py")):
        yield p.relative_to(SRC).as_posix(), p.read_text(encoding="utf-8")


def test_no_src_reads_a_retired_block():
    bad = []
    for rel, text in _files():
        if rel in RETIRED_ALLOWED:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if RETIRED.search(line) and not any(f in line for f in RETIRED_LINES.get(rel, ())):
                bad.append(f"{rel}:{n}: {line.strip()}")
    assert not bad, "retired block names in src (FLEET-ADR-110):\n" + "\n".join(bad)


#: (file, function) -> the matcher calls / reads that function's body must make (N2: the CALL is
#: checked in the function that decides, not a substring anywhere in the file). Names are attribute or callee names.
READER_CALLS = {
    ("execution/signature_blocks.py", "layout_lexicon_from_bundle"): {"require", "corporate_legal_forms"},              # R1
    ("execution/signature_blocks.py", "_person_name_line"): {"designation_at_end"},                # R2
    ("surface/folds.py", "abbreviations"): {"legal_forms_of", "spellings"},                         # R3
    ("surface/folds.py", "identity_key"): {"legal_forms_of", "designation_at_end"},                 # R4
    ("surface/cuts.py", "suffix_forms"): {"legal_forms_of"},                                        # R5
    ("surface/cuts.py", "after_suffix"): {"is_form"},
    ("surface/cuts.py", "removed_cut"): {"is_form"},
    ("surface/dispatch.py", "_pack_of"): {"surface_pack"},                                           # R6
    ("execution/_span_completion.py", "policy_from_bundle"): {"require", "corporate_legal_forms", "keys"},               # R7 (E1 key)
    ("flow/spine_bindings.py", "_abbreviation_words"): {"_LEGAL_BLOCK", "spellings"},                # R8
    ("flow/spine_bindings.py", "_list_abbreviations"): {"_LEGAL_BLOCK", "spellings"},                # R9
    ("flow/spine_bindings.py", "_list_maker_gate"): {"_LEGAL_BLOCK", "spellings"},                   # R10
    ("flow/spine_bindings.py", "_anchor_evidence"): {"_strip_legal_forms"},                         # S2 (E1: no case)
    ("flow/spine_bindings.py", "_legal_strip_tokens"): {"_strip_legal_forms", "spellings"},         # R12
    ("flow/spine_bindings.py", "_strip_legal_forms"): {"require", "_LEGAL_BLOCK"},
    # FLEET-ADR-114: the readers read the one list through the list-field view (`bundle.lists`); the surface pack
    # carries the parsed list under its name
    ("flow/list_fields.py", "surface_pack"): {"require", "LEGAL_BLOCK"},
    ("flow/spine_bindings.py", "_strip_sets"): {"_legal_strip_tokens"},                             # S3-S10
    ("flow/spine_bindings.py", "_raw_strip_tokens"): {"_legal_strip_tokens"},
    ("flow/spine_bindings.py", "birth_slugs"): {"_legal_strip_tokens"},                             # S1
    ("flow/spine_bindings.py", "detect_entities"): {"_legal_strip_tokens"},                         # S6
    ("execution/anchor_match.py", "match_anchor"): {"requested_case"},                              # R11
    ("flow/agentic_bindings.py", "resolve_self_reference"): {"_strip_sets"},                     # S11
}


def _function_names(rel: str, func: str) -> set:
    """Every attribute, callee and name read inside ``func`` (top level or nested) of ``rel``."""
    tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
    nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func]
    assert nodes, f"{rel}: no function {func!r} (rename? update READER_CALLS)"
    out = set()
    for fn in nodes:
        for n in ast.walk(fn):
            if isinstance(n, ast.Attribute):
                out.add(n.attr)
            elif isinstance(n, ast.Name):
                out.add(n.id)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):   # getattr(pack, "legal_forms", None)
                out.add(n.value)
    return out


def test_every_reader_goes_through_the_one_matcher():
    """What it proves: each listed deciding function reads the matcher (or the one helper that does). What it does
    not prove: that no OTHER function in these files decides a legal form on its own (the retired-name and
    freeze checks cover literal lists; a reader computing forms some other way would need its own row here)."""
    missing = [f"{rel}:{func} lacks {sorted(need - _function_names(rel, func))}"
               for (rel, func), need in READER_CALLS.items() if not need <= _function_names(rel, func)]
    assert not missing, "\n".join(missing)


def test_cue_words_are_read_only_on_the_typing_path():
    bad = [rel for rel, text in _files() if "company_cue_words" in text and rel not in CUE_ALLOWED]
    assert not bad, f"company_cue_words named outside the typing/refusal path: {bad}"


def test_every_surface_strip_selection_is_an_examined_site():
    found = set()
    for rel, text in _files():
        for line in text.splitlines():
            if re.search(r'[!=]= *"strip"', line):
                hit = next((f for (r, f) in STRIP_SELECTIONS if r == rel and f in line), None)
                assert hit is not None, f"unexamined surface: strip selection in {rel}: {line.strip()}"
                found.add((rel, hit))
    assert found == STRIP_SELECTIONS, f"an examined site disappeared: {STRIP_SELECTIONS - found}"
