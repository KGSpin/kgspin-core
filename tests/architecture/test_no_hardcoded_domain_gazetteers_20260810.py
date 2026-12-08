"""Build-fail gate — core ships NO domain
gazetteer.

Sibling of ``test_no_hardcoded_domain_default_20260621.py``. That gate stops
one narrow leak: a concrete-domain string bound to a ``domain`` parameter.
This gate stops the leak the 2026-08-10 fleet code review actually found —
**gazetteers**: module-level collections of string literals that encode one
domain's vocabulary (SEC filing jargon, ticker/issuer names, executives'
given names, drug names, clinical-trial ids) inside the domain-agnostic
extraction engine.

Ten BLOCKERs (B3–B12 in ``findings-core.md``) were evacuated that day, each
to a bundle-config seam with an empty default. This gate is what stops them
coming back — and stops the *next* one, which is the point: the class
re-entered twice before (``registrant``/``issuer``/``filer`` were purged
2026-06-03 and were back in ``entity_filters`` by August).

What it scans
-------------
Every module under ``src/kgspin_core/``. For each **module-level** assignment
whose value is a literal ``set``/``frozenset``/``list``/``tuple``/``dict`` of
strings (or a call like ``frozenset({...})``), it collects the string
elements and flags any that hit :data:`_BANNED_VOCAB`.

Why module-level collections specifically: that is the shape a gazetteer
takes. A domain word inside a function body is usually a comparison or a
message; a domain word inside a module-level literal set is a vocabulary the
engine ships. Scanning only this shape is what keeps the gate free of the
false positives that made the plan's Risk #3 a real concern.

What it does NOT scan
---------------------
* Docstrings and comments — they are ``ast`` Constants/ignored, never
  collection elements. Prose may say "10-K" while explaining an evacuation
  (several evacuated sites do exactly that, deliberately).
* ``tests/`` — behavioural tests legitimately use real-world instance data.
* The 22 M-class type-literal findings (wave 2). Those are single type
  strings branching engine behavior (``"COMPANY"``, ``"EXECUTIVE"``), a
  different defect class with a different fix, explicitly OUT of wave 1.
  They are not in ``_BANNED_VOCAB``, so they cannot trip this gate — no
  allow-list entry needed, and no wave-2 file is exempted wholesale.

Adding to the banned vocabulary is how the gate ratchets. Adding to
:data:`_ALLOWED_SITES` is how you record a deliberate, reviewed exception —
it takes a reason string, and an entry that no longer matches anything fails
the suite so stale exemptions cannot accumulate.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src" / "kgspin_core"


# ---------------------------------------------------------------------------
# The banned vocabulary — one domain's instance data / genre jargon.
# ---------------------------------------------------------------------------
#
# Grouped by the finding that motivated each block. Every entry is compared
# case-insensitively against whole string elements AND against the individual
# whitespace-separated words of multi-word elements, so "form 10-K" is caught
# by "10-k" and "Johnson & Johnson" by "johnson".

#: SEC / securities-filing genre jargon (B5, B6, B7, B9, B10).
_BANNED_FILING_JARGON: Set[str] = {
    "10-k", "10k", "10-q", "10q", "8-k", "8k", "20-f", "s-1", "def",
    "edgar", "sec", "cik", "ticker",
    "registrant", "issuer", "filer", "filings",
    "pursuant", "securities", "commission",
    "ixbrl", "xbrl",
    "stockholders", "shareholders",
    "prospectus",
}

#: Company / issuer instance names (B1, B2 — the deleted demo + financial
#: pattern factories — and the anti-contamination seed list).
_BANNED_COMPANY_NAMES: Set[str] = {
    "nvidia", "xilinx", "activision", "blizzard", "microsoft",
    "apple", "intel", "google", "alphabet", "samsung", "merck",
    "jnj", "unh", "unitedhealth", "aapl", "msft", "jpm", "tsla", "amzn",
    "ibm", "oracle", "salesforce", "meta", "netflix",
}

#: Person instance names — the executive given/family names that made the
#: B3 given-name list a PERSON-prior gazetteer for specific people.
_BANNED_PERSON_NAMES: Set[str] = {
    "lisa", "su", "satya", "nadella", "sundar", "pichai", "elon", "musk",
    "jensen", "huang", "indra", "nooyi", "bourla", "albert",
    "papermaster", "victor", "peng",
}

#: Life-sciences / clinical instance data (the anti-contamination seed list
#: and the pharma half of the B8 conceptual-noun gazetteer).
_BANNED_CLINICAL: Set[str] = {
    "tylenol", "remicade", "tremfya", "comirnaty", "paxlovid", "keytruda",
    "humira", "nct", "fda",
}

_BANNED_VOCAB: Set[str] = (
    _BANNED_FILING_JARGON
    | _BANNED_COMPANY_NAMES
    | _BANNED_PERSON_NAMES
    | _BANNED_CLINICAL
)


# ---------------------------------------------------------------------------
# Reviewed exceptions.
# ---------------------------------------------------------------------------
#
# Key: "<repo-relative path>::<assigned name>". Value: why it is allowed.
# An entry that matches nothing FAILS the suite (see
# ``test_no_stale_gazetteer_allowlist_entries``) so this list cannot rot into
# a graveyard of exemptions for code that has already been fixed.
_ALLOWED_SITES: Dict[str, str] = {
    # Empty by design: wave 1 left no
    # site needing an exemption. Add an entry here only for a reviewed match
    # that is genuinely not a domain gazetteer, with the reason spelled out.
}


# ---------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------

_COLLECTION_NODES = (ast.Set, ast.List, ast.Tuple, ast.Dict)

#: Callables whose single literal-collection argument is still a gazetteer:
#: ``frozenset({...})``, ``set([...])``, ``tuple((...))``.
_COLLECTION_CALLS = {"frozenset", "set", "tuple", "list"}


def _string_elements(node: ast.AST) -> List[str]:
    """Return every string literal directly inside a literal collection.

    Dict keys AND values are both collected — a gazetteer is just as much a
    gazetteer when it is the keys of a weight map.
    """
    out: List[str] = []

    if isinstance(node, ast.Call):
        func = node.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name in _COLLECTION_CALLS and len(node.args) == 1:
            return _string_elements(node.args[0])
        return out

    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            for sub in (key, value):
                if sub is None:
                    continue
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    out.append(sub.value)
                elif isinstance(sub, _COLLECTION_NODES):
                    out.extend(_string_elements(sub))
        return out

    if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                out.append(elt.value)
            elif isinstance(elt, _COLLECTION_NODES):
                out.extend(_string_elements(elt))
        return out

    # A binary op (``A | frozenset({...})``) still ships the literal half.
    if isinstance(node, ast.BinOp):
        out.extend(_string_elements(node.left))
        out.extend(_string_elements(node.right))
        return out

    return out


def _banned_hits(elements: List[str]) -> List[str]:
    """Return the banned tokens present among ``elements``."""
    hits: Set[str] = set()
    for raw in elements:
        lowered = raw.strip().lower()
        if not lowered:
            continue
        if lowered in _BANNED_VOCAB:
            hits.add(lowered)
            continue
        # Multi-word element: check each word (catches "form 10-K",
        # "Johnson & Johnson", "annual report on form 10-k").
        for word in lowered.replace("/", " ").replace(",", " ").split():
            stripped = word.strip(".;:()[]'\"")
            if stripped in _BANNED_VOCAB:
                hits.add(stripped)
    return sorted(hits)


def _module_level_assignments(tree: ast.Module) -> List[Tuple[str, ast.AST, int]]:
    """Yield ``(name, value_node, lineno)`` for module- AND class-level
    assignments.

    Still does not descend into function bodies: a domain word inside a
    function is usually a comparison or a message, and scanning those is what
    makes a gate noisy enough to be switched off. A domain word bound to a
    module- or class-level constant is a vocabulary the engine SHIPS.

    A later change widened this from module-level only.
    The original scope was not a judgement call — the wave-1 sites all happened
    to be module-level, and the scanner generalized from them. It cost exactly
    one miss: ``Stitcher._ROLE_KEYWORDS``, sixteen corporate officer titles
    bound at CLASS level, which sat one indent level outside a gate written to
    stop precisely that shape and was found five days later by the wave-2
    sweep. Class-level names are reported as ``Class.name`` so the key in
    :data:`_ALLOWED_SITES` stays unambiguous.
    """
    out: List[Tuple[str, ast.AST, int]] = []

    def _collect(body: List[ast.stmt], prefix: str = "") -> None:
        for node in body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        out.append((prefix + target.id, node.value, node.lineno))
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if isinstance(node.target, ast.Name):
                    out.append((prefix + node.target.id, node.value, node.lineno))
            elif isinstance(node, ast.ClassDef):
                _collect(node.body, f"{prefix}{node.name}.")

    _collect(tree.body)
    return out


def _scan_repo() -> Tuple[List[str], Set[str]]:
    """Return ``(violations, matched_allowlist_keys)`` across ``src/``."""
    violations: List[str] = []
    matched: Set[str] = set()

    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        rel = py_file.relative_to(_REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(), filename=str(py_file))

        for name, value, lineno in _module_level_assignments(tree):
            elements = _string_elements(value)
            if not elements:
                continue
            hits = _banned_hits(elements)
            if not hits:
                continue

            key = f"{rel}::{name}"
            if key in _ALLOWED_SITES:
                matched.add(key)
                continue
            violations.append(
                f"{rel}:{lineno}: {name} contains domain vocabulary "
                f"{hits} ({len(elements)} string elements)"
            )

    return violations, matched


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_core_ships_no_domain_gazetteer() -> None:
    """No module under ``src/kgspin_core/`` binds a module-level collection of
    domain-instance / genre-jargon string literals.

    The domain's vocabulary lives in the compiled bundle and is injected at
    the seams (``_build_lexical_cue_sets``, ``fragment_filter_config_from_bundle``,
    ``layout_lexicon_from_bundle``, ``doctype_terms_from_bundle``,
    ``entity_constraints.conceptual_noun_blocklist``, ``protagonist.self_reference``,
    ``structural_words``). Core's defaults are empty.
    """
    violations, _ = _scan_repo()

    assert not violations, (
        "kgspin-core must not ship a domain gazetteer "
        "(sprint-domain-evacuation-20260810; RCA-20260810: bundle content "
        "belongs to the tuner lane, and genre vocabulary belongs to the "
        "bundle). Move the vocabulary to a bundle-config seam with an EMPTY "
        "default — see the evacuated sites (B3-B12) for the pattern, or the "
        "chunk_selector.py:169 / spacy_aligner.py:70 / lineage.py:698 "
        "precedents. If a site is genuinely not a domain gazetteer, add it to "
        "_ALLOWED_SITES with a reason. Offending sites:\n  "
        + "\n  ".join(violations)
    )


def test_no_stale_gazetteer_allowlist_entries() -> None:
    """Every ``_ALLOWED_SITES`` entry still matches a real site.

    An exemption that no longer applies is worse than no exemption: it
    silently widens the gate for a name someone may reuse later.
    """
    _, matched = _scan_repo()
    stale = sorted(set(_ALLOWED_SITES) - matched)

    assert not stale, (
        "Stale _ALLOWED_SITES entries — these no longer match a flagged "
        "site, so the exemption is dead and must be deleted:\n  "
        + "\n  ".join(stale)
    )


def test_evacuated_blocker_sites_have_empty_defaults() -> None:
    """The ten B3-B12 sites still default empty at import time.

    A ratchet with teeth: the gate above is vocabulary-driven and would miss
    a re-population that used *different* words (a competitor's name, a new
    regulator's jargon). This test asserts the structural invariant instead —
    these particular constants are empty in core, whatever the words would be.
    """
    # TWO OF THE TEN B3-B12
    # SITES ARE GONE BY DELETION, which is the strongest form of "evacuated":
    #
    #   * B6  `_fragment_filter._SECTION_HEADER_KEYWORDS` and
    #         `_fragment_filter._STRUCTURAL_DOC_PATTERN` — the module was
    #         legacy-only.
    #   * B7  `fan_out_orchestrator._PEH_STOPWORDS` — likewise.
    #
    # Their evacuation SEAMS are unaffected: `entity_constraints.structural_doc_patterns`
    # (B6) and `entity_constraints.entity_stoplist` (B7) are bundle keys, not
    # engine constants, and both still exist. What went is core's copy of the
    # words, which is what this ratchet was defending. The remaining eight
    # sites are asserted below exactly as before.
    # FIVE
    # more sites are GONE BY DELETION: `type_scorer` (B3/B12's four
    # lexical cue sets, records lexical_*.md), `linguistic_preprocessor` (B5),
    # and `signature_blocks._STRONG_TITLE_TOKENS` / `_CORP_SUFFIXES` (B11 —
    # the lexicon's titles and suffixes are now the artifact's served homes,
    # layout_normalization.md). Asserted below as staying deleted.
    from kgspin_core.execution import entity_filters, signature_blocks
    for gone_name in ("_CONCEPTUAL_NOUNS", "_THE_PHRASE_SELF_REF_EXEMPTS"):
        assert not hasattr(entity_filters, gone_name), f"entity_filters.{gone_name} is back"
    from kgspin_core.execution import _agentic_helpers

    empty_sets = {
        # B8 (entity_filters' copy and B9's `_THE_PHRASE_SELF_REF_EXEMPTS` are GONE BY DELETION with their functions:
        # vocabulary review rule 5)
        "_agentic_helpers._CONCEPTUAL_NOUNS": _agentic_helpers._CONCEPTUAL_NOUNS,
        # B11
        "signature_blocks._TITLE_TOKENS": signature_blocks._TITLE_TOKENS,
    }

    non_empty = {name: sorted(value) for name, value in empty_sets.items() if value}
    assert not non_empty, (
        "Evacuated B3-B12 gazetteers must stay EMPTY in core — the vocabulary "
        "is bundle-supplied through the seams "
        "(sprint-domain-evacuation-20260810). Re-populated:\n  "
        + "\n  ".join(f"{k} = {v}" for k, v in non_empty.items())
    )

    # B6 trigger 1 and B7 asserted properties of `_fragment_filter` and
    # `fan_out_orchestrator`; both modules are deleted (see the note above), so
    # the assertions are replaced by the stronger one — that they stay deleted.
    # A re-added module carrying the same constants would fail here rather than
    # quietly re-arming the gazetteer this ratchet exists to keep empty.
    for gone in ("execution/_fragment_filter.py",
                 "execution/fan_out_orchestrator.py",
                 "execution/type_scorer.py",
                 "execution/linguistic_preprocessor.py"):
        assert not (_SRC_ROOT / gone).exists(), (
            f"{gone} is back. It held an evacuated B3-B12 gazetteer site "
            "(_SECTION_HEADER_KEYWORDS / _STRUCTURAL_DOC_PATTERN for B6, "
            "_PEH_STOPWORDS for B7). Restore its empty-default assertion in "
            "`empty_sets` above in the same commit."
        )


def test_deleted_domain_artifacts_stay_deleted() -> None:
    """``_anti_contamination``, ``create_demo_bundle`` and
    ``create_financial_patterns`` are gone from ``src/`` and every re-export.

    These were the three whole-artifact deletions of wave 1 (B1, B2, and the
    CEO's no-replacement-guard directive). Import-level assertions so a
    re-added factory fails the build rather than waiting for a code review.
    """
    banned_names = (
        "_anti_contamination",
        "create_demo_bundle",
        "create_financial_patterns",
    )
    offenders: List[str] = []
    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        rel = py_file.relative_to(_REPO_ROOT).as_posix()
        text = py_file.read_text()
        tree = ast.parse(text, filename=str(py_file))
        # AST-level: real code references only. A prose mention of the
        # deleted name inside an evacuation note is fine and expected.
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in banned_names:
                offenders.append(f"{rel}:{node.lineno}: reference to {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in banned_names:
                offenders.append(f"{rel}:{node.lineno}: attribute {node.attr}")
            elif isinstance(node, ast.alias) and node.name in banned_names:
                offenders.append(f"{rel}: import of {node.name}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in banned_names:
                    offenders.append(f"{rel}:{node.lineno}: def {node.name}")

    assert not offenders, (
        "Deleted wave-1 domain artifacts must not return "
        "(sprint-domain-evacuation-20260810): the anti-contamination "
        "instance-token validator, the demo bundle factory and the EDGAR "
        "seed-pattern factory were removed by CEO directive with no "
        "replacement guard. Offending references:\n  "
        + "\n  ".join(offenders)
    )
