"""LANE ADHERENCE (vp-eng M4) — no row of F1–F15 puts a domain literal in core.



THE RULE, AND WHY IT IS TESTED PER ROW
----------------------------------------
A repo declared **domain-agnostic** carries, in production code,
no instance names from any one consumer's domain, no embedded vocabularies or
gazetteers, no domain-literal branching. Domain content is INJECTED from
configuration with empty defaults, so the engine works identically for a
consumer the authors never met.

This sprint is the highest-risk sprint that rule has faced, because every row
wires a feature whose whole purpose is to compare a surface against a LIST:
determiners, function words, office titles, months, country names, corporate
suffixes, generic endpoints, citation shapes, licensing cues. Every one of those
lists is exactly the thing that must NOT be here — and the tempting shortcut in
each case is four words in a set literal that makes a probe go green.

So this file scans the modules each row touched and asserts, per row, that the
vocabulary is absent. The scan is deliberately mechanical: it reads string
constants and set/list/frozenset/tuple literals out of the AST rather than
grepping, so a token hidden in a comment does not fail and a token hidden in a
container does not pass.

THE PLANTED-LITERAL ARM
-------------------------
A gate nobody has watched fail is a gate nobody knows the shape of. The last
test in this file PLANTS a literal in a copy of a scanned module's AST and
asserts the scanner condemns it — so the scanner's own sensitivity is proven
rather than assumed, and the day someone weakens it, that test goes red.

WHAT IS DELIBERATELY NOT CONDEMNED
------------------------------------
* **Shape constants** — a span band (2..80 characters), a CamelCase pattern, a
  token-boundary regex. These are orthography and geometry, true of every
  language and every domain, and pushing them into a bundle would be
  configuration theatre: no consumer would ever set them differently, and the
  field would be one more declared thing nobody reads. They are named
  explicitly in ``_ALLOWED_SHAPE_CONSTANTS`` with the reason.
* **Structural vocabulary the ENGINE owns** — mechanism names, sieve names,
  outcome words, evidence-family ids, key paths. These are the engine's own
  contract surface; they are not a consumer's domain.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "kgspin_core"

#: SPEC row -> the production modules that row's wiring touched. Keyed by row so
#: a failure names the FEATURE whose lane was crossed, not just a file: the
#: reviewer's next question is always "which feature did this?".
ROW_MODULES = {
    "F1 precision levers": (
        "execution/_native_precision.py",
        "execution/_precision_levers.py",
        "execution/_span_completion.py",
        "execution/_generic_endpoint_sieve.py",
        "execution/_citation_shape_sieve.py",
        "execution/_licensing_clause_window.py",
    ),
    "F2 ontology.suppress": ("flow/native_bundle.py",),
    "F3 confidence floors": ("flow/native_bundle.py", "flow/step_policy.py"),
    "F4 clean_candidates": (
        "capabilities/sieves.py",
        "execution/_candidate_sieves.py",
    ),
    "F6 self_loop": ("flow/native_bundle.py",),
    # F7's per-predicate read + the enumeration PRODUCER. The producer is the
    # highest-risk module in this sprint for exactly the reason the docstring
    # gives: it decides where a list ENDS, and the tempting shortcut is a set of
    # English connectives that makes the probe green.
    "F7 formation": ("flow/native_bundle.py",
                     "execution/_native_formation.py",
                     "execution/_object_enumeration.py",
                     "flow/spine_bindings.py::_enumerated_object_seats",
                     "flow/spine_bindings.py::extract_relationships_trigger"),
    "F8 fan-out knobs": ("flow/step_policy.py",),
    # SCOPED TO THE FUNCTIONS THE ROW WIRED. `spine_bindings.py` is 5k lines of
    # SHARED handler code that long predates this sprint, and scanning it whole
    # makes this gate report every historical decision as this sprint's. The
    # `module::function` form scans one function body, which is what "the row
    # introduced no vocabulary" actually means.
    "F9 endpoint types": ("flow/spine_bindings.py::_promotable",
                          "flow/spine_bindings.py::bind_relationships"),
    "F11 relation_kind": ("flow/native_bundle.py",),
    "F13 genre": ("flow/native_genre.py",),
    "F14 ledger 1.3": ("provenance/ledger_contract.py",),
}

#: Tokens that would mean the engine had grown a domain vocabulary. Each entry
#: is one of the lists a row was tempted to inline, with the row that would have
#: inlined it. Lower-cased at comparison; a bare substring is NOT enough (a
#: `bundle_key` string legitimately contains "COMPANY" as a placeholder), so the
#: scan compares whole string constants and whole container members.
FORBIDDEN_TOKENS = {
    # F2 / F4 — the language-universal lists SPEC §D judgement 2 routes to PACK
    # GOVERNANCE. If any of these appears here, the pack request was skipped.
    "the", "a", "an", "our", "its", "their", "this", "that", "these", "those",
    "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
    "united states", "germany", "japan", "china", "france",
    # F1 / F2 — corporate-suffix and office-title gazetteers.
    "inc", "inc.", "corp", "corp.", "ltd", "ltd.", "llc", "plc",
    "chief executive officer", "ceo", "cfo", "chairman", "president",
    # Domain TYPE names. These belong to a consumer's ontology and reach the
    # engine only through the artifact.
    "company", "corporate_leader", "commercial_offering", "regulator",
    "branded_product", "executive",
    # Domain PREDICATES.
    "acquired", "divested", "competes_with", "offers", "holds_position_at",
    "is_subsidiary_of",
    # Instance names. The G-F gate: never an instance identifier in generic
    # vocabulary, whatever the sprint appears to need.
    "nvidia", "johnson & johnson", "apple",
    "acme", "globex",
}

#: Shape and geometry constants that are NOT domain content, with the reason
#: each is allowed. Named individually rather than waved through by category:
#: an allowance nobody has to justify is how a category grows.
_ALLOWED_SHAPE_CONSTANTS = {
    # execution/_candidate_sieves.py
    "_SPAN_MIN_CHARS": "a one-character span is a tokenizer artifact in every language",
    "_SPAN_MAX_CHARS": "an eighty-character span is a clause in every language",
}


def _targets(row: str) -> list:
    """``(path, tree)`` per entry, narrowed to one function where scoped."""
    out = []
    for entry in ROW_MODULES[row]:
        rel, _, function = entry.partition("::")
        path = SRC / rel
        assert path.exists(), f"{row}: {path} is named by the row map and is missing"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if not function:
            out.append((path, tree))
            continue
        node = next(
            (n for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
             and n.name == function),
            None,
        )
        assert node is not None, (
            f"{row}: {rel} declares no function {function!r}. A scoped scan "
            f"whose target has been renamed silently scans NOTHING, which is "
            f"the shape of gate this sprint exists to eliminate."
        )
        out.append((path, node))
    return out


def _string_constants(tree: ast.AST) -> list:
    """Every string CONSTANT in the module, docstrings excluded.

    Docstrings are prose about the rule and legitimately name what the rule
    forbids — this file's own docstring does. Excluding them is what keeps the
    scan about code.
    """
    excluded = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = getattr(node, "body", None) or []
            if body and isinstance(body[0], ast.Expr) and \
                    isinstance(body[0].value, ast.Constant) and \
                    isinstance(body[0].value.value, str):
                excluded.add(id(body[0].value))
        # F-STRING FRAGMENTS ARE PROSE, NOT DATA. An f-string's literal parts
        # are `ast.Constant` nodes inside a `JoinedStr`, so a ledger reason
        # reading "...the seat's declared type..." contributes the fragment
        # `'the '` — which is an English article being assembled into a
        # sentence, never a token anything is compared against. Including them
        # would make this gate fire on the QUALITY of the engine's prose, which
        # is precisely the wrong incentive: the fix would be to write worse
        # messages.
        if isinstance(node, ast.JoinedStr):
            for part in node.values:
                if isinstance(part, ast.Constant):
                    excluded.add(id(part))
    return [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        and id(node) not in excluded
    ]


@pytest.mark.parametrize("row", sorted(ROW_MODULES))
def test_no_row_introduces_a_domain_vocabulary_into_core(row):
    """Per SPEC row: every token, type and threshold comes from the artifact."""
    offences = []
    for path, tree in _targets(row):
        for value in _string_constants(tree):
            token = value.strip().lower()
            if token in FORBIDDEN_TOKENS:
                offences.append(f"{path.relative_to(REPO)}: {value!r}")
    assert not offences, (
        f"{row} put domain vocabulary in core:\n  "
        + "\n  ".join(offences)
        + "\n\nEvery token, type and threshold this row needs comes from the "
          "compiled artifact, the flow's policy, or the linguistic pack. A "
          "language-universal list the pack does not carry is a PACK "
          "GOVERNANCE request (SPEC §D judgement 2), never an inline literal — "
          "and 'F2 ships with the lists the pack has' is the spec's own answer "
          "to a missing one."
    )


@pytest.mark.parametrize("row", sorted(ROW_MODULES))
def test_no_row_hides_a_vocabulary_inside_a_container_literal(row):
    """The other half: a set/list/tuple literal of domain tokens.

    A single forbidden string is the obvious failure. The one that actually
    happens is a four-member set literal inside a helper, which reads as an
    implementation detail and is a gazetteer.
    """
    offences = []
    for path, tree in _targets(row):
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Set, ast.List, ast.Tuple)):
                continue
            members = [
                e.value.strip().lower() for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            hits = sorted(set(members) & FORBIDDEN_TOKENS)
            if hits:
                offences.append(
                    f"{path.relative_to(REPO)}:{node.lineno} contains {hits}"
                )
    assert not offences, (
        f"{row} embedded a vocabulary in a container literal:\n  "
        + "\n  ".join(offences)
    )


def test_the_sieve_rules_carry_no_vocabulary_at_all():
    """F4's rules take their vocabulary as a PARAMETER, or need none.

    Stated separately because it is the strongest form of the rule and the one
    the sieve module was designed around: two rules are pure surface shape and
    three take a pack block, so there is no third category in which a list
    could hide.
    """
    from kgspin_core.capabilities.sieves import SIEVES

    for spec in SIEVES.values():
        assert spec.requires_pack_block is None or isinstance(spec.requires_pack_block, str)
    needs_vocab = {n for n, s in SIEVES.items() if s.requires_pack_block}
    assert needs_vocab, (
        "at least one sieve must need a pack block; if none does, either the "
        "roster shrank or a list was inlined"
    )


def test_a_sieve_missing_its_pack_block_reports_unavailable_never_a_pass():
    """The load-bearing consequence of carrying no vocabulary.

    If a missing block silently passed every candidate, inlining the list would
    be invisible in the output and the rule above would be the only thing
    stopping it. The refusal is what makes the absence findable.
    """
    from kgspin_core.execution._candidate_sieves import UNAVAILABLE, run_sieve

    verdict = run_sieve("zero_determiner", surface="the Company", vocabulary=())
    assert verdict.state == UNAVAILABLE
    assert verdict.missing_pack_block == "determiners"


def test_the_allowed_shape_constants_still_exist_and_are_still_shape():
    """An allowance nobody has to justify is how a category grows.

    Each entry in ``_ALLOWED_SHAPE_CONSTANTS`` is a NUMBER about orthography or
    geometry, not a token about a domain. This asserts they are still there and
    still numeric — the day one becomes a list of words, the allowance stops
    applying and this test says so.
    """
    from kgspin_core.execution import _candidate_sieves

    for name, reason in _ALLOWED_SHAPE_CONSTANTS.items():
        assert hasattr(_candidate_sieves, name), (
            f"{name} is allowed by this gate with the reason {reason!r}; it no "
            f"longer exists, so the allowance describes nothing"
        )
        value = getattr(_candidate_sieves, name)
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (
            f"{name} is allowed because it is a SHAPE constant (a number about "
            f"orthography). It is now {type(value).__name__}, and a container "
            f"here would be a vocabulary wearing an allowance."
        )


def test_the_scanner_condemns_a_planted_literal():
    """MUST_FAIL: the gate's own sensitivity, proven rather than assumed.

    Plants a forbidden token into a copy of a scanned module's source and
    asserts the same scan that passes above now finds it. Without this, a
    weakened scanner and a clean tree are indistinguishable — which is the
    failure family this whole sprint exists to close, applied to its own gate.
    """
    path = SRC / "execution" / "_candidate_sieves.py"
    planted = path.read_text(encoding="utf-8") + (
        "\n\n_PLANTED_GAZETTEER = {'january', 'february', 'the'}\n"
    )
    tree = ast.parse(planted)

    found_strings = {
        v.strip().lower() for v in _string_constants(tree)
    } & FORBIDDEN_TOKENS
    assert found_strings, "the string-constant scan did not see the planted tokens"

    found_containers = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            members = {e.value.strip().lower() for e in node.elts
                       if isinstance(e, ast.Constant) and isinstance(e.value, str)}
            found_containers.extend(sorted(members & FORBIDDEN_TOKENS))
    assert found_containers, "the container scan did not see the planted gazetteer"


def test_every_spec_row_that_wires_something_is_in_the_row_map():
    """A row wired with no lane-adherence entry is a lane nobody is watching.

    vp-eng M4 asks for ALL rows. F5, F10 and F15 are absent deliberately and
    the reason is recorded here rather than in a sprint doc that drifts: those
    three introduce no vocabulary, no type and no threshold — F5 renders a
    shape the genre declares, F10 emits markers from lists the artifact
    carries, F15 layers a type the artifact states. There is nothing for this
    gate to scan, and an empty entry would read as coverage. F12 (the selectivity
    term) is gone: it fed a coalescence scorer no flow ran, and both modules were
    removed from the engine (docs/removed-modules.md).
    """
    wired = {"F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10",
             "F11", "F13", "F14", "F15"}
    scanned = {row.split()[0] for row in ROW_MODULES}
    no_vocabulary = {"F5", "F10", "F15"}
    assert scanned | no_vocabulary == wired, (
        f"rows neither scanned nor declared vocabulary-free: "
        f"{sorted(wired - scanned - no_vocabulary)}"
    )
