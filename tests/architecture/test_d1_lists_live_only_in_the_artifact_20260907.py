"""LANE ADHERENCE — the D1 lever CONTENT lives ONLY in the artifact.

Authority: the decision of 2026-09-07 — "the F1 lever content is DOMAIN vocabulary,
in the domain, tunable."

THE RISK THIS FILE EXISTS TO HOLD
-----------------------------------
M1-2 wires three levers to read their lists from
``relationship_defaults.precision`` (and a relationship's own) and asks for a demo in which ``Memory`` is
refused as a generic endpoint. There is a four-word shortcut to that demo — a
``_DEFAULT_GENERIC_NOUNS`` frozenset in the sieve — and it would make the probe
green, the ACTS transcript convincing, and the engine domain-bearing.

It is the sharper version of the same risk the parent sprint's
``test_feature_parity_no_domain_literals`` holds, because this sprint's whole
subject is the CONTENT rather than the switch, and it is the first time core has
been asked to make a lever visibly REFUSE something.

WHAT IS ASSERTED
----------------
1. every D1 list DEFAULTS EMPTY at its reader, so an artifact that supplies
   nothing arms nothing (which is also AC-6 arm C);
2. no scanned module carries a D1 vocabulary token as a literal;
3. **MUST_FAIL** — a planted lexicon literal is condemned by the same scan, so
   the gate's sensitivity is proven rather than assumed.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "kgspin_core"

#: The three edge levers, their content field, and the reader that must default
#: it to empty. The table is the row map: a lever added without a row here is a
#: lever this gate does not watch.
D1_LEVERS = (
    ("generic_endpoint_sieve", "generic_noun_lexicon",
     "execution/_generic_endpoint_sieve.py"),
    ("licensing_cue", "inversion_cues",
     "execution/_licensing_clause_window.py"),
    ("citation_shape_sieve", "reject_pattern",
     "execution/_citation_shape_sieve.py"),
)

#: A D1 vocabulary sample from the diagnosis' own population, plus the shapes a
#: shortcut would reach for. Whole-token comparison, never substring: a
#: ``bundle_key`` string legitimately contains a field name.
D1_TOKENS = {
    # generic_noun_lexicon (diagnosis R4_GENERIC)
    "gpu", "gpus", "llm", "llms", "memory", "bandwidth", "latency",
    "throughput", "accuracy", "performance", "model", "models", "framework",
    "platform", "api", "cloud", "network", "inference", "training",
    # inversion_cues (diagnosis R3_INVERTED)
    "rather than", "instead of", "as opposed to", "in place of",
    "rather than relying on", "without relying on",
    # reject_pattern shapes (diagnosis R2_CITATION)
    "et al", "et al.", "ibid", "ibid.", "op. cit.",
}


def _module(rel: str) -> ast.AST:
    path = SRC / rel
    assert path.exists(), f"{path} is named by D1_LEVERS and is missing"
    return ast.parse(path.read_text(encoding="utf-8"))


def _literals(tree: ast.AST) -> list:
    """String constants, docstrings and f-string fragments excluded.

    Same exclusions as ``test_feature_parity_no_domain_literals`` and for the
    same reasons: a docstring naming what the rule forbids is prose about the
    rule, and an f-string fragment is a sentence being assembled — condemning
    either would make this gate fire on the QUALITY of the engine's prose.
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
        if isinstance(node, ast.JoinedStr):
            for part in node.values:
                if isinstance(part, ast.Constant):
                    excluded.add(id(part))
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in excluded]


@pytest.mark.parametrize("lever,content_key,module", D1_LEVERS)
def test_the_lever_carries_no_d1_vocabulary_of_its_own(lever, content_key, module):
    offences = [v for v in _literals(_module(module))
                if v.strip().lower() in D1_TOKENS]
    assert not offences, (
        f"{lever} carries D1 vocabulary in core: {offences}. The list is the "
        f"DOMAIN's (decision of 2026-09-07) and reaches the engine only through "
        f"`relationships.<REL>.precision.{lever}.{content_key}`. A default here "
        f"would make every consumer inherit one customer's corpus."
    )


@pytest.mark.parametrize("lever,content_key,module", D1_LEVERS)
def test_the_content_defaults_empty_so_an_artifact_that_says_nothing_arms_nothing(
        lever, content_key, module):
    """AC-6 arm C, at the reader: absent content ⇒ the lever refuses nothing."""
    from kgspin_core.execution import _citation_shape_sieve as citation
    from kgspin_core.execution import _generic_endpoint_sieve as generic
    from kgspin_core.execution import _licensing_clause_window as licensing

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _native_bundle_double import native_bundle

    def _Bare():
        """An artifact that arms the lever and supplies NO content."""
        return native_bundle(relationships={"p": {"precision": {lever: {"enabled": "enabled"}}}},
                             identity={"bundle_schema_version": "6.3.3"})

    if lever == "generic_endpoint_sieve":
        assert generic.policy_from_bundle(_Bare(), "p").lexicon == frozenset()
    elif lever == "licensing_cue":
        assert licensing.policy_from_bundle(_Bare(), "p").inversion_markers == ()
    else:
        assert citation.policy_from_bundle(_Bare(), "p").patterns == ()


def test_an_armed_lever_with_no_content_is_REPORTED_not_silently_admitting():
    """The other half of "defaults empty": it must not default QUIETLY.

    The v6.8 sweep measured 3 256 admitted / 0 refused and read it as a feature
    verdict. It was an empty-content finding wearing a feature verdict's
    clothes, and the reason the two were indistinguishable is that nothing in
    the run said which.
    """
    from kgspin_core.execution._precision_levers import empty_content_levers

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _native_bundle_double import native_bundle

    def _Armed():
        return native_bundle(relationships={"p": {"precision": {
            "generic_endpoint_sieve": {"enabled": "enabled"},
            "licensing_cue": {"enabled": "enabled"},
            "citation_shape_sieve": {"enabled": "enabled"},
        }}}, identity={"bundle_schema_version": "6.3.3"})

    reported = dict(empty_content_levers(_Armed(), "p"))
    assert reported == {lever: key for lever, key, _ in D1_LEVERS}


def test_the_scanner_condemns_a_planted_lexicon_literal():
    """MUST_FAIL: the gate's own sensitivity, proven rather than assumed.

    A gate nobody has watched fail is a gate nobody knows the shape of. If this
    test ever goes green by accident, the scan above has stopped scanning.
    """
    path = SRC / "execution" / "_generic_endpoint_sieve.py"
    planted = path.read_text(encoding="utf-8") + (
        "\n_DEFAULT_GENERIC_NOUNS = frozenset({'gpu', 'llm', 'memory'})\n"
    )
    offences = [v for v in _literals(ast.parse(planted))
                if v.strip().lower() in D1_TOKENS]
    assert offences, (
        "the scan did not see a planted generic-noun lexicon; it would not see "
        "a real one either"
    )
