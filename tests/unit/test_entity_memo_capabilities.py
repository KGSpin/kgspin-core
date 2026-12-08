"""BUG-804 (sprint adr108-master-data-layer-s2) — every entity-model capability consults the
entity-model memo.

The memo (BUG-456 cut 0) was wired at ``detect_entities`` only; ``evidence_model_ner`` — the
fan-out flows' entity-model step, listed beside it in ``ENTITY_MODEL_CAPABILITIES`` — called
spaCy/GLiNER directly, so a fan-out export recorded no ``entity_model_outputs`` and a fan-out
replay served nothing. Nothing asserted that every listed capability reads the memo. This
file is that assertion (structural, over the binding's source), plus the unbound guarantee.
"""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest

from kgspin_core.capabilities.registry import ENTITY_MODEL_CAPABILITIES
from kgspin_core.flow import spine_bindings as sb_module

#: every entity-model entry point a binding may call (spaCy, GLiNER; single or batched)
MODEL_CALLS = frozenset({
    "_spacy_extract_entities", "_spacy_extract_batch", "gliner_hits", "_gliner_hits",
    "gliner_hits_batch", "_gliner_extract_entities", "_gliner_extract_entities_batch",
})


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _is_unbound_test(test: ast.AST) -> bool:
    """``_ememo is None``"""
    return (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Is) and _name(test.left) == "_ememo"
            and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None)


def _model_call_sites(fn):
    """Every model call in ``fn``'s source, classified ``memo`` (inside a lambda handed to
    ``<memo>.call``), ``unbound`` (inside the body of ``if _ememo is None``) or ``direct``."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(fn))))
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _name(node.func) in MODEL_CALLS):
            continue
        kind, cur = "direct", node
        while cur in parents:
            par = parents[cur]
            if isinstance(cur, ast.Lambda) and isinstance(par, ast.Call) and \
                    _name(par.func) == "call" and cur in par.args:
                kind = "memo"
                break
            if isinstance(par, ast.If) and _is_unbound_test(par.test) and cur in par.body:
                kind = "unbound"
                break
            cur = par
        out.append((_name(node.func), kind, node.lineno))
    return out


@pytest.mark.parametrize("cap", ENTITY_MODEL_CAPABILITIES)
def test_every_entity_model_capability_consults_the_memo(cap):
    fn = getattr(sb_module, cap)
    sites = _model_call_sites(fn)
    assert sites, f"{cap}: no model call found — the structural check would prove nothing"
    direct = [s for s in sites if s[1] == "direct"]
    assert not direct, (f"{cap}: model call(s) outside the entity-model memo and outside its "
                        f"`_ememo is None` branch (BUG-804): {direct}")
    memo = {n for n, k, _ in sites if k == "memo"}
    unbound = {n for n, k, _ in sites if k == "unbound"}
    assert memo, f"{cap}: no model call goes through the memo"
    assert unbound <= memo, (f"{cap}: model(s) called on the unbound branch with no memo twin: "
                             f"{sorted(unbound - memo)}")
    src = inspect.getsource(inspect.unwrap(fn))
    assert "ENTITY_MODEL_MEMO" in src


def test_the_list_names_the_two_entity_model_steps():
    # a new entity-model capability joins the list, and so this check, by being added there
    assert set(ENTITY_MODEL_CAPABILITIES) == {"detect_entities", "evidence_model_ner"}


def test_the_structural_check_catches_a_direct_call():
    def _bad(state, step, ctx):  # pragma: no cover - parsed, never run
        _ememo = ctx.services.get("entity_model_memo")
        if _ememo is None:
            hits = _spacy_extract_entities("t", {})  # noqa: F821
        else:
            hits = _ememo.call("k", lambda: _spacy_extract_entities("t", {}))  # noqa: F821
        return gliner_hits_batch(["t"], None), hits  # noqa: F821
    kinds = sorted(k for _n, k, _l in _model_call_sites(_bad))
    assert kinds == ["direct", "memo", "unbound"]


def test_unit_text_keys_the_whole_list_in_order():
    from kgspin_core.replay.entity_memo import EntityModelMemo, unit_text
    a, b = unit_text(["x", "y"]), unit_text(["y", "x"])
    assert a != b and EntityModelMemo.key("c", "spacy_batch", "i", a) != \
        EntityModelMemo.key("c", "spacy_batch", "i", b)
    assert unit_text(["Zq Corp é"]) == '["Zq Corp é"]'
