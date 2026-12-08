"""build-fail gate — core hard-codes NO domain.

kgspin-core is the **domain-agnostic** extraction engine. The domain
(``"financial"``, ``"clinical"``, …) is owned by the demo-app / compiled
bundle and *injected* into core at construction time (``bundle.domain``,
``HModuleAgent(domain=...)``, ``create_h_module_agent(domain=...)``,
``GLiNERBackend(domain=...)``). A built-in ``domain="financial"`` default
silently couples core to one domain — exactly the leak this gate forbids.

This gate AST-walks every module under ``src/kgspin_core/`` and fails if any
of these bind a *concrete-domain string literal* to ``domain``:

  * a function/method parameter named ``domain`` with a string-literal default
    (``def f(..., domain: str = "financial")``),
  * a keyword argument ``domain="financial"`` in a call
    (``EntityType(domain="financial")``),
  * an assignment ``domain = "financial"`` / ``domain: str = "financial"``.

Only the domain-NEUTRAL sentinels in ``_ALLOWED`` are permitted as literal
defaults — ``""`` ("no domain", the bundle's own convention) and ``"generic"``.
A domain sourced from the bundle (``getattr(bundle, "domain", "")``) is a
Name/Attribute, not a literal, and is unaffected.

AST-based by design: docstring usage examples (e.g. the ``EntityType(...)``
snippet in ``type_registry``'s module docstring) are string Constants, never
parsed as code, so they cannot false-positive this gate. It ratchets: any
re-introduction of a hard-coded domain default in core ``src/`` fails CI.
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src" / "kgspin_core"

# The parameter / target name that must never carry a concrete-domain literal.
_TARGET = "domain"

# Domain-NEUTRAL sentinels that ARE allowed as literal defaults. "" is the
# bundle's own "no domain" convention; "generic" is the neutral fallback used
# on the discovery_deep injection path. Anything else (a real domain name) is
# a coupling violation.
_ALLOWED = {"", "generic"}


def _is_str_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _offending_value(node: ast.AST) -> str | None:
    """Return the literal string if ``node`` is a non-neutral domain literal."""
    if _is_str_literal(node) and node.value not in _ALLOWED:
        return node.value
    return None


def _scan_tree(tree: ast.AST) -> list[tuple[int, str]]:
    """Return ``(lineno, detail)`` for every hard-coded ``domain`` literal."""
    offenders: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        # 1) function/method parameter defaults: domain=<literal>
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            # positional (incl. positional-only) args align to the TAIL of
            # `defaults`; kw-only args align 1:1 with `kw_defaults`.
            pos_args = a.posonlyargs + a.args
            for arg, default in zip(pos_args[len(pos_args) - len(a.defaults):],
                                    a.defaults):
                if arg.arg == _TARGET and (v := _offending_value(default)) is not None:
                    offenders.append(
                        (default.lineno, f"param default {_TARGET}={v!r}"))
            for arg, default in zip(a.kwonlyargs, a.kw_defaults):
                if (default is not None and arg.arg == _TARGET
                        and (v := _offending_value(default)) is not None):
                    offenders.append(
                        (default.lineno, f"kw-only default {_TARGET}={v!r}"))

        # 2) call keyword: f(..., domain="financial")
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == _TARGET and (v := _offending_value(kw.value)) is not None:
                    offenders.append((kw.value.lineno, f"keyword {_TARGET}={v!r}"))

        # 3) assignment: domain = "financial"
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == _TARGET for t in node.targets):
                if (v := _offending_value(node.value)) is not None:
                    offenders.append((node.lineno, f"assign {_TARGET} = {v!r}"))

        # 4) annotated assignment: domain: str = "financial"
        elif isinstance(node, ast.AnnAssign):
            if (isinstance(node.target, ast.Name) and node.target.id == _TARGET
                    and node.value is not None):
                if (v := _offending_value(node.value)) is not None:
                    offenders.append(
                        (node.lineno, f"annotated assign {_TARGET} = {v!r}"))

    return offenders


def test_core_hardcodes_no_domain_default() -> None:
    """No module under ``src/kgspin_core/`` binds a concrete-domain literal to
    ``domain`` . Domain is injected from the
    bundle / demo-app; core assumes none."""
    offenders: list[str] = []
    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for lineno, detail in _scan_tree(tree):
            offenders.append(f"{py_file.relative_to(_REPO_ROOT)}:{lineno}: {detail}")

    assert not offenders, (
        "kgspin-core must not hard-code a domain (sprint-domain-purge-20260621: "
        "core is domain-agnostic; the domain is injected from the bundle / "
        "demo-app). Allowed neutral sentinels: "
        f"{sorted(_ALLOWED)}. Offending domain literals:\n  "
        + "\n  ".join(offenders)
    )
