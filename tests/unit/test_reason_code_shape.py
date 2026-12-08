"""``reason_code`` keeps its shape across every reason text the engine emits.

Reason prose is edited from time to time (wording, removed references). The code that
attribution joins on must survive that: for every literal reason passed as ``reason=``
(or as ``_mark``'s fifth argument) anywhere in ``kgspin_core``, a reason that carries a
digit gets a code of the form ``<mechanism>.<outcome>.<8 hex>``, and two distinct reason
templates never share a code.
"""
import ast
import re
from pathlib import Path

import kgspin_core
from kgspin_core.algebra.ledger import MechanismEvent, reason_template

_SRC = Path(kgspin_core.__file__).parent
_CODE = re.compile(r"^abstention\.applied\.[0-9a-f]{8}$")


def _skeleton(node):
    """A literal reason's text with each ``{placeholder}`` rendered as ``{x}``; None if not literal."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{x}" for v in node.values)
    return None


def _literal_reasons():
    out = []
    for path in sorted(_SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            args = [kw.value for kw in node.keywords if kw.arg == "reason"]
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            if name == "_mark" and len(node.args) >= 5:
                args.append(node.args[4])
            for a in args:
                text = _skeleton(a)
                if text:
                    out.append((f"{path.relative_to(_SRC)}:{a.lineno}", text))
    return out


def _code(reason):
    return MechanismEvent(step="s", mechanism="abstention", inputs={}, outcome="applied", reason=reason).reason_code


def test_literal_reasons_are_found():
    assert len(_literal_reasons()) > 100


def test_digit_bearing_reasons_keep_the_code_format():
    for where, text in _literal_reasons():
        code = _code(text)
        if re.search(r"\d", text):
            assert code is not None and _CODE.match(code), (where, text, code)
        else:
            assert code is None, (where, text, code)


def test_distinct_templates_never_share_a_code():
    by_code = {}
    for where, text in _literal_reasons():
        code = _code(text)
        if code is not None:
            by_code.setdefault(code, {})[reason_template(text)] = where
    collisions = {c: t for c, t in by_code.items() if len(t) > 1}
    assert not collisions, collisions
