"""BUG-935: a bare form that P04 refused as ambiguous between DIFFERENT legal designations
(``ALIAS_DISTINCT_DESIGNATIONS``) is resolved by no later arm, the self-reference key check included.

The one rule: the legal-suffix arm marks the bare candidate ``DESIGNATION_REFUSED``, and both readers honour it:
``_register_alias`` (every later alias arm) and ``_resolve_by_self_reference_key``. Nothing else reads it.
"""
from __future__ import annotations


from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.state import FlowState

from tests.unit.test_self_ref_key_20261116 import _obj, _run

REFUSED = {sb.DESIGNATION_REFUSED: {"reason_code": sb.ALIAS_DISTINCT_DESIGNATIONS, "designations": ["inc", "na"]}}


def test_the_key_check_honours_the_p04_refusal():
    prot = _obj("p", "ACME Corp.", is_protagonist=True)
    bare = _obj("b", "ACME", **REFUSED)          # keys `acme`: the registrant's legal-form-stripped name
    other = _obj("d", "ACME(R)")                 # the same key, no refusal: still resolves
    n, st = _run([prot, bare, other])
    assert n == 1
    assert "resolves_to" not in bare.attributes
    assert other.attributes["resolves_to"] == "p"
    held = [e for e in st.signals.events
            if e.mechanism == "self_reference_registration" and e.outcome == "refused"]
    assert [(e.object_id, e.inputs["reason_code"], e.inputs["key"]) for e in held] == [
        ("b", sb.ALIAS_DISTINCT_DESIGNATIONS, "acme")]


def test_every_later_alias_arm_honours_the_p04_refusal():
    st = FlowState()
    full = _obj("f", "ACME Holdings")
    bare = _obj("b", "ACME", **REFUSED)
    for o in (full, bare):
        st.register(o)
    step = CompiledStep(8, CAPABILITIES["register_doc_aliases"], (), {})
    aliases: list = []
    assert sb._register_alias(st, step, full, bare, "acme", "head", aliases) == 0
    assert aliases == [] and "resolves_to" not in bare.attributes
    ev = [e for e in st.signals.events if e.mechanism == "doc_alias_resolution" and e.outcome == "refused"]
    assert [(e.object_id, e.inputs["reason_code"], e.inputs["alias_kind"]) for e in ev] == [
        ("b", sb.ALIAS_DISTINCT_DESIGNATIONS, "head")]


def test_the_marker_is_read_only_by_the_alias_arms_and_the_key_check():
    """One rule, two readers: edges, seats and admission do not read it (they read IDENTITY_REFUSED)."""
    import inspect
    src = inspect.getsource(sb)
    readers = [ln.strip() for ln in src.splitlines() if "attributes.get(DESIGNATION_REFUSED)" in ln]
    assert len(readers) == 2, readers
