"""the self-reference check by NORMALISED KEY.

ledger: a born candidate whose
key (letters and digits, case-folded, the pack's brand-symbol decorations and the possessive clitic stripped) is a
key of the registrant's declared name, self-reference tokens or captured aliases resolves onto the registrant as
"we" / "the Company" do. Whole key only. No master data.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.algebra import TypedObject
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.flow import spine_bindings as sb
from tests._step import compiled_step
from kgspin_core.flow.state import FlowState
from kgspin_core.surface import dispatch as _dispatch

SYMBOLS = ["(R)", "(SM)", "(TM)", "©", "®", "℠", "™"]


@pytest.fixture
def pack():
    """Bind the run's pack as a run does (the declared marks are `_normalize`'s to drop: one normaliser)."""
    token = _dispatch._RUN.set(_dispatch.SurfaceRun({"brand_symbols": SYMBOLS}))
    yield
    _dispatch._RUN.reset(token)


@pytest.mark.parametrize("surface,key", [
    ("ACME(R)", "acme"), ("ACME (R)", "acme"), ("Acme®", "acme"), ("ACME's", "acme"), ("ACME’s", "acme"),
    ("acme(tm)", "acme"), ("ACME(R) Widget(TM)", "acmewidget"), ("Intel® Arc™", "intelarc"),
    ("Intel Corporation", "intelcorporation"), ("the Company", "thecompany"), ("", ""),
])
def test_key(pack, surface, key):
    assert sb._self_ref_key(surface) == key


def test_key_without_the_block_keeps_the_letter_forms():
    """The decorations are the PACK's: with no pack bound (no block declared), "(R)" is letters like any other."""
    assert sb._self_ref_key("ACME(R)") == "acmer"
    assert sb._self_ref_key("Acme®") == "acme"          # _normalize already drops the symbol


def _obj(oid, surface, **attrs):
    return TypedObject(object_id=oid, attributes={"surface": surface, **attrs})


LEGAL = frozenset({"corp", "corporation", "inc"})


def _run(cands, aliases=None, tokens=("we", "the Company"), main="ACME Corp.", symbols=SYMBOLS,
         record=SimpleNamespace(key_steps=("strip_legal_suffix",))):
    st = FlowState()
    for o in cands:
        st.register(o)
    bundle = SimpleNamespace(
        identity=SimpleNamespace(linguistic_pack=SimpleNamespace(vocabulary={"brand_symbols": list(symbols)})),
        protagonist=SimpleNamespace(self_reference=list(tokens), declaration_type="COMPANY"),
        ontology={"COMPANY": SimpleNamespace(document_name_matching=lambda _genre: record)})
    ctx = SimpleNamespace(services={"bundle": bundle, "main_entity": main})
    step = compiled_step(8, CAPABILITIES["register_doc_aliases"], (), {})
    saved = sb._strip_sets
    sb._strip_sets = lambda b: (frozenset(), LEGAL)
    token = _dispatch._RUN.set(_dispatch.SurfaceRun({"brand_symbols": list(symbols)}))
    try:
        n = sb._resolve_by_self_reference_key(st, step, ctx, cands, list(aliases or ()))
    finally:
        sb._strip_sets = saved
        _dispatch._RUN.reset(token)
    return n, st


def test_decorated_registrant_resolves_and_compound_does_not():
    prot = _obj("default:acme corp", "ACME Corp.", is_protagonist=True)
    dec = _obj("default:acme", "ACME(R)")
    comp = _obj("default:acme widget", "ACME(R) Widget(TM)")
    n, _ = _run([prot, dec, comp])
    assert n == 1
    assert dec.attributes["resolves_to"] == "default:acme corp"
    assert dec.attributes["resolved_by"] == "self_reference"
    assert "resolves_to" not in comp.attributes
    assert "resolves_to" not in prot.attributes


def test_declared_name_key_alone():
    """A declared name matches its decorated whole form without any captured alias."""
    prot = _obj("p", "ACME", is_protagonist=True)
    dec = _obj("d", "ACME™")
    n, _ = _run([prot, dec], main="ACME")
    assert n == 1 and dec.attributes["resolves_to"] == "p"


def test_legal_form_stripped_declared_name_is_a_key():
    """The declared name minus its declared legal form ("ACME Corp." -> acme) is in the key set: the written-out
    (R) and the symbol both resolve, with no captured alias (v6 of the lorem variants)."""
    prot = _obj("p", "ACME Corp.", is_protagonist=True)
    dec = _obj("d", "ACME(R)")
    sym = _obj("s", "Acme®")
    n, _ = _run([prot, dec, sym])
    assert n == 2 and dec.attributes["resolves_to"] == "p" and sym.attributes["resolves_to"] == "p"


def test_the_stripped_declared_name_is_a_key_only_where_the_record_sets_legal_forms_aside():
    dec = _obj("d", "ACME(R)")
    n, _ = _run([_obj("p", "ACME Corp.", is_protagonist=True), dec], record=None)
    assert n == 0 and "resolves_to" not in dec.attributes


def test_a_name_that_is_not_a_legal_form_is_not_stripped():
    """Only a DECLARED legal form strips: "ACME Widgets" keeps its key, so a decorated "ACME(R)" stays apart."""
    prot = _obj("p", "ACME Widgets", is_protagonist=True)
    dec = _obj("d", "ACME(R)")
    n, _ = _run([prot, dec], main="ACME Widgets")
    assert n == 0 and "resolves_to" not in dec.attributes


def test_alias_of_another_referent_is_not_a_key():
    prot = _obj("p", "ACME Corp.", is_protagonist=True)
    dec = _obj("d", "Widgetco®")
    n, _ = _run([prot, dec], aliases=[{"alias": "widgetco", "referent": "other", "kind": "head"}])
    assert n == 0


def test_skips_resolved_and_binding_refused():
    prot = _obj("p", "ACME", is_protagonist=True)
    done = _obj("d1", "ACME(R)", resolves_to="x", resolved_by="doc_alias:head")
    refused = _obj("d2", "Acme®", identity_refused={"full_forms": 2, "legal_entities": ["a", "b"]})
    n, _ = _run([prot, done, refused], main="ACME")
    assert n == 0
    assert done.attributes["resolves_to"] == "x"


def test_no_registrant_is_a_no_op():
    n, st = _run([_obj("d", "ACME(R)")], main="")
    assert n == 0


def _key_before_d19(surface, brand_symbols):
    """`_self_ref_key` as d13 wrote it (its own case-blind mark loop), kept here as the reference."""
    s, low = str(surface or ""), str(surface or "").casefold()
    for sym in sorted({str(x) for x in brand_symbols if x}, key=len, reverse=True):
        sym_low = sym.casefold()
        i = low.find(sym_low)
        while i >= 0:
            s, low = s[:i] + s[i + len(sym):], low[:i] + low[i + len(sym):]
            i = low.find(sym_low, i)
    words = []
    for w in s.split():
        core = w.rstrip(".,;:)]}\"'”")
        for clitic in sb._POSSESSIVE_CLITICS:
            if core.casefold().endswith(clitic) and len(core) > len(clitic):
                w = core[: -len(clitic)]
                break
        words.append(w)
    return "".join(c for c in sb._normalize(" ".join(words)) if c.isalnum())


@pytest.mark.parametrize("surface", [
    "Intel(R)", "Intel®", "Intel(TM)", "intel(tm)", "Intel™", "the Company", "Intel Corporation", "INTEL CORPORATION",
    "Intel's", "Intel(R)'s", "Intel(R) Arc(TM)", "Tallowmere(R)", "Tallowmere®", "ACME (R)", "U.S.", "we",
])
def test_one_normaliser_gives_the_keys_the_d13_loop_gave(pack, surface):
    """the loop is gone; under the run's bound pack the key is the same on every case."""
    assert sb._self_ref_key(surface) == _key_before_d19(surface, SYMBOLS)


def test_the_named_cases():
    tok = _dispatch._RUN.set(_dispatch.SurfaceRun({"brand_symbols": SYMBOLS}))
    try:
        assert [sb._self_ref_key(x) for x in ("Intel(R)", "Intel®", "Intel(TM)", "the Company")] == \
            ["intel", "intel", "intel", "thecompany"]
    finally:
        _dispatch._RUN.reset(tok)
