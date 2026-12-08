"""BUG-875: a declared mark written in letters ("(r)", "(TM)") is dropped from a candidate's identity key, in any
case, exactly where the glyph mark ("®") already is; a real "r" token is untouched."""
from __future__ import annotations

import re

import pytest

from kgspin_core.execution._mark_runs import compile_marks
from kgspin_core.flow.spine_bindings import _mark_pattern, _normalize
from kgspin_core.surface import dispatch as d
from kgspin_core.surface.folds import FoldSet

PACK = {"brand_symbols": ["(R)", "(SM)", "(TM)", "©", "®", "℠", "™"]}


@pytest.fixture
def bound():
    def _bind(pack):
        return d._RUN.set(d.SurfaceRun(FoldSet(("exact",)), pack))
    tokens = []
    yield lambda pack=PACK: tokens.append(_bind(pack))
    for t in reversed(tokens):
        d._RUN.reset(t)


@pytest.mark.parametrize("surface,key", [
    ("Intel(r) Software Guard Extensions: EPID", "intel software guard extensions epid"),   # the BUG-875 repro
    ("Intel(R) Software Guard Extensions", "intel software guard extensions"),
    ("ACME(r) Widget(Tm)", "acme widget"),
    ("Acme (sM) Cloud", "acme cloud"),
    ("Intel® Software Guard Extensions", "intel software guard extensions"),   # the glyph: as before
    ("Ryzen r Series", "ryzen r series"),          # a real "r" token is a word of the name
    ("Robert R. Roe", "robert r roe"),
    ("Harbor (Rt) Fund", "harbor rt fund"),        # parentheses that are not a declared mark
    ("Fitness+SM", "fitness+sm"),                  # BUG-418's glued rendering is not this rule
])
def test_declared_marks_drop_from_the_identity(bound, surface, key):
    bound()
    assert _normalize(surface) == key


def test_the_letter_mark_and_the_glyph_key_alike(bound):
    bound()
    assert _normalize("Intel(r) SGX") == _normalize("Intel® SGX") == _normalize("INTEL(TM) SGX".title()) == "intel sgx"


def test_unbound_run_is_unchanged():
    """No bound pack (a v1 run, a direct call): the identity rule is the one before BUG-875."""
    assert d.active() is None
    assert _normalize("Intel(r) Software Guard Extensions: EPID") == "intelr software guard extensions epid"


def test_no_declared_block_is_unchanged(bound):
    bound({})
    assert _normalize("Intel(r) SGX") == "intelr sgx"


def test_only_declared_marks_strip(bound):
    """Core holds no list: a pack declaring only the glyphs strips no letter form."""
    bound({"brand_symbols": ["®", "™"]})
    assert _normalize("Intel(r) SGX") == "intelr sgx"
    assert _normalize("Intel® SGX") == "intel sgx"


def test_compile_marks_keeps_lettered_tokens_only():
    pat = compile_marks(PACK["brand_symbols"])
    assert pat is not None and pat.flags & re.IGNORECASE
    assert sorted(pat.pattern.split("|")) == sorted(["\\(R\\)", "\\(SM\\)", "\\(TM\\)"])
    assert compile_marks(["®", "™"]) is None
    assert compile_marks(None) is None


def test_pattern_compiled_once_per_run(bound):
    bound()
    first = _mark_pattern()
    assert first is _mark_pattern() and d.active().cache.mark_re_built
