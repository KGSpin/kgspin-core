"""BUG-979: ``protagonist.self_reference.case: sensitive`` is honoured; ``positional`` refused.

"the Company", the defined term of a filing, is not "the company". Every reader of the declared self-reference
case-folded its text first, so a ``sensitive`` declaration could never be told apart. The running-text readers
(``_self_reference_regex`` and its callers) and the surface reader (the deictic matcher) now read a sensitive
token as written; an artifact declaring none reads exactly as before.
"""
from __future__ import annotations

import re
from types import SimpleNamespace as N

import pytest

import kgspin_core.flow.spine_bindings as SB
from kgspin_core.execution import _deictic_match as DM
from kgspin_core.execution import _endpoint_provenance as EP
from kgspin_core.execution import _self_reference_case as SRC


def _bundle(entries):
    """A bundle whose protagonist view reads ``entries`` the way the native view does."""
    from kgspin_core.flow.native_bundle import ProtagonistView

    view = ProtagonistView(N(_y={"protagonist": {"self_reference": entries}}))
    return N(protagonist=N(self_reference=view.self_reference,
                           self_reference_sensitive=view.self_reference_sensitive))


SENS = [{"tokens": ["the Company"], "case": "sensitive"}]
LOOSE = [{"tokens": ["the company"]}]


def _hits(self_re, text):
    return [(m.start(), m.end()) for m in SRC.finditer(self_re, text.lower(), text)]


def test_the_view_names_only_the_sensitive_tokens_as_written():
    b = _bundle(SENS + [{"tokens": ["registrant"], "case": "insensitive"}])
    assert b.protagonist.self_reference_sensitive == ("the Company",)
    assert _bundle(LOOSE).protagonist.self_reference_sensitive == ()


def test_a_sensitive_token_matches_only_as_written_in_running_text():
    self_re = SB._self_reference_regex(_bundle(SENS))
    text = "As the Company noted, the company of record filed."
    assert _hits(self_re, text) == [(3, 14)]
    assert SRC.search(self_re, "the company filed.", "the company filed.") is None
    assert SRC.search(self_re, "the company filed.", "the Company filed.").span() == (0, 11)


def test_the_positions_the_seat_pool_reads_honour_case():
    self_re = SB._self_reference_regex(_bundle(SENS))
    written = "the company sold units to the Company."
    got = SB._self_reference_positions(written.lower(), self_re, [], (), written=written)
    assert [(a, n) for a, n, _w in got] == [(26, 11)]


def test_the_registrant_surface_and_the_endpoint_readers_honour_case():
    self_re = SB._self_reference_regex(_bundle(SENS))
    assert SB._is_registrant_surface("the Company", self_re, set())
    assert not SB._is_registrant_surface("the company", self_re, set())
    assert EP.is_self_reference("the Company", (0, 11), self_re)
    assert not EP.is_self_reference("the company", (0, 11), self_re)
    assert EP.self_reference_spans("so the Company and the company", (0, 30), self_re) == [(3, 14)]


def test_the_insensitive_default_is_todays_pattern_exactly():
    tokens = ["the company", "Company", "registrant"]
    self_re = SB._self_reference_regex(_bundle([{"tokens": tokens}]))
    today = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in sorted(
        {t.strip().lower() for t in tokens}, key=len, reverse=True)) + r")(?!\w)")
    assert isinstance(self_re, re.Pattern) and self_re.pattern == today.pattern
    text = "The Company, the company and the registrant."
    assert _hits(self_re, text) == [(m.start(), m.end()) for m in today.finditer(text.lower())]


def test_a_mixed_list_reads_each_token_by_its_own_case():
    self_re = SB._self_reference_regex(_bundle(SENS + [{"tokens": ["registrant"]}]))
    text = "The REGISTRANT and the company; the Company."
    assert _hits(self_re, text) == [(4, 14), (32, 43)]


def _matcher(entries):
    b = _bundle(entries)
    return DM.SelfReferenceAnchorMatcher.build(b.protagonist.self_reference, ("the",), ("the",), ("a",),
                                               sensitive=b.protagonist.self_reference_sensitive)


def test_the_deictic_matcher_honours_case_on_the_surface():
    m = _matcher(SENS)
    assert m.match("the Company") is not None and m.match("the Company's") is not None
    assert m.match("the company") is None
    assert m.match("The Company") is None          # as written means as written: a sentence-initial form is its own token
    loose = _matcher(LOOSE)
    assert loose.match("the company") is not None and loose.match("THE COMPANY") is not None


def test_positional_is_refused_at_load_by_name():
    from kgspin_core.flow.native_bundle import NativeBundle

    fake = N(_y={"protagonist": {"self_reference": [{"tokens": ["the Company"], "case": "positional"}]},
                 "identity": {"name": "t", "domain_version": "0"}}, _source=None,
             _FIX_RECOMPILE_FOR_ADR095="recompile")
    fake._refuse = lambda *a, **k: NativeBundle._refuse(fake, *a, **k)
    with pytest.raises(Exception, match=r"case: positional — not a legal value for "
                                        r"protagonist.self_reference\[\]\.case"):
        NativeBundle._validate_self_reference_case(fake)
    ok = N(_y={"protagonist": {"self_reference": SENS + LOOSE}})
    NativeBundle._validate_self_reference_case(ok)                       # sensitive / default: accepted


def test_the_evidence_callers_hand_the_matcher_the_surface_as_written():
    """The matcher folds what it must itself; a caller that folds FIRST erases a `sensitive` token's case (the lorem
    E2704 run on the first BUG-979 tree: `self_reference_match` still slugged "the Company" at `sensitive`). Every
    probe/match on the self-reference matcher in the flow passes the written surface once a sensitive token is
    declared, and the folded one otherwise (so a default bundle's ledger is byte-for-byte today's)."""
    import inspect
    m = _matcher(SENS)
    assert m.probe("the company") is None                      # folding first would have made this "the Company"
    src = inspect.getsource(SB)
    calls = re.findall(r"anchor_ref\.(?:probe|match)\(([^\n]*)", src)
    assert len(calls) >= 4, calls
    for args in calls:
        assert ".lower()" not in args or "sensitive else" in args, args


def test_a_folded_identity_key_never_satisfies_a_sensitive_token():
    """The lorem E2704 run on BUG-979 v2: the bundle declares `company` (lower case) as `sensitive`, and the head-noun
    path also probes the candidate's STRIPPED identity key, which is normalised to lower case. "Company" folded to
    "company" then matched the lower-case token "as written". A caller-folded surface is passed as ``folded`` and a
    sensitive token never matches it; an insensitive token reads it exactly as before."""
    m = _matcher([{"tokens": ["company"], "case": "sensitive"}])
    assert m.probe("Company", folded=("company",)) is None       # the written surface is capitalised: no match
    assert m.probe("company", folded=("company",)) is not None   # written lower case: matches as written
    loose = _matcher([{"tokens": ["company"]}])
    assert loose.probe("company", folded=("company",)) is not None
    assert loose.probe("zzz", folded=("company",)) is not None   # an insensitive token still reads the folded key
    import inspect
    src = inspect.getsource(SB)
    assert "_stripped_form(s, _lead, _trail))\n" not in src.split("def _is_self_ref_surface")[1].split("return")[0]
    assert "folded=(key,)" in src


# -- v4: the remaining readers (lorem E2704 on v3: the self-reference KEY check still resolved "Company") ------------

LOWER_SENS = [{"tokens": ["company", "we"], "case": "sensitive"}]


def _key_check(monkeypatch, entries, surfaces):
    b = _bundle(entries)
    monkeypatch.setattr(SB, "_bundle", lambda _ctx: b)
    monkeypatch.setattr(SB._protagonist, "declaration", lambda _services: N(names=[]))
    monkeypatch.setattr(SB, "_strip_sets", lambda _b: (frozenset(), frozenset()))
    monkeypatch.setattr(SB, "identity_of", lambda o: o.object_id)
    marks = []
    monkeypatch.setattr(SB, "_mark", lambda _st, _sp, mech, outcome, _why="", **kw: marks.append((mech, outcome, kw)))
    reg = N(object_id="dumelle", attributes={"surface": "Dumelle", "is_protagonist": True})
    cands = [reg] + [N(object_id=f"c{i}", attributes={"surface": s}) for i, s in enumerate(surfaces)]
    n = SB._resolve_by_self_reference_key(N(), None, N(services={}), cands, [])
    return n, {c.attributes["surface"]: c.attributes.get("resolves_to") for c in cands[1:]}, marks


def test_the_key_check_reads_a_sensitive_token_as_written(monkeypatch):
    n, resolved, marks = _key_check(monkeypatch, LOWER_SENS, ["Company", "company", "We"])
    assert resolved == {"Company": None, "company": "dumelle", "We": None} and n == 1
    assert sum(1 for m, o, kw in marks if o == "no_op" and kw.get("object_id")) == 2   # each refusal recorded


def test_the_key_check_insensitive_control_is_unchanged(monkeypatch):
    n, resolved, _ = _key_check(monkeypatch, [{"tokens": ["company", "we"]}], ["Company", "company", "We"])
    assert n == 3 and set(resolved.values()) == {"dumelle"}


def test_the_birth_sweeps_and_declared_tests_read_a_sensitive_token_as_written():
    finder = SRC.written_finder(["company", "our"], ["company"])
    text = "The Company and the company; Our plan."
    assert [m.group(0) for m in finder.finditer(text)] == ["company", "Our"]
    assert SRC.written_finder(["company"], ()) is None          # none sensitive: the caller keeps its own pattern
    test = SRC.declared_test(["company", "we"], ["company"], SB._normalize)
    assert test("company") and not test("Company") and test("We") and test("we")
    plain = SRC.declared_test(["company"], (), SB._normalize)
    assert plain("Company") and plain("company")


def test_the_declared_surface_exemption_reads_a_sensitive_token_as_written(monkeypatch):
    b = N(protagonist=_bundle(LOWER_SENS).protagonist)
    monkeypatch.setattr(SB, "_type_vocabulary", lambda _b: {})
    assert SB._normalize("company") not in SB._declared_surface_set(b)
    assert SB._declared_sensitive_tokens(b) == ("company", "we")
    loose = N(protagonist=_bundle([{"tokens": ["company"]}]).protagonist)
    assert SB._normalize("company") in SB._declared_surface_set(loose)


def test_the_agentic_enforcer_reads_a_sensitive_token_as_written():
    from kgspin_core.prompting.enforce import Enforcer, EnforcerConfig
    cfg = EnforcerConfig(self_reference_type="SELF")
    e = Enforcer(types={"SELF"}, seats={}, parent_of={}, config=cfg, self_reference=("company",),
                 self_reference_sensitive=("company",))
    assert e.is_self_reference("company", "SELF") and not e.is_self_reference("Company", "SELF")
    assert e.check_entity("Company", "SELF") is not None and e.check_entity("company", "SELF") is None
    loose = Enforcer(types={"SELF"}, seats={}, parent_of={}, config=cfg, self_reference=("company",))
    assert loose.is_self_reference("Company", "SELF")


def test_the_synthetic_referent_keeps_a_sensitive_token_as_written(monkeypatch):
    from kgspin_core.execution import signature_blocks as SBK
    monkeypatch.setattr(SBK, "_stoplisted_surfaces", lambda _b: frozenset())
    sens = N(protagonist=N(self_reference=["the company"], self_reference_sensitive=("the company",)))
    loose = N(protagonist=N(self_reference=["the company"], self_reference_sensitive=()))
    assert SBK.referent_from_bundle(sens)[0] == "the company"
    assert SBK.referent_from_bundle(loose)[0] == "the Company"


def test_no_self_reference_reader_compares_a_folded_form_without_the_sensitive_view():
    """Source guard: every flow module that reads ``protagonist.self_reference`` to DECIDE a match also reads the
    sensitive view (or goes through `_self_reference_case` / the deictic matcher, which do)."""
    import inspect
    from kgspin_core.flow import agentic_bindings as AB
    from kgspin_core.prompting import enforce as EN
    for mod in (SB, AB, EN):
        src = inspect.getsource(mod)
        assert "self_reference_sensitive" in src, mod.__name__
    src = inspect.getsource(SB._resolve_by_self_reference_key)
    assert "written_agrees" in src
