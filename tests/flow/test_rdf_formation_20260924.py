"""Formation elements R P S K L O (R&D branch rd/formation-list-shape; landed by
behind the BR-6 declarations —
see test_formation_landing_br6_20260925.py for the arming).

Model-free unit tests of each element's rule. Invented names only (no filing text);
the census rows each rule answers are cited in the sprint's design.md.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from kgspin_core.flow.spine_bindings import (
    DEFINED_TERM_NESTED_NAMER, RESOLVES_TO, _collapse_nested_namers, _normalize,
    _person_form_fits, _registrant_terms_quoted_before,
)
from kgspin_core.flow.state import FlowState


def _obj(oid, surface, **attrs):
    return NS(object_id=f"default:{oid}", attributes={"surface": surface, **attrs})


def _step():
    return NS(capability=NS(name="register_doc_aliases"))


def _t(s):
    return tuple(_normalize(s).split())


# ------------------------------------------------------------------ R1 term-before-name
def test_r1_quoted_short_form_before_the_registrant_is_its_defined_term():
    text = ("References in this report to “SPC,” “we,” “us” or the "
            "“Company” mean Solar Pellwater Circuits, Inc. and our subsidiaries.")
    reg = _obj("solar pellwater circuits inc", "Solar Pellwater Circuits, Inc.", is_protagonist=True)
    spc = _obj("spc", "SPC")
    we = _obj("we", "we")
    by_norm = {_normalize(o.attributes["surface"]): o for o in (reg, spc, we)}
    defined = {}
    added = _registrant_terms_quoted_before(text, [reg, spc, we], by_norm,
                                            {o.object_id: o for o in (reg, spc, we)}, defined)
    assert added == {spc.object_id}
    assert list(defined[spc.object_id]) == [reg.object_id]
    assert we.object_id not in defined           # not a short form of the registrant


def test_r1_refuses_a_quoted_term_that_is_not_a_short_form_and_reads_no_later_sentence():
    text = ("References in the table to “LIBOR” mean a floating rate. "
            "Solar Pellwater Circuits, Inc. reports it.")
    reg = _obj("solar pellwater circuits inc", "Solar Pellwater Circuits, Inc.", is_protagonist=True)
    libor = _obj("libor", "LIBOR")
    by_norm = {"solar pellwater circuits inc": reg, "libor": libor}
    defined = {}
    assert _registrant_terms_quoted_before(text, [reg, libor], by_norm,
                                           {o.object_id: o for o in (reg, libor)}, defined) == set()
    assert defined == {}


# ------------------------------------------------------------------ R2 nested namers
def test_r2_a_namer_shorter_than_the_term_is_a_sub_span_misread():
    state = FlowState()
    term = _obj("lorem bank na", "Lorem Bank, N.A.")
    longer = _obj("lorem bank national association", "Lorem Bank, National Association")
    inner = _obj("national association", "National Association")
    kept = _collapse_nested_namers(state, _step(), term,
                                   {longer.object_id: longer, inner.object_id: inner},
                                   frozenset({"the"}))
    assert list(kept) == [longer.object_id]
    assert any(e.inputs.get("reason_code") == DEFINED_TERM_NESTED_NAMER
               for e in state.signals.events)


def test_r2_determiner_variants_collapse_and_two_real_names_stay_ambiguous():
    term = _obj("lsb", "LSB")
    a = _obj("the lorem standards board", "the Lorem Standards Board")
    b = _obj("lorem standards board", "Lorem Standards Board")
    assert len(_collapse_nested_namers(FlowState(), _step(), term,
                                       {a.object_id: a, b.object_id: b}, frozenset({"the"}))) == 1
    # P04 control: "Lorem Unit of <X>" and "<X>" both at least as long as the term
    unit = _obj("lorem unit of vorta holdings corp", "Lorem Unit of Vorta Holdings Corp")
    vorta = _obj("vorta holdings corp", "Vorta Holdings Corp")
    vt = _obj("vortaholdings", "VortaHoldings")
    assert len(_collapse_nested_namers(FlowState(), _step(), vt,
                                       {unit.object_id: unit, vorta.object_id: vorta},
                                       frozenset({"the"}))) == 2


def test_r2_never_sets_the_registrant_aside():
    term = _obj("halcyondynamics", "HalcyonDynamics")
    reg = _obj("halcyon dynamics inc", "Halcyon Dynamics Inc", is_protagonist=True)
    mgmt = _obj("lorem management of halcyon dynamics inc", "Lorem Management of Halcyon Dynamics Inc")
    kept = _collapse_nested_namers(FlowState(), _step(), term,
                                   {reg.object_id: reg, mgmt.object_id: mgmt}, frozenset({"the"}))
    assert reg.object_id in kept


# ------------------------------------------------------------------ P person forms
@pytest.mark.parametrize("short, full, fits", [
    ("O. Venn", "Orla Venn", True),                       # initials
    ("Tobin Quarle", "Tobin R. Quarle", True),            # dropped middle initial
    ("T. R. Quarle", "Tobin R. Quarle", True),
    ("J. Marrow Jr.", "R. J. Marrow Jr.", True),          # truncated span
    ("Tom Roos", "Thomas Roos", False),                   # nickname: no vocabulary, no fit
    ("A. Brennock", "Paul Brennock", False),              # a different person
    ("Anna Brennock", "Paul Brennock", False),
    ("Venn", "Orla Venn", True),                          # bare surname
])
def test_p_person_form_fit(short, full, fits):
    assert _person_form_fits(_t(short), _t(full)) is fits


# ------------------------------------------------------------------ S structural shapes
from kgspin_core.flow.spine_bindings import _structural_shape  # noqa: E402


def _freq(text):
    import re
    out = {}
    for m in re.finditer(r"(?<![A-Za-z])[a-z]+(?![A-Za-z])", text):
        out[m.group(0)] = out.get(m.group(0), 0) + 1
    return out


_DOC = ("Our management reviews it. Management meets. The management team and management "
        "committee met worldwide; worldwide, worldwide sales grew. See Item 7 and Item 8 and "
        "Item 9. We sell contact lenses. Ipsum Economy service is offered. RSUs (including "
        "PRSUs) vest. The Pellwater acquisition closed. SpinCo’s national bank subsidiary. "
        "Lorvex-77474462 is a compound. Solvane® is sold; our solvane line.")


@pytest.mark.parametrize("surface, shape", [
    ("Management", "lower_single"),
    ("Worldwide", "lower_single"),
    ("Contact Lenses", "lower_phrase"),
    ("PRSUs", "plural_acronym"),
    ("Pellwater acquisition", "deal_noun"),
    ("SpinCo’s national bank", "possessive_head"),
    ("Item", "section_label"),
    ("Ipsum Economy", None),          # never written lower case as a phrase: kept
    ("Pellwater", None),
])
def test_s_structural_shape(surface, shape):
    got = _structural_shape(surface, (), _DOC, _freq(_DOC), frozenset({"acquisition"}), False)
    assert got == shape


def test_s_refusal_cases_mark_and_list_member():
    doc = _DOC
    at = doc.index("Solvane") + len("Solvane")
    # a brand-marked surface is a name even if the doc writes it lower case too
    assert _structural_shape("Solvane", [(at - 7, at)], doc, {"solvane": 5}, frozenset(), False) is None
    # a single token a claimed list seated is a member, not a heading word
    assert _structural_shape("Management", (), doc, _freq(doc), frozenset(), True) is None


def test_s_code_fragment():
    doc = "…bermekimab (Lorvex-77474462), an investigational drug"
    s = doc.index("Lorvex")
    assert _structural_shape("Lorvex", [(s, s + 6)], doc, _freq(doc), frozenset(), False) == "code_fragment"


# ------------------------------------------------------------------ K nominal: empty / unclear agent
from kgspin_core.execution._nominal_seating import nominal_seats  # noqa: E402


def _occ(text, *names):
    return [(text.index(n), text.index(n) + len(n), n) for n in names]


def _seat(text, trigger, occ, flag=True):
    t0 = text.index(trigger)
    return nominal_seats(text, (t0, t0 + len(trigger)), occ, agent_fits=lambda o: True,
                         patient_fits=lambda o: True, same=lambda a, b: a == b,
                         function_words=frozenset({"of", "the"}), agent_markers=frozenset(),
                         empty_agent_on_of_patient=flag)


def test_k_of_patient_only_leaves_the_agent_seat_empty():
    text = "Goodwill associated with the acquisition of Pellwater Inc. in the segment."
    got = _seat(text, "acquisition of", _occ(text, "Pellwater Inc."))
    assert got.shape == "of_patient_only" and got.agent is None and not got.agent_written
    assert got.patient[2] == "Pellwater Inc."


def test_k_a_company_earlier_in_the_clause_makes_the_agent_unclear():
    text = "The impairment of Dolvara and costs related to the acquisition of Pellwater Inc."
    got = _seat(text, "acquisition of", _occ(text, "Dolvara", "Pellwater Inc."))
    assert got.shape == "agent_unclear" and got.agent is None and got.agent_written


def test_k_flag_off_keeps_the_reading_order_rule():
    text = "Goodwill associated with the acquisition of Pellwater Inc. in the segment."
    assert _seat(text, "acquisition of", _occ(text, "Pellwater Inc."), flag=False) is None


# ------------------------------------------------------------------ O possessor parent
from kgspin_core.flow.spine_bindings import _possessor_before  # noqa: E402


def test_o_the_clause_possessor_is_the_parent():
    text = ("SpinCo’s principal bank subsidiary is Lorem Bank, N.A. SpinCo’s principal "
            "non-bank subsidiary is Ipsum Securities LLC.")
    reg = _obj("spinco", "SpinCo")
    trig = text.index("subsidiary is Ipsum")
    floor = text.index("Lorem Bank")          # the reading-order subject from clause 1
    at, who = _possessor_before(text, trig, floor, {"spinco": reg})
    assert who is reg and text[at:at + 6] == "SpinCo"


def test_o_needs_lower_case_modifiers_only_and_a_resolvable_possessor():
    text = "SpinCo’s Lorem Division subsidiary is Ipsum LLC."
    assert _possessor_before(text, text.index("subsidiary"), 0, {"spinco": _obj("spinco", "SpinCo")}) is None
    text2 = "Vorta’s principal subsidiary is Ipsum LLC."
    assert _possessor_before(text2, text2.index("subsidiary"), 0, {"spinco": _obj("spinco", "SpinCo")}) is None


# ------------------------------------------------------------------ L member birth / chain
import re as _re  # noqa: E402

from kgspin_core.execution._list_unit import find_list_unit, members_in_region  # noqa: E402
from kgspin_core.flow.spine_bindings import _instance_shape_refusal, _skip_lead_words  # noqa: E402


def _birth(text):
    """A stand-in for the claimed-list birth: the name-shaped run at ``lead``."""
    def birth(lead, end, last):
        m = _re.match(r"[A-Z][A-Za-z0-9\-]*(?:\s[A-Z][A-Za-z0-9\-]*)*", text[lead:end])
        return (lead, lead + m.end(), text[lead:lead + m.end()]) if m else None
    return birth


def _spans(text, *names):
    return [(text.index(n), text.index(n) + len(n), n) for n in names]


def test_l1_leading_determiners_are_set_aside():
    t = "the Quentra family"
    assert t[_skip_lead_words(t, 0, len(t), frozenset({"the", "a"})):].startswith("Quentra")
    assert _skip_lead_words("the", 0, 3, frozenset({"the"})) == 0      # nothing left: unchanged


def test_l2_model_codes_are_instance_shaped_in_list_birth():
    assert _instance_shape_refusal("A100", {}) is None
    assert _instance_shape_refusal("GB200", {}) is None
    assert _instance_shape_refusal("2024", {}) == "number"


def test_l3_slash_alias_is_a_second_member_but_a_hyphenated_compound_is_not():
    t = "Lorem pain: Castrelle ODT/Vendura and Solvimet, Kelvax/IMMUN-Torvac and Brivel"
    got = [m[2] for m in members_in_region(t, t.index(":") + 1, _spans(t, "Castrelle ODT", "Solvimet"),
                                           ["and"], birth=_birth(t))]
    assert got[:3] == ["Castrelle ODT", "Vendura", "Solvimet"]
    assert "IMMUN-Torvac" not in got


def test_l4_a_member_after_a_gloss_re_enters_on_the_lists_own_signature():
    t = ("Key products include: DOLVARA (quentimab), OSKAREL (brivumab) and TARVEXA/MERIDEL "
         "(lorevir), ipsum medicines for the treatment of lorem fatigue in combination with other "
         "products and CASTRELLE (amexaban), a once-daily regimen; VENDURA (sitamab), a treatment.")
    unit = find_list_unit(t, [(t.index("products"), t.index("products") + 8)],
                          _spans(t, "DOLVARA", "OSKAREL", "VENDURA"), ["and"], birth=_birth(t))
    names = [m[2] for m in unit.members]
    assert "CASTRELLE" in names and "MERIDEL" in names and "VENDURA" in names


def test_l4_control_a_capitalised_word_inside_a_gloss_does_not_re_enter():
    t = ("Key products include: DOLVARA (quentimab), a treatment for adults with Lorem Syndrome "
         "and Ipsum (IPS) disease; VENDURA (sitamab), a treatment.")
    unit = find_list_unit(t, [(t.index("products"), t.index("products") + 8)],
                          _spans(t, "DOLVARA", "VENDURA"), ["and"], birth=_birth(t))
    names = [m[2] for m in unit.members]
    assert "Ipsum" not in names and "IPS" not in names


def test_k_a_written_possessor_no_detector_recorded_is_the_agent():
    text = "Claims against Harrowgate in connection with Harrowgate’s acquisition of Pellwater Inc. in 2019."
    occ = [(text.index("Harrowgate"), text.index("Harrowgate") + 10, "Harrowgate"),
           (text.index("Pellwater Inc."), text.index("Pellwater Inc.") + 14, "Pellwater Inc.")]
    t0 = text.index("acquisition of")
    got = nominal_seats(text, (t0, t0 + 14), occ, agent_fits=lambda o: True, patient_fits=lambda o: True,
                        same=lambda a, b: a == b, function_words=frozenset({"of", "the"}),
                        agent_markers=frozenset(), resolve=lambda t: "Harrowgate" if t == "Harrowgate" else None,
                        empty_agent_on_of_patient=True)
    assert got.shape == "possessor" and got.agent[2] == "Harrowgate"


def test_l1_the_family_form_births_the_brand_and_the_row_goes_on():
    t = "Vaccines: the Quentra family, Dolvara, Oskarel and Meridel"
    got = [m[2] for m in members_in_region(t, t.index(":") + 1, _spans(t, "Dolvara", "Oskarel", "Meridel"),
                                           ["and"], birth=lambda lead, end, last: _birth(t)(
                                               _skip_lead_words(t, lead, end, frozenset({"the"})), end, last))]
    assert got == ["Quentra", "Dolvara", "Oskarel", "Meridel"]


# ------------------------------------------------------------------ K2 clause gap
from kgspin_core.flow.spine_bindings import _in_clause  # noqa: E402


@pytest.mark.parametrize("gap, ok", [
    (" ", True),
    ("., through its lorem unit, ", True),            # "Inc." — the span stops before the dot
    (", through its lorem unit, ", True),              # one balanced insertion
    (", net of cash ", False),                          # a single comma ends the clause
    (" (JnJ-1), an investigational drug ", False),      # parenthesis
    (" practices in the region that later ", False),    # > 4 words
])
def test_k2_in_clause(gap, ok):
    assert _in_clause(gap) is ok


# ------------------------------------------------------------------ L5 copula-opened list
def test_l5_a_declared_copula_opens_the_list_and_keeps_the_first_member():
    t = "Our product brands for lorem arrays are Quenta-700, Quenta Ultra MPX, Brivel HBM and Brivel Prime."
    cues = [(t.index("product"), t.index("product") + 7), (t.index("brands"), t.index("brands") + 6)]
    unit = find_list_unit(t, cues, _spans(t, "Quenta Ultra MPX", "Brivel HBM"), ["and"],
                          birth=_birth(t), copulas=("are", "is"))
    assert [m[2] for m in unit.members][:4] == ["Quenta-700", "Quenta Ultra MPX", "Brivel HBM", "Brivel Prime"]


def test_l5_control_no_copula_block_or_prose_after_the_copula_is_no_list():
    t = "Our product brands for lorem arrays are Quenta-700, Quenta Ultra MPX and Brivel HBM."
    cues = [(t.index("brands"), t.index("brands") + 6)]
    assert find_list_unit(t, cues, _spans(t, "Quenta Ultra MPX", "Brivel HBM"), ["and"],
                          birth=_birth(t), copulas=()) is None
    t2 = "Our products are sold through distributors, retailers and online stores."
    assert find_list_unit(t2, [(t2.index("products"), t2.index("products") + 8)], [], ["and"],
                          birth=_birth(t2), copulas=("are",)) is None
