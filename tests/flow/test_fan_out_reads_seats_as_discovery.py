"""Fan-out reads a name and a noun anchor's seats as discovery does.

* A NAME NEVER ENDS ON A POSSESSIVE CLITIC, on every birth path: fan-out's proper-noun birth takes a trailing clitic
  off with the rule discovery's detections read (``_name_without_clitic``), so "<X> Corporation's plant" births
  "<X> Corporation", never a key read as a plural ("... corporations").
* ONE RULE CUTS A NAME AT A CLITIC INSIDE IT (``_split_named_parts``), whichever apostrophe is written: "<X>
  Corporation's <Y> Suite" is two names and "<Surname>'s Corporation" one, by what the models read on its own. The
  models read one form of the apostrophe, and the text keeps its own.
* ONE DECLARATION, ONE READING: where the verb frame names no role (a noun anchor, "<X>'s wholly owned subsidiary is
  <Y>"), the fan-out binder seats the pair by the weighted seat choice discovery's trigger runs, over the same
  signals and declarations (``formation.possessor_seat``, the noun frame's seats), at that choice's confidence,
  never by position alone. Every member of a list is judged on its own pair, and a mention stands at its own words.

Probe flows ``f`` (fan-out) and ``d`` (discovery) on the unread-levers probe artifact, with an ``is_subsidiary_of``
predicate added (the parent on the object seat). Every name is invented.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest

from tests.fixtures.unread_levers.synthetic import _formation, _predicate, build_artifact, flow

FLOWS = ("f", "d")
ORVIK, CASTREL = "default:orvik corporation", "default:castrel corporation"
WEIGHTS = {"anchor_attachment": 0.5, "anchor_complement": 0.5, "anchor_possessor": 0.5, "aside": 0.0,
           "attributive": 0.5, "birth_anchor": 0.5, "clause_licence": 1.0, "contradictor": 0.5, "coordination": 0.5,
           "cue": 0.5, "filer_unwritten": 0.0, "list_member": 0.5, "master_data": 0.3, "position": 0.3,
           "possessive": 1.0, "possessive_clitic": 0.5, "role": 1.0, "type": 0.4, "type_signature": 0.5}


@pytest.fixture(autouse=True)
def within():
    """A hard limit: a loop that never ends fails its test instead of hanging the suite."""
    import signal

    def stop(_sig, _frame):
        raise TimeoutError("the naming step did not end")
    old = signal.signal(signal.SIGALRM, stop)
    signal.alarm(60)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


def _artifact() -> Dict[str, Any]:
    art = build_artifact()
    rel = _predicate("One company is owned or controlled by another, its parent.", "COMPANY", "is a subsidiary of",
                     kind="standard", anchors=("subsidiary", "subsidiaries"), role="object",
                     formation=_formation(possessor_seat="object"))
    rel["confidence_floor"] = {"anchor": 0.25, "cue_claim": 0.3, "model_proposal": 0.5,
                               "construction": 0.25, "agentic_proposal": 0.5}
    rel["seat_choice"] = {"anchor_attachment_seat": "object", "anchor_complement_seat": "subject",
                          "anchor_possessor_seat": "object"}
    art["relationships"]["is_subsidiary_of"] = rel
    art["relationship_defaults"] = {"seat_choice": {
        "list_member_seat": "object", "lone_candidate_keeps_type": True,
        "weights": {k: {"value": v} for k, v in WEIGHTS.items()}}}
    return art


def run(name: str, text: str, main: str = "Pellwater Limited", artifact=None, master=None):
    from kgspin_core.algebra import Calibrator
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.compiler import compile_flow
    from kgspin_core.flow.executor import Executor
    from kgspin_core.flow.native_bundle import NativeBundle
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS

    bundle = NativeBundle(artifact or _artifact())
    weights = {n: s.evidence_weights for n, s in bundle.ontology.items() if s.evidence_weights is not None}
    services = {"bundle": bundle,
                "calibrator": Calibrator(weights, type_paths={n: s.key_path for n, s in bundle.ontology.items()}),
                "main_entity": main, "genre": None, "master_data": master or {},
                "doc_id": f"fan-out-seats-{name}"}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        compile_flow(flow(name)), text, ontology=bundle.ontology.eligibility, services=services)


def rels(state, predicate="is_subsidiary_of"):
    return sorted((r["subject"], r["object"]) for r in (state.get("admitted_relationship")
                                                        if state.has("admitted_relationship") else [])
                  if r["predicate"] == predicate)


def keys(state):
    return {o.object_id for o in state.get("entity_candidate")} if state.has("entity_candidate") else set()


# --------------------------------------------------------------------------- a name never carries its clitic

def test_the_birth_surface_drops_a_trailing_possessive_clitic():
    from kgspin_core.flow.spine_bindings import _born_surface, _name_without_clitic
    assert _born_surface("Orvik Corporation's") == "Orvik Corporation"
    assert _born_surface("Orvik Corporation\u2019s") == "Orvik Corporation"
    assert _name_without_clitic("Orvik Corporation's") == "Orvik Corporation"
    assert _born_surface("Orvik Corporation") == "Orvik Corporation"
    assert _born_surface("Orvik's Quellor Suite") == "Orvik's Quellor Suite"       # only a TRAILING clitic
    assert _name_without_clitic("Q's") == "Q's"                                    # a bare form under two characters


def test_a_possessor_is_born_under_its_own_name_on_fan_out():
    st = run("f", "Pellwater Limited reported results.\n\nOrvik Corporation's plant supplies Castrel Corporation.\n\n")
    assert ORVIK in keys(st)
    assert not any(k.endswith("corporations") for k in keys(st))
    ev = [e for e in st.signals.events
          if e.step == "birth_slugs" and e.inputs.get("reason_code") == "possessive_clitic_stripped"]
    assert len(ev) == 1 and ev[0].inputs["surfaces"] == ["Orvik Corporation"]


#: a name that carries a clitic of its own, and what cutting it there would bear
OWN_CLITIC = [("Marrick{a}s Corporation", ("marrick", "corporation")),
              ("Corrin{a}s Holdings Corporation", ("corrin", "holdings corporation"))]


@pytest.mark.parametrize("apostrophe", ("'", "\u2019"), ids=("straight", "curly"))
@pytest.mark.parametrize("name", FLOWS)
def test_a_clitic_inside_a_name_never_cuts_it(name, apostrophe):
    for written, parts in OWN_CLITIC:
        company = written.format(a=apostrophe)
        st = run(name, f"Pellwater Limited reported results.\n\n{company} acquired Castrel Corporation.\n\n")
        surfaces = {o.attributes.get("surface") for o in st.get("entity_candidate")}
        assert company in surfaces, (company, surfaces)
        assert not {f"default:{p}" for p in parts} & keys(st), company
        assert [(r["predicate"], r["object"]) for r in st.get("admitted_relationship")] == [("acquired", CASTREL)]


@pytest.mark.parametrize("apostrophe", ("'", "\u2019"), ids=("straight", "curly"))
def test_a_run_is_the_same_name_with_either_apostrophe(apostrophe):
    st = run("f", f"Pellwater Limited reported results.\n\nThe chief of Quenby{apostrophe}s Corporation{apostrophe}s "
                  f"plant met Castrel Corporation.\n\n")
    slugs = [s["surface"] for s in st.get("slug_candidate")]
    assert f"Quenby{apostrophe}s Corporation" in slugs            # the inner clitic stays, the trailing one goes
    assert not {"Quenby", "Corporation", "s"} & set(slugs)


@pytest.mark.parametrize("quoted", ("\u2018{}\u2019", "'{}'", "\u201c{}\u201d"), ids=("curly", "straight", "double"))
def test_a_run_ends_where_its_quotation_does(quoted):
    st = run("f", f"Pellwater Limited reported results.\n\nUnder the slogan {quoted.format('One Orvik')} Orvik "
                  f"Corporation offers the {quoted.format('Opal Engine')} and Quenby Suite of Brisk Holdings\u2019 Mirren "
                  f"Bank.\n\n")
    slugs = {s["surface"] for s in st.get("slug_candidate")}
    assert {"One Orvik", "Orvik Corporation", "Opal Engine"} <= slugs
    assert not [s for s in slugs if ("One" in s and "Corporation" in s) or ("Opal" in s and "Quenby" in s)]
    assert any("Brisk Holdings\u2019 Mirren Bank" in s for s in slugs)      # an apostrophe, with no quotation open


# --------------------------------------------------------------------------- one rule names on both flows

def _reads(monkeypatch, *names):
    """The entity model reads exactly ``names``, wherever the text writes them. A name is typed COMPANY unless it is
    given as ``(name, type)``."""
    import kgspin_core.execution.ner.spacy as spacy_ner

    def fake(text, *a, **kw):
        out = []
        for name, label in ((n, "COMPANY") if isinstance(n, str) else n for n in names):
            at = text.find(name)
            while at >= 0:
                out.append({"text": name, "spacy_type": label, "start": at, "end": at + len(name)})
                at = text.find(name, at + 1)
        return sorted(out, key=lambda e: (e["start"], e["end"]))
    monkeypatch.setattr(spacy_ner, "_spacy_extract_entities", fake)
    monkeypatch.setattr(spacy_ner, "_spacy_extract_batch", lambda texts, *a, **kw: [fake(t) for t in texts])


def _surfaces(st):
    return {o.attributes["surface"]: o for o in st.get("entity_candidate")}


@pytest.mark.parametrize("form", ("Inc.", "Corp.", "Ltd.", "Co.", "S.A."))
@pytest.mark.parametrize("name", FLOWS)
def test_a_possessor_may_end_on_an_abbreviated_legal_form(monkeypatch, name, form):
    _reads(monkeypatch, f"Pellen {form}", ("Quenby Suite", "COMMERCIAL_OFFERING"))
    st = run(name, f"Pellwater Limited reported results.\n\nBanks use Pellen {form}'s Quenby Suite.\n\n"
                   "Clinics use Quenby Suite.\n\n")
    got = _surfaces(st)
    assert {f"Pellen {form}", "Quenby Suite"} <= set(got) and not any("'s" in s for s in got), set(got)


@pytest.mark.parametrize("apostrophe", ("'", "\u2019"), ids=("straight", "curly"))
@pytest.mark.parametrize("name", FLOWS)
def test_a_possessor_and_what_it_possesses_are_two_names(monkeypatch, name, apostrophe):
    _reads(monkeypatch, "Orvik Corporation", "Quenby Suite", "Castrel Corporation")
    st = run(name, f"Pellwater Limited reported results.\n\nOrvik Corporation{apostrophe}s Quenby Suite serves "
                   f"Castrel Corporation.\n\n")
    assert {"Orvik Corporation", "Quenby Suite", "Castrel Corporation"} <= set(_surfaces(st))
    assert not [s for s in _surfaces(st) if f"{apostrophe}s" in s]
    for each in ("Orvik Corporation", "Quenby Suite"):                      # each reading votes on its own name
        assert "spacy" in {m.family for m in _surfaces(st)[each].markers}
    # ... placed by its position on that name's own mention, never by its spelling alone
    placed = [(e.inputs["placed_by_position"], e.inputs["placed_by_identity"]) for e in st.signals.events
              if e.step == "evidence_model_ner" and "placed_by_identity" in e.inputs]
    assert placed == ([(3, 0)] if name == "f" else [])


@pytest.mark.parametrize("apostrophe", ("'", "\u2019"), ids=("straight", "curly"))
@pytest.mark.parametrize("name", FLOWS)
def test_a_name_read_whole_is_one_name_whatever_is_read_inside_it(monkeypatch, name, apostrophe):
    whole = f"Corrin{apostrophe}s Marine Group"
    _reads(monkeypatch, whole, "Marine Group", "Castrel Corporation")
    st = run(name, f"Pellwater Limited reported results.\n\n{whole} serves Castrel Corporation.\n\n")
    assert whole in _surfaces(st) and "Corrin" not in _surfaces(st)


def test_a_run_of_three_names_is_three_names_each_with_its_mentions(monkeypatch):
    _reads(monkeypatch, "Orvik Corporation", "Castrel Corporation", "Quenby Suite")
    text = ("Pellwater Limited reported results.\n\nOrvik Corporation's Castrel Corporation's Quenby Suite serves "
            "banks.\n\nLarch Ledger competes with Quenby Suite.\n\n")
    st = run("f", text)
    got = _surfaces(st)
    assert {"Orvik Corporation", "Castrel Corporation"} <= set(got) and not [s for s in got if "'s" in s]
    assert [a for a, _b in got["Quenby Suite"].attributes["all_spans"]] == [
        text.index("Quenby Suite"), text.rindex("Quenby Suite")]            # one name, both its mentions
    for o in got.values():
        spans = o.attributes["all_spans"]
        assert o.attributes["mentions"] == len(spans) and tuple(o.attributes["span"]) == tuple(spans[0])
    (ev,) = [e for e in st.signals.events if e.inputs.get("reason_code") == "run_split_at_named_parts"]
    assert ev.step == "evidence_model_ner" and ev.inputs["runs_split"] == 1


@pytest.mark.parametrize("name", FLOWS)
def test_two_names_a_connector_joins_are_two_names(monkeypatch, name):
    _reads(monkeypatch, "Quenby Suite", "Larkspan Corporation")
    st = run(name, "Pellwater Limited reported results.\n\nBanks compared Quenby Suite and Larkspan Corporation.\n\n")
    assert {"Quenby Suite", "Larkspan Corporation"} <= set(_surfaces(st))
    assert "Quenby Suite and Larkspan Corporation" not in _surfaces(st)


def test_a_run_no_reading_cuts_keeps_its_name(monkeypatch):
    # the possessed is read by no model, or only as a bare legal form
    _reads(monkeypatch, "Corporation", "Castrel Corporation")
    st = run("f", "Pellwater Limited reported results.\n\nMarrick's Corporation serves Castrel Corporation.\n\n")
    assert "Marrick's Corporation" in _surfaces(st) and not {"Marrick", "Corporation"} & set(_surfaces(st))
    assert not [e for e in st.signals.events if e.inputs.get("reason_code") == "run_split_at_named_parts"]


def test_the_runs_own_main_entity_is_one_name(monkeypatch):
    _reads(monkeypatch, "Marine Group", "Castrel Corporation")
    st = run("f", "Corrin's Marine Group serves Castrel Corporation.\n\n", main="Corrin's Marine Group")
    assert "Corrin's Marine Group" in _surfaces(st) and "Corrin" not in _surfaces(st)


@pytest.mark.parametrize("sentence, read, names", [
    ("Orvik Corporation and Castrel Corporation compete.", ("Orvik Corporation and Castrel Corporation",),
     {"Orvik Corporation", "Castrel Corporation"}),
    ("Larch Ledger funds Orvik Corporation and Castrel Corporation.", ("Orvik Corporation and Castrel Corporation",),
     {"Orvik Corporation", "Castrel Corporation", "Larch Ledger"}),
    ("Orvik Corporation's Quenby Suite grew, and Quenby Suite serves banks.",
     ("Orvik Corporation's Quenby Suite", "Quenby Suite"), {"Orvik Corporation", "Quenby Suite"}),
    ("Banks compared Marrick and Tamsin Corporation.", ("Marrick and Tamsin Corporation", "Marrick"),
     {"Marrick", "Tamsin Corporation"}),
])
@pytest.mark.parametrize("name", FLOWS)
def test_naming_ends_when_a_reading_is_itself_two_names(monkeypatch, name, sentence, read, names):
    # the model's own reading is cut on every pass; only the parts of the run being judged say whether to go on
    _reads(monkeypatch, *read)
    got = set(_surfaces(run(name, f"Pellwater Limited reported results.\n\n{sentence}\n\n")))
    if name == "d":                                             # nothing reads this one there: no model, no legal form
        names = names - {"Larch Ledger"}
    assert names <= got and not [s for s in got if " and " in s or "'s" in s]


@pytest.mark.parametrize("written, read, names", [
    # a title before a person: the possessor ends at the clitic, the person is read after it
    ("Orvik Corporation's President Vera Lisk", ("Orvik Corporation", "Vera Lisk"),
     ("Orvik Corporation", "President Vera Lisk")),
    # the possessor's name ends on its legal form's period
    ("Pellen Inc.'s Quenby Suite", ("Pellen Inc.", "Quenby Suite"), ("Pellen Inc.", "Quenby Suite")),
    # a list of possessives glued into one run: every name in it
    ("Orvik Corporation's Opal Engine and Larkspan Corporation's Dirve Platform",
     ("Orvik Corporation", "Opal Engine", "Larkspan Corporation", "Dirve Platform"),
     ("Orvik Corporation", "Opal Engine", "Larkspan Corporation", "Dirve Platform")),
    # a run longer than the name a model read whole
    ("Yesterday Corrin's Marine Group", ("Corrin's Marine Group", "Marine Group"), None),
    ("Yesterday Corrin's Marine Group", ("Marine Group",), ("Yesterday Corrin", "Marine Group")),
    ("Marrick's Corporation", ("Marrick", "Corporation"), None),
    # only the person is read: nothing says the possessor is a name on its own
    ("Corrin's Marine Group President Vera Lisk", ("Vera Lisk",), None),
])
def test_the_readings_around_a_clitic_say_what_a_run_is(monkeypatch, written, read, names):
    _reads(monkeypatch, *read, "Castrel Corporation")
    st = run("f", f"Pellwater Limited reported results.\n\n{written} met Castrel Corporation.\n\n")
    got = set(_surfaces(st)) - {"Pellwater Limited", "Castrel Corporation"} - (set() if names else set(read))
    assert got == set(names or (written,))


@pytest.mark.parametrize("name", FLOWS)
def test_a_name_read_whole_is_cut_where_its_part_is_named_elsewhere(monkeypatch, name):
    # discovery's rule comes first on both flows: a part named outside the span is a name on its own
    _reads(monkeypatch, "Corrin's Marine Group", "Marine Group")
    got = _surfaces(run(name, "Pellwater Limited reported results.\n\nCorrin's Marine Group grew, and Marine Group "
                              "serves banks.\n\n"))
    assert {"Corrin", "Marine Group"} <= set(got) and "Corrin's Marine Group" not in got


def test_a_run_past_the_end_of_its_sentence_is_left_alone(monkeypatch):
    # its words are not all in the text the models read
    import kgspin_core.flow.spine_bindings as SB
    real, glued = SB._split_runs_at_named_parts, "Orvik Corporation's Quenby Suite"

    def longer(state, *a):
        (o,) = [o for o in state.get("entity_candidate") if o.attributes["surface"] == glued]
        ((start, end),) = o.attributes["all_spans"]
        o.attributes["all_spans"] = [(start, end + 40)]
        return real(state, *a)
    monkeypatch.setattr(SB, "_split_runs_at_named_parts", longer)
    _reads(monkeypatch, "Orvik Corporation", "Quenby Suite")
    st = run("f", f"Pellwater Limited reported results.\n\nBanks use {glued}.\n\nClinics use other tools.\n\n")
    assert glued in _surfaces(st)


def test_the_main_entity_is_one_name_inside_a_longer_run(monkeypatch):
    _reads(monkeypatch, "Marine Group", "Castrel Corporation")
    st = run("f", "Corrin's Marine Group Corporation reported results.\n\nYesterday Corrin's Marine Group met "
                  "Castrel Corporation.\n\n", main="Corrin's Marine Group Corporation")
    assert not {"Yesterday Corrin", "Corrin"} & set(_surfaces(st))


def test_a_reading_of_words_a_cut_name_no_longer_holds_is_placed_nowhere(monkeypatch):
    """The second sentence writes the cut name in lower case and a model reads it: no candidate stands there, and the
    glued name it spells is gone, so its vote may not land on the removed one."""
    glued = "Orvik Corporation's Quenby Suite"
    _reads(monkeypatch, "Orvik Corporation", "Quenby Suite", glued.lower())
    st = run("f", f"Pellwater Limited reported results.\n\n{glued} serves banks.\n\nThey know "
                  f"{glued.lower()} well.\n\n")
    (ev,) = [e for e in st.signals.events if e.step == "evidence_model_ner" and "placed_by_identity" in e.inputs]
    assert (ev.inputs["placed_by_position"], ev.inputs["placed_by_identity"]) == (2, 0)


# --------------------------------------------------------------------------- a compound keeps its record when it is cut

MAKER = {"larkspan": {"type": "COMPANY", "canonical": "Larkspan Corporation", "id": "m1"}}


def _compounds(policy: str) -> Dict[str, Any]:
    art = _artifact()
    art["ontology"]["effective_lists"]["COMPANY"]["master_data"] = "master/probe@test"
    art["ontology"]["effective_lists"]["COMMERCIAL_OFFERING"]["surface_policy"] = policy
    art["compound_formation"] = {"enabled": True, "predicate": "offers"}
    for cells in art["evidence_weights"].values():
        cells["spacy"] = {"value": 0.9}
    return art


@pytest.mark.parametrize("policy, product, alias", [
    ("core", "Opal Engine", "Larkspan Opal Engine"),
    ("maker_retaining", "Larkspan Opal Engine", "Opal Engine"),
    ("whole", "Larkspan Opal Engine", None),
])
@pytest.mark.parametrize("name", FLOWS)
def test_a_cut_compound_keeps_its_policy_and_its_edge(monkeypatch, name, policy, product, alias):
    """"<Maker> <Product>'s <Part>": discovery cuts at the clitic and then splits the maker off. Fan-out splits the
    maker off first; the cut leaves the same names, the declared policy applied, and the same declared edge."""
    offering = "COMMERCIAL_OFFERING"
    _reads(monkeypatch, "Larkspan Corporation", ("Larkspan Opal Engine", offering), ("Opal Engine", offering),
           ("Quenby Suite", offering))
    text = ("Pellwater Limited reported results.\n\nLarkspan Corporation grew. Larkspan Opal Engine's Quenby Suite "
            "serves banks. Opal Engine grew.\n\n")
    st = run(name, text, artifact=_compounds(policy), master=MAKER)
    got = _surfaces(st)
    assert {product, "Quenby Suite"} <= set(got) and not [s for s in got if "'s" in s]
    o = got[product].attributes
    at = text.index("Larkspan Opal Engine")
    assert [c["span"] for c in o.get("compound_occurrences") or ()] == ([] if alias is None else [[at, at + 20]])
    assert [a for a in o.get("aliases") or ()] == ([] if alias is None else [alias])
    assert o.get("surface_policy") == ("maker_retaining" if policy == "maker_retaining" else None)
    offered = {r["object"]: r.get("formation") for r in st.get("admitted_relationship") if r["predicate"] == "offers"
               and r["subject"].startswith("default:larkspan")}
    assert (f"default:{product.lower()}" in offered) is (alias is not None)
    if name == "f" and alias:                               # on discovery the possessive scan formed it first
        assert offered == {f"default:{product.lower()}": "compound_formation"}


def test_only_the_cut_occurrence_of_a_compound_moves(monkeypatch):
    offering = "COMMERCIAL_OFFERING"
    whole = "Larkspan Opal's Quenby Suite"
    text = (f"Pellwater Limited reported results.\n\n{whole} serves banks.\n\n{whole} grew, and Quenby Suite serves "
            "clinics.\n\n")
    first, second = text.index("Larkspan"), text.rindex("Larkspan")
    _reads(monkeypatch, (whole, offering), ("Quenby Suite", offering))      # named outside it in the second one only
    got = _surfaces(run("f", text, artifact=_compounds("maker_retaining"), master=MAKER))
    spans = {n: [c["span"] for c in got[n].attributes.get("compound_occurrences") or ()] for n in got}
    assert spans[whole] == [[first, first + len(whole)]] and spans["Larkspan Opal"] == [[second, second + 13]]
    assert got["Larkspan Opal"].attributes["aliases"] == ["Opal"]


def test_a_compound_whose_product_is_not_born_goes_to_no_other_name(monkeypatch):
    import kgspin_core.flow.spine_bindings as SB
    offering, real = "COMMERCIAL_OFFERING", SB._detector_birth_refusal
    monkeypatch.setattr(SB, "_detector_birth_refusal", lambda s, w: "common_noun" if s == "Opal Engine" else real(s, w))
    _reads(monkeypatch, ("Opal Engine", offering), ("Quenby Suite", offering))
    got = _surfaces(run("f", "Pellwater Limited reported results.\n\nLarkspan Opal Engine's Quenby Suite serves banks."
                             "\n\n", artifact=_compounds("core"), master=MAKER))
    assert "Opal Engine" not in got and not got["Quenby Suite"].attributes.get("compound_occurrences")


@pytest.mark.parametrize("policy, kept", [("core", False), ("maker_retaining", True), ("whole", True)])
@pytest.mark.parametrize("name", FLOWS)
def test_a_makers_name_that_owns_a_clitic_is_not_cut_at_it(monkeypatch, name, policy, kept):
    # the maker's name is "Marrick's": the clitic is no possessive of "Marrick", and the policy says what is kept
    offering, compound = "COMMERCIAL_OFFERING", "Marrick's Opal Engine"
    _reads(monkeypatch, ("Opal Engine", offering), *([(compound, offering)] if name == "d" else []))
    st = run(name, f"Pellwater Limited reported results.\n\nBanks buy {compound} daily.\n\n",
             artifact=_compounds(policy),
             master={"marrick's": {"type": "COMPANY", "canonical": "Marrick's", "id": "m2"}})
    got = _surfaces(st)
    assert "Marrick" not in got
    assert (compound in got) is kept and ("Opal Engine" in got) is not kept


@pytest.mark.parametrize("name", FLOWS)
def test_a_claimed_run_is_one_name(monkeypatch, name):
    """An embedded-master host is claimed whole (the head is the master's own mention), whatever is read inside it."""
    from tests.flow.test_prd139_embedded_master_flow import artifact
    _reads(monkeypatch, ("Marine Engine", "COMMERCIAL_OFFERING"))
    st = run(name, "Pellwater Limited reported results.\n\nBanks buy Corrin's Marine Engine daily.\n\n",
             artifact=artifact(), master={"corrin marine": {"id": "m3", "type": "COMPANY", "surface": "Corrin Marine",
                                                            "source": "probe", "confidence": 1.0, "common": False}})
    assert {"Corrin's Marine Engine", "Corrin's Marine"} <= set(_surfaces(st)) and "Corrin" not in _surfaces(st)


def test_the_names_of_a_cut_run_take_their_keyword_evidence_at_birth(monkeypatch):
    import kgspin_core.flow.spine_bindings as SB
    asked, real = [], SB._keyword_markers
    monkeypatch.setattr(SB, "_keyword_markers", lambda state, ctx, objects=None: (
        asked.append(None if objects is None else sorted(o.attributes["surface"] for o in objects))
        or real(state, ctx, objects)))
    _reads(monkeypatch, "Orvik Corporation", "Quenby Suite")
    run("f", "Pellwater Limited reported results.\n\nOrvik Corporation's Quenby Suite serves banks.\n\n")
    assert ["Orvik Corporation", "Quenby Suite"] in asked


@pytest.mark.parametrize("why", ("gate", "removed_upstream"))
def test_a_part_that_may_not_be_born_is_withheld(monkeypatch, why):
    import kgspin_core.flow.spine_bindings as SB
    from kgspin_core.algebra import MarkerArray, TypedObject
    if why == "gate":
        monkeypatch.setattr(SB, "_detector_birth_refusal", lambda s, w: "common_noun" if s == "Quenby Suite" else None)
    else:                                       # an earlier step took this identity off the wire
        real = SB._split_runs_at_named_parts
        monkeypatch.setattr(SB, "_split_runs_at_named_parts", lambda state, *a: (state.register(TypedObject(
            object_id="default:quenby suite", markers=MarkerArray(), attributes={"surface": "Quenby Suite"})),
            real(state, *a))[1])
    _reads(monkeypatch, "Orvik Corporation", "Quenby Suite")
    st = run("f", "Pellwater Limited reported results.\n\nOrvik Corporation's Quenby Suite serves banks.\n\n")
    assert "Orvik Corporation" in _surfaces(st) and "Quenby Suite" not in _surfaces(st)


# the shared rule, on the detections of one text
def _part(family, text, surface):
    from kgspin_core.flow.spine_bindings import _AT
    at = text.index(surface)
    return (family, surface, "", 0.0, False, surface, {_AT: (at, at + len(surface))})


RUN = "Orvik's Quenby Suite Limited"


@pytest.mark.parametrize("read, cut", [
    (("Quenby Suite Limited",), True),                      # the rest of the run is read as a name
    (("Orvik", "Quenby Suite"), True),                      # one reading ends at the clitic, another begins after it
    (("Orvik's", "Suite"), True),                           # ... with the clitic in the reading or out of it
    (("Quenby Suite",), False),                             # nothing is read on the left, and the rest is more than it
    (("Orvik",), False),                                    # nothing is read on the right
    (("Orvik", "Limited"), False),                          # a bare legal form is no name
    (("Orvik", "Castrel"), False),                          # the other name stands outside the run
    ((RUN, "Orvik", "Quenby Suite Limited"), False),        # a reading spans the clitic: one name
    (("Orvik's Quenby", "Orvik", "Quenby Suite"), False),
    ((), False),
])
def test_where_two_names_meet_in_a_run(read, cut):
    import kgspin_core.flow.spine_bindings as SB
    text = f"Yesterday {RUN} bought Castrel."
    dets = [_part("proper_run", text, RUN), *(_part("model", text, r) for r in read)]
    out, poss, _coord = SB._split_named_parts(dets, text, (), frozenset({"limited"}), (), ())
    assert [d[1] for d in out if d[0] == "proper_run"] == (["Orvik", "Quenby Suite Limited"] if cut else [RUN])
    assert poss == ([RUN] if cut else [])


def test_a_detection_is_judged_by_what_is_named_outside_it_only():
    import kgspin_core.flow.spine_bindings as SB
    text = f"Yesterday {RUN} bought Castrel."
    dets = [_part("model", text, r) for r in (RUN, "Orvik", "Quenby Suite Limited")]
    assert SB._split_named_parts(dets, text, (), frozenset({"limited"}), (), ()) == (dets, [], [])


@pytest.mark.parametrize("declared", ("Corrin's Group and Marrick Limited",
                                      "CORRIN\u2019S Group and Marrick Limited"))
def test_a_declared_name_is_whole_wherever_a_run_writes_it(declared):
    import kgspin_core.flow.spine_bindings as SB
    names = SB._declared_identities((declared,), frozenset({"limited"}))
    # the clitic after the name is a possessive
    assert SB._kept_names("Yesterday Corrin's Group and Marrick's", names, 5) == [(15, 41)]
    text = "Yesterday Corrin's Group and Marrick Limited grew."
    run_ = _part("proper_run", text, text[:-6])
    run_[6][SB._KEPT_AT] = SB._kept_names(run_[1], names, 0)
    read = [_part("model", text, r) for r in ("Corrin's Group", "Group and Marrick Limited", "Marrick Limited")]
    out = SB._split_named_parts([run_, *read], text, ("and",), frozenset({"limited"}), (), (declared,))[0]
    assert out[0] == run_
    # ... and no name declared: the connector and the clitic are judged by the readings
    out = SB._split_named_parts([run_, *read[:1], read[2]], text, ("and",), frozenset({"limited"}), (),
                                ("Corrin's Group",))[0]
    assert out[0] == run_


def test_a_makers_name_a_split_kept_is_cut_at_neither_a_clitic_nor_a_connector():
    import kgspin_core.flow.spine_bindings as SB
    text = "Corrin's Trading and Dorrin Opal Limited's Quenby Suite grew."
    run_ = _part("proper_run", text, text[:-6])
    read = [_part("model", text, r) for r in ("Corrin", "Corrin's Trading", "Quenby Suite", "Corrin's Trading")]
    args = (text, ("and",), frozenset({"limited"}), (), ())
    led = (*run_[:6], {**run_[6], SB._KEPT_AT: [(0, 27)]})                    # the maker: "Corrin's Trading and Dorrin"
    parts = [d for d in SB._split_named_parts([led, *read], *args)[0] if d[0] == "proper_run"]
    assert [d[1] for d in parts] == ["Corrin's Trading and Dorrin Opal Limited", "Quenby Suite"]
    again = [d for d in SB._split_named_parts([*parts, *read], *args)[0] if d[0] == "proper_run"]
    assert [d[1] for d in again] == [d[1] for d in parts]
    parts = [(*d[:6], {SB._AT: d[6][SB._AT]}) for d in parts]                                   # no such name: cut
    again = [d for d in SB._split_named_parts([*parts, *read], *args)[0] if d[0] == "proper_run"]
    assert [d[1] for d in again] == ["Corrin's Trading", "Dorrin Opal Limited", "Quenby Suite"]


def test_a_run_never_names_a_part_of_another():
    import kgspin_core.flow.spine_bindings as SB
    text = "Orvik's Quenby Suite serves banks. Quenby Suite grew."
    det = _part("proper_run", text, "Orvik's Quenby Suite")
    other = ("proper_run", "Quenby Suite", "", 0.0, False, "Quenby Suite", {SB._AT: (35, 47)})
    readings = SB._Readings([det, other], frozenset())
    assert readings.places == {} and not readings.named_outside("quenby suite", det[6][SB._AT])


def test_an_unplaced_reading_names_a_part_and_one_inside_the_span_does_not():
    import kgspin_core.flow.spine_bindings as SB
    text = "Orvik's Quenby Suite serves banks. Quenby Suite grew."
    inside, outside = _part("model", text, "Quenby Suite"), (35, 47)
    named = lambda *d: SB._Readings(d, frozenset()).named_outside("quenby suite", (0, 20))      # noqa: E731
    assert not named(inside) and named((*inside[:6], {SB._AT: outside})) and named((*inside[:6], {}))
    assert SB._Readings((inside,), frozenset()).named_outside("quenby suite", None)


# --------------------------------------------------------------------------- how an apostrophe is typed changes nothing

@pytest.fixture
def straight_reader(monkeypatch):
    """A model that reads the names around a possessive only where its apostrophe is the straight one, as the trained
    models do on many sentences; everything else about it is the declared model's."""
    import re

    from kgspin_core.execution import ner_models as NM
    load, asked = NM._REGISTRY.load, []

    class Reader:
        def __init__(self, nlp):
            self._nlp = nlp

        def __getattr__(self, item):
            return getattr(self._nlp, item)

        def __call__(self, text, **kw):
            asked.append(text)
            doc = self._nlp(text, **kw)
            spans = [doc.char_span(*m.span(k), label="ORG") for m in re.finditer(
                r"(\w+ \w+(?:'s|(?<=s)')) (Opal Engine|Quenby Suite)", text) for k in (1, 2)]
            doc.ents = [sp for sp in spans if sp is not None]
            return doc

        def pipe(self, texts, **kw):
            kw.pop("batch_size", None)
            return [self(t, **kw) for t in texts]
    monkeypatch.setattr(NM._REGISTRY, "load", lambda entry: Reader(load(entry)))
    return asked


@pytest.mark.parametrize("apostrophe", ("'", "\u2019"), ids=("straight", "curly"))
@pytest.mark.parametrize("possessor", ("Orvik Corporation{a}s", "Brisk Holdings{a}"), ids=("singular", "plural"))
@pytest.mark.parametrize("name", FLOWS)
def test_a_possessive_is_read_alike_whichever_apostrophe_it_is_written_with(straight_reader, name, possessor,
                                                                            apostrophe):
    from kgspin_core.execution.ner.spacy import collect_label_spans
    written = possessor.format(a=apostrophe)
    text = f"Pellwater Limited reported results.\n\n{written} Opal Engine serves banks.\n\n"
    with collect_label_spans() as hits:
        st = run(name, text)
    assert {h["text"] for h in hits} == {written, "Opal Engine"}                # a reading, as the text writes it
    got = {s: [text[a:b] for a, b in o.attributes["all_spans"]] for s, o in _surfaces(st).items()}
    maker = written.rstrip("s" if written.endswith("s") else "").rstrip(apostrophe)
    assert got[maker] == [maker] and got["Opal Engine"] == ["Opal Engine"]
    assert not [s for s in got if apostrophe in s]
    assert straight_reader and not [t for t in straight_reader if "\u2019" in t]      # every reading, the parse too


@pytest.mark.parametrize("name", FLOWS)
def test_a_plural_possessive_that_is_one_name_stays_whole(monkeypatch, name):
    _reads(monkeypatch, "Farmers' Bank Corporation", "Bank Corporation", "Castrel Corporation")
    got = _surfaces(run(name, "Pellwater Limited reported results.\n\nFarmers' Bank Corporation serves Castrel "
                              "Corporation.\n\n"))
    assert "Farmers' Bank Corporation" in got and "Farmers" not in got


# --------------------------------------------------------------------------- where a part stands, what judging costs

@pytest.mark.parametrize("written, names", [
    ("Orvik Bank's Orvik", ("Orvik Bank", "Orvik")),
    ("Orvik Suite Limited and Orvik Suite", None),                    # the last word is no legal form: not judged
    ("Orvik Limited and Marrick Orvik Limited", ("Orvik Limited", "Marrick Orvik Limited")),
    ("Quenby Limited and Quenby Limited", ("Quenby Limited", "Quenby Limited")),
])
@pytest.mark.parametrize("family", ("proper_run", "model"))
def test_a_part_stands_where_it_was_cut(family, written, names):
    import kgspin_core.flow.spine_bindings as SB
    text = f"Yesterday {written} grew, says Orvik."
    read = [("model", "Orvik", "", 0.0, False, "Orvik", {SB._AT: (text.rindex("Orvik"), text.rindex("Orvik") + 5)}),
            _part("model", text, "Orvik Bank" if "Bank" in written else "Orvik")]
    out = SB._split_named_parts([_part(family, text, written), *read], text, ("and",), frozenset({"limited"}), (), ())
    parts = [d for d in out[0] if d[6].get("split_from")]
    assert tuple(d[1] for d in parts) == (names or ())
    assert [text[slice(*d[6][SB._AT])] for d in parts] == [d[1] for d in parts]
    ends = [d[6][SB._AT] for d in parts]
    assert ends == sorted(ends) and all(a[1] <= b[0] for a, b in zip(ends, ends[1:]))


def test_two_products_of_one_name_each_stand_at_their_own_words(monkeypatch):
    _reads(monkeypatch, "Orvik Corporation", "Castrel Corporation", "Cloud Suite")
    text = ("Pellwater Limited reported results.\n\nOrvik Corporation's Cloud Suite and Castrel Corporation's Cloud "
            "Suite serve banks.\n\n")
    got = _surfaces(run("f", text))
    assert [a for a, _b in got["Cloud Suite"].attributes["all_spans"]] == [
        text.index("Cloud Suite"), text.rindex("Cloud Suite")]


def test_a_run_inside_a_run_already_cut_stands_as_the_same_names(monkeypatch):
    """The text's shorter runs are born beside the long one that holds them; what is cut is cut once."""
    import kgspin_core.flow.spine_bindings as SB
    carry, first = SB._carry_maker_split, {}

    def recorded(run_, name, *a):
        first[run_.attributes["surface"]] = name.attributes["surface"]
        return carry(run_, name, *a)
    monkeypatch.setattr(SB, "_carry_maker_split", recorded)
    _reads(monkeypatch, "Orvik Corporation", "Quenby Suite", "Castrel Corporation", "Opal Engine")
    inner = "Castrel Corporation's Opal Engine"
    text = f"Pellwater Limited reported results.\n\nOrvik Corporation's Quenby Suite and {inner} serve banks.\n\n"
    got = _surfaces(run("f", text))
    assert first == {f"Orvik Corporation's Quenby Suite and {inner}": "Orvik Corporation", inner: "Castrel Corporation"}
    for name in ("Orvik Corporation", "Quenby Suite", "Castrel Corporation", "Opal Engine"):
        assert got[name].attributes["all_spans"] == [(text.index(name), text.index(name) + len(name))]


def test_a_run_that_is_a_part_of_another_goes_on_as_its_first_name(monkeypatch):
    import kgspin_core.flow.spine_bindings as SB
    carry, first = SB._carry_maker_split, {}
    monkeypatch.setattr(SB, "_carry_maker_split", lambda run_, name, *a: (
        first.update({run_.attributes["surface"]: name.attributes["surface"]}), carry(run_, name, *a))[1])
    inner = "Castrel Corporation's Quenby Corporation"
    # the connector is cut first: only then is "Quenby Corporation" written outside the rest
    _reads(monkeypatch, "Quenby Corporation", "Quenby Corporation Suite", inner)
    run("f", f"Pellwater Limited reported results.\n\nQuenby Corporation Suite and {inner} serve banks.\n\n")
    assert first == {f"Quenby Corporation Suite and {inner}": "Quenby Corporation Suite", inner: "Castrel Corporation"}


def test_the_main_entity_is_kept_whole_in_a_run_inside_a_run(monkeypatch):
    name = "Corrin's Marine Group Corporation"
    _reads(monkeypatch, "Orvik Corporation", "Quenby Suite", "Corrin", "Marine Group Corporation")
    got = _surfaces(run("f", f"{name} reported results.\n\nOrvik Corporation's Quenby Suite and {name} serve "
                             "banks.\n\n", main=name))
    assert name in got and "Orvik Corporation" in got and "Marine Group Corporation" not in got


def test_a_declarations_legal_forms_are_read_once(monkeypatch):
    """A pack declares thousands of them, and every surface of every pair of a sentence is completed by them."""
    from types import SimpleNamespace

    from kgspin_core.surface import bounds
    fold, folds, spent = bounds.fold, [], []
    monkeypatch.setattr(bounds, "fold", lambda *a, **kw: (folds.append(a), fold(*a, **kw))[1])
    index = SimpleNamespace(tokens=[SimpleNamespace(text=t) for t in ("Orvik", "Quenby", "Form")])
    for n in (50, 50, 51):
        folds.clear()
        made = bounds.SpanBounds(index, {}, bounds.BoundsPolicy(designators=tuple(f"Quenby{i} Form" for i in range(n))))
        spent.append(len(folds))
        assert len(made._designators) == n
    assert spent[1] == len(index.tokens) and spent[0] >= 100 and spent[2] >= 100


def _names(n):
    first, second = ("Bra", "Cor", "Del", "Fen", "Gar", "Hol", "Jun", "Kel"), (
        "dan", "fex", "gil", "hod", "jin", "kam", "lun", "mox", "nib", "pod", "quin", "rus", "sov", "tev", "vux", "wim",
        "xan", "yel", "zor", "bik")
    return [a + b for a in first for b in second][:n]


def _glued(n):
    names = _names(2 * n)
    pairs = [(f"{a} Corporation", f"{b} Suite") for a, b in zip(names[::2], names[1::2])]
    return " and ".join(f"{m}'s {p}" for m, p in pairs), [x for pair in pairs for x in pair]


@pytest.mark.parametrize("long", [
    _glued,
    lambda n: (_glued(n)[0].replace(" and ", ", "), _glued(n)[0].split(" and ")),       # each read as one name
    lambda n: (" ".join(_names(4 * n)), _names(4 * n)[:1]),
], ids=("glued", "listed", "plain"))
def test_the_work_of_naming_grows_with_the_sentence(monkeypatch, long):
    """Counted in names keyed and readings looked at, never in seconds: twice the sentence, about twice the work."""
    import kgspin_core.flow.spine_bindings as SB
    real, normalize, steps = SB._split_runs_at_named_parts, SB._normalize, [0]

    def counting(surface):
        steps[0] += 1
        return normalize(surface)

    def split(*a):
        steps[0] = 0
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(SB, "_normalize", counting)
            return real(*a)
    monkeypatch.setattr(SB, "_split_runs_at_named_parts", split)
    spent = []
    for n in (10, 20, 40):
        written, read = long(n)
        _reads(monkeypatch, *read)
        run("f", f"Pellwater Limited reported results.\n\n{written} serve banks.\n\n")
        spent.append(steps[0])
    assert 0 < spent[0] <= 400 and spent[1] <= 2.2 * spent[0] and spent[2] <= 2.2 * spent[1], spent


# --------------------------------------------------------------------------- one declaration, one reading

#: a noun anchor: the possessor is the parent (`formation.possessor_seat: object`), the copula's complement the child
NOUN_ANCHOR = "Pellwater Limited reported results.\n\nOrvik Corporation's wholly owned subsidiary is Castrel Corporation.\n\n"
#: no possessive: only position speaks, and it is too weak for the anchor floor on either flow
POSITION_ONLY = "Pellwater Limited reported results.\n\nOrvik Corporation subsidiaries include Castrel Corporation.\n\n"


def _seat_choice_events(st, step):
    return [e for e in st.signals.events if e.step == step and e.mechanism == "seat_choice"
            and e.inputs.get("predicate") == "is_subsidiary_of"]


def _floor_refusals(st):
    return sorted((e.inputs["subject"], e.inputs["object"], e.inputs["confidence"]) for e in st.signals.events
                  if e.mechanism == "rel_confidence_floor" and e.outcome == "refused" and "subject" in e.inputs
                  and e.inputs.get("predicate") == "is_subsidiary_of")


@pytest.fixture(scope="module")
def noun_anchor():
    return run("f", NOUN_ANCHOR)


def test_a_noun_anchor_seats_the_possessor_as_parent_on_fan_out(noun_anchor):
    # reading order alone seated the possessor as the child: orvik -> castrel
    assert (CASTREL, ORVIK) in rels(noun_anchor)
    assert (ORVIK, CASTREL) not in rels(noun_anchor)


def test_the_fan_out_pair_is_the_weighted_choice_and_carries_its_confidence(noun_anchor):
    ev = _seat_choice_events(noun_anchor, "bind_relationships")
    assert len(ev) == 1 and ev[0].outcome == "applied" and ev[0].inputs["site"] == "fan_out_binder"
    rec = ev[0].inputs["seat_choice"]
    orvik = next(c for c in rec["candidates"] if c["key"].startswith(ORVIK))
    assert {t["signal"] for t in orvik["contributors"]["object"]} >= {"possessive", "anchor_possessor"}
    best = max(rec["pairs"], key=lambda p: p["confidence"])
    edge = next(r for r in noun_anchor.get("admitted_relationship") if (r["subject"], r["object"]) == (CASTREL, ORVIK))
    assert best["subject"].startswith(CASTREL) and edge["confidence"] == best["confidence"]


def test_position_alone_forms_the_same_pair_at_the_same_confidence_on_both_flows():
    # no possessive, no frame: position is the one orienting signal; the pair it forms is too weak for the floor,
    # on fan-out exactly as on discovery (before, fan-out bound it at the anchor's signal strength and admitted it)
    got = {name: run(name, POSITION_ONLY) for name in FLOWS}
    assert _floor_refusals(got["f"]) == _floor_refusals(got["d"]) != []
    for name in FLOWS:
        assert (ORVIK, CASTREL) not in rels(got[name]), name


NO_PAIR = "Pellwater Limited reported results.\n\nOrvik Corporation's subsidiaries include Castrel Corporation.\n\n"


def test_no_weighted_pair_forms_no_edge_on_either_flow():
    # the possessive votes Orvik Corporation into the object seat, and nothing votes Castrel Corporation into the
    # subject seat: the weighted choice forms no pair, so no anchor edge forms, on fan-out as on discovery (before,
    # fan-out fell back to reading order and bound Orvik Corporation -> Castrel Corporation)
    got = {name: run(name, NO_PAIR) for name in FLOWS}
    assert [e.outcome for e in _seat_choice_events(got["f"], "bind_relationships")] == ["no_op"]
    for name in FLOWS:
        assert rels(got[name]) == [], name


ONE_SIDE = ("Pellwater Limited reported results.\n\nCastrel Corporation, Orvik Corporation's wholly owned subsidiary, "
            "grew.\n\n")


def test_a_pair_on_one_side_of_the_anchor_is_seated_by_the_weighted_choice():
    # both names stand before the anchor
    st = run("f", ONE_SIDE)
    assert rels(st) == [(CASTREL, ORVIK)]
    (ev,) = _seat_choice_events(st, "bind_relationships")
    edge = next(r for r in st.get("admitted_relationship") if r["predicate"] == "is_subsidiary_of")
    assert edge["confidence"] == max(p["confidence"] for p in ev.inputs["seat_choice"]["pairs"])


def test_the_main_entity_is_an_ordinary_candidate_of_the_weighted_choice():
    # Pellwater Limited is the run's main entity; the sentence says it is the child
    st = run("f", "Castrel Corporation's wholly owned subsidiary is Pellwater Limited.\n\n")
    assert _seat_choice_events(st, "bind_relationships")
    assert rels(st) == [("default:pellwater limited", CASTREL)]


@pytest.mark.parametrize("main", ("Pell Corporation", "Pellwater Maritime Holdings Corporation"))
def test_a_written_self_reference_keeps_its_signals_whatever_the_registrants_name_length(main):
    """"Our" stands at its own three letters. Read at the length of the registrant's name, it covered the words after
    it (the cue among them), and its possessive reading was lost for a long name only."""
    st = run("f", f"{main} reported results.\n\nOur wholly owned subsidiary is Castrel Corporation.\n\n", main=main)
    parent = f"default:{main.lower()}"
    (ev,) = _seat_choice_events(st, "bind_relationships")
    ours = next(c for c in ev.inputs["seat_choice"]["candidates"] if c["key"].startswith(parent))
    assert ours["span"][1] - ours["span"][0] == 3 and ours["self_reference"]["token"].lower() == "our"
    assert {t["signal"] for t in ours["contributors"]["object"]} >= {"possessive", "anchor_possessor"}
    assert rels(st) == [(CASTREL, parent)]


def test_the_seated_endpoint_is_the_mention_as_written(monkeypatch):
    """The choice reads "Our" as the registrant and hands the binder the mention itself, at its own place."""
    import kgspin_core.flow.spine_bindings as SB
    pick, got = SB._seat_pair_pick, []
    monkeypatch.setattr(SB, "_seat_pair_pick", lambda *a, **kw: got.append(pick(*a, **kw)) or got[-1])
    run("f", "Pell Corporation reported results.\n\nOur wholly owned subsidiary is Castrel Corporation.\n\n",
        main="Pell Corporation")
    (_child, parent, _others, _pairs) = next(g for g in got if g is not None)
    assert str(parent.attributes["surface"]).lower() == "our"


# --------------------------------------------------------------------------- a list member is judged on its own pair

DARVALE = "default:darvale corporation"
LISTED = ("Pellwater Limited reported results.\n\nOrvik Corporation's acquisition of Castrel Corporation, Darvale "
          "Corporation and Ferrow Corporation closed.\n\n")


def _listing(floor: float) -> Dict[str, Any]:
    art = _artifact()
    rel = _predicate("One company gains control of another.", "COMPANY", "acquired", kind="standard",
                     anchors=("acquisition",), formation=_formation(possessor_seat="subject", enumeration="enabled"))
    rel["confidence_floor"] = {"anchor": floor, "cue_claim": 0.9, "model_proposal": 0.9,
                               "construction": floor, "agentic_proposal": 0.9}
    rel["seat_choice"] = {"anchor_attachment_seat": "object", "anchor_possessor_seat": "subject"}
    art["relationships"]["acquired"] = rel
    return art


def test_every_list_member_carries_its_own_pairs_confidence():
    st = run("f", LISTED, artifact=_listing(0.0))
    (ev,) = [e for e in st.signals.events if e.mechanism == "seat_choice" and e.step == "bind_relationships"
             and e.inputs.get("predicate") == "acquired"]
    pairs = {(p["subject"].split("@")[0], p["object"].split("@")[0]): p["confidence"]
             for p in ev.inputs["seat_choice"]["pairs"]}
    edges = {(r["subject"], r["object"]): r["confidence"] for r in st.get("admitted_relationship")
             if r["predicate"] == "acquired"}
    assert set(edges) >= {(ORVIK, CASTREL), (ORVIK, DARVALE)}
    assert all(edges[k] == pairs[k] for k in edges)


def test_no_member_passes_a_floor_its_own_pair_is_below():
    # every pair of the hit is below 0.99; a member at the flat signal strength was judged apart from its evidence
    st = run("f", LISTED, artifact=_listing(0.99))
    refused = {(e.inputs["subject"], e.inputs["object"]): e.inputs["confidence"] for e in st.signals.events
               if e.mechanism == "rel_confidence_floor" and e.outcome == "refused" and "subject" in e.inputs}
    assert {(ORVIK, CASTREL), (ORVIK, DARVALE)} <= set(refused) and 0.3 not in refused.values()
    assert not rels(st, "acquired")


def test_a_member_the_choice_formed_no_pair_with_forms_no_edge(monkeypatch):
    import kgspin_core.flow.spine_bindings as SB
    pick = SB._seat_pair_pick

    def without_darvale(*a, **kw):
        got = pick(*a, **kw)
        return got if got is None else (*got[:3], {k: v for k, v in got[3].items() if DARVALE not in k})
    monkeypatch.setattr(SB, "_seat_pair_pick", without_darvale)
    st = run("f", LISTED, artifact=_listing(0.0))
    assert (ORVIK, CASTREL) in rels(st, "acquired") and (ORVIK, DARVALE) not in rels(st, "acquired")
    assert [e for e in st.signals.events if e.inputs.get("reason_code") == "seat_choice_no_pair"
            and e.inputs.get("object") == DARVALE]


def _rivals(floor: float = 0.0, co_member: float = 0.5) -> Dict[str, Any]:
    art = _artifact()
    rel = _predicate("Two companies are rivals; every member of a list of rivals is a rival of every other.", "COMPANY",
                     "competes with", kind="standard", anchors=("competitors include",), symmetric=True, role=None,
                     formation=_formation(enumeration="enabled", co_member_pairs={"COMPANY": "cross"}))
    rel["direction"] = "undirected"
    rel["confidence_floor"] = {"anchor": floor, "cue_claim": 0.9, "model_proposal": 0.9,
                               "construction": floor, "agentic_proposal": 0.9}
    rel["seat_choice"] = {"anchor_attachment_seat": "either", "anchor_complement_seat": "either",
                          "anchor_possessor_seat": "either", "weights": {"co_member": {"value": co_member}}}
    art["relationships"]["competes_with"] = rel
    return art


@pytest.mark.parametrize("name", FLOWS)
def test_every_pair_the_choice_formed_is_an_edge(name):
    """The list's members pair with each other more strongly than with the name outside the list; that pair does not
    stand for the others."""
    st = run(name, "Orvik Corporation reported results.\n\nOrvik Corporation's competitors include Castrel Corporation "
                   "and Darvale Corporation.\n\n", main="Orvik Corporation", artifact=_rivals())
    assert {frozenset(p) for p in rels(st, "competes_with")} == {
        frozenset(p) for p in ((ORVIK, CASTREL), (ORVIK, DARVALE), (CASTREL, DARVALE))}
    assert len(rels(st, "competes_with")) == 3                                  # an undirected pair is one edge


@pytest.mark.parametrize("co_member, assertions", ((0.5, 3), (0.0, 2)),
                         ids=("a_pair_of_the_list_is_strongest", "one_with_the_outside_is"))
def test_a_pair_is_asserted_once(co_member, assertions):
    """Neither its other order nor the pair the list walk already formed is a second assertion of it."""
    st = run("f", "Orvik Corporation reported results.\n\nOrvik Corporation's competitors include Castrel Corporation "
                  "and Darvale Corporation.\n\n", main="Orvik Corporation", artifact=_rivals(co_member=co_member))
    bound = [e for e in st.signals.events if e.step == "bind_relationships" and e.mechanism == "rel_endpoint_binding"
             and e.inputs.get("predicate") == "competes_with"]
    assert [e.outcome for e in bound] == ["applied"] * assertions
    assert [r["support"] for r in st.get("relationship_candidate")] == [1, 1, 1]


def test_a_pair_of_the_choice_is_judged_at_its_own_confidence():
    text = ("Orvik Corporation reported results.\n\nOrvik Corporation's competitors include Castrel Corporation and "
            "Darvale Corporation.\n\n")
    st = run("f", text, main="Orvik Corporation", artifact=_rivals())
    got = {frozenset((r["subject"], r["object"])): r["confidence"] for r in st.get("admitted_relationship")
           if r["predicate"] == "competes_with"}
    listed = got[frozenset((CASTREL, DARVALE))]
    assert listed == max(got.values()) and sorted(got.values())[1] < listed
    st = run("f", text, main="Orvik Corporation", artifact=_rivals(floor=listed))
    assert {frozenset(p) for p in rels(st, "competes_with")} == {frozenset((CASTREL, DARVALE))}


@pytest.mark.parametrize("name", FLOWS)
def test_one_rival_is_seated_as_the_members_of_a_list_are(name):
    """The possessor speaks for either side of an undirected pair; it holds one, and is no rival of the name on the
    other."""
    st = run(name, "Orvik Corporation reported results.\n\nOrvik Corporation's competitors include Castrel "
                   "Corporation.\n\n", main="Orvik Corporation", artifact=_rivals(floor=0.3))
    assert rels(st, "competes_with") in ([(ORVIK, CASTREL)], [(CASTREL, ORVIK)])


def test_a_pair_of_the_choice_with_a_seat_below_its_declared_floor_is_no_edge(monkeypatch):
    """The strongest pair clears the seeding floor of both seats; that does not admit the pairs beside it."""
    import kgspin_core.flow.spine_bindings as SB
    art = _rivals()
    art["relationships"]["competes_with"]["seat_prior_seeding_floor"] = {"subject": 0.1, "object": 0.1}
    text = ("Orvik Corporation reported results.\n\nOrvik Corporation's competitors include Castrel Corporation and "
            "Darvale Corporation.\n\n")
    assert len(rels(run("f", text, main="Orvik Corporation", artifact=art), "competes_with")) == 3
    mass = SB._agreeing_seat_mass
    monkeypatch.setattr(SB, "_agreeing_seat_mass",
                        lambda o, *a, **kw: 0.0 if SB.identity_of(o) == ORVIK else mass(o, *a, **kw))
    st = run("f", text, main="Orvik Corporation", artifact=art)
    assert {frozenset(p) for p in rels(st, "competes_with")} == {frozenset((CASTREL, DARVALE))}
    # the object's floor alone: a name that may be seated as the subject is no object
    art["relationships"]["competes_with"]["seat_prior_seeding_floor"] = {"subject": 0.1, "object": 0.5}
    monkeypatch.setattr(SB, "_agreeing_seat_mass",
                        lambda o, *a, **kw: 0.2 if SB.identity_of(o) == CASTREL else 1.0)
    st = run("f", text, main="Orvik Corporation", artifact=art)
    assert {frozenset(p) for p in rels(st, "competes_with")} == {frozenset((CASTREL, DARVALE)),
                                                                 frozenset((ORVIK, DARVALE))}


# --------------------------------------------------------------------------- the inputs discovery's trigger passes

def test_the_binder_passes_the_choice_what_discovery_passes(monkeypatch):
    """Independent-evidence selection (``bundle``), what speaks against a subject seat, the written token, and the
    unwritten filer all reach the fan-out choice."""
    import kgspin_core.flow.spine_bindings as SB
    seen: list = []
    real, filer = SB._seat_candidates, SB._add_unwritten_filer
    monkeypatch.setattr(SB, "_seat_candidates", lambda occ, **kw: seen.append(kw) or real(occ, **kw))
    fillers: list = []
    monkeypatch.setattr(SB, "_add_unwritten_filer", lambda *a, **kw: fillers.append(kw) or filer(*a, **kw))
    run("f", "Pellwater Corporation reported results.\n\n" + NOUN_ANCHOR.split("\n\n")[1] + "\n\n",
        main="Pellwater Corporation")
    assert seen and all(kw["bundle"] is not None and kw["written"] is not None and kw["self_ref"] is not None
                        and kw["negatives"] is not None and kw["open_unsettled"] for kw in seen)
    assert fillers and fillers[0]["filer"].object_id == "default:pellwater corporation"


def test_a_candidate_the_subject_gate_speaks_against_carries_it_on_both_flows():
    # a segment of the registrant's own name before the cue: the gate votes against its subject seat
    art = _artifact()
    art["relationships"]["is_subsidiary_of"]["formation"]["subject_gate"] = "enabled"
    art["relationship_defaults"]["seat_choice"]["weights"]["subject_gate"] = {"value": 0.7}
    text = ("Pellwater Marine Corporation reported results.\n\nMarine Corporation subsidiaries include Castrel "
            "Corporation.\n\n")
    for name, step in (("f", "bind_relationships"), ("d", "extract_relationships_trigger")):
        st = run(name, text, main="Pellwater Marine Corporation", artifact=art)
        (ev,) = _seat_choice_events(st, step)
        seg = next(c for c in ev.inputs["seat_choice"]["candidates"] if c["key"].startswith("default:marine corp"))
        assert "subject_gate" in {t["signal"] for t in seg["contributors"]["subject"]}, name


def test_the_strongest_pair_is_seated(monkeypatch):
    """Among the weighted choice's pairs, the one with the strongest confidence takes the seats, at its confidence."""
    import kgspin_core.flow.spine_bindings as SB
    from kgspin_core.algebra.markers import MarkerArray
    from kgspin_core.algebra.objects import TypedObject
    from kgspin_core.execution import _seat_choice as SC

    objs = [TypedObject(object_id=f"default:{n}", markers=MarkerArray(), attributes={"surface": n.title()})
            for n in ("alda", "brenn", "corse")]
    cands = [SC.SeatCandidate(f"{o.object_id}@{i * 10}", o, i * 10, i * 10 + 5) for i, o in enumerate(objs)]
    pairs = [SC.SeatPair(cands[0], cands[1], 0.2, {}), SC.SeatPair(cands[2], cands[1], 0.6, {}),
             SC.SeatPair(cands[1], cands[0], 0.4, {})]
    monkeypatch.setattr(SB, "_seat_spec_of", lambda b, p: type("S", (), {"list_member_seat": "object"})())
    monkeypatch.setattr(SB, "_seat_candidates", lambda occ, **kw: (cands, set(), set()))
    monkeypatch.setattr(SB, "_seat_decl", lambda b, p: {"dominance": {}, "undirected": False})
    monkeypatch.setattr(SB, "_formation_enabled", lambda *a: False)
    monkeypatch.setattr(SB, "_subject_seat_negatives", lambda *a, **kw: {})
    monkeypatch.setattr(SB, "_self_reference_regex", lambda b: None)
    monkeypatch.setattr(SB, "_detected_lists", lambda *a, **kw: [])
    monkeypatch.setattr(SB, "_hit_pair_signals", lambda *a, **kw: None)
    monkeypatch.setattr(SB, "_mark", lambda *a, **kw: None)
    monkeypatch.setattr(SC, "all_pairs", lambda *a, **kw: (pairs, {}))
    hit = type("H", (), {"predicate": "is_subsidiary_of", "anchor_start": 6, "anchor_end": 9, "sentence_index": 0})()
    got = SB._seat_pair_pick(None, None, hit, bundle=object(), sent={"start": 0, "end": 40, "text": "x" * 40},
                             pool=[(1.0, c.start, c.obj) for c in cands], canonical={}, subj_types=set(),
                             obj_types=set(), anchor_at=6, parse=None)
    assert got[:3] == (objs[2], objs[1], [(objs[1], objs[0]), (objs[0], objs[1])])      # the rest, strongest first
    assert got[3] == {("default:alda", "default:brenn"): 0.2, ("default:corse", "default:brenn"): 0.6,
                      ("default:brenn", "default:alda"): 0.4}


def test_no_pair_is_a_refusal_not_a_fallback(monkeypatch):
    """An armed weighted choice that forms no pair returns the refusal, never None (which would fall back to
    reading order)."""
    import kgspin_core.flow.spine_bindings as SB
    from kgspin_core.algebra.markers import MarkerArray
    from kgspin_core.algebra.objects import TypedObject
    from kgspin_core.execution import _seat_choice as SC

    objs = [TypedObject(object_id=f"default:{n}", markers=MarkerArray(), attributes={"surface": n.title()})
            for n in ("alda", "brenn")]
    cands = [SC.SeatCandidate(f"{o.object_id}@{i * 10}", o, i * 10, i * 10 + 5) for i, o in enumerate(objs)]
    monkeypatch.setattr(SB, "_seat_spec_of", lambda b, p: type("S", (), {"list_member_seat": "object"})())
    monkeypatch.setattr(SB, "_seat_candidates", lambda occ, **kw: (cands, set(), set()))
    monkeypatch.setattr(SB, "_seat_decl", lambda b, p: {"dominance": {}, "undirected": False})
    monkeypatch.setattr(SB, "_formation_enabled", lambda *a: False)
    monkeypatch.setattr(SB, "_subject_seat_negatives", lambda *a, **kw: {})
    monkeypatch.setattr(SB, "_self_reference_regex", lambda b: None)
    monkeypatch.setattr(SB, "_detected_lists", lambda *a, **kw: [])
    monkeypatch.setattr(SB, "_hit_pair_signals", lambda *a, **kw: None)
    monkeypatch.setattr(SB, "_mark", lambda *a, **kw: None)
    monkeypatch.setattr(SC, "all_pairs", lambda *a, **kw: ([], {}))
    hit = type("H", (), {"predicate": "is_subsidiary_of", "anchor_start": 6, "anchor_end": 9, "sentence_index": 0})()
    got = SB._seat_pair_pick(None, None, hit, bundle=object(), sent={"start": 0, "end": 40, "text": "x" * 40},
                             pool=[(1.0, c.start, c.obj) for c in cands], canonical={}, subj_types=set(),
                             obj_types=set(), anchor_at=6, parse=None)
    assert got == (None, None, [], {})


def test_the_binder_records_why_no_pair_was_seated(monkeypatch):
    import kgspin_core.flow.spine_bindings as SB
    from kgspin_core.algebra.markers import MarkerArray
    from kgspin_core.algebra.objects import TypedObject

    scope = [(i * 10, TypedObject(object_id=f"default:{n}", markers=MarkerArray(), attributes={"surface": n.title()}))
             for i, n in enumerate(("alda", "brenn"))]
    monkeypatch.setattr(SB, "_eligible", lambda sc, types, canonical: [(1.0, p, o) for p, o in sc])
    monkeypatch.setattr(SB, "_seat_prior_seeding_floor", lambda b, p: {})
    monkeypatch.setattr(SB, "_seat_pair_pick", lambda *a, **kw: (None, None, 0.0, {}))
    hit = type("H", (), {"predicate": "is_subsidiary_of", "anchor_start": 6, "anchor_end": 9, "sentence_index": 0})()
    trace, conf = {}, {}
    got = SB._seat_endpoints(None, None, hit, scope, 6, {"subject_types": ("COMPANY",), "object_types": ("COMPANY",)},
                             None, {}, [], None, [], trace=trace, bundle=object(), sent={"start": 0, "end": 40},
                             seat_conf=conf)
    assert got == (None, None) and conf == {}
    assert trace["refusal"] == "the weighted seat choice formed no pair"
