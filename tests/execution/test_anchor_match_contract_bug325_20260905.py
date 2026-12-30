"""The anchor matcher must honour the contract its marker records.



A bundle declares COMPANY anchors ``{"tokens": [..., "Co", ...], "position":
"trailing", "surface": "strip"}``; the adornment table defaults them
``match: word_boundary``; the emitted marker recorded exactly that. The code ran
``token.lower() in lowered`` — a substring test — so "Co" typed *consolidated
financial statements*, *commission*, *oncology*, *congress* as COMPANY.

Measured on JNJ/N5a at ``91631cd``: ``anchor:COMPANY:co`` fired on 140
candidates, **138** of which contain "co" only inside a word.

Two defects, and the second is the worse one:

1. the match did not implement ``word_boundary`` or ``position``;
2. the marker copied ``match``/``position`` from the STATIC adornment table, so
   the ledger asserted a contract the mechanism was not keeping. An instrument
   that reports the DECLARED mode regardless of the observed one cannot be used
   to find bugs — and this one was found in spite of it.

Pin (c) is the one that matters most: it re-checks every emitted marker against
the surface, so the instrument can never again contradict the mechanism.
"""

from __future__ import annotations

from tests._fixture_flows import served_fixture_dir  # fixture-roster sweep 2026-09-24

import pytest

from kgspin_core.execution import anchor_match as am
from _native_bundle_double import native_bundle  # noqa: E402  (a real bundle over YAML-shaped content)


# ---------------------------------------------------------------------------
# (a) unit — the boundary and position rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("surface,token,position,expect", [
    # THE case from the bug report and the sprint's acceptance bar.
    ("the consolidated financial statements", "Co", "trailing", False),
    ("commission", "Co", "trailing", False),
    ("oncology", "Co", "trailing", False),
    ("congress", "Co", "trailing", False),
    # ...and the ones it must still catch.
    ("Acme Co", "Co", "trailing", True),
    ("Acme Co.", "Co", "trailing", True),
    ("Johnson & Johnson Co", "Co", "trailing", True),
    ("Microsoft Corporation", "Corporation", "trailing", True),
    # the other short tokens measured, all substring false positives
    ("cisco systems", "Ms", "leading", False),
    ("samsung electronics co ltd", "Ms", "leading", False),
    ("nvidia corporation", "NV", "trailing", False),
    ("unitedhealth group incorporated", "Lt", "leading", False),
    ("the committee of sponsoring organizations", "Miss", "leading", False),
    ("3.0 3.8 International", "NA", "trailing", False),
    # honorifics are LEADING and must still work
    ("Mr. Smith", "Mr", "leading", True),
    ("Dr. Jane Roe", "Dr.", "leading", True),
])
def test_the_boundary_rule(surface, token, position, expect):
    assert am.match_anchor(surface, token, requested_match=am.WORD_BOUNDARY,
                           requested_position=position).matched is expect


def test_a_hyphen_does_not_open_a_token_boundary():
    """The delimiter decision the sprint plan left to this report.

    A hyphen joins a compound into ONE lexical unit. Treating it as a boundary
    would re-admit exactly the false-positive class this fixes — "co-op",
    "co-development", "co-founder" all typing COMPANY — under the name of a fix.
    Corporate suffixes attach as separate whitespace-delimited words.
    """
    assert not am.match_anchor("Co-op Bank", "Co", requested_match=am.WORD_BOUNDARY, requested_position="trailing").matched
    assert not am.match_anchor("co-development agreement", "Co", requested_match=am.WORD_BOUNDARY).matched
    assert am.match_anchor("Acme Co", "Co", requested_match=am.WORD_BOUNDARY, requested_position="trailing").matched


def test_position_is_enforced_not_just_the_boundary():
    """`co` inside "… co ltd" IS at a token boundary but is NOT trailing.

    The entry declares `position: trailing`, so it must not fire — and `ltd`,
    which is trailing, must. This is the declared contract doing real work:
    boundary alone would still accept the interior hit.
    """
    surface = "shanghai auson pharmaceuticals co ltd"
    assert not am.match_anchor(surface, "Co", requested_match=am.WORD_BOUNDARY, requested_position="trailing").matched
    assert am.match_anchor(surface, "Ltd", requested_match=am.WORD_BOUNDARY, requested_position="trailing").matched


def test_a_declared_compositional_match_still_substring_matches():
    """`compositional` is a DECLARED mode and stays reachable. What changed is
    that it must be asked for — it is no longer what `word_boundary` silently
    did."""
    hit = am.match_anchor("consolidated", "Co", requested_match=am.COMPOSITIONAL)
    assert hit.matched and hit.match == am.COMPOSITIONAL
    # ...and it claims NO token position, because a substring has none
    assert hit.position is None and hit.position_enforced is False


def test_adjacent_is_reported_unenforced_never_silently_satisfied():
    """`adjacent` asks where the token sits relative to the entity it adorns —
    a relation in the surrounding TEXT. This matcher is given only the candidate
    surface and cannot decide it.

    The boundary contract is still enforced; the position request is recorded as
    NOT adjudicated. Inventing a semantics and recording it as the declared one
    would be worse than the defect this sprint fixes.
    """
    hit = am.match_anchor("chief executive officer", "chief executive officer",
                          requested_match=am.WORD_BOUNDARY, requested_position=am.ADJACENT)
    assert hit.matched
    assert hit.position_enforced is False
    assert "adjacent" in hit.position_note


def test_a_multi_word_token_is_held_to_the_same_boundary_rule():
    assert am.match_anchor("chief executive officer", "chief executive officer", requested_match=am.WORD_BOUNDARY).matched
    assert not am.match_anchor("deputy chief executive officership", "chief executive officer",
                               requested_match=am.WORD_BOUNDARY).matched


def test_a_refusal_always_carries_a_reason():
    """"did not fire" must be as findable as "fired" — the property whose
    absence let this defect live in a ledger designed to expose it."""
    hit = am.match_anchor("consolidated", "Co", requested_match=am.WORD_BOUNDARY, requested_position="trailing")
    assert not hit.matched
    assert "INSIDE a word" in hit.reason
    hit2 = am.match_anchor("acme co ltd", "Co", requested_match=am.WORD_BOUNDARY, requested_position="trailing")
    assert not hit2.matched
    assert "trailing" in hit2.reason


def test_the_matcher_uses_no_regex():
    """VP-Eng MAJOR-1, as an executable check rather than a promise.

    A backtracking regex over filing text is the failure mode this guarantee
    exists to prevent; the module must not import `re` at all.
    """
    import inspect
    src = inspect.getsource(am)
    assert "import re" not in src and "re.compile" not in src, (
        "anchor_match must stay regex-free: single pass over a pre-tokenised "
        "surface, no backtracking on filing text"
    )


# ---------------------------------------------------------------------------
# (c) the property: the RECORD must be re-checkable against the surface
# ---------------------------------------------------------------------------
#
# This is the pin that matters. Defect 2 was not "the matcher is wrong" but
# "the record describes something the matcher did not do", and the only durable
# guard against that is to re-derive the claim from the surface and compare.


def _anchor_markers(state):
    out = []
    for obj in state.objects.values():
        for m in obj.markers.all():
            if getattr(m, "family", "") == "anchor":
                out.append((obj.attributes.get("surface", ""), m))
    return out


#: A document that carries BOTH shapes: a real corporate suffix in the trailing
#: position, and the worked example whose only "Co" is inside
#: "Consolidated".
DOC = (
    "Acme Holdings Inc. is the registrant. Beta Co. reported record revenue. "
    "The consolidated financial statements were filed with the commission. "
    "Gamma Corporation and the audit committee reviewed oncology results."
)


#: The run's registrant — supplied through the MAIN_ENTITY service, as a run does.
_REGISTRANT = "Acme Holdings Inc."


def _bundle():
    return native_bundle(
        ontology={
            "COMPANY": {
                "keywords": [],
                # EXACTLY the shape the shipped bundle declares: position trailing,
                # the
                # short token beside its longer siblings.
                "anchors": [{"tokens": ["Co", "Inc.", "Corporation"],
                             "position": "trailing", "surface": "strip"}],
                "stoplist": {},
                "negation": [],
            },
        },
        tiers={"ORG": ["COMPANY"]},
    )


def _run():
    from kgspin_core.algebra import Calibrator
    from kgspin_core.algebra.ontology import OntologyEligibility
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.compiler import compile_flow_file
    from kgspin_core.flow.executor import Executor
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS

    flow = compile_flow_file(
        served_fixture_dir()
        / "fan_out_balanced.FLOW.yaml")
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor",
                                   "master_data")}
               for t in ("COMPANY", "PERSON")}
    bundle = _bundle()
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        flow, DOC,
        ontology=OntologyEligibility(children_by_parent={"ORG": ("COMPANY",)}),
        services={"bundle": bundle, "calibrator": Calibrator(weights),
                  "main_entity": _REGISTRANT, "doc_id": "bug325"},
    )


def test_every_emitted_anchor_marker_survives_recheck():
    """PIN (c). For every anchor marker the engine emits on a REAL flow run,
    re-run the matcher on the recorded token and surface and assert the recorded
    ``match`` and ``position`` are what actually happens.

    Before this sprint this test could not pass: the recorded values came from
    the adornment table and described a mode the code never ran.
    """
    state = _run()
    markers = _anchor_markers(state)
    assert markers, "the fixture must emit at least one anchor marker"
    for surface, m in markers:
        detail = m.derivation.detail
        recheck = am.match_anchor(
            surface, detail["token"],
            requested_match=detail.get("requested_match"),
            requested_position=detail.get("requested_position"),
        )
        assert recheck.matched, (
            f"marker claims {detail['token']!r} matched {surface!r}, but a "
            f"re-check says it does not: {recheck.reason}"
        )
        assert detail["match"] == recheck.match, (
            f"recorded match {detail['match']!r} != observed {recheck.match!r} "
            f"on {surface!r}"
        )
        assert detail["position"] == recheck.position, (
            f"recorded position {detail['position']!r} != observed "
            f"{recheck.position!r} on {surface!r}"
        )


def test_the_consolidated_financial_statements_carries_no_company_anchor():
    """The sprint's acceptance case (ii), as a pin. "Co" inside "Consolidated"
    is the worked example."""
    state = _run()
    for surface, m in _anchor_markers(state):
        low = surface.lower()
        assert "consolidated" not in low and "commission" not in low, (
            f"{surface!r} still carries {m.source_id!r} — the substring match is back"
        )


def test_the_real_suffixes_still_fire():
    """The negative control for the pin above: a fix that simply stopped
    emitting anchors would pass every test so far. These must still fire."""
    state = _run()
    fired = {s.lower() for s, _ in _anchor_markers(state)}
    assert any("beta co" in s for s in fired), f"trailing 'Co.' lost: {fired}"
    assert any("gamma corporation" in s for s in fired), f"'Corporation' lost: {fired}"


def test_a_refused_assert_is_recorded_not_silent():
    """A token that OCCURS but does not satisfy its contract must leave a
    reasoned refusal. Removing markers silently would trade one blind spot for
    another — and this sprint exists because a silent record hid a defect."""
    state = _run()
    refusals = [e for e in state.signal_ledger()["mechanism_events"]
                if e["mechanism"] == "anchor_assert" and e["outcome"] == "refused"]
    assert refusals, "a token that occurred but did not qualify left no record"
    assert any("INSIDE a word" in e["reason"] for e in refusals)
