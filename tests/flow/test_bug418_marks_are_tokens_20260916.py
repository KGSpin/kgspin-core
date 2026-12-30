"""A mark is a TOKEN of the name, never the end of one.



THE LEDGER (AAPL 10-K, ``discovery_deep``, core 27be2d2), four shapes:

* ``Apple Watch® Series 10`` admitted as ``Apple Watch® Series``, edge on
  ``apple watch`` — spaCy's span stops at the glyph;
* ``Apple Watch SE®`` / ``AirPods Pro®`` / ``HomePod mini®`` — no record of any
  kind: the detector stops before the modifier the mark closes, or proposes
  nothing;
* ``iPhone`` / ``AppleCare`` — a bare heading line precedes the marked prose and
  ``first_per_chunk`` records only the heading, so the ® never reaches the
  candidate (the only vote is spaCy COMPANY 0.35 → UNKNOWN);
* ``Apple Fitness+SM`` — ℠ written as the letters ``SM``, absorbed into the
  surface.

Model-free and lorem-shaped: invented names, the filing's geometry. Core adds no
token — every mark below is declared by the test's artifact double.
"""

from __future__ import annotations

from typing import Any, Dict

from kgspin_core.execution._mark_runs import (
    declared_marks, mark_at, marked_run_end, strip_trailing_rendering,
)
from kgspin_core.execution.anchor_match import DELIMITER_ROLE, INTERIOR, match_anchor
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS, _normalize, _pre_strip_surface

BRAND = {"tokens": ["™", "®", "©", "℠"], "source": "linguistic/vocabulary/brand_symbols",
         "position": "trailing", "surface": "strip", "role": "delimiter"}
VOCAB: Dict[str, Any] = {"OFFERING": {"keywords": [], "anchors": [BRAND], "stoplist": []}}
MARKS = declared_marks(VOCAB)

#: The AAPL product paragraphs, lorem-shaped.
PASSAGE = (
    "Lumen\n"
    "Lumen® is the Company’s line of lenses. The Lumen line includes Lumen 16 Pro and Lumen SE®.\n"
    "The Company’s line of orbits includes Tessel Orbit Ultra® 2, Tessel Orbit® Series 10 and Tessel Orbit SE®. "
    "Its line of pods includes Quill Pods®, Quill Pods Pro®, Quill Pods Max® and Varne® products. "
    "Home includes Hearth Hub® and Hearth Hub mini®, speakers.\n"
    "Tessel Care\n"
    "The Company offers support under the Tessel Care® brand.\n"
    "Services include Tessel Arcade®, a game service; Tessel Fitness+SM, a fitness service; and ATM access.\n"
)


def _run(surface: str, nth: int = 0) -> str:
    at = -1
    for _ in range(nth + 1):
        at = PASSAGE.index(surface, at + 1)
    end = marked_run_end(PASSAGE, at, at + len(surface), MARKS)
    return PASSAGE[at:strip_trailing_rendering(PASSAGE, at, end, MARKS)]


# --- the declared marks ---------------------------------------------------------


def test_marks_are_the_artifacts_delimiter_tokens_and_their_letter_renderings():
    assert set(MARKS.glyphs) == {"™", "®", "©", "℠"}
    assert dict(MARKS.renderings) == {"SM": "℠", "TM": "™"}, (
        "the letter rendering is the declared glyph's Unicode compatibility "
        "form — ® and © have none, so no letters stand for them")


def test_an_artifact_declaring_no_delimiter_has_no_marks_and_nothing_moves():
    none = declared_marks({"OFFERING": {"anchors": [dict(BRAND, role=None)]}})
    assert not none
    text = "Tessel Orbit® Series 10"
    assert marked_run_end(text, 0, len("Tessel Orbit"), none) == len("Tessel Orbit")


# --- (b) a mark inside the run does not end it ------------------------------------


def test_a_mark_inside_a_proper_noun_run_does_not_end_the_span():
    assert _run("Tessel Orbit®") == "Tessel Orbit® Series 10"
    assert _run("Tessel Orbit Ultra") == "Tessel Orbit Ultra® 2", "a digit designation continues"


def test_the_run_ends_at_a_lower_case_word_a_comma_a_conjunction_or_a_line():
    assert _run("Lumen", 1) == "Lumen®", "'is' is not part of a name"
    assert _run("Quill Pods") == "Quill Pods®", "the comma closes the run"
    assert _run("Hearth Hub") == "Hearth Hub®", "'and' closes the run"
    assert _run("Varne") == "Varne®", "'products' is a common noun"
    assert _run("Tessel Care", 1) == "Tessel Care®"


# --- (c) the marked variant beside its head ---------------------------------------


def test_a_marked_one_token_variant_is_its_own_name():
    assert _run("Tessel Orbit", 2) == "Tessel Orbit SE®"
    assert _run("Quill Pods", 1) == "Quill Pods Pro®"
    assert _run("Hearth Hub", 1) == "Hearth Hub mini®", "a lower-case modifier the mark closes"
    assert _run("Lumen", 4) == "Lumen SE®"


def test_the_variant_arm_needs_a_name_shaped_head():
    text = "products Pro® line"
    assert marked_run_end(text, 0, len("products"), MARKS) == len("products")


# --- (d) a mark written as letters --------------------------------------------------


def test_a_service_mark_written_as_letters_is_taken_off_the_surface():
    assert _run("Tessel Fitness+SM") == "Tessel Fitness+"
    at = PASSAGE.index("Tessel Fitness+")
    assert mark_at(PASSAGE, at + len("Tessel Fitness+"), MARKS) == (2, "℠")


def test_letters_that_could_be_the_name_are_never_a_mark():
    assert mark_at("ATM access", 1, MARKS) is None, "glued to a letter: ambiguous, refused"
    assert mark_at("WidgetTM", 6, MARKS) is None
    assert mark_at("Pods TM", 5, MARKS) is None, "after a space: a word, not a mark"
    assert mark_at("Fitness+SMx", 8, MARKS) is None, "followed by a word character"


def test_the_pre_strip_reader_presents_the_declared_token_for_its_rendering():
    at = PASSAGE.index("Tessel Fitness+")
    attrs = {"surface": "Tessel Fitness+", "all_spans": [(at, at + len("Tessel Fitness+"))]}
    assert _pre_strip_surface(PASSAGE, attrs, (), ("™", "®", "©", "℠"), MARKS) == "Tessel Fitness+℠"
    # Without the marks the reader is exactly what it was.
    assert _pre_strip_surface(PASSAGE, attrs, (), ("™", "®", "©", "℠")) == "Tessel Fitness+"


# --- the delimiter anchor reads a mark inside the run -------------------------------


def test_the_delimiter_anchor_asserts_on_a_mark_inside_the_run():
    hit = match_anchor("Tessel Orbit® Series 10", "®", requested_match="word_boundary",
                       requested_position="trailing", requested_role=DELIMITER_ROLE)
    assert hit.matched and hit.position == INTERIOR
    closing = match_anchor("Tessel Orbit SE®", "®", requested_match="word_boundary",
                           requested_position="trailing", requested_role=DELIMITER_ROLE)
    assert closing.matched and closing.position == "trailing", "the edge case is unchanged"


# --- at birth: detect_entities -------------------------------------------------------


def _detect(monkeypatch, spacy_hits, gliner_hits=()):
    from kgspin_core.capabilities import CAPABILITIES
    from tests._ner_models_double import models
    from tests._step import compiled_step
    from kgspin_core.flow.state import FlowState
    from tests.flow.test_phaseb_discovery_wiring import _Bundle, _Ctx  # type: ignore

    class _MarkedBundle(_Bundle):
        ONTOLOGY = {**_Bundle.ONTOLOGY, "OFFERING": {"keywords": [], "anchors": [BRAND]}}

    class _MarkedCtx(_Ctx):
        services = {**_Ctx.services, "bundle": _MarkedBundle()}

    def fake_spacy(text, label_map):  # noqa: ARG001
        out = []
        for surface, nth in spacy_hits:
            at = -1
            for _ in range(nth + 1):
                at = text.index(surface, at + 1)
            out.append({"text": surface, "spacy_type": "COMPANY", "start": at,
                        "end": at + len(surface)})
        return out

    monkeypatch.setattr("kgspin_core.execution.ner.spacy._spacy_extract_entities", fake_spacy)
    monkeypatch.setattr("kgspin_core.execution.ner.gliner._gliner_extract_entities",
                        lambda text, labels: list(gliner_hits))  # noqa: ARG005
    ctx = _MarkedCtx()
    st = FlowState(); st.put("document", [PASSAGE])
    SPINE_BINDINGS.handler("preprocess_layout")(st, compiled_step(0, CAPABILITIES["preprocess_layout"], (), {}), ctx)
    SPINE_BINDINGS.handler("chunk_text")(st, compiled_step(1, CAPABILITIES["chunk_text"], (), {"max_chars": 4000, "overlap": 0}), ctx)
    SPINE_BINDINGS.handler("detect_entities")(st, compiled_step(2, CAPABILITIES["detect_entities"], (), {"models": models("spacy")}), ctx)
    return st, {_normalize(o.attributes["surface"]): o for o in st.objects.values()}


def test_birth_grows_a_detector_span_that_stopped_at_a_mark(monkeypatch):
    st, by = _detect(monkeypatch, [("Tessel Orbit®", 0), ("Tessel Orbit", 2)])
    assert "tessel orbit series 10" in by and "tessel orbit se" in by, sorted(by)
    assert "tessel orbit" not in by, "the fragment is not a candidate of its own"
    assert len(by["tessel orbit series 10"].markers) == 0, (
        "the fragment's type vote is not carried onto the grown name (the "
        "ampersand precedent)")


def test_a_head_that_grew_still_heads_its_marked_siblings(monkeypatch):
    """Lorem L19a's gap: the detector saw ONLY 'Tessel Orbit®', which grew into
    'Tessel Orbit® Series 10'. Its sibling 'Tessel Orbit SE®' is still found —
    the scan reads the detector's own text as well as the grown surface."""
    st, by = _detect(monkeypatch, [("Tessel Orbit®", 0)])
    assert {"tessel orbit series 10", "tessel orbit se", "tessel orbit ultra 2"} <= set(by), sorted(by)
    assert "tessel orbit" not in by


def test_birth_proposes_the_marked_variant_beside_its_head(monkeypatch):
    st, by = _detect(monkeypatch, [("Quill Pods®", 0), ("Hearth Hub®", 0)])
    assert {"quill pods pro", "quill pods max", "hearth hub mini"} <= set(by), sorted(by)
    assert len(by["quill pods"].markers) == 1, "the head keeps its own detector vote"
    assert len(by["quill pods pro"].markers) == 0, "the variant is born from an occurrence"


def test_birth_records_the_marked_occurrence_after_a_bare_heading(monkeypatch):
    st, by = _detect(monkeypatch, [("Lumen", 0), ("Tessel Care", 0)])
    for norm, surface in (("lumen", "Lumen"), ("tessel care", "Tessel Care")):
        obj = by[norm]
        spans = obj.attributes["all_spans"]
        assert any(PASSAGE[b:b + 1] == "®" for _a, b in spans), (norm, spans)
        assert _pre_strip_surface(PASSAGE, obj.attributes, (), ("®",)) == surface + "®"


def test_birth_takes_a_letter_mark_off_the_surface(monkeypatch):
    """RETRACTED BY a later fix, the
    identity key only: a ``+`` is part of the name it closes, so the candidate's
    key is ``tessel fitness+`` (it was ``tessel fitness`` while ``_normalize``
    deleted the ``+``). The rule pinned here is unchanged: the letter
    mark comes off the surface and the vote stays."""
    st, by = _detect(monkeypatch, [("Tessel Fitness+SM", 0)])
    assert "tessel fitness+" in by and "tessel fitness+sm" not in by, sorted(by)
    obj = by["tessel fitness+"]
    assert obj.attributes["surface"] == "Tessel Fitness+"
    assert len(obj.markers) == 1, "taking a mark off is not a grown span: the vote stays"


def test_the_birth_is_ledgered_once_with_its_counts(monkeypatch):
    st, _by = _detect(monkeypatch, [("Tessel Orbit®", 0), ("Quill Pods®", 0), ("Lumen", 0),
                                    ("Tessel Fitness+SM", 0)])
    events = [e for e in st.signal_ledger()["mechanism_events"]
              if e["mechanism"] == "model_detection"
              and e["inputs"].get("reason_code") == "mark_is_a_token"]
    assert len(events) == 1
    inputs = events[0]["inputs"]
    assert inputs["mark_runs_grown"] == 1 and inputs["mark_renderings_stripped"] == 1
    assert inputs["mark_variants_born"] >= 2 and inputs["marked_occurrences_recorded"] >= 1


def test_a_name_no_mark_touches_emits_nothing(monkeypatch):
    st, by = _detect(monkeypatch, [("Home", 0)])
    assert not [e for e in st.signal_ledger()["mechanism_events"]
                if e["inputs"].get("reason_code") == "mark_is_a_token"]
