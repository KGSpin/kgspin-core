"""BUG-323 round 2 — a degraded run must be findable from its ledger alone.

The 2026-09-03 tuner sweep ran with GLiNER intermittently failing to load. Every
affected run completed and reported success: spaCy still births candidates, so
even the candidate count looked unremarkable, and the only trace was a
``model_detection no_op`` reading "GLiNER contributed 0 marker(s)" — which is
what a document with genuinely no entities also produces. Five cell/fixture
pairs of rubric readings were emitted that way, and naming the cause took a
nine-commit bisect.

Two checks land here, both RECORDING rather than
refusing:

  1. ``pack_resolution`` — SUPERSEDED, and the tests that pinned it are gone.
     FLEET-ADR-095 (core Stream 2, 2026-09-05) made the compiled artifact
     self-contained: the vocabulary is INLINE and core walks nothing, so a
     resolution that could fail no longer exists. The successor contract —
     refuse a pre-format-2 artifact at load, recompute the digest, record
     ``linguistic_pack_provenance`` — is pinned in
     ``tests/flow/test_self_contained_bundle_20260905.py``. Named here rather
     than deleted silently, because "the tests for this went away" is the
     question a reader of this file will otherwise ask.

  2. ``_assert_detector_placed`` — a flow that DECLARES a detector must have
     placed it. ``4ed7cfe``'s preflight checks models once per PROCESS; a sweep
     is many cells in one process, so a model placed for cell 1 and lost by
     cell 40 passes the preflight and fails silently thereafter.

Both emit on SUCCESS as well as failure where they can: a signal that only
appears when something is wrong cannot be used to confirm that nothing is.
"""

from __future__ import annotations

import pytest


from kgspin_core.capabilities import CAPABILITIES
from _native_bundle_double import NativeBundleDouble  # noqa: E402  (bundle stubs need the full NativeBundle surface)


# ---------------------------------------------------------------------------
# 1 · the per-cell detector-placement check
# ---------------------------------------------------------------------------


def _Step():
    """A real CompiledStep for the step whose binding calls the check."""
    from kgspin_core.flow.compiler import CompiledStep
    return CompiledStep(0, CAPABILITIES["evidence_model_ner"], (), {})


def _events(state, mechanism):
    return [e for e in state.signal_ledger()["mechanism_events"]
            if e["mechanism"] == mechanism]


def _fresh_state():
    from kgspin_core.flow.state import FlowState
    return FlowState()


_STEP = _Step()


def test_an_unplaced_detector_is_refused_by_name(monkeypatch):
    """The sweep's actual failure: the tool exists but no model was ever placed
    (``effective_backend is None``), which is precisely what the tuner's
    ``inference_backend.gliner: None`` recorded on every fixture that moved."""
    from kgspin_core.flow import spine_bindings as sb
    import kgspin_core.tools.gliner_tool as gt

    class _Unplaced:
        effective_backend = None

    monkeypatch.setattr(gt, "_gliner_tool", _Unplaced(), raising=False)
    state = _fresh_state()
    sb._assert_detector_placed(state, _STEP, "gliner")

    refusals = [e for e in _events(state, "model_detection") if e["outcome"] == "refused"]
    assert len(refusals) == 1
    ev = refusals[0]
    assert ev["inputs"]["placement"] == "not_placed"
    assert ev["inputs"]["component"] == "gliner"
    assert "not evidence of absence" in ev["reason"]
    # the per-PROCESS/per-CELL distinction is the reason this check exists
    assert "per PROCESS" in ev["reason"] or "per-cell" in ev["reason"].lower()


def test_a_placed_detector_is_silent(monkeypatch):
    """No refusal when the model actually ran — otherwise the signal is noise
    and readers learn to filter it out."""
    from kgspin_core.flow import spine_bindings as sb
    import kgspin_core.tools.gliner_tool as gt

    class _Placed:
        effective_backend = "torch-cpu"

    monkeypatch.setattr(gt, "_gliner_tool", _Placed(), raising=False)
    state = _fresh_state()
    sb._assert_detector_placed(state, _STEP, "gliner")
    assert _events(state, "model_detection") == []


def test_a_missing_singleton_is_also_refused(monkeypatch):
    """`None` singleton = the tool was never constructed. Same consequence for
    the reading, so the same refusal."""
    from kgspin_core.flow import spine_bindings as sb
    import kgspin_core.tools.gliner_tool as gt

    monkeypatch.setattr(gt, "_gliner_tool", None, raising=False)
    state = _fresh_state()
    sb._assert_detector_placed(state, _STEP, "gliner")
    refusals = [e for e in _events(state, "model_detection") if e["outcome"] == "refused"]
    assert len(refusals) == 1
    assert "no tool singleton" in refusals[0]["reason"]


def test_the_check_never_breaks_a_run(monkeypatch):
    """A diagnostic that can take down extraction is worse than the blindness it
    cures. An undeclared component, and an import that explodes, are both no-ops."""
    from kgspin_core.flow import spine_bindings as sb

    state = _fresh_state()
    sb._assert_detector_placed(state, _STEP, "a_detector_that_does_not_exist")
    assert _events(state, "model_detection") == []

    def _boom(_name):
        raise RuntimeError("import exploded")

    monkeypatch.setattr("importlib.import_module", _boom)
    state = _fresh_state()
    sb._assert_detector_placed(state, _STEP, "gliner")   # must not raise
    assert _events(state, "model_detection") == []


# ---------------------------------------------------------------------------
# 2 · the regression this pair exists to prevent
# ---------------------------------------------------------------------------


def test_a_degraded_run_is_distinguishable_from_an_empty_document(monkeypatch):
    """The BUG-323 defect, stated as a property.

    Losing GLiNER and reading an empty document produce the same
    ``model_detection no_op``. What must differ is that the degraded run ALSO
    carries a refusal — so a reader can separate the two from the ledger alone,
    without re-running anything.
    """
    from kgspin_core.flow import spine_bindings as sb
    import kgspin_core.tools.gliner_tool as gt

    class _Unplaced:
        effective_backend = None

    class _Placed:
        effective_backend = "torch-cpu"

    degraded = _fresh_state()
    monkeypatch.setattr(gt, "_gliner_tool", _Unplaced(), raising=False)
    sb._mark(degraded, _STEP, "model_detection", "no_op",
             "GLiNER contributed 0 marker(s)", component="gliner")
    sb._assert_detector_placed(degraded, _STEP, "gliner")

    genuinely_empty = _fresh_state()
    monkeypatch.setattr(gt, "_gliner_tool", _Placed(), raising=False)
    sb._mark(genuinely_empty, _STEP, "model_detection", "no_op",
             "GLiNER contributed 0 marker(s)", component="gliner")
    sb._assert_detector_placed(genuinely_empty, _STEP, "gliner")

    def refused(state):
        return [e for e in _events(state, "model_detection") if e["outcome"] == "refused"]

    assert refused(degraded), "a degraded run must be identifiable from its ledger"
    assert not refused(genuinely_empty), "an empty document must not look degraded"


# ---------------------------------------------------------------------------
# 3 · the last silent path: a misaligned GLiNER batch
# ---------------------------------------------------------------------------


def test_a_misaligned_gliner_batch_records_a_degradation(monkeypatch):
    """BUG-323 (iii). The third failure path in ``_gliner_extract_entities_batch``.

    Its two siblings — tool unavailable, predict raising — have recorded a
    degradation since ``8db25b5``. This one discarded the batch and returned
    empty lists with only a log line, so the binding emitted a bare
    ``model_detection no_op`` "GLiNER contributed 0 marker(s)" — indistinguishable
    from a document that genuinely holds nothing. That is the mis-typing
    ``8db25b5`` was written to end, surviving on the one path it did not cover.

    It needs its OWN signal: here the model LOADS and IS placed, so the per-cell
    placement check correctly stays quiet and cannot cover this.
    """
    from kgspin_core.execution import detection_errors as de
    from kgspin_core.execution.ner import gliner as g

    class _Model:
        def batch_predict_entities(self, texts, labels, **_):  # noqa: ARG002 - protocol shape
            return [[]]                      # one result for three inputs

    class _Tool:
        effective_backend = "torch-cpu"      # loaded AND placed
        def _load_model(self):
            return _Model()

    monkeypatch.setattr(g, "_get_gliner_tool", lambda: _Tool())
    ledger = de.DetectionErrorLedger()
    with de.bind_ledger(ledger):
        out = g._gliner_extract_entities_batch(["a.", "b.", "c."], ["COMPANY"])

    # alignment is still honoured — the caller must never silently misalign
    assert out == [[], [], []]

    counts = ledger.exception_counts()
    assert counts["total"] == 1, "a discarded batch must be recorded, not just logged"
    assert de.DetectionErrorKind.MODEL_PREDICT in counts["by_kind"]
    assert "gliner_batch_misaligned" in counts["by_stage"]


def test_an_aligned_gliner_batch_records_nothing(monkeypatch):
    """The negative control: a healthy batch must stay silent, or the signal is
    noise and readers learn to filter it out."""
    from kgspin_core.execution import detection_errors as de
    from kgspin_core.execution.ner import gliner as g

    class _Model:
        def batch_predict_entities(self, texts, labels, **_):  # noqa: ARG002 - protocol shape
            return [[] for _ in texts]

    class _Tool:
        effective_backend = "torch-cpu"
        def _load_model(self):
            return _Model()

    monkeypatch.setattr(g, "_get_gliner_tool", lambda: _Tool())
    ledger = de.DetectionErrorLedger()
    with de.bind_ledger(ledger):
        out = g._gliner_extract_entities_batch(["a.", "b."], ["COMPANY"])

    assert out == [[], []]
    assert ledger.exception_counts()["total"] == 0


def test_every_failure_path_in_the_batch_call_now_records(monkeypatch):
    """The property, not the instance: all three exits that return empty lists
    record a degradation. A fourth added later without one re-opens BUG-323."""
    from kgspin_core.execution import detection_errors as de
    from kgspin_core.execution.ner import gliner as g

    class _Raises:
        effective_backend = "torch-cpu"
        def _load_model(self):
            raise RuntimeError("429 from the model hub")

    class _Misaligns:
        effective_backend = "torch-cpu"
        def _load_model(self):
            class _M:
                def batch_predict_entities(self, texts, labels, **_):  # noqa: ARG002 - protocol shape
                    return []
            return _M()

    for label, tool in (("tool_unavailable", None),
                        ("predict_raised", _Raises()),
                        ("misaligned", _Misaligns())):
        monkeypatch.setattr(g, "_get_gliner_tool", lambda t=tool: t)
        ledger = de.DetectionErrorLedger()
        with de.bind_ledger(ledger):
            out = g._gliner_extract_entities_batch(["a.", "b."], ["COMPANY"])
        assert out == [[], []], label
        assert ledger.exception_counts()["total"] == 1, (
            f"{label}: returned [] for every sentence without recording a "
            f"degradation — this is the BUG-323 shape"
        )


# ---------------------------------------------------------------------------
# 4 · the rule: check what was ATTEMPTED, never what was merely DECLARED
# ---------------------------------------------------------------------------
#
# Defect 1, found while held. The two detection
# sites disagreed: ``evidence_model_ner`` checked inside the attempted-call
# branch but hardcoded one component; ``detect_entities`` covered every
# component but ran unconditionally at function end. The second is a FALSE
# POSITIVE path: a bundle declaring gliner with an empty label vocabulary never
# invokes it, so a fresh process has no singleton and the check reported
# ``not_placed`` for a model nobody asked to load — mislabelling an
# already-reported condition ("no labels declared", which emits its own
# refusal) as a load failure. That is the error class the check exists to
# prevent, so it must not be the error the check commits.


def test_the_rule_checks_attempted_not_declared(monkeypatch):
    """``_assert_attempted_detectors_placed`` is the single rule both sites call."""
    from kgspin_core.flow import spine_bindings as sb
    import kgspin_core.tools.gliner_tool as gt

    monkeypatch.setattr(gt, "_gliner_tool", None, raising=False)

    # declared but NOT attempted -> silent
    state = _fresh_state()
    sb._assert_attempted_detectors_placed(state, _STEP, set())
    assert _events(state, "model_detection") == [], (
        "a detector that was never invoked must not be reported not_placed"
    )

    # attempted and not placed -> refused
    state = _fresh_state()
    sb._assert_attempted_detectors_placed(state, _STEP, {"gliner"})
    assert [e["outcome"] for e in _events(state, "model_detection")] == ["refused"]


@pytest.mark.parametrize("site", ["evidence_model_ner", "detect_entities"])
def test_declared_gliner_with_no_labels_produces_no_not_placed(monkeypatch, site):
    """THE PIN, run against BOTH sites.

    A bundle that declares gliner but yields no label vocabulary must produce
    ZERO ``not_placed`` at either site: the model was never asked to load, and
    the no-labels condition already has its own refusal.

    Driven through the real bindings rather than the helper, so a future change
    that reintroduces an unconditional check at either site fails here.
    """
    from kgspin_core.flow import spine_bindings as sb
    from kgspin_core.flow.compiler import CompiledStep
    from kgspin_core.flow.state import FlowState
    import kgspin_core.tools.gliner_tool as gt

    # no singleton: if the check were keyed on DECLARATION this would fire
    monkeypatch.setattr(gt, "_gliner_tool", None, raising=False)
    # the bundle declares gliner but the vocabulary is empty
    monkeypatch.setattr(sb, "_type_vocabulary", lambda _b: set())

    class _Bundle(NativeBundleDouble):
        # an artifact declaring nothing: no types, no relationships, no
        # protagonist block (ADR-075 — every such view reads empty on the
        # delegate); the registrant is the `main_entity` service below.
        entity_constraints: dict = {}

    class _Ctx:
        services = {"bundle": _Bundle(), "main_entity": "Acme Inc.", "doc_id": "d"}

    state = FlowState()
    state.put("document", ["Acme Inc. filed a report."])
    sb.SPINE_BINDINGS.handler("preprocess_layout")(
        state, CompiledStep(0, CAPABILITIES["preprocess_layout"], (), {}), _Ctx())

    step = CompiledStep(1, CAPABILITIES[site], (), {"components": ("gliner",)})
    try:
        sb.SPINE_BINDINGS.handler(site)(state, step, _Ctx())
    except Exception:                       # noqa: BLE001
        # the step may refuse for unrelated reasons on a stub bundle; the
        # assertion below is about what it did NOT emit, which still holds
        pass

    not_placed = [e for e in _events(state, "model_detection")
                  if e["inputs"].get("placement") == "not_placed"]
    assert not_placed == [], (
        f"{site}: reported not_placed for a detector that was declared but "
        f"never invoked (no labels) — the false-positive path defect 1 fixed"
    )

    # GAP-3, ASSERTED — the place the previous sprint's comment marked.
    #
    # This test found the asymmetry and could not pin it: the two sites reported
    # the no-labels condition differently, and ``detect_entities`` did not report
    # it at all (`if "gliner" in components and labels:` with no else — a declared
    # detector skipped in SILENCE, on the site every discovery cell runs). It was
    # recorded as GAP-3 in docs/backlog/bugs/BUG-323-*.md and scoped by
    #
    #
    # Both sites now emit the SHARED ``no_labels`` record
    # (``execution/detector_placement``): declared, never invoked, no load
    # attempted. Silence at either site fails here.
    no_labels = [e for e in _events(state, "model_detection")
                 if e["inputs"].get("placement") == "no_labels"]
    assert len(no_labels) == 1, (
        f"{site}: a declared detector with an empty label vocabulary must be "
        f"reported, once — got {no_labels!r}. Skipping it in silence leaves "
        f"'declared but not invoked' with the same trace as 'invoked and found "
        f"nothing', which is BUG-323 itself."
    )
    ev = no_labels[0]
    assert ev["outcome"] == "refused"
    assert ev["inputs"]["component"] == "gliner"
    assert ev["inputs"]["declared"] is True
    assert ev["inputs"]["effective_backend"] is None
    assert "not evidence of absence" in ev["reason"]
