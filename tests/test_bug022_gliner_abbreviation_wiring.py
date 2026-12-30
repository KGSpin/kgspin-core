"""Regression — `create_backend()` must thread the bundle-sourced
abbreviation sets into the GLiNER backend's internal sentence pre-split.

Sprint relocated the abbreviation
frozensets out of the `utils/text.py` module globals; `split_sentences()`
now takes them as arguments. `GLiNERBackend.complete()` pre-splits text
into 384-token-window-aligned sentences. Until this regression test
existed, nothing covered the `create_backend()` → `GLiNERBackend`
forwarding path — so a GLiNER backend built via the factory silently ran
its window pre-split with EMPTY abbreviation sets, able to chop a window
mid-abbreviation and lose entity context. This test closes that gap.
"""

import pytest

from kgspin_core.agents.backends import create_backend

_PROTECTED = frozenset({"Mr", "Dr", "Adm", "Lt", "Inc"})
_MULTI_DOT = frozenset({"U.S", "Ph.D"})
# GLiNERBackend
# now requires explicit labels or a bundle at construction. These tests
# exercise the abbreviation-forwarding gap, not label derivation, so
# pass a minimal explicit label list.
_TEST_LABELS = ["PERSON", "ORGANIZATION"]


@pytest.fixture
def _stub_gliner_tool(monkeypatch):
    """Stub the heavy GLiNER model load so the test exercises only the
    `create_backend()` → `GLiNERBackend.__init__` constructor wiring."""
    monkeypatch.setattr(
        "kgspin_core.tools.gliner_tool.get_gliner_tool",
        lambda *a, **k: object(),
    )


def test_create_backend_forwards_abbreviations_to_gliner(_stub_gliner_tool):
    """REGRESSION: a GLiNER backend built via `create_backend()`
    receives the abbreviation sets — it must NOT run with empty sets."""
    be = create_backend(
        "gliner",
        model="acme/detector@r1",
        dotless_abbreviations=_PROTECTED,
        dotted_abbreviations=_MULTI_DOT,
        labels=_TEST_LABELS,
    )
    assert be.__class__.__name__ == "GLiNERBackend"
    assert be._dotless_abbreviations == _PROTECTED
    assert be._dotted_abbreviations == _MULTI_DOT
    # The gap this test closes — empty here is the regression:
    assert be._dotless_abbreviations, "GLiNER got EMPTY dotless_abbreviations"
    assert be._dotted_abbreviations, "GLiNER got EMPTY dotted_abbreviations"


def test_create_backend_gliner_default_is_empty(_stub_gliner_tool):
    """Documents the default: a bundle-less `create_backend('gliner')`
    call (not the production path) yields empty frozensets — the
    production path (cli/commands.py) always passes the
    bundle-sourced sets."""
    be = create_backend("gliner", model="acme/detector@r1", labels=_TEST_LABELS)
    assert be._dotless_abbreviations == frozenset()
    assert be._dotted_abbreviations == frozenset()


def test_create_backend_abbreviation_args_are_keyword_only(_stub_gliner_tool):
    """The abbreviation parameters are keyword-only — they cannot be bound
    positionally (which would silently mis-bind `backend_type`)."""
    with pytest.raises(TypeError):
        create_backend("gliner", _PROTECTED, _MULTI_DOT, labels=_TEST_LABELS)  # noqa: positional
