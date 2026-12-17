"""Task 1 regression tests (no default token cap).

Locks the VP Eng 2026-04-14 memo directive: the production-path LLM
backend Protocol and every concrete backend must accept
``max_tokens=None`` and let the model / SDK use its own ceiling.
A hardcoded 4096 cap was truncating long JSON responses on JNJ-scale
documents.

The intentional-bound site in ``q_head/validator.py`` keeps its bounded cap and is tagged
``# ARCH: INTENTIONAL_BOUND`` so grep audits can tell it apart.
"""

import inspect

import pytest


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_hmodule_agent_extract_async_default_max_tokens_is_none
#   test_hmodule_agent_extract_default_max_tokens_is_none
#   test_no_4096_default_in_production_backends
# --------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Protocol + mixin
# ---------------------------------------------------------------------------


def test_model_backend_protocol_default_max_tokens_is_none():
    from kgspin_core.agents.backends import ModelBackend

    sig = inspect.signature(ModelBackend.complete)
    param = sig.parameters["max_tokens"]
    assert param.default is None, (
        f"ModelBackend.complete max_tokens default must be None, "
        f"got {param.default!r}"
    )


def test_model_backend_protocol_async_default_max_tokens_is_none():
    from kgspin_core.agents.backends import ModelBackend

    sig = inspect.signature(ModelBackend.complete_async)
    param = sig.parameters["max_tokens"]
    assert param.default is None, (
        f"ModelBackend.complete_async max_tokens default must be None, "
        f"got {param.default!r}"
    )


def test_basemodelbackend_mixin_async_default_max_tokens_is_none():
    from kgspin_core.agents.backends import BaseModelBackend

    sig = inspect.signature(BaseModelBackend.complete_async)
    param = sig.parameters["max_tokens"]
    assert param.default is None


# ---------------------------------------------------------------------------
# Concrete backends — signatures only (no network / SDK load)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "backend_class_path",
    [
        "kgspin_core.agents.backends.AnthropicBackend",
        "kgspin_core.agents.backends.GeminiBackend",
        "kgspin_core.agents.backends.OllamaBackend",
        "kgspin_core.agents.backends.GLiNERBackend",
        "kgspin_core.agents.backends.NexaBackend",
        "kgspin_core.agents.backends.OpenAIBackend",
        "kgspin_core.agents.backends.MistralBackend",
    ],
)
def test_concrete_backend_complete_default_max_tokens_is_none(backend_class_path):
    """Signature-only test — we pull the class via importlib rather
    than instantiating so we don't need vendor SDKs installed."""
    import importlib

    module_path, class_name = backend_class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    sig = inspect.signature(cls.complete)
    param = sig.parameters["max_tokens"]
    assert param.default is None, (
        f"{backend_class_path}.complete max_tokens default must be None "
        f"(no default token cap), got {param.default!r}"
    )


# ---------------------------------------------------------------------------
# HModuleAgent
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# Source-level grep gate — the 4096 hardcode must not creep back in
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Intentional-bound sites stay bounded
# ---------------------------------------------------------------------------


def test_intentional_bound_sites_still_have_bounded_caps():
    """The three legitimate bounded-response sites must keep their
    caps. If any of them dropped their max_tokens under the sprint's
    "unbound" sweep that would be a mistake — they're designed for
    short structured responses."""
    import pathlib

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    expected = {
        repo_root / "src" / "kgspin_core" / "q_head" / "validator.py":
            ("max_tokens=200", "INTENTIONAL_BOUND"),
        # Core no longer compiles a bundle or resolves the main entity with an LLM, so the bounded calls those
        # paths made are gone; a site the check cannot read is a site it does not check while appearing to.
    }
    for path, (cap_snippet, tag) in expected.items():
        text = path.read_text(encoding="utf-8")
        assert cap_snippet in text, (
            f"{path.name}: expected bounded cap {cap_snippet!r} — "
            f"don't remove it when removing default token caps"
        )
        assert tag in text, (
            f"{path.name}: expected INTENTIONAL_BOUND tag for future "
            f"audit archaeology (VP Eng Sprint 01 MINOR)"
        )
