"""The anthropic backend accepts ANTHROPIC_AUTH_TOKEN as well as ANTHROPIC_API_KEY, so the pre-check does too."""
from kgspin_core.flow import agentic_bindings as ab

KEYS = ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


def test_auth_token_alone_is_a_key_for_anthropic(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "dummy")
    why = ab.provider_refusal("anthropic", "m")
    assert why is None or "not installed" in why, why


def test_no_key_at_all_is_still_refused(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    assert "is not set" in ab.provider_refusal("anthropic", "m")


def test_the_no_key_message_names_every_key_the_precheck_reads(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    for name, keys in ab.PROVIDER_KEYS.items():
        refusal = ab.provider_refusal(name, "m")
        for key in keys:
            assert key in refusal, (key, refusal)
