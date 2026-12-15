"""The anthropic backend accepts ANTHROPIC_AUTH_TOKEN as well as ANTHROPIC_API_KEY, so the pre-check does too."""
from kgspin_core.flow import agentic_bindings as ab

KEYS = ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


def test_auth_token_alone_is_a_key_for_anthropic(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "dummy")
    for request in ("anthropic", "env"):
        why = ab.provider_refusal(request)
        assert why is None or "not installed" in why, why


def test_no_key_at_all_is_still_refused(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    assert "is not set" in ab.provider_refusal("anthropic")


def test_the_no_key_messages_name_every_key_the_precheck_reads(monkeypatch):
    import types
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    refusal = ab.provider_refusal("env")
    _b, _r, _m, unbound = ab.resolve_backend(types.SimpleNamespace(services={}))
    for message in (refusal, unbound):
        for _name, keys in ab.ENV_PROVIDER_ORDER:
            for key in keys:
                assert key in message, (key, message)
    assert "ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN)" in refusal
