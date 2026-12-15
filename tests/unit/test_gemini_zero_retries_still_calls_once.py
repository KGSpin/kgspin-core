"""``max_retries: 0`` makes the Gemini call once and retries nothing; it never skips the call and returns None."""
import pytest

from kgspin_core.agents.backends.gemini import GeminiBackend


def _backend(max_retries):
    b = object.__new__(GeminiBackend)       # no client: the call under test is a plain function
    b.max_retries, b.base_delay = max_retries, 0.0
    return b


def test_zero_retries_makes_the_call_once():
    calls = []
    assert _backend(0)._execute_with_retry(lambda: calls.append(1) or "reply") == "reply"
    assert calls == [1]


def test_zero_retries_raises_the_first_error():
    calls = []

    def _fail():
        calls.append(1)
        raise RuntimeError("503 unavailable")
    with pytest.raises(RuntimeError):
        _backend(0)._execute_with_retry(_fail)
    assert calls == [1]
