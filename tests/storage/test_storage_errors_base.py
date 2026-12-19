"""Object-store errors are ordinary exceptions that keep their triage context."""

from __future__ import annotations

from kgspin_core.storage.errors import ObjectNotFoundError, ObjectStoreError


def test_the_base_is_a_plain_exception() -> None:
    assert ObjectStoreError.__bases__ == (Exception,)
    assert issubclass(ObjectNotFoundError, ObjectStoreError)


def test_context_is_kept_copied_and_rendered() -> None:
    src = {"uri": "file:///x"}
    err = ObjectNotFoundError("no object at file:///x", context=src)
    src["uri"] = "changed"
    assert err.context == {"uri": "file:///x"}
    assert str(err) == "no object at file:///x | context={'uri': 'file:///x'}"
    assert str(ObjectStoreError("m")) == "m"
