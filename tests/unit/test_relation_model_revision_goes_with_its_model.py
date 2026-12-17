"""The relation model's default revision is a commit of the default model's repository: it applies only together with
the default model. A bundle naming another model and no revision is refused at load, asking for one."""
from __future__ import annotations

import pytest

from kgspin_core.tools import relation_model as rm

DEFAULT = rm.RELATION_MODEL_DEFAULTS["relex"]


def test_absent_block_and_default_model_read_the_pinned_revision():
    for block in (None, {}, {"model": DEFAULT["model"]}, {"model": {"value": DEFAULT["model"], "lineage": "bootstrap"}}):
        cfg = rm.resolve(block)
        assert (cfg["model"], cfg["revision"]) == (DEFAULT["model"], DEFAULT["revision"]), block


def test_another_model_without_a_revision_is_refused_asking_for_one():
    with pytest.raises(rm.RelationModelRefused) as exc:
        rm.resolve({"model": "acme/relations"})
    msg = str(exc.value)
    assert "acme/relations" in msg and "revision" in msg and "revision: null" in msg


def test_another_model_with_a_revision_or_an_explicit_null_is_read_as_written():
    cfg = rm.resolve({"model": "acme/relations", "revision": "abc123"})
    assert (cfg["model"], cfg["revision"], cfg["basis"]["revision"]) == ("acme/relations", "abc123", "instance")
    cfg = rm.resolve({"model": "acme/relations", "revision": None})
    assert (cfg["revision"], cfg["basis"]["revision"]) == (None, "instance")
    cfg = rm.resolve({"model": "acme/relations", "revision": {"value": None, "lineage": "bootstrap"}})
    assert cfg["revision"] is None


def test_the_default_model_may_name_another_revision():
    assert rm.resolve({"model": DEFAULT["model"], "revision": "abc123"})["revision"] == "abc123"
    assert rm.resolve({"revision": None})["revision"] is None


def test_the_bundle_refuses_it_at_load():
    from types import SimpleNamespace

    from kgspin_core.flow.native_bundle import NativeBundle
    bundle = SimpleNamespace(_y={"relation_model": {"model": "acme/relations"}},
                             _refuse=lambda msg, *_a, **_k: ValueError(msg))
    with pytest.raises(ValueError, match="revision"):
        NativeBundle.relation_model.fget(bundle)
