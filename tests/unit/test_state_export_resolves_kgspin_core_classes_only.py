"""A state export names each class it holds as `module:qualname`; reading one back resolves only a class defined in a
kgspin_core module at exactly that name. A name that reaches something else through a kgspin_core module's imports (a
function such as `subprocess.run`, or a class defined elsewhere) is refused, and the class must be of the kind the
record expects: an object record a TypedObject (`rehydrate` calls it), `$enum` an enum, `$dc` a dataclass."""
from __future__ import annotations

import enum
import types

import pytest

from kgspin_core.algebra.markers import Derivation, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.flow import state_export
from kgspin_core.flow.state_export import StateExportError, rehydrate


@pytest.mark.parametrize("qual", [
    "kgspin_core.data_root:subprocess.run",     # a function, reached through data_root's `import subprocess`
    "kgspin_core.data_root:os.system",
    "kgspin_core.data_root:Path",               # a class, but defined in pathlib, not at this name
    "kgspin_core.data_root:no_such_name",
    "os:system",                                # not a kgspin_core module at all
])
def test_a_name_that_is_not_a_kgspin_core_class_is_refused(qual):
    with pytest.raises(StateExportError, match="refusing to instantiate"):
        state_export._resolve(qual, "a TypedObject")


@pytest.mark.parametrize("qual", ["kgspin_core..x:Y", "kgspin_core.:Y", "kgspin_core.x-y:Y", "kgspin_core.a b:Y",
                                  "kgspin_core.data_root:", "kgspin_core.data_root:a..b"])
def test_a_malformed_name_is_refused_before_any_import(qual, monkeypatch):
    def no_import(name, *a, **k):
        raise AssertionError(f"import attempted for {name!r}")
    monkeypatch.setattr(state_export, "importlib", types.SimpleNamespace(import_module=no_import))
    with pytest.raises(StateExportError, match="not a dotted name"):
        state_export._resolve(qual, "a TypedObject")


def test_an_unknown_kgspin_core_module_is_refused_with_its_name():
    with pytest.raises(StateExportError, match=r"kgspin_core\.nope"):
        state_export._resolve("kgspin_core.nope:X", "a TypedObject")


def test_a_kgspin_core_class_resolves_to_itself():
    assert state_export._resolve(state_export._qual(TypedObject), "a TypedObject") is TypedObject


def test_an_object_record_naming_a_function_is_refused_before_it_is_called():
    doc = {"schema": state_export.STATE_EXPORT_SCHEMA, "version": state_export.STATE_EXPORT_VERSION,
           "objects": {"o1": {"type": "kgspin_core.data_root:subprocess.run"}}}
    with pytest.raises(StateExportError, match="refusing to instantiate"):
        rehydrate(doc)


def test_an_object_record_naming_a_class_that_is_not_a_typed_object_is_refused():
    other = next(v for v in vars(state_export).values()
                 if isinstance(v, type) and issubclass(v, Exception) and v.__module__ == state_export.__name__)
    doc = {"schema": state_export.STATE_EXPORT_SCHEMA, "version": state_export.STATE_EXPORT_VERSION,
           "objects": {"o1": {"type": state_export._qual(other)}}}
    with pytest.raises(StateExportError, match="not a TypedObject"):
        rehydrate(doc)
    assert not issubclass(other, (TypedObject, enum.Enum))


def test_a_dc_record_naming_a_class_that_is_not_a_dataclass_is_refused():
    with pytest.raises(StateExportError, match="not a dataclass"):
        state_export._Decoder({})._dec_body({"$dc": state_export._qual(MarkerArray), "f": {}})


def test_an_enum_record_naming_a_class_that_is_not_an_enum_is_refused():
    with pytest.raises(StateExportError, match="not an enum"):
        state_export._Decoder({})._dec_body({"$enum": state_export._qual(Derivation), "name": "x"})
