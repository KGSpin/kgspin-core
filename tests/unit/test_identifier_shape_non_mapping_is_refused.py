"""A genre identifier-shape entry that is not a mapping is refused by name, not with an AttributeError."""
import pytest

from kgspin_core.master_binding.export import MalformedIdentifierShape, identifier_shapes_of


@pytest.mark.parametrize("entry", ["CIK-\\d+", ["id", "kind", "pat"], 7])
def test_a_non_mapping_shape_is_refused(entry):
    with pytest.raises(MalformedIdentifierShape):
        identifier_shapes_of({"identifier_shapes": [entry]})


def test_a_mapping_shape_still_compiles():
    (shape,) = identifier_shapes_of({"identifier_shapes": [{"id": "cik", "key_kind": "cik", "pattern": r"CIK (\d+)"}]})
    assert shape.id == "cik"
