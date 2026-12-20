"""`lint_type_ambiguity` reads each type's `semantic_anchors` from `types_hierarchy`. The import of the key's name
once sat inside the module docstring, so any input with a `types_hierarchy` raised NameError."""
from __future__ import annotations

from kgspin_core.cli.type_validator import lint_type_ambiguity


def test_two_types_sharing_a_semantic_anchor_are_reported():
    patterns = {
        "entity_patterns": [{"name": "A"}, {"name": "B"}],
        "entity_constraints": {"types_hierarchy": {
            "A": {"semantic_anchors": {"en": ["shared phrase"]}},
            "B": {"semantic_anchors": {"en": ["Shared Phrase"]}},
        }},
    }
    warnings = lint_type_ambiguity(patterns)
    assert any(set(w.get("types") or ()) == {"A", "B"} for w in warnings), warnings
