"""Object enumeration walks the longest candidate at a position: a nested shorter name at the same start ("Dolor"
inside "Dolor Sit Amet") does not stop the list."""
from types import SimpleNamespace

from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.execution import _native_formation, _object_enumeration
from kgspin_core.flow import spine_bindings as sb


def _obj(name, start):
    return TypedObject(object_id=f"d:{name.lower()}", markers=MarkerArray(),
                       attributes={"surface": name, "all_spans": [(start, start + len(name))]})


def test_a_nested_candidate_does_not_end_the_enumeration(monkeypatch):
    text = "Lorem sells Ipsum, Dolor Sit Amet and Consectetur."
    subject, head = _obj("Lorem", 0), _obj("Ipsum", text.index("Ipsum"))
    nested, whole = _obj("Dolor", text.index("Dolor")), _obj("Dolor Sit Amet", text.index("Dolor"))
    last = _obj("Consectetur", text.index("Consectetur"))
    monkeypatch.setattr(_native_formation, "formation_block", lambda bundle, predicate: {})
    monkeypatch.setattr(_object_enumeration, "policy_from_block", lambda block: _object_enumeration.EnumerationPolicy(
        enabled=True, separators=(",", "and"), separators_declared=True))
    monkeypatch.setattr(sb, "_with_item_leads", lambda _bundle, policy: policy)
    bundle = SimpleNamespace(relationships={"sells": SimpleNamespace(object_types=("COMMERCIAL_OFFERING",))})
    scope = [(0, subject), (text.index("Ipsum"), head), (text.index("Dolor"), nested),
             (text.index("Dolor"), whole), (text.index("Consectetur"), last)]
    seats = sb._enumerated_object_seats(bundle, SimpleNamespace(predicate="sells"), {"start": 0, "text": text},
                                        scope, subject, head)
    assert [o.attributes["surface"] for o, _c in seats] == ["Ipsum", "Dolor Sit Amet", "Consectetur"]
