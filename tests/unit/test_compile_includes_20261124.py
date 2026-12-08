"""kgspin_core.compile.includes: include and reference resolution.

Neutral placeholder data only (alpha, beta, ...); no domain vocabulary.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from kgspin_core.compile.includes import (
    CrossChecks,
    EntryKind,
    FieldType,
    IncludeRefused,
    check_cross_lists,
    resolve,
)

FT = {
    "fw": FieldType.words(),
    "cw": FieldType.words(),
    "pats": FieldType.pattern(),
    "forms": FieldType.legal_form(provenance_keys=("note",)),
    "roles": FieldType.map_of(("left", "right"), EntryKind.WORDS),
    "order": FieldType.single(),
    "nested.deep": FieldType.words(),
}
NO_CHECKS = CrossChecks()
CHECKS = CrossChecks(legal_form_field="forms", one_block_fields=("fw", "cw"), cue_field="cw")

LIB = "lib/one@1.0.0"
LIB_FILE = {
    "version": "1.0.0",
    "lists": {
        "fw": {"type": "words", "entries": ["beta", "gamma"]},
        "fw2": {"type": "words", "entries": ["gamma", "delta"]},
        "pats": {"type": "pattern", "entries": [{"key": "p1", "pattern": "a+", "meaning": "m1"},
                                                {"key": "p2", "pattern": "b+", "meaning": "m2", "enabled": False}]},
        "forms": {"type": "legal_form", "entries": [{"form": "Kx", "aliases": ["K.X."], "note": "n1"},
                                                    {"form": "Qv"}]},
        "roles": {"type": "map", "of": "words", "entries": {"left": ["l1", "l2"], "right": ["r1"]}},
        "order": {"type": "single", "value": "sov"},
        "nested_ref": {"type": "words", "entries": ["eps", {"ref": "lib/one@1.0.0#fw"}]},
    },
}


def _write(root: Path, ident: str, doc) -> Path:
    path = root / f"{ident}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    _write(tmp_path, LIB, LIB_FILE)
    _write(tmp_path, "inc/one@1.0.0", {"version": "1.0.0", "fields": {
        "fw": ["i1", {"ref": f"{LIB}#fw"}], "cw": ["c1"], "order": "svo"}})
    _write(tmp_path, "inc/two@1.0.0", {"version": "1.0.0", "fields": {"fw": ["i2"], "nested": {"deep": ["d2"]}}})
    return tmp_path


def _resolve(source, root, checks=NO_CHECKS, **kw):
    return resolve(source, root=root, field_types=FT, cross_checks=checks, **kw)


def _ref(name: str) -> dict:
    return {"ref": f"{LIB}#{name}"}


def _sources(res, name):
    return [o["source"] for o in res.origins[name]]


# ------------------------------------------------------------------------------------------- explosion / override

def test_explosion_in_place_and_in_order(root):
    res = _resolve({"fw": ["alpha", _ref("fw"), "omega", _ref("fw2")]}, root)
    assert res.fields["fw"] == ["alpha", "beta", "gamma", "omega", "delta"]
    ref1, ref2 = f"{LIB}#fw", f"{LIB}#fw2"
    assert _sources(res, "fw") == ["inline", ref1, [ref1, ref2], "inline", ref2]
    assert all(o["removed_by_not"] is False for o in res.origins["fw"])


@pytest.mark.parametrize("source, expected_fw, expected_src", [
    ({"include": [{"include": "inc/one@1.0.0"}]}, ["i1", "beta", "gamma"], ["inc/one@1.0.0", f"{LIB}#fw",
                                                                            f"{LIB}#fw"]),
    ({"include": [{"include": "inc/one@1.0.0"}, {"include": "inc/two@1.0.0"}]}, ["i2"], ["inc/two@1.0.0"]),
    ({"include": [{"include": "inc/two@1.0.0"}, {"include": "inc/one@1.0.0"}]}, ["i1", "beta", "gamma"],
     ["inc/one@1.0.0", f"{LIB}#fw", f"{LIB}#fw"]),
    ({"include": [{"include": "inc/one@1.0.0"}, {"include": "inc/two@1.0.0"}], "fw": ["own"]}, ["own"], ["inline"]),
], ids=["one-include", "later-include-wins", "order-matters", "bundle-wins"])
def test_override_order(root, source, expected_fw, expected_src):
    res = _resolve(source, root)
    assert res.fields["fw"] == expected_fw
    assert _sources(res, "fw") == expected_src


def test_override_is_per_field_and_nothing_implied(root):
    res = _resolve({"include": [{"include": "inc/one@1.0.0"}, {"include": "inc/two@1.0.0"}]}, root)
    assert res.fields["cw"] == ["c1"]                   # only include one sets it
    assert res.fields["nested.deep"] == ["d2"]          # dotted path inside an include's fields
    assert res.fields["order"] == "svo"
    assert "pats" not in res.fields and "roles" not in res.fields   # absent stays absent
    assert res.includes == ("inc/one@1.0.0", "inc/two@1.0.0")


def test_dotted_field_in_bundle_source(root):
    res = _resolve({"nested": {"deep": ["x1"]}}, root)
    assert res.fields["nested.deep"] == ["x1"]


# ------------------------------------------------------------------------------------------- types accepted

def test_pattern_accepted_and_normalised(root):
    res = _resolve({"pats": [{"key": "p0", "pattern": "c+", "meaning": "m0"}, _ref("pats")]}, root)
    assert res.fields["pats"] == [
        {"key": "p0", "pattern": "c+", "meaning": "m0", "enabled": True},
        {"key": "p1", "pattern": "a+", "meaning": "m1", "enabled": True},
        {"key": "p2", "pattern": "b+", "meaning": "m2", "enabled": False}]


def test_legal_form_accepted_and_normalised(root):
    res = _resolve({"forms": [_ref("forms"), {"form": "Zw", "enabled": False}]}, root)
    assert res.fields["forms"] == [{"form": "Kx", "aliases": ["K.X."], "enabled": True, "note": "n1"},
                                   {"form": "Qv", "enabled": True}, {"form": "Zw", "enabled": False}]


def test_map_inline_with_ref_per_key_and_whole_map_ref(root):
    res = _resolve({"roles": {"left": ["l0", {"ref": f"{LIB}#fw"}]}}, root)
    assert res.fields["roles"] == {"left": ["l0", "beta", "gamma"]}
    assert [o["source"] for o in res.origins["roles"]["left"]] == ["inline", f"{LIB}#fw", f"{LIB}#fw"]
    assert res.removed["roles"] == {"left": []}
    whole = _resolve({"roles": _ref("roles")}, root)
    assert whole.fields["roles"] == {"left": ["l1", "l2"], "right": ["r1"]}
    assert whole.origins["roles"]["right"] == [{"source": f"{LIB}#roles", "removed_by_not": False}]


@pytest.mark.parametrize("value, expected, src", [
    ("svo", "svo", "inline"), (3, 3, "inline"), (_ref("order"), "sov", f"{LIB}#order")])
def test_single_inline_and_ref(root, value, expected, src):
    res = _resolve({"order": value}, root)
    assert res.fields["order"] == expected
    assert res.origins["order"] == {"source": src, "removed_by_not": False}
    assert "order" not in res.removed


def test_literal_dash_token_is_kept(root):
    res = _resolve({"fw": ["-", "alpha", "--"]}, root)
    assert res.fields["fw"] == ["-", "alpha", "--"]


def test_empty_list_is_declared_empty(root):
    res = _resolve({"fw": []}, root)
    assert res.fields["fw"] == [] and res.origins["fw"] == [] and res.removed["fw"] == []


# ------------------------------------------------------------------------------------------- dedupe

def test_dedupe_keeps_first_position_with_both_origins(root):
    res = _resolve({"fw": ["beta", "alpha", _ref("fw")]}, root)
    assert res.fields["fw"] == ["beta", "alpha", "gamma"]
    assert res.origins["fw"][0] == {"source": ["inline", f"{LIB}#fw"], "removed_by_not": False}


def test_legal_form_dedupe_by_key_keeps_first_provenance(root):
    res = _resolve({"forms": [{"form": "Kx", "aliases": ["K.X."]}, _ref("forms")]}, root)
    assert res.fields["forms"][0] == {"form": "Kx", "aliases": ["K.X."], "enabled": True}
    assert res.origins["forms"][0]["source"] == ["inline", f"{LIB}#forms"]


# ------------------------------------------------------------------------------------------- {not}

@pytest.mark.parametrize("field, value, gone, kept", [
    ("fw", [_ref("fw"), {"not": "beta"}], "beta", ["gamma"]),
    ("pats", [_ref("pats"), {"not": "p1"}], {"key": "p1", "pattern": "a+", "meaning": "m1", "enabled": True},
     [{"key": "p2", "pattern": "b+", "meaning": "m2", "enabled": False}]),
    ("forms", [_ref("forms"), {"not": "k x"}], {"form": "Kx", "aliases": ["K.X."], "enabled": True, "note": "n1"},
     [{"form": "Qv", "enabled": True}]),
], ids=["words", "pattern-by-key", "legal-form-by-normalised-form"])
def test_not_removes_and_records(root, field, value, gone, kept):
    res = _resolve({field: value}, root)
    assert res.fields[field] == kept
    assert res.removed[field] == [{"value": gone, "source": f"{LIB}#{field}", "removed_by_not": True,
                                   "not_position": 1, "not_source": "inline"}]
    assert len(res.origins[field]) == len(res.fields[field])


def test_not_written_in_an_include_names_its_file(root):
    _write(root, "inc/neg@1.0.0", {"version": "1.0.0", "fields": {"fw": [_ref("fw"), {"not": "gamma"}]}})
    res = _resolve({"include": [{"include": "inc/neg@1.0.0"}]}, root)
    assert res.fields["fw"] == ["beta"]
    assert res.removed["fw"][0]["not_source"] == "inc/neg@1.0.0"


def test_not_removes_a_deduped_entry_with_both_origins(root):
    res = _resolve({"fw": ["beta", _ref("fw"), {"not": "beta"}]}, root)
    assert res.fields["fw"] == ["gamma"]
    assert res.removed["fw"][0]["source"] == ["inline", f"{LIB}#fw"]


# ------------------------------------------------------------------------------------------- hashes

def test_file_hash_recorded(root):
    res = _resolve({"fw": [_ref("fw")], "include": [{"include": "inc/two@1.0.0"}]}, root)
    expect = hashlib.sha256((root / f"{LIB}.yaml").read_bytes()).hexdigest()
    assert res.files[LIB] == {"path": f"{LIB}.yaml", "sha256": expect}
    assert set(res.files) == {LIB, "inc/two@1.0.0"}
    assert res.compiled()["files"][LIB]["sha256"] == expect


def test_hash_matching_expected_passes(root):
    sha = hashlib.sha256((root / f"{LIB}.yaml").read_bytes()).hexdigest()
    _resolve({"fw": [_ref("fw")]}, root, expected_hashes={LIB: sha})


def test_custom_locate(root):
    (root / "alt").mkdir()
    (root / "alt" / "one-v1.0.0.json").write_text(json.dumps(LIB_FILE), encoding="utf-8")
    res = _resolve({"fw": [_ref("fw")]}, root, locate=lambda f, v: f"alt/{f.rsplit('/', 1)[-1]}-v{v}.json")
    assert res.fields["fw"] == ["beta", "gamma"] and res.files[LIB]["path"] == "alt/one-v1.0.0.json"


# ------------------------------------------------------------------------------------------- refusals

REFUSALS = [
    # grammar
    ("ref-bad-version", {"fw": [{"ref": "lib/one@1.0#fw"}]}, "bad_ref"),
    ("ref-no-list", {"fw": [{"ref": "lib/one@1.0.0"}]}, "bad_ref"),
    ("ref-dotdot", {"fw": [{"ref": "../one@1.0.0#fw"}]}, "bad_ref"),
    ("ref-extra-key", {"fw": [{"ref": f"{LIB}#fw", "x": 1}]}, "bad_ref"),
    ("not-extra-key", {"fw": [{"not": "beta", "x": 1}]}, "bad_not"),
    ("not-non-string", {"fw": [_ref("fw"), {"not": 3}]}, "bad_not"),
    ("include-bare-string", {"include": ["inc/one@1.0.0"]}, "bad_include"),
    ("include-not-list", {"include": {"include": "inc/one@1.0.0"}}, "bad_include"),
    ("include-twice", {"include": [{"include": "inc/one@1.0.0"}, {"include": "inc/one@1.0.0"}]}, "bad_include"),
    ("include-lists-only-file", {"include": [{"include": LIB}]}, "bad_include"),
    # files
    ("unknown-file", {"fw": [{"ref": "lib/none@1.0.0#fw"}]}, "unknown_file"),
    ("unknown-version", {"fw": [{"ref": "lib/one@9.9.9#fw"}]}, "unknown_file"),
    ("unknown-list", {"fw": [_ref("nope")]}, "unknown_list"),
    ("unknown-include", {"include": [{"include": "inc/none@1.0.0"}]}, "unknown_file"),
    # types
    ("ref-wrong-type-words<-pattern", {"fw": [_ref("pats")]}, "wrong_type"),
    ("ref-wrong-type-pattern<-words", {"pats": [_ref("fw")]}, "wrong_type"),
    ("ref-wrong-type-forms<-words", {"forms": [_ref("fw")]}, "wrong_type"),
    ("ref-wrong-type-map<-words", {"roles": _ref("fw")}, "wrong_type"),
    ("ref-wrong-type-single<-words", {"order": _ref("fw")}, "wrong_type"),
    ("ref-wrong-type-words<-map", {"fw": [_ref("roles")]}, "wrong_type"),
    ("words-int", {"fw": ["alpha", 7]}, "bad_entry"),
    ("words-bool", {"fw": [True]}, "bad_entry"),
    ("words-empty", {"fw": [""]}, "bad_entry"),
    ("words-record", {"fw": [{"word": "alpha"}]}, "bad_entry"),
    ("words-null-field", {"fw": None}, "bad_value"),
    ("words-scalar-field", {"fw": "alpha"}, "bad_value"),
    ("pattern-missing-meaning", {"pats": [{"key": "k", "pattern": "a"}]}, "bad_entry"),
    ("pattern-unknown-key", {"pats": [{"key": "k", "pattern": "a", "meaning": "m", "x": 1}]}, "unknown_key"),
    ("pattern-enabled-not-bool", {"pats": [{"key": "k", "pattern": "a", "meaning": "m", "enabled": "yes"}]},
     "bad_entry"),
    ("pattern-does-not-compile", {"pats": [{"key": "k", "pattern": "(", "meaning": "m"}]}, "bad_entry"),
    ("pattern-string", {"pats": ["a+"]}, "bad_entry"),
    ("form-missing", {"forms": [{"aliases": ["Kx"]}]}, "bad_entry"),
    ("form-no-alnum", {"forms": [{"form": ".."}]}, "bad_entry"),
    ("form-aliases-string", {"forms": [{"form": "Kx", "aliases": "K.X."}]}, "bad_entry"),
    ("form-undeclared-provenance", {"forms": [{"form": "Kx", "other": "v"}]}, "unknown_key"),
    ("form-provenance-mapping", {"forms": [{"form": "Kx", "note": {"a": 1}}]}, "bad_entry"),
    ("map-unknown-key", {"roles": {"middle": ["m"]}}, "unknown_key"),
    ("map-list", {"roles": ["l1"]}, "bad_value"),
    ("map-not-in-place", {"roles": {"not": "l1"}}, "bad_not"),
    ("single-list", {"order": ["svo"]}, "bad_value"),
    ("single-not", {"order": {"not": "svo"}}, "bad_not"),
    # dedupe and negation
    ("not-unmatched", {"fw": [_ref("fw"), {"not": "betta"}]}, "not_unmatched"),
    ("not-matches-alias-only", {"forms": [{"form": "Kx", "aliases": ["Kxq"]}, {"not": "Kxq"}]}, "not_unmatched"),
    ("not-duplicate", {"fw": [_ref("fw"), {"not": "beta"}, {"not": "beta"}]}, "duplicate_not"),
    ("pattern-key-conflict", {"pats": [{"key": "p1", "pattern": "z", "meaning": "m"}, _ref("pats")]},
     "conflicting_duplicate"),
    ("form-key-conflict", {"forms": [{"form": "K.X"}, _ref("forms")]}, "conflicting_duplicate"),
    ("form-key-collision", {"forms": [{"form": "Kx"}, {"form": "Rr", "aliases": ["kx"]}]}, "key_collision"),
    ("nested-ref", {"fw": [_ref("nested_ref")]}, "nested_ref"),
]


@pytest.mark.parametrize("source, code", [r[1:] for r in REFUSALS], ids=[r[0] for r in REFUSALS])
def test_refusals(root, source, code):
    with pytest.raises(IncludeRefused) as exc:
        _resolve(source, root)
    assert exc.value.code == code, str(exc.value)
    assert str(exc.value).startswith(f"[{code}]")


def test_refusal_names_field_entry_and_ref(root):
    with pytest.raises(IncludeRefused) as exc:
        _resolve({"fw": [_ref("pats")]}, root)
    assert exc.value.field == "fw" and exc.value.ref == f"{LIB}#pats" and "pattern" in exc.value.rule
    with pytest.raises(IncludeRefused) as exc:
        _resolve({"fw": ["alpha", _ref("fw"), {"not": "betta"}]}, root)
    assert exc.value.field == "fw" and exc.value.entry == "inline[2]"


@pytest.mark.parametrize("ident, doc, code", [
    ("inc/nest@1.0.0", {"version": "1.0.0", "include": [{"include": "inc/one@1.0.0"}], "fields": {}},
     "nested_include"),
    ("inc/badver@1.0.0", {"version": "2.0.0", "fields": {}}, "version_mismatch"),
    ("inc/floatver@1.0.0", {"version": 1.0, "fields": {}}, "bad_file"),
    ("inc/extra@1.0.0", {"version": "1.0.0", "fields": {}, "other": 1}, "bad_file"),
    ("inc/unknownfield@1.0.0", {"version": "1.0.0", "fields": {"zz": ["a"]}}, "unknown_field"),
    ("inc/unknownnested@1.0.0", {"version": "1.0.0", "fields": {"nested": {"zz": ["a"]}}}, "unknown_field"),
], ids=["nested-include", "version-mismatch", "unquoted-version", "unknown-top-key", "unknown-field",
        "unknown-nested-field"])
def test_include_file_refusals(root, ident, doc, code):
    _write(root, ident, doc)
    with pytest.raises(IncludeRefused) as exc:
        _resolve({"include": [{"include": ident}]}, root)
    assert exc.value.code == code, str(exc.value)


def test_unparseable_file_refused(root):
    (root / "inc").mkdir(exist_ok=True)
    (root / "inc" / "broken@1.0.0.yaml").write_text("version: [unclosed\n", encoding="utf-8")
    with pytest.raises(IncludeRefused) as exc:
        _resolve({"include": [{"include": "inc/broken@1.0.0"}]}, root)
    assert exc.value.code == "bad_file"


def test_hash_mismatch_refused(root):
    with pytest.raises(IncludeRefused) as exc:
        _resolve({"fw": [_ref("fw")]}, root, expected_hashes={LIB: "0" * 64})
    assert exc.value.code == "hash_mismatch"


def test_locate_outside_root_refused(root):
    with pytest.raises(IncludeRefused) as exc:
        _resolve({"fw": [_ref("fw")]}, root, locate=lambda f, v: f"../{f}@{v}.yaml")
    assert exc.value.code == "outside_root"


@pytest.mark.parametrize("make", [
    lambda: FieldType(EntryKind.MAP, keys=("a",)),
    lambda: FieldType.map_of((), EntryKind.WORDS),
    lambda: FieldType.map_of(("a", "a"), EntryKind.WORDS),
    lambda: FieldType.map_of(("ref",), EntryKind.WORDS),
    lambda: FieldType.map_of(("a",), EntryKind.SINGLE),
    lambda: FieldType(EntryKind.WORDS, keys=("a",)),
    lambda: FieldType(EntryKind.WORDS, provenance_keys=frozenset({"note"})),
    lambda: FieldType.legal_form(provenance_keys=("aliases",)),
], ids=["map-no-inner", "map-no-keys", "map-dup-keys", "map-marker-key", "map-of-single", "words-keys",
        "words-provenance", "provenance-shadows-record-key"])
def test_bad_field_type_refused(make):
    with pytest.raises(IncludeRefused) as exc:
        make()
    assert exc.value.code == "bad_field_type"


@pytest.mark.parametrize("field_types", [{"x__origins": FieldType.words()}, {"x": "words"}, {"": FieldType.words()}])
def test_bad_field_table_refused(root, field_types):
    with pytest.raises(IncludeRefused) as exc:
        resolve({}, root=root, field_types=field_types, cross_checks=NO_CHECKS)
    assert exc.value.code == "bad_field_type"


# ------------------------------------------------------------------------------------------- cross-list (I6)

def test_cross_list_n_refused_at_compile(root):
    with pytest.raises(IncludeRefused) as exc:
        _resolve({"forms": [_ref("forms")], "fw": ["alpha", "k.x"]}, root, CHECKS)
    assert exc.value.code == "one_block_n" and exc.value.field == "fw" and exc.value.entry == "k.x"


def test_cross_list_n_disabled_form_passes_and_absent_side_skips(root):
    _resolve({"forms": [{"form": "Kx", "enabled": False}], "fw": ["kx"]}, root, CHECKS)
    _resolve({"forms": [_ref("forms")]}, root, CHECKS)          # no words field present: nothing to compare


def test_cross_list_n_on_compiled_fields_for_the_loader():
    fields = {"forms": [{"form": "Kx", "aliases": ["Kxx"], "enabled": True}], "cw": ["KXX"]}
    with pytest.raises(IncludeRefused) as exc:
        check_cross_lists(fields, CHECKS)
    assert exc.value.code == "one_block_n"


@pytest.mark.parametrize("anchor, code", [
    ({"source": "pack/forms", "position": "leading"}, "anchor_position_j"),
    ({"source": "lib/one@1.0.0#cw", "surface": "strip"}, "anchor_surface_k"),
    ({"source": "pack/cw", "surface": "replace"}, "anchor_surface_k"),
], ids=["j-position", "k-strip-ref-source", "k-replace"])
def test_cross_list_anchor_refusals(root, anchor, code):
    types = {"TYPE_A": {"anchors": [anchor]}}
    with pytest.raises(IncludeRefused) as exc:
        _resolve({"fw": ["alpha"]}, root, CHECKS, anchor_types=types)
    assert exc.value.code == code
    with pytest.raises(IncludeRefused):
        check_cross_lists({}, CHECKS, types)


def test_cross_list_anchor_allowed(root):
    types = {"TYPE_A": {"anchors": [{"source": "pack/forms", "position": "end_of_name"},
                                    {"source": "pack/cw", "surface": "keep"}]}}
    _resolve({"fw": ["alpha"]}, root, CHECKS, anchor_types=types)


# ------------------------------------------------------------------------------------------- shape / determinism

def _full_source():
    return {"include": [{"include": "inc/one@1.0.0"}], "fw": ["alpha", _ref("fw"), {"not": "gamma"}, "-"],
            "pats": [_ref("pats")], "forms": [_ref("forms")], "roles": {"left": ["l0"], "right": [_ref("fw2")]},
            "order": _ref("order")}


def test_compiled_shape(root):
    out = _resolve(_full_source(), root, CHECKS).compiled()
    assert set(out) == {"lists", "files", "includes", "resolver"}
    lists = out["lists"]
    for name in ("fw", "pats", "forms", "cw"):
        assert len(lists[name + "__origins"]) == len(lists[name])
        assert name + "__removed" in lists
    assert lists["fw__removed"][0]["value"] == "gamma"
    assert set(lists["roles__origins"]) == {"left", "right"}
    assert lists["order__origins"] == {"source": f"{LIB}#order", "removed_by_not": False}
    assert "order__removed" not in lists
    assert out["includes"] == ["inc/one@1.0.0"]


def test_determinism_byte_identical(root):
    a = json.dumps(_resolve(_full_source(), root, CHECKS).compiled(), sort_keys=True)
    b = json.dumps(_resolve(_full_source(), root, CHECKS).compiled(), sort_keys=True)
    assert a == b
