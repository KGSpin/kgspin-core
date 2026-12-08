"""BUG-733 (core half): rung (i) ``identity_key`` binds only a COVERED type, only to a master of
an authority that type declares.

On the bound copy (B0, 2026-10-21) the filer's identity sat on rows of types the coverage
declaration does not cover, and rung (i), evaluated before coverage, bound them to the filer's
company master: 104 COMMERCIAL_OFFERING and 2 AMBIGUOUS entities. The ruling lets rung (i)
override a covered type's out-of-coverage CONDITIONS (a filer's legal form); it never lets an
uncovered type bind to a master of another type. Invented ids and names throughout.

MUST-FAIL (verified at main 718fe0bf2: 3 failed, 2 passed): the two uncovered entities come back
``bound`` by ``identity_key`` to the filer's master, and so does a covered type (UNIVERSITY) whose
declared authorities do not include the filer's.
"""

from __future__ import annotations

import pytest

from kgspin_core.master_binding import MasterBindingService, bind_master


#: set 4 (rule 7): the hierarchy is the COMPILED ARTIFACT's `relationships.<REL>.hierarchy`; this
#: test's artifact, written in the compiled shape
COMPILED = {"relationships": {}}


def _service_from(data):
    return MasterBindingService.from_mapping(data, compiled=COMPILED)


FILER = "cik:0000001"


def _service():
    return _service_from({
        "versions": {"policy_version": "pol-1", "coverage_version": "cov-1",
                     "snapshot_version": "snap-1"},
        "masters": [
            {"master_id": FILER, "authority": "cik", "name": "LOREM CORP",
             "display_name": "Lorem", "aliases": [{"surface": "lorem", "kind": "name"}]},
            {"master_id": "ror:x1", "authority": "ror", "name": "Schola Lorem", "aliases": []},
        ],
        "policy": {"suffix_tiers": {"safe": ["corp", "inc"], "ambiguous": ["group"]}},
        "coverage": {
            "uncovered_condition": "type_not_covered",
            "types": {
                "COMPANY": {
                    "authorities": ["cik"],
                    # the ruling's case: a covered type's condition rung (i) overrides
                    "out_of_coverage": [{"id": "foreign_form", "kind": "trailing_token",
                                         "tokens": ["xg"]}],
                },
                "UNIVERSITY": {"authorities": ["ror"]},
                # COMMERCIAL_OFFERING and AMBIGUOUS: no authority (absent, and declared empty)
                "COMMERCIAL_OFFERING": {"authorities": []},
            },
        },
        "key_shapes": {"identity_kinds": {"cik": {"zero_pad": 7}}},
    })


def _filer_entity(eid, text, etype):
    return {"id": eid, "text": text, "entity_type": etype,
            "protagonist": {"identity": FILER, "placeholder": False}}


def _doc(*entities):
    return {"doc_id": "doc-733", "entities": list(entities), "relationships": [],
            "structured_fields": {}, "identifier_matches": [], "declared_attributes": []}


def _binding(result, old):
    new = result.id_map[old]
    return next(e for e in result.document["entities"] if e["id"] == new)["binding"]


@pytest.fixture(scope="module")
def result():
    return bind_master(_doc(
        _filer_entity("c1", "Lorem Corp", "COMPANY"),
        _filer_entity("o1", "Lorem Widget", "COMMERCIAL_OFFERING"),
        _filer_entity("a1", "Lorem Thing", "AMBIGUOUS"),
        _filer_entity("c2", "Lorem Xg", "COMPANY"),
        _filer_entity("u1", "Lorem Hall", "UNIVERSITY"),
    ), _service())


@pytest.mark.parametrize("old", ["o1", "a1"])
def test_an_uncovered_type_carrying_the_filer_identity_stays_out_of_coverage(result, old):
    b = _binding(result, old)
    assert b["state"] == "unmastered:out_of_coverage", b
    assert b["coverage_condition"] == "type_not_covered", b
    assert not str(result.id_map[old]).startswith("cik:")


def test_a_company_with_the_same_identity_still_binds(result):
    b = _binding(result, "c1")
    assert result.id_map["c1"] == FILER
    assert b["state"] == "bound" and b["rule"] == "identity_key", b


def test_the_identity_key_still_overrides_a_covered_types_condition(result):
    """The ruling is untouched: a COMPANY whose legal form is an out-of-coverage
    condition still binds through the filer's identity."""
    b = _binding(result, "c2")
    assert result.id_map["c2"] == FILER
    assert b["state"] == "bound" and b["rule"] == "identity_key", b


def test_a_covered_type_never_binds_to_a_master_of_an_authority_it_does_not_declare(result):
    """UNIVERSITY declares `ror`, not `cik`: the filer's identity is not a key for it."""
    assert result.id_map["u1"] != FILER
    assert _binding(result, "u1").get("rule") != "identity_key"
