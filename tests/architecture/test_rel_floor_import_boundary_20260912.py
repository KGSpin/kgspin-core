"""AMENDMENT-1 §3 — the floor map reaches rel formation through NativeBundle ONLY.

The per-source floor is the artifact's, and the artifact reaches the engine as
one object.  A rel-formation module that opened a bundle file, or reached for a
loader of its own, would be a second door onto the same declaration — and the
two doors would disagree the first time one of them learned about a new key.

This is a STRUCTURAL test on the import graph rather than a behavioural one,
because the failure it guards against is invisible in behaviour: a module that
reads the right numbers through the wrong door produces the right answer until
the day it does not.

Written for (build 2), and scoped to the
modules that read `relationships.<p>.confidence_floor` or stamp
`evidence_source`.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
CORE = REPO / "src" / "kgspin_core"

#: The rel-formation surface: the modules that stamp a rel-evidence source or
#: adjudicate an edge against the floor.
REL_FORMATION = (
    "flow/spine_bindings.py",
    "flow/agentic_bindings.py",
    "flow/_reading_worth.py",
    "capabilities/relationship_sources.py",
)

#: Anything that LOADS an artifact — off disk, or out of configuration — behind
#: the accessor's back.  `NativeBundle` itself is the door; these are windows.
#:
#: `json` is NOT on this list, and deliberately.  `agentic_bindings` serialises
#: an LLM request and parses its reply with it, which has nothing to do with the
#: artifact; banning the module outright would make this test a test of an
#: unrelated dependency, and the first lane that needed `json` for a good reason
#: would delete the boundary rather than the false positive.  The module that
#: adjudicates the floor is pinned separately below, where the ban is specific.
FORBIDDEN_MODULES = {
    "yaml",
    "kgspin_core.flow.bundle_loader",
}

#: The one legal door, named so the failure message can point at it.
THE_DOOR = "kgspin_core.flow.native_bundle.NativeBundle"


def _imports(path: pathlib.Path):
    """(module, line) for every import in the file, including function-local ones."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                yield node.module, node.lineno


@pytest.mark.parametrize("relative", REL_FORMATION)
def test_rel_formation_imports_no_bundle_file_reader(relative):
    path = CORE / relative
    assert path.exists(), f"{relative} moved; update this boundary test"
    offenders = [
        f"{relative}:{line}: imports {module}"
        for module, line in _imports(path)
        if module in FORBIDDEN_MODULES
        or module.endswith(".bundle_loader")
    ]
    assert not offenders, (
        f"rel formation must read the artifact through {THE_DOOR} and nothing "
        f"else — the floor map and the rel-evidence source names included:\n"
        + "\n".join(offenders))


#: `relationships.<REL>.confidence_floor`, gathered per predicate.
_THE_FLOOR_READ = ("{name: rel.confidence_floor for name, rel in "
                   "bundle.relationships.items()")


def test_the_adjudicating_module_parses_no_artifact_of_its_own():
    """`spine_bindings` reads the floor and refuses the edge, and it does that
    from the object the executor handed it — never from a file.

    Pinned as the ABSENCE of a JSON parser in the module, which is the cheapest
    true statement available: there is no legitimate reason for the binder to
    hold one, so its arrival is the signal.
    """
    text = (CORE / "flow" / "spine_bindings.py").read_text()
    modules = {module for module, _line in _imports(CORE / "flow" / "spine_bindings.py")}
    assert "json" not in modules, (
        "the module that adjudicates the per-source floor acquired a JSON "
        "parser; if it is now reading an artifact, that is the second door "
        f"this boundary exists to keep shut — the first is {THE_DOOR}")
    assert _THE_FLOOR_READ in text, (
        "…and the view is still how it gets the map, or this test is "
        "guarding a door nobody uses")


def test_the_floor_map_has_exactly_one_read_site_in_rel_formation():
    """One view read, through the bare-name indirection D4 established.

    A second call site is not merely redundant: the registry's taint tracker
    resolves a BARE-NAME call through the import map and cannot resolve
    `alias.fn(...)`, so a second, differently-spelled read is how the key stops
    being visible in the read-site registry.
    """
    source = (CORE / "flow" / "spine_bindings.py").read_text()
    assert source.count(_THE_FLOOR_READ) == 1, (
        "the view is read once, inside `_rel_confidence_floors`")
    judge = (CORE / "flow" / "_reading_worth.py").read_text()
    assert (source.count("_rel_confidence_floors("), judge.count("_rel_confidence_floors(")) == (1, 1), (
        "its definition and its ONE caller, the judge admission asks")


def test_the_source_names_are_read_from_the_one_authority():
    """No rel producer spells a source id as a bare literal.

    Quorum counts families and the floor is keyed by sources: in both cases a
    private copy of the string is a way for a vote — or an edge — to be judged
    by something nobody declared, with the receipt none the wiser.
    """
    for relative in ("flow/spine_bindings.py", "flow/agentic_bindings.py"):
        text = (CORE / relative).read_text()
        for literal in ('"evidence_source": "', "'evidence_source': '"):
            assert literal not in text, (
                f"{relative} stamps a rel-evidence source as a literal; import "
                f"the constant from kgspin_core.capabilities.relationship_sources")
