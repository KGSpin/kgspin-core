"""NO bundle read in ``src/`` may carry an engine-side default.


## The defect this ends

``getattr(bundle, "some_key", default)`` looks like configuration with a
sensible fallback. On the v6.3 engine it is usually something else: the compiled
artifact declares a fixed set of keys, ``NativeBundle`` exposes an accessor per
key it serves, and ``NativeBundle.__getattr__`` RAISES for everything else. A
defaulted read SWALLOWS that raise. So a read of a key no artifact can carry
returns its default forever, silently, and the lever above it never fires while
looking exactly like a lever that is merely turned off.

That is not hypothetical. This sprint converted 177 such reads and found, among
them, a dependency-anchor matcher that could never build a spec, a cross-chunk
stitcher that returned at its first guard, a honorific coalescer stripping
nothing while the artifact carried the honorifics inline, and a preprocessor
chain that was empty on every run — each of them shipped, reviewed, and
measured. None of it failed; it all no-opped.

## The rule

Two spellings, and only two:

* **a key the artifact serves** -> read it directly, ``bundle.ontology``.
  If it is ever absent the read RAISES, which is the point: the engine stops
  instead of quietly running on a fallback nobody chose.
* **a key the artifact does not serve** -> there is no read. The branch is
  deleted and the value it could only ever take is written as the constant it
  is, with the reason beside it.

The one sanctioned exception is a declared read HELPER whose key is a parameter
(``stamping/_f16_reads.py``): it is declared in
``_bundle_read_declarations.BUNDLE_READ_HELPERS`` so the registry still records
every call site, and its keys are baselined as ghosts so the tolerated state is
visible. That is why this gate matches on a LITERAL key — a parameterised read
is a different, declared mechanism, not a way around this rule.

## Why the detector is tested against a plant

A gate that scans for a pattern is worth exactly what its pattern is worth, and
a scanner that silently matches nothing passes forever.
:func:`test_the_detector_catches_a_planted_read` therefore feeds the detector a
module that DOES contain a defaulted read and asserts it is found. Without it,
this file could be broken by a one-character typo in a regex and still be green
on every run — the same false-confidence shape the rule above exists to end.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import textwrap

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "kgspin_core"


def _read_declarations():
    """``execution/_bundle_read_declarations.py``, loaded BY PATH.

    It holds only constants, precisely so the registry generator and this test
    can load it outside the package (its own "IMPORT-LIGHT CONTRACT").
    """
    path = SRC / "execution" / "_bundle_read_declarations.py"
    spec = importlib.util.spec_from_file_location("_kgspin_read_decls", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _baselined() -> set[tuple[str, str]]:
    """The tolerated (file, key) pairs, from the mechanism's own list.

    Read from ``execution/_bundle_read_declarations.py`` rather than restated
    here. A gate that keeps its own copy of the exception list is a second
    source of truth that drifts from the first, which is the defect this repo's
    derived-artifact gate exists to prevent — and it would let a read be
    tolerated by one mechanism and invisible to the other.

    The module is loaded BY PATH, honouring its own import-light contract (it
    holds only constants precisely so the generator and this test can load it
    outside the package).
    """
    # the
    # BASELINED_GHOST_READS exemption is DELETED — no defaulted read of an
    # unserved key is tolerated, so nothing is baselined.
    return set()

#: Receiver names that denote a bundle at a read site. Matched on the NAME, so
#: ``bundle``, ``self.bundle``, ``_bundle(ctx)`` and any receiver whose name
#: contains "bundle" are all covered — the AC-1 grep only knew the first three.
_BUNDLE_NAMES = {"bundle", "b", "_bundle", "nb", "native", "native_bundle", "bnd"}


def _receiver_name(node: ast.AST) -> str | None:
    """The name to test, for each receiver spelling a read site actually uses."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
    return None


def _module_string_constants(tree: ast.Module) -> dict[str, str]:
    """Module-level ``NAME = "literal"`` bindings, so a named key is still a key.

    Without this, ``getattr(bundle, DOMAIN_ONTOLOGY_FIELD, None)`` reads as a
    dynamic access and slips the gate — and naming your key would be a one-line
    way to reintroduce exactly the defect this file forbids. The registry
    generator resolves these the same way, which is why a read behind a constant
    is a LITERAL read to both of us and needs no dynamic declaration.
    """
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out[target.id] = node.value.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            out[node.target.id] = node.value.value
    return out


def _defaulted_reads(source: str, label: str) -> list[tuple[str, str]]:
    """Every defaulted bundle read in ``source``, as ``(key, rendered site)``.

    A key is "literal" if it is a string constant OR a module-level name bound
    to one.
    """
    findings: list[tuple[str, str]] = []
    tree = ast.parse(source)
    constants = _module_string_constants(tree)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) == 3):
            continue
        name = _receiver_name(node.args[0])
        if name is None:
            continue
        lowered = name.lower()
        if not (lowered in _BUNDLE_NAMES or "bundle" in lowered):
            continue
        key_node = node.args[1]
        if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
            key = key_node.value
        elif isinstance(key_node, ast.Name) and key_node.id in constants:
            key = constants[key_node.id]
        else:
            # A genuinely dynamic key is the declared-helper mechanism
            # (BUNDLE_READ_HELPERS / DECLARED_DYNAMIC_BUNDLE_READS), not this
            # defect — those are enforced by the registry generator instead.
            continue
        findings.append((key, f"{label}:{node.lineno}  "
                              f"getattr({ast.unparse(node.args[0])}, {key!r}, "
                              f"{ast.unparse(node.args[2])})"))
    return findings


def _helper_call_sites(source: str, label: str, helpers: dict) -> list[tuple[str, str]]:
    """Reads made through a DECLARED read helper, one per literal-key call site.

    The generator records these the same way, and it must: a helper takes its
    key as a parameter, so without walking its CALL SITES the reads would be
    invisible to both of us — which is the coverage hole
    ``BUNDLE_READ_HELPERS`` exists to close.

    These are not offences. They are counted so
    :func:`test_every_baselined_read_still_exists` can tell a baselined read
    that is still there from one that has been removed.
    """
    found: list[tuple[str, str]] = []
    tree = ast.parse(source)
    # Resolve module-level string constants here too. The `getattr` scan already
    # does, and a helper called with a NAMED key (`awaiting_artifact_key(
    # ANCHOR_HEAD_GATE, …)`) is the same read written the other way — a
    # staleness check that saw only literals called that baseline entry "gone"
    # while the call sat in the file.
    constants = _module_string_constants(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        spec = helpers.get(name)
        if spec is None:
            continue
        index = spec["key_arg_index"]
        if len(node.args) <= index:
            continue
        key_node = node.args[index]
        if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
            key = key_node.value
        elif isinstance(key_node, ast.Name) and key_node.id in constants:
            key = constants[key_node.id]
        else:
            continue
        found.append((spec["key_path_prefix"] + key,
                      f"{label}:{node.lineno}  {name}({key!r}, …)"))
    return found


def _scan_src() -> list[tuple[str, str, str]]:
    """``(repo-relative file, key, rendered site)`` for every bundle read in src/.

    All THREE mechanisms the registry knows: defaulted ``getattr`` reads,
    declared-helper call sites, and declared-dynamic sites. A staleness check
    that saw only the first two would call a baselined dynamic read "gone" while
    it sits in the file — which is exactly what it did before this comment.
    """
    decls = _read_declarations()
    helpers = decls.BUNDLE_READ_HELPERS
    dynamic = [
        (d["file"], key, f"{d['file']}:declared-dynamic:{d['function']}({key!r})")
        for d in decls.DECLARED_DYNAMIC_BUNDLE_READS for key in d["keys"]
    ]
    found: list[tuple[str, str, str]] = []
    for path in sorted(SRC.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(REPO))
        source = path.read_text(encoding="utf-8")
        for key, rendered in _defaulted_reads(source, rel):
            found.append((rel, key, rendered))
        for key, rendered in _helper_call_sites(source, rel, helpers):
            found.append((rel, key, rendered))
    found.extend(dynamic)
    return found


def test_no_defaulted_bundle_read_survives_in_src() -> None:
    """THE GATE. Zero defaulted bundle reads in ``src/`` beyond the baseline."""
    baseline = _baselined()
    offenders = [rendered for rel, key, rendered in _scan_src()
                 if (rel, key) not in baseline and "getattr(" in rendered]
    assert offenders == [], (
        "defaulted bundle read(s) in src/:\n  " + "\n  ".join(offenders)
        + "\n\nA default here swallows NativeBundle.__getattr__'s AttributeError, "
        "so a key no compiled artifact declares reads as its fallback forever and "
        "the code above it never runs while looking merely switched off.\n"
        "Either the artifact serves the key — then read it directly, "
        "`bundle.<key>`, and let an absent key RAISE — or it does not, and the "
        "branch is dead: delete it and write the value it could only ever take "
        "as the constant it is, with the reason. If the key must genuinely be a "
        "parameter, use a declared read helper (BUNDLE_READ_HELPERS in "
        "execution/_bundle_read_declarations.py) so the registry still sees "
        "every call site."
    )


def test_the_detector_catches_a_planted_read() -> None:
    """AC-2: the plant. If this fails, the gate above is blind and green.

    Four receiver spellings, because all four occur in this repo's history and a
    detector that only knew ``bundle`` would have missed a quarter of them; plus
    a fifth read whose key is a MODULE CONSTANT, because naming the key would
    otherwise be a one-line way around the whole gate.
    """
    planted = textwrap.dedent(
        '''
        def one(bundle):
            return getattr(bundle, "a_key_no_artifact_declares", False)

        def two(self):
            return getattr(self.bundle, "another_key", {})

        def three(ctx):
            return getattr(_bundle(ctx), "a_third_key", None)

        def four(native_bundle):
            return getattr(native_bundle, "a_fourth_key", ())

        A_NAMED_KEY = "a_fifth_key"

        def five(bundle):
            return getattr(bundle, A_NAMED_KEY, None)
        '''
    )
    found = _defaulted_reads(planted, "<planted>")
    assert len(found) == 5, (
        "the defaulted-read detector found "
        f"{len(found)} of 5 planted reads: {found}\n"
        "The gate in this file is only as good as this function. A detector "
        "that matches nothing passes every run and protects nothing."
    )


def test_the_detector_does_not_flag_the_two_legal_spellings() -> None:
    """The gate must not push code toward a WORSE shape to get green.

    A direct read of a served key is the shape the sprint converted TO, and a
    declared helper with a parameterised key is the sanctioned exception. If
    either tripped this gate, the cheapest way to pass would be to reintroduce a
    default somewhere else — so both are asserted clean.
    """
    legal = textwrap.dedent(
        '''
        def direct(bundle):
            return bundle.ontology or {}

        def helper(bundle, key, absent):
            return getattr(bundle, key, absent)

        def not_a_bundle(response):
            return getattr(response, "status_code", 0)
        '''
    )
    assert _defaulted_reads(legal, "<legal>") == []


