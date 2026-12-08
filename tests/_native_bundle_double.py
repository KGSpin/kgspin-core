"""A complete ``NativeBundle``-shaped test double that cannot drift from the real one.



## The problem this solves

Before the cutover, core read bundle config as
``getattr(bundle, "some_key", <default>)``. That tolerated a PARTIAL test
double: a ``SimpleNamespace`` declaring the three attributes a test cared about
would sail through code that read thirty, because every undeclared attribute
quietly produced its default.

The cutover removed those defaults. A key the artifact serves is now read
directly — ``bundle.ontology`` — and an absent attribute RAISES, which is
the entire point: on a real run a missing key means a malformed artifact and the
engine must stop rather than silently proceed on a fallback nobody chose.

The consequence for tests is immediate and was not a surprise: a double that
declares three of thirty accessors now raises ``AttributeError`` the moment the
code under test reads a fourth. The double was always incomplete; only the
defaults were hiding it.

## Why this is a base class and not a fixture

Because the fix must be impossible to get wrong LATER. There were six separate
hand-rolled ``_Bundle`` classes in ``tests/flow/`` alone, each declaring a
different subset, each drifting from ``NativeBundle`` independently. Adding the
missing attributes to six classes fixes today and guarantees the same failure the
next time an accessor is added.

So this base does not RESTATE the accessor surface. It DELEGATES to a real
``NativeBundle``, built from a minimal but genuinely valid compiled artifact
(``artifact_format: 4``, schema 6.3.48, the declared list fields under ``list_fields`` and the parser's
``ner_models.dependency_roles``: the one shape core reads, FLEET-ADR-114). Every
accessor a subclass does not override answers exactly what a real artifact
declaring nothing answers — ``{}``, ``[]``, ``''``, ``frozenset()`` — and a new
accessor on ``NativeBundle`` is inherited by every double in the suite the day it
lands.

## How to use it

Subclass and override only what the test is about::

    class _Bundle(NativeBundleDouble):
        sections = {"cover_page": {"features": {"birth_slugs": "disabled"}}}

Overriding with a plain class attribute works because ``__getattr__`` is only
consulted for attributes normal lookup does not find.

**Prefer :func:`native_bundle` for anything under ``ontology`` /
``relationships`` / ``protagonist`` / the pack.** Since ADR-075 those are
section VIEWS keyed by the YAML schema's own names, and the honest way to put
content under them is to put it in the artifact: :func:`native_bundle` takes the
content in the YAML's shape and builds a real ``NativeBundle`` over the compiled
artifact it would compile to.

**This is a double, not a fixture for the real thing.** A test that needs real
artifact behaviour should build a ``NativeBundle`` from a real bundle.json; this
exists for the many unit tests that need a bundle-shaped object to reach the code
they are actually testing.
"""

from __future__ import annotations

import json
from typing import Any

from kgspin_core.flow.native_bundle import NativeBundle

__all__ = ["NativeBundleDouble", "minimal_native_bundle", "native_bundle",
           "bundle_double", "formation"]


def _pack_defaults() -> dict:
    """The flat pack blocks EVERY bundle of the round carries and the vocabulary-review readers read whole
    (V3: ``function_words``, ``list_delimiters``, ``definite_determiners``), taken from the committed
    fixture pack (``tests/_adr110.PACK_SOURCE``), plus the ``corporate_legal_forms`` and ``company_cue_words`` blocks
    of blueprint's contract fixture (``tests/fixtures/adr110/compiled-linguistic-packs-sample.json``), whose overlap
    with its cue words is disabled as blueprint's generator does (the cue-word list itself is retired). A
    double carries them unless its test supplies its own field: a reader refuses an absent field where it reads
    (``ListFieldMissing``)."""
    from tests._adr110 import CONTRACT_SAMPLE, pack_blocks
    sample = json.loads(CONTRACT_SAMPLE.read_text(encoding="utf-8"))["linguistic_packs"]["vocabulary"]
    flat = pack_blocks("function_words", "list_delimiters", "definite_determiners")
    return {**_DECLARED_EMPTY, **flat,
            "corporate_legal_forms": _one_block(sample["corporate_legal_forms"], flat["function_words"],
                                                sample["company_cue_words"]),
            **_pattern_blocks(), **_parser_fact_blocks()}


#: The words fields the double DECLARES EMPTY (``[]``): the pack-shape double carried no block for them and every
#: reader read the absence as empty; the declared shape refuses an absent field where a reader reads it, so the double
#: declares them, as a real bundle for a language without them would (FLEET-ADR-114: declared ``[]`` reads empty).
_DECLARED_EMPTY = {name: [] for name in ("indefinite_determiners", "determiners", "abbreviations", "honorifics",
                                         "list_introducers", "office_titles", "agent_markers", "copulas",
                                         "brand_symbols")}


def _parser_fact_blocks() -> dict:
    """The language pack's six parser-fact blocks (c62/c64; added at integration i7),
    VERBATIM from ``tests/_parser_facts_double`` (blueprint b1 + b3 + b5, the b5 arms' en pack): the executor binds
    them for every run of a v6.3 artifact and refuses (``[p]``) an artifact whose pack lacks one, so a double without
    them is refused before its first document, and a test built on it reads the facts a production run reads."""
    from tests._parser_facts_double import english_blocks
    return english_blocks()


def _pattern_blocks() -> dict:
    """The language pack's pattern blocks (held rows, set 3), taken whole from the round's twowiki
    bundle: patterns of orthography, not word lists. A double without them is refused where a reader reads one."""
    from kgspin_core.surface.patterns import PATTERN_BLOCKS

    from tests._round import round_bundle
    vocab = round_bundle("twowiki")["list_fields"]
    # rulings F12: the run's name connectives are pack content too (a flat block, taken whole from the arm)
    return {**{name: vocab[name] for name in PATTERN_BLOCKS}, "name_connectives": vocab["name_connectives"]}


def _one_block(entries: list, *others: list) -> list:
    """R5 as blueprint's generator applies it (``tests._adr110.one_block``): the double takes its legal forms and its
    function words from two different fixtures, so it applies the rule itself; refusal (n) is what an artifact meets."""
    from tests._adr110 import one_block
    return one_block(entries, *others)


#: The list-level settings the contract states for ``corporate_legal_forms`` (schema 6.3.47: a single field).
_LEGAL_SETTINGS = {"corporate_legal_forms_position": "end_of_name"}
#: The same settings as the legal-form parser takes them (``{list: {setting: value}}``).
_LEGAL_ATTRIBUTES = {"corporate_legal_forms": {"position": "end_of_name"}}


def _list_fields(vocabulary: dict) -> tuple:
    """``(list_fields, ner_models)`` of a compiled bundle over ``{field: value}``: every vocabulary field under
    ``list_fields`` by its bare name, the legal-form list's setting field, and ``dependency_roles`` at its schema
    path ``ner_models.dependency_roles`` (6.3.48)."""
    from kgspin_core.flow.list_fields import LIST_FIELDS
    lists, ner = dict(_LEGAL_SETTINGS), {}
    for name, value in vocabulary.items():
        f = LIST_FIELDS.get(name)
        if f is not None and not f.path.startswith("vocabulary."):
            ner[f.path.split(".", 1)[1]] = value
        else:
            lists[name] = value
    return lists, ner


def _model_declaration() -> dict:
    """The round twowiki bundle's model declaration (``ner_models`` without its parser roles): at schema 6.3.48 the
    parser's ``dependency_roles`` sit IN the model declaration, beside the declared ``syntax`` model, so a double that
    carries the roles carries the model they are set with (a ``ner_models`` block with no model is malformed).
    Binding it loads nothing; a model loads at its first use."""
    from tests._round import round_bundle
    return {k: v for k, v in round_bundle("twowiki")["ner_models"].items() if k != "dependency_roles"}


def _with_lists(compiled: dict, vocabulary: dict) -> dict:
    lists, ner = _list_fields(vocabulary)
    compiled["list_fields"] = lists
    if ner:
        compiled["ner_models"] = {**_model_declaration(), **dict(compiled.get("ner_models") or {}), **ner}
    return compiled


def minimal_native_bundle(**overrides: Any) -> NativeBundle:
    """A real ``NativeBundle`` over the smallest artifact that LOADS.

    Not the smallest dict — the smallest artifact that survives
    ``NativeBundle.__init__``'s validation (format check, pack digest,
    predicate-exclusion reachability, anchor reachability). Anything less would
    be a shape the engine refuses, which is not a useful thing to test against.
    """
    data: dict[str, Any] = _with_lists({
        "artifact_format": 4,
        "bundle_schema_version": "6.3.48",
        "identity": {
            "name": "test-double",
            "domain": "",
            "domain_version": "6.3.1",
            "bundle_schema_version": "6.3.48",
        },
    }, _pack_defaults())
    data.update(overrides)
    return NativeBundle(data)


def native_bundle(*, ontology: dict | None = None, tiers: dict | None = None,
                  relationships: dict | None = None, protagonist: dict | None = None,
                  vocabulary: dict | None = None, suppress: list | None = None,
                  identity: dict | None = None, **top_level: Any) -> NativeBundle:
    """A real ``NativeBundle`` from content written in the YAML schema's shape.

    * ``ontology`` — ``{<TYPE>: {anchors, keywords, stoplist, negation,
      definition, span_completion, confidence_floor, evidence_weights}}``, the
      leaves of ``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>``;
    * ``tiers`` — ``{<SPACY_TYPE>: [<DOMAIN_TYPE>, ...]}``, the parent tier;
    * ``relationships`` — ``{<REL_NAME>: {subject_types, object_types, anchors,
      cues, precision, formation, confidence_floor, ...}}``, verbatim;
    * ``protagonist`` — ``{declaration_type, self_reference}``;
    * ``vocabulary`` — ``{<field>: value}``, the declared list fields (``list_fields``; ``dependency_roles`` at
      ``ner_models``);
    * ``suppress`` — ``ontology.suppress``; ``identity`` — merged into the
      identity block; ``**top_level`` — ``gliner_label_aliases``, ``sections``,
      ``agentic`` (their compiled path IS their YAML path).

    It writes the COMPILED artifact those compile to (``effective_lists``,
    top-level ``evidence_weights``, ``children_by_parent``, the list fields) and
    loads it through the real loader, so a test exercises exactly the path a
    run does.
    """
    effective: dict = {}
    weights: dict = {}
    for type_name, leaves in (ontology or {}).items():
        leaves = dict(leaves or {})
        cells = leaves.pop("evidence_weights", None)
        effective[type_name] = leaves
        if cells is not None:
            weights[type_name] = cells
    compiled: dict[str, Any] = {}
    compiled_ontology: dict[str, Any] = {"effective_lists": effective,
                                         "children_by_parent": dict(tiers or {})}
    if suppress is not None:
        compiled_ontology["suppress"] = suppress
    compiled["ontology"] = compiled_ontology
    if weights:
        compiled["evidence_weights"] = weights
    if relationships is not None:
        compiled["relationships"] = relationships
    if protagonist is not None:
        compiled["protagonist"] = protagonist
    vocab = {**_pack_defaults(), **(vocabulary or {})}
    _with_lists(compiled, vocab)
    if "ner_models" in top_level and "ner_models" in compiled:
        top_level = {**top_level, "ner_models": {**dict(top_level["ner_models"] or {}), **compiled["ner_models"]}}
    base = minimal_native_bundle()._d  # the smallest artifact that loads
    ident = dict(base["identity"])
    ident.update(identity or {})
    compiled["identity"] = ident
    compiled.update(top_level)
    return minimal_native_bundle(**compiled)


class NativeBundleDouble:
    """Every ``NativeBundle`` accessor, at the value an empty artifact gives it.

    Subclass and override the few a test is about. Everything else delegates to
    a real ``NativeBundle``, so the double's surface is the real surface by
    construction rather than by maintenance.
    """

    #: Built once per subclass instance, lazily, so constructing a double is
    #: cheap and a subclass overriding everything never pays for it.
    _delegate: NativeBundle | None = None

    def __getattr__(self, name: str) -> Any:
        # Reached ONLY for attributes normal lookup did not find — so a subclass
        # class-attribute or instance-attribute override always wins, and this
        # answers for the rest.
        if name.startswith("_"):
            # Never fabricate privates: an internal attribute a caller reaches
            # for and does not find is a real error, not an absent config key.
            raise AttributeError(name)
        delegate = type(self)._delegate
        if delegate is None:
            delegate = type(self)._delegate = minimal_native_bundle()
        return getattr(delegate, name)


def bundle_double(**overrides: Any) -> NativeBundleDouble:
    """A drop-in replacement for ``SimpleNamespace(**fields)`` in bundle stubs.

    Same call shape as the ``SimpleNamespace`` many unit tests use to build a
    bundle stub, and the same behaviour for every field the caller supplies. The
    difference is what happens for a field the caller did NOT supply: a
    ``SimpleNamespace`` raises ``AttributeError``, which was invisible while core
    read config with ``getattr(..., default)`` and is now a test failure at the
    first served accessor the code under test touches. This answers with what a
    real artifact declaring nothing answers.

    Use it where the stub stands in for a compiled bundle. Keep
    ``SimpleNamespace`` for stubs of anything else — the point is not that
    ``SimpleNamespace`` is wrong, it is that a BUNDLE has a known surface and a
    stub of one should have it too. In particular keep it for stubs that carry
    bare ``lambda`` attributes: this builds a CLASS, so a lambda stored on one
    becomes a method and is handed ``self``.

    Overrides are set as INSTANCE attributes, not class attributes, so
    ``del stub.some_field`` works exactly as it does on a ``SimpleNamespace``.
    Several tests delete a field to simulate a bundle that does not declare it —
    the most direct way to write that assertion — and a class attribute cannot be
    deleted through an instance.
    """
    stub = type("_BundleDouble", (NativeBundleDouble,), {})()
    for name, value in overrides.items():
        object.__setattr__(stub, name, value)
    return stub


# ---------------------------------------------------------------------------
# BUG-364 (2026-09-08) — arming the offers/symmetry levers THE WAY AN ARTIFACT DOES
# ---------------------------------------------------------------------------
#
# Until this sprint these levers were armed in tests with bundle-wide keys —
# ``offers_subject_coref_enabled``, ``offers_enumeration_enabled``,
# ``enumeration_fan_out_predicates``, ``offers_subject_gate_enabled``,
# ``offers_object_typing_by_role_enabled``, ``symmetric_predicates``. No
# compiled v6.3 artifact serves any of them, so the tests were green while the
# levers could not be armed on ANY real run. That gap is the whole of BUG-364,
# and a stub that can arm something the compiler cannot is how it stayed
# invisible for a month.
#
# The successors are per predicate: ``relationships.<REL>.formation.<feature>``
# (F7, ruling C7) and ``relationships.<REL>.symmetric``. These two helpers
# build those shapes, WITH THE WORDS THE SCHEMA DECLARES — ``protagonist`` and
# ``enabled``, never ``True``. The vocabulary is closed and ``bool("disabled")``
# is ``True``, so a test that armed with a boolean would be testing a coercion
# the engine refuses at load.


def formation(predicates=("offers",), *, subject_coreference: bool = False,
              enumeration: bool = False, subject_gate: bool = False,
              object_typing_by_role: bool = False) -> dict:
    """``{predicate: {sub-feature: declared word}}`` for the given predicates.

    A sub-feature left False is OMITTED rather than written ``disabled``: an
    artifact that says nothing and one that says ``disabled`` both read unarmed,
    and omission is what an artifact declaring only the levers it wants looks
    like.
    """
    block: dict = {}
    if subject_coreference:
        block["subject_coreference"] = "protagonist"
    if enumeration:
        block["enumeration"] = "enabled"
    if subject_gate:
        block["subject_gate"] = "enabled"
    if object_typing_by_role:
        block["object_typing_by_role"] = "enabled"
    return {p: dict(block) for p in predicates}
