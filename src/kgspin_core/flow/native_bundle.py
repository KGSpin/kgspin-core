"""Adapter over a v6.3-NATIVE compiled bundle, for the spine bindings.

The v6.3 compiled artifact is not the legacy compiled bundle: it is the shape the
ratified domain dictionary describes — ``ontology.children_by_parent``,
``ontology.effective_lists`` carrying the anchor-object construct with its
adornments, top-level ``evidence_weights`` per R4 family, and ``relationships``
with endpoint types and negation.

This adapter exposes that to the spine WITHOUT going through the legacy bundle,
which is the point: **no legacy-key translator, no credibility-matrix technique
mapping, real graded weights, and PERSON live.**

Three of the night's flags close on this shape:
  * FLAG-3 — ``keywords`` (capture) and ``anchors`` (assert) are SEPARATE lists,
    so nothing has to be read as capture-only to avoid manufacturing families.
  * FLAG-4 — ``evidence_weights`` is keyed by R4 family directly; the legacy
    six-technique matrix is not consulted.
  * K-9 — ``children_by_parent`` IS the eligible-child-type set, ready-made.

FLAG-2 does not close, and the reason changes: the native bundle declares NO
spaCy label map, so a spaCy label has to reach a domain type through the shared
parent (MODEL s3). See :attr:`OntologyView.label_projection`.

**Format 2 — BEHAVIOUR CHANGE.** The compiled artifact is now
SELF-CONTAINED: the linguistic pack's vocabulary is materialised INTO it at
compile time and core opens no file the artifact points at. The ancestor walk
that used to locate ``references/common/<pack>.yaml`` is DELETED, and with it
``_pack``/``_pack_values``/``pack_resolution``/``_pack_cache`` — resolution that
depended on where the artifact FILE sat, so two byte-identical bundles could
extract differently. What replaces it is the bundle's declared list fields
(``list_fields``; ``flow/list_fields``), and a REFUSAL, by the
bundle's schema check, of any artifact in the retired pack shape.

**SCHEMA NAMING PARITY.**
Core's names ARE the YAML schema's field names: ``bundle.identity.domain_version``,
``bundle.ontology["COMPANY"].anchors``, ``bundle.ontology["COMPANY"].evidence_weights``,
``bundle.relationships["offers"].cues``, ``bundle.lists`` (the list fields).
The compiled artifact is not shaped like the YAML everywhere; where it is not,
ONE table says where each compiled key lives in the YAML
(``flow/_compiled_shape.py``, generated with citations into the blueprint compiler at a pinned commit) and the
LOADER below restructures the artifact by it, once, at construction. No read
site ever sees a compiled name. An attribute that COMPUTES over declared fields
says so with :func:`derived_view` and names the YAML paths it reads; the
declared-vs-wired generator refuses any bundle read that is neither a YAML
path nor a registered view (``UNDECLARED_READ``, exit 2). There is no alias and
no legacy name.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.capabilities import declared_keys, required_settings
from kgspin_core.capabilities.adornments import (LIST_KIND, STOPLIST_GROUPS, AnchorEntryError, joined, joined_stoplist,
                                                 validate_entry, validate_entry_matching)
from kgspin_core.capabilities.relationship_precision import where_written, with_precision
from kgspin_core.capabilities.vocabularies import OTHER_PARENT
from kgspin_core.flow._compiled_shape import COMPILED_TO_YAML
from kgspin_core.flow import list_fields
from kgspin_core.flow.list_fields import ListFieldsView, strip_kind_origins

#: Schema 6.3.27 `invariant_why`: the tolerance a parent
#: row's summed `subtype_prior` values may exceed 1 by (float summation).
SUBTYPE_PRIOR_ROW_TOLERANCE = 1e-9
#: schema 6.3.27 `subtype_prior.lineage` — the closed vocabulary.
SUBTYPE_PRIOR_LINEAGES = ("bootstrap", "measured")

__all__ = ["MalformedArtifact", "NativeBundle",
           "derived_view", "load_native_bundle"]

_log = logging.getLogger(__name__)

#: The artifact format and the list fields are checked by the ONE list reader, ``flow/list_fields.read_declared_lists``;
#: the retired pack shape is refused by the schema check in :meth:`NativeBundle._read_lists`.


class MalformedArtifact(ValueError):
    """A compiled artifact this engine refuses to load.

    Raised from :class:`NativeBundle`'s constructor — BEFORE the first document,
    so a sweep cannot bank a cell that a bad artifact produced. The entrypoint
    turns it into exit 2 (``scripts/spec/run_extract.py``).

    Refusing rather than degrading is the whole point, and restores the
    rule of no silent empty-set fallback
    on the native shape. There is no opt-out flag and no ledger-and-continue:
    both were considered and both leave the reader with a run that LOOKS like a
    measurement.
    """


def derived_view(*, source: Tuple[str, ...]) -> Callable:
    """Mark an attribute that COMPUTES a view over declared fields.

    ``source`` names the artifact key paths the view reads, in the schema's
    spelling with ``<TYPE>`` / ``<REL>`` wildcards. The declared-vs-wired
    generator reads the decorator from the AST (it never imports this module),
    checks every source path against the schema and the compile-projection
    table, and emits the derived-views table. A view is named by what it
    derives from, never by a legacy key; an undecorated attribute that is not
    itself a declared path is a gate failure.

    Runtime-inert: it records the sources on the function and returns it.
    """
    def mark(fn: Callable) -> Callable:
        fn.__derived_view_source__ = tuple(source)
        return fn
    return mark


class _View:
    """One section of the artifact. Holds the bundle; carries no state of its own."""

    __slots__ = ("_b",)

    def __init__(self, bundle: "NativeBundle") -> None:
        self._b = bundle


# ---------------------------------------------------------------------------
# identity.*
# ---------------------------------------------------------------------------

class IdentityView(_View):
    """``identity.*`` — who the artifact is. BOOTSTRAP_ONLY leaves, read verbatim."""

    __slots__ = ()

    def _block(self) -> Mapping[str, Any]:
        return self._b._y["identity"]

    @property
    def name(self) -> str:
        return str(self._block().get("name", "") or "")

    @property
    def domain(self) -> str:
        return str(self._block().get("domain", ""))

    @property
    def domain_version(self) -> str:
        """The DOMAIN's revision, empty when the bundle declares none."""
        return str(self._block().get("domain_version", "") or "")

    @property
    def bundle_schema_version(self) -> str:
        """Which SCHEMA this conforms to.

        Distinct from :attr:`domain_version`, which is the DOMAIN's revision.
        F13's handshake prints the schema version because that is what says
        whether the v6.3.2 blocks (F1's ``precision``, F2's ``ontology.suppress``,
        F3's per-type floor, F6's ``self_loop``, F7's ``formation``) can be
        present at all; the domain version says whether their VALUES moved.
        """
        return str(self._block().get("bundle_schema_version", "") or "")

    @property
    def description(self) -> str:
        return str(self._block().get("description", "") or "")

    @property
    def analyst_persona(self) -> Optional[str]:
        """``identity.analyst_persona`` (schema 6.3.22) — the reader role, one
        line, or ``None`` when the artifact declares none. Read by the shared
        prompt reader (:mod:`kgspin_core.prompting.fields`); an absent persona
        omits the persona section, it is never borrowed from another field."""
        raw = self._block().get("analyst_persona")
        text = str(raw).strip() if isinstance(raw, str) else ""
        return text or None


# ---------------------------------------------------------------------------
# ontology.*
# ---------------------------------------------------------------------------

class TypeView(_View):
    """``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.*`` for ONE domain type.

    Addressed by the domain type alone (``bundle.ontology["COMPANY"]``): the
    compiler has already flowed the parent tier's lists down to it ("union
    across parent -> child"), which is what the lists here are. Each attribute
    is the YAML leaf of the same name; ``None`` / ``[]`` means the type
    declares nothing for it.
    """

    __slots__ = ("_name",)

    def __init__(self, bundle: "NativeBundle", name: str) -> None:
        super().__init__(bundle)
        self._name = name

    def _spec(self) -> Mapping[str, Any]:
        spec = self._b._types.get(self._name)
        return spec if isinstance(spec, Mapping) else {}

    @property
    @derived_view(source=("ontology.<SPACY_TYPE>",))
    def parent(self) -> Optional[str]:
        """The spaCy parent tier this domain type sits under, or ``None`` when the
        artifact places it under none. Two parents are refused at load."""
        return self._b._parent_of.get(self._name)

    @property
    @derived_view(source=("ontology.<SPACY_TYPE>.<DOMAIN_TYPE>",))
    def key_path(self) -> str:
        """The type's FULLY-QUALIFIED YAML path, ``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>``.

        Every ledger ``bundle_key`` naming a per-type field is built on this:
        ``ontology.ORG.COMPANY.
        evidence_weights.seat_prior.value``, never ``ontology.COMPANY.…``. A type
        the artifact places under no parent (a hand-built test artifact; every
        compiled one places every type) keeps the tier as the schema's own
        wildcard, so the key can never read as a real parent.
        """
        return f"ontology.{self.parent or '<SPACY_TYPE>'}.{self._name}"

    @property
    def keywords(self) -> List[str]:
        """``keywords`` as their tokens.

        ``keywords`` and ``anchors`` stay SEPARATE — the whole point of the
        native shape (FLAG-3): nothing has to be read as capture-only to avoid
        manufacturing families.
        """
        return _tokens(self._spec().get("keywords"))

    @property
    def anchors(self) -> List[Any]:
        """``anchors``: each entry as written, with the ``match`` and ``case`` the bundle's ``entry_matching`` block
        writes for type anchors beside it."""
        return self._b._entries_of(self._name, "anchors")

    @property
    def stoplist(self) -> List[Any]:
        """``stoplist`` as one list: each entry with its group (``whole_surface``, ``compositional``, ``last_word``) as
        ``match`` and the ``case`` the ``entry_matching`` block writes for stoplists."""
        return self._b._entries_of(self._name, "stoplist")

    @property
    def negation(self) -> List[Any]:
        """``negation``: each entry with the ``position`` the ``entry_matching`` block writes for negation cues."""
        return self._b._entries_of(self._name, "negation")

    @property
    def definition(self) -> Optional[str]:
        """The domain's prose for the type, or ``None``.

        The domain's semantic definitions are
        GLiNER's zero-shot labels: a bare ``COMMERCIAL_OFFERING`` is a token the
        model has never seen, and "a named product, service, platform or model
        offered by an organization" is a sentence it has seen many of.
        ABSENT (or blank) ⇒ ``None`` ⇒ the label is the bare type name, which is
        byte-identical to what every run did before this read existed.
        """
        raw = self._spec().get("definition")
        if raw is None:
            return None
        text = str(raw).strip()
        return text or None

    @property
    def positive_examples(self) -> List[str]:
        """``positive_examples`` (schema 6.3.22) — surfaces that ARE this type.
        Text a model or a rater READS; nothing in core matches against them."""
        return _example_surfaces(self._spec().get("positive_examples"))

    @property
    def negative_examples(self) -> List[str]:
        """``negative_examples`` (schema 6.3.22) — surfaces that are NOT this type."""
        return _example_surfaces(self._spec().get("negative_examples"))

    @property
    def span_completion(self) -> bool:
        """``span_completion``: may a cut-short name of this type be completed to its legal form (``enabled`` or
        ``disabled``)."""
        return _enabled(self._spec()["span_completion"], f"ontology.{self._name}.span_completion")

    @property
    def span_completion_max_extension_tokens(self) -> Optional[int]:
        """How many tokens a completion may add to a name. Written wherever ``span_completion`` is ``enabled``; ``None``
        where it is not written, and nothing completes there."""
        raw = self._spec().get("span_completion_max_extension_tokens")
        if raw is not None and (not isinstance(raw, int) or isinstance(raw, bool) or raw < 1):
            raise self._b._refuse(
                f"ontology.{self._name}.span_completion_max_extension_tokens is {raw!r}, not a whole number of 1 or more",
                "It is the number of tokens a completion may add. A completion that may add none is "
                "`span_completion: disabled`.",
                fix="Set a whole number of 1 or more in the domain instance and recompile.")
        return raw

    @property
    def confidence_floor(self) -> float:
        """F3 — the type's tunable floor.

        The per-type floor is the DOMAIN's lever (a customer decides how much
        evidence a COMPANY needs). The fan-out floor is an algorithmic constant
        and lives on the flow step instead (SPEC §D judgement 1) — see
        ``flow.step_policy``. One value, one home, and the two are different
        values.
        """
        raw = self._spec()["confidence_floor"]
        try:
            value = _number(raw)
        except (TypeError, ValueError):
            raise self._b._refuse(
                f"ontology.{self._name}.confidence_floor is {raw!r}",
                "A confidence floor is a number. A value that cannot be "
                "read as one would leave the gate unarmed while the domain "
                "believes it set it — a declared lever that does nothing.",
            ) from None
        # the floor is in EVIDENCE UNITS (the type's agreeing mass); any finite value >= 0
        if not (math.isfinite(value) and value >= 0.0):
            raise self._b._refuse(
                f"ontology.{self._name}.confidence_floor is {value}, not a finite number >= 0",
                "The floor is compared with the type's evidence, a sum of calibrated votes, in evidence units. "
                "A negative floor refuses nothing and a non-finite one refuses everything; both are silent.",
                fix="Set a finite number >= 0 in the domain instance and recompile.")
        return value

    @property
    def surface_policy(self) -> str:
        """``surface_policy`` (schema 6.3.24) — how a name of this type that is written after another name, or with a
        title, is named.

        Closed values: ``maker_retaining`` (the whole keeps the name — "Acme
        Widget"; the lead is also its own entity; the remainder is another spelling),
        ``core`` (the name is the remainder, and a title is no part of it),
        ``whole`` (nothing is cut). Every type writes one (a required setting); a value
        outside the three is REFUSED.
        """
        raw = self._spec().get("surface_policy")
        value = str(raw).strip()
        if value not in SURFACE_POLICIES:
            raise self._b._refuse(
                f"ontology.{self._name}.surface_policy is {raw!r}",
                f"The schema's values are {list(SURFACE_POLICIES)} (6.3.24, closed).",
                fix="Correct the type's `surface_policy` in the domain instance and recompile.")
        return value

    @derived_view(source=("ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.document_name_matching",
                          "ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.document_name_matching_by_genre"))
    def document_name_matching(self, genre: Optional[str] = None) -> Optional[Any]:
        """``document_name_matching`` / ``document_name_matching_by_genre`` as the
        :class:`~kgspin_core.flow.document_names.Recipe` of a document of ``genre``, or ``None``: the type writes no
        record, or the one that governs lists no step, and every spelling of the type is its own entity."""
        from kgspin_core.flow.document_names import DocumentNameMatchingError, recipe

        try:
            return recipe(self._spec(), genre, f"ontology.{self._name}")
        except DocumentNameMatchingError as exc:
            raise self._b._refuse(str(exc), "The record is {key_steps, naming}, with the two minimums where it lists "
                                            "`ordered_tokens`; its steps and naming rules are from closed "
                                            "lists.") from None

    @property
    def master_data(self) -> Optional[str]:
        """``master_data`` (schema 6.3.31 carries it into ``bundle.json``)
        — the URI of this type's master records, or ``None``.

        A DECLARATION only: the records themselves arrive at run time as
        ``ctx.services["master_data"]``, as ``identity_snap`` reads them. The
        embedded-master claim reads it to find a predicate's mastered head seat
        (D14(b)). A value that is not a non-empty string is REFUSED: a blank
        declaration would make a seat look mastered and resolve to nothing.
        """
        raw = self._spec().get("master_data")
        if raw is None:
            return None
        if not isinstance(raw, str) or not raw.strip():
            raise self._b._refuse(
                f"ontology.{self._name}.master_data is {raw!r}",
                "The schema declares a master-data URI (a non-empty string).",
                fix="Correct the type's `master_data` in the domain instance and recompile "
                    "through kgspin-blueprint.")
        return raw.strip()

    @property
    def model_label(self) -> Optional[str]:
        """``model_label`` (schema 6.3.25, CONTRACT-20261003-feature-wireup-fields §1)
        — the ONE plain-language label a zero-shot entity model (GLiNER) is asked
        for this type, or ``None`` when the type declares none.

        A declared value that is not a non-empty
        string is REFUSED at load: a blank label asks the model for nothing and
        reads, in the artifact, like a label.
        """
        return _model_label(self._b, self._spec().get("model_label"),
                            f"ontology.{self._name}.model_label")

    @property
    def evidence_weights(self) -> Dict[str, Any]:
        """``evidence_weights.<family>`` — the type's calibration cells.

        Keyed by R4 family directly (FLAG-4): the legacy six-technique matrix
        is not consulted. A fresh copy per read.
        """
        return dict(self._spec()["evidence_weights"])


class OntologyView(_View, Mapping):
    """``ontology.*`` — domain type -> :class:`TypeView`, plus the type-less leaves.

    Iterates the domain types in the artifact's own order. ``suppress`` is the
    YAML's ``ontology.suppress``; ``children_by_parent`` and the views after it
    are :func:`derived_view` s over the spaCy parent tier ``ontology.<SPACY_TYPE>``.
    """

    __slots__ = ()

    @derived_view(source=("ontology.<SPACY_TYPE>.<DOMAIN_TYPE>",))
    def __getitem__(self, type_name: str) -> TypeView:
        """``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>`` addressed by the domain type alone:
        the parent is resolved by the view (:attr:`TypeView.parent`), never by
        the caller — spelled ``bundle.ontology[<TYPE>]``."""
        if type_name not in self._b._types:
            raise KeyError(type_name)
        return TypeView(self._b, type_name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._b._types)

    def __len__(self) -> int:
        return len(self._b._types)

    @property
    def suppress(self) -> List[Dict[str, Any]]:
        """F2 — ``ontology.suppress``: TYPE-LESS veto anchors.

        Distinct from the per-type ``stoplist``, and the distinction is the
        feature: ``CEO``, ``January``, ``United States`` are not "not a
        COMPANY", they are *not an entity at all*, and expressing that as a
        stoplist entry on every type in turn is both lossy and unmaintainable.
        Each entry comes with the ``match`` and ``case`` the bundle's ``entry_matching`` block writes for this list.

        ``resolve > suppress`` still holds: ``evidence_anchors`` evaluates the
        self-reference arm first and a resolved mention never reaches this
        list (probe P07's ordering, unchanged).

        **The engine supplies no vocabulary.** What is suppressed comes
        entirely from the artifact — SPEC §D judgement 2 routes months,
        countries and given names to PACK GOVERNANCE rather than letting core
        carry them, so F2 ships acting on whatever lists the pack has.
        """
        raw = self._b._y["ontology"]["suppress"]
        if raw is None:
            return []
        if not isinstance(raw, (list, tuple)):
            raise self._b._refuse(
                f"ontology.suppress is {type(raw).__name__}, not a list",
                "It is a list of anchor objects. A mapping or a string here "
                "would read downstream as 'nothing is suppressed', which is "
                "the silent-empty-set failure this refusal exists to prevent.",
            )
        return joined(raw, self._b.entry_matching["suppress"])

    @property
    @derived_view(source=("ontology.<SPACY_TYPE>",))
    def children_by_parent(self) -> Dict[str, tuple]:
        """spaCy parent -> the domain types nested under it (K-9): the YAML's
        two tiers, ``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>``, as a map."""
        return {p: tuple(c or ()) for p, c in self._b._tiers.items()}

    @property
    @derived_view(source=("ontology.<SPACY_TYPE>", "ner_models"))
    def eligibility(self) -> OntologyEligibility:
        """The observation's eligible child-type set, over the parent tier. A parent
        beyond the static vocabulary is legal only when the bundle's ``ner_models.label_map`` names it.
        """
        from kgspin_core.execution.ner_models import declared_model_parents

        return OntologyEligibility(children_by_parent=self.children_by_parent,
                                   model_parents=declared_model_parents(self._b.ner_models))

    @property
    # The member read is `…evidence_weights.spacy.subtype_prior` (schema 6.3.27
    # `evidence_family_defaults.spacy.subtype_prior.path`); the source names its
    # declared field, `…evidence_weights`, because the declared-vs-wired schema
    # walk does not descend into family cell members (dev-report, Mechanism gaps).
    @derived_view(source=("ontology.<SPACY_TYPE>",
                          "ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.evidence_weights"))
    def label_projection(self) -> Dict[str, Tuple[Tuple[str, float], ...]]:
        """Top-level PARENT -> its DISTRIBUTION over domain types, ``{parent: ((child, prior), …)}``.

        The key is the PARENT, no longer a
        model label. A model's label reaches a parent through
        ``ner_models.label_map`` (``execution.ner_models``) and the parent reaches
        its children here. For a spaCy-labelled model under an identity label_map the
        two are the same strings, so the projection is the one it always was. The
        reserved parent ``OTHER`` never has a row (§3).

        The artifact declares NO label map. MODEL s3 says parents are spaCy
        types and are structural only — never extracted — while extraction emits
        domain types. So a spaCy label reaches a type through its parent's
        children, and this projection is EXPLICIT rather than assumed.

        **Schema 6.3.27.** Each child may declare
        ``evidence_weights.spacy.subtype_prior`` = P(child | the parent's label).
        A parent ROW (the children of one parent) is read one of two ways:

          * the row declares NO prior — nothing says what the label is evidence
            for, so it casts no vote, and the caller can see the row is dropped;
          * the row declares priors — every child with a prior ``> 0``, at that
            prior, in the ontology's child order. A child with no prior, or a
            prior of 0, receives NO spaCy share; a row whose priors are all
            0 is DROPPED.

        A spaCy hit casts one marker per child at ``raw_score = prior`` (§3), so
        a row summing to ``<= 1`` (refused at load otherwise) never asserts more
        mass than today's one vote. PER-GENRE priors are not read (they are
        never averaged): this projection stays per-domain, and a per-genre prior
        would still change only the cell :meth:`NativeBundle._subtype_prior` reads.
        """
        mapping: Dict[str, Tuple[Tuple[str, float], ...]] = {}
        for parent, children in self._b._tiers.items():
            if parent == OTHER_PARENT:
                # OTHER's row is ALWAYS
                # empty — no NER hit is ever evidence for a sub-type of OTHER
                continue
            kids = [str(k) for k in (children or ())]
            priors = {k: self._b._subtype_prior(parent, k) for k in kids}
            if any(p is not None for p in priors.values()):
                total = sum(p for p in priors.values() if p is not None)
                if total > 1.0 + SUBTYPE_PRIOR_ROW_TOLERANCE:
                    raise self._b._refuse(
                        f"ontology.{parent}: the children's evidence_weights.spacy."
                        f"subtype_prior values sum to {total!r}, above 1 "
                        f"({ {k: p for k, p in priors.items() if p is not None} })",
                        "One spaCy hit casts one marker per "
                        "child at its prior, and a row summing above 1 would assert "
                        "more mass than the single vote it replaces.",
                        fix="Correct the priors in the domain instance (a tuning "
                            "receipt is the source of a measured prior) and recompile.")
                row = tuple((k, p) for k, p in priors.items() if p is not None and p > 0.0)
                if row:
                    mapping[parent] = row
        return mapping


# ---------------------------------------------------------------------------
# relationships.<REL_NAME>.*
# ---------------------------------------------------------------------------

class RelationshipView(_View):
    """``relationships.<REL_NAME>.*`` for ONE predicate.

    Each attribute is the YAML leaf of the same name, normalised and checked
    against its closed vocabulary; ``None`` means the predicate declares
    nothing for it, and an unarmed lever reads the same whether the artifact is
    silent or says ``disabled``. A malformed value is REFUSED
    (:class:`MalformedArtifact`) naming the key path.
    """

    __slots__ = ("_name",)

    def __init__(self, bundle: "NativeBundle", name: str) -> None:
        super().__init__(bundle)
        self._name = name

    def _spec(self) -> Mapping[str, Any]:
        return self._b._rel_block(self._name)

    @property
    def subject_types(self) -> List[str]:
        return list(self._spec().get("subject_types") or [])

    @property
    def object_types(self) -> List[str]:
        return list(self._spec().get("object_types") or [])

    @property
    def model_label(self) -> Optional[str]:
        """``model_label`` (schema 6.3.25, CONTRACT-20261003-feature-wireup-fields §1)
        — the plain-language label GLiREL is asked for this predicate, or ``None``.

        All-or-none across the artifact (``NativeBundle.relation_model_labels``): when every
        predicate declares one, GLiREL is sent these instead of the predicate ids.
        """
        return _model_label(self._b, self._spec().get("model_label"),
                            f"relationships.{self._name}.model_label")

    @property
    @derived_view(source=("relationship_defaults.precision", "relationships.<REL>.precision"))
    def precision(self) -> Optional[Dict[str, Any]]:
        """F1 edge side — the precision levers this predicate reads, or ``None``: the bundle-wide settings, with each
        key the predicate writes in place of the bundle-wide one (``capabilities/relationship_precision``).

        The block the D1 levers read: ``generic_endpoint_sieve``,
        ``licensing_cue``, ``assertion``, ``citation_shape_sieve``. A predicate can write any
        key of its own: an inverted-cue guard that is right for
        ``licensed_from`` may be wrong for ``competes_with``.

        TWO AUTHORED SHAPES PER LEVER, and the schema declares both — a bare
        ENUM STRING (``generic_endpoint_sieve: enabled``) and a BLOCK
        (``licensing_cue: {enabled: enabled, cue_window_tokens: 4}``). Both are
        normalised to the block form where the two levels are merged, so the
        MECHANISM modules never learn that a schema field has two spellings.

        **The enum goes through :func:`_enabled`, not through ``bool()``.**
        ``bool("disabled")`` is ``True``, and these levers REMOVE things.
        Found by AC-6b: the first reader treated all three as blocks, so on
        the landed ``financial-v6.3.2`` artifact two of the three levers read
        UNARMED while the domain had enabled them on all six predicates.
        """
        block = self._spec().get("precision")
        if not isinstance(block, Mapping):
            return None
        levers: Dict[str, Any] = {}
        for lever, raw in block.items():
            entry = dict(raw)
            if "enabled" in entry:
                entry["enabled"] = _enabled(entry["enabled"], self._b.precision_key(self._name, f"{lever}.enabled"))
            levers[str(lever)] = entry
        return levers

    @property
    def self_loop(self) -> Optional[str]:
        """F6 — ``refuse`` | ``allow``, or ``None``.

        Meaningful on ``symmetric: true``, where the June forensics found
        ``NMS competes_with Northwind Micro Systems``: two surfaces of one
        company, bound as a rivalry. Absent = the binder's behaviour is
        unchanged.
        """
        raw = self._spec().get("self_loop")
        if raw is None:
            return None
        value = str(raw).strip().lower()
        if value not in ("refuse", "allow"):
            raise self._b._refuse(
                f"relationships.{self._name}.self_loop is {raw!r}",
                "The declared values are 'refuse' and 'allow'. Anything "
                "else would fall to the unarmed branch while the domain "
                "believes it stated a rule.",
            )
        return value

    @property
    def reading_order_first_seat(self) -> Optional[str]:
        """TYP-4 r3 (schema 6.3.28) — ``subject`` | ``object``, or ``None``.

        On an identical-seat predicate whose direction nothing determines, the
        binder binds on reading order; this names the seat the FIRST candidate
        takes. ``none`` = no edge is bound on reading order. Ignored on an
        undirected predicate (direction carries no meaning there).
        """
        raw = self._spec().get("reading_order_first_seat")
        if raw is None:
            return None
        value = str(raw).strip().lower()
        if value not in ("subject", "object"):
            raise self._b._refuse(
                f"relationships.{self._name}.reading_order_first_seat is {raw!r}",
                "The declared values are 'subject', 'object' and 'none'. Anything else "
                "would bind on the default seat while the domain believes it "
                "stated the other.",
            )
        return value

    @property
    def seat_prior_seeding_floor(self) -> Optional[Dict[str, float]]:
        """Schema 6.3.28: ``{subject: <mass>, object: <mass>}``, ``any`` read as a missing
        key, or ``None``; each value a finite number >= 0, with no upper bound.

        The minimum SUMMED AGREEING mass of a seat's type (each family's strongest
        vote, summed over the agreeing families, mass-only votes excluded — the
        quantity the type verdict settles on, which can exceed 1)
        a candidate must already carry to take that seat (and so
        to receive the seat's prior). A MISSING key is today's
        guard for that seat (any positive mass); ``0.0`` admits every candidate in
        scope. Refused when malformed: a floor that silently read as absent would
        leave the lever inert while a tuning pass believed it moved.
        """
        import math

        raw = self._spec().get("seat_prior_seeding_floor")
        if raw is None:
            return None
        where = f"relationships.{self._name}.seat_prior_seeding_floor"
        if not isinstance(raw, Mapping):
            raise self._b._refuse(
                f"{where} is {type(raw).__name__}, not a map",
                "The field is a per-seat map {subject: <mass>, object: <mass>} "
                "(schema 6.3.28); a scalar form does not exist.")
        out: Dict[str, float] = {}
        for seat, value in raw.items():
            if seat not in ("subject", "object"):
                raise self._b._refuse(
                    f"{where} declares seat {seat!r}",
                    "The keys are 'subject' and 'object'. Any other key would be "
                    "read by nothing.")
            if value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or float(value) < 0.0):
                raise self._b._refuse(
                    f"{where}.{seat} is {value!r}",
                    "A floor is a summed agreeing mass: a finite number >= 0 (it can exceed 1).")
            out[str(seat)] = float(value)
        return out

    @property
    def formation(self) -> Optional[Dict[str, Any]]:
        """F7 — the ONE formation policy block (C7), checked, or ``None``.

        The sub-features read from one block, never several conditionally-wired
        switches: the anchor-object roles already cover some of them, and a test
        can only say WHICH if all are declared in one place.

        **EVERY VALUE IS CHECKED AGAINST A CLOSED VOCABULARY HERE**, where the
        artifact is seen whole and the refusal can name it; the load-time
        validators visit every predicate, so a malformed block refuses before
        the first document. The check is not ``bool()``: these sub-features ADD
        edges, so a mis-armed one would look like better recall. An unknown
        SUB-FEATURE name is refused too — a misspelled ``enumeration`` would
        otherwise parse, arm nothing and never announce itself.
        """
        from kgspin_core.execution._native_formation import (
            FORMATION_FEATURES, FORMATION_KEYS, FORMATION_MAPS, FORMATION_PARAMETERS, FORMATION_SEATS,
            FORMATION_VOCABULARY, FORMATION_WEIGHTS,
        )

        block = self._spec().get("formation")
        if not isinstance(block, Mapping):
            return None
        checked: Dict[str, Any] = {}
        for feature, raw in block.items():
            where = f"relationships.{self._name}.formation.{feature}"
            if str(feature) in FORMATION_PARAMETERS:
                # BR-6 TUNABLE integers (schema v6.3.21): a bare integer at or
                # above the parameter's floor. A bool is refused although Python
                # calls it an int — `true` is a switch word, not a count.
                low = FORMATION_PARAMETERS[str(feature)]
                if isinstance(raw, bool) or not isinstance(raw, int) or raw < low:
                    raise self._b._refuse(
                        f"{where} is {raw!r}",
                        f"The schema declares an integer >= {low} for this "
                        f"parameter. Coercing it would move a bound the "
                        f"domain did not set.",
                        fix="Correct the value in the domain instance and "
                            "recompile.",
                    )
                checked[str(feature)] = raw
                continue
            if str(feature) in FORMATION_WEIGHTS:
                if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not 0 <= raw < float("inf"):
                    raise self._b._refuse(
                        f"{where} is {raw!r}",
                        "The schema declares a number of 0 or more: what a failed check takes off a reading's worth. "
                        "Leave it unset to take the reading to 0.",
                        fix="Correct the value in the domain instance and recompile.")
                checked[str(feature)] = raw
                continue
            if str(feature) in FORMATION_MAPS:
                checked[str(feature)] = self._check_formation_map(
                    where, raw, FORMATION_MAPS[str(feature)])
                continue
            if str(feature) in FORMATION_SEATS:
                # a SEAT name from a closed set (`possessor_seat`: subject | object), read exactly as the
                # compiler reads it: no other spelling, case or surrounding space
                legal = FORMATION_SEATS[str(feature)]
                if not isinstance(raw, str) or raw not in legal:
                    raise self._b._refuse(
                        f"{where} is {raw!r}, not a legal value (the legal values: {', '.join(legal)})",
                        "The field names the seat a possessor takes in this relationship's possessive; leave it "
                        "unset where the possessive says nothing.",
                        fix=f"Declare {where} as one of {', '.join(legal)} in the domain instance and recompile.")
                checked[str(feature)] = raw
                continue
            if str(feature) not in FORMATION_FEATURES:
                raise self._b._refuse(
                    f"{where} is not a formation sub-feature",
                    f"The block declares exactly {list(FORMATION_KEYS)}. "
                    f"An unrecognised name would parse, arm "
                    f"nothing, and never announce itself — which is the "
                    f"declared-and-inert setting the engine refuses.",
                    fix="Correct the sub-feature name in the domain instance "
                        "and recompile.",
                )
            # The BLOCK spelling carries its arming under ``enabled``; the
            # BARE ENUM is the whole declaration. Both are legal and both
            # are judged by the same vocabulary, so the producers never
            # learn that a schema field has two spellings.
            word = raw.get("enabled") if isinstance(raw, Mapping) else raw
            is_coref = str(feature) == "subject_coreference"
            if is_coref and isinstance(word, (list, tuple)):
                self._check_coreference_types(where, word)
            elif word is not None and (
                    isinstance(word, (list, tuple, Mapping))
                    or str(word).strip().lower()
                    not in FORMATION_VOCABULARY[str(feature)]):
                raise self._b._refuse(
                    f"{where} is {word!r}",
                    f"The schema declares "
                    f"{sorted(FORMATION_VOCABULARY[str(feature)])}"
                    + (" or a non-empty LIST of declared domain types "
                       "(blueprint compiles "
                       "`<type or [types]>` to the list)" if is_coref else "")
                    + " for this sub-feature. Coercing it would arm or "
                      "disarm a producer the domain did not choose, and "
                      "these sub-features ADD edges — so the mistake would "
                      "look like better recall.",
                    fix="Correct the value in the domain instance and "
                        "recompile.",
                )
            checked[str(feature)] = raw
        return checked

    def _check_formation_map(self, where: str, raw: Any, values: tuple) -> Dict[str, str]:
        """A ``formation`` MAP judged whole
        (``co_member_pairs``: entity type -> ``cross | refuse``).

        Three refusals, each a map a consumer would otherwise read as a rule the
        domain never stated: not a mapping; a key that is not a declared domain
        type (it would scope co-members of a type no entity can settle in); a
        value outside the closed vocabulary (``bool()``-style coercion would
        cross a list the domain meant to refuse — and crossing ADDS edges, so
        the mistake would look like better recall). Values are lower-cased, as
        every formation word is."""
        if not isinstance(raw, Mapping):
            raise self._b._refuse(
                f"{where} is {raw!r}",
                f"The schema declares a map of entity type -> one of "
                f"{list(values)} (a type that is not listed is refused).",
                fix="Declare the map in the domain instance and recompile.")
        declared = {str(t) for t in self._b._types}
        undeclared = sorted(str(t) for t in raw if str(t) not in declared)
        if undeclared:
            raise self._b._refuse(
                f"{where} names {undeclared!r}, which this artifact does not "
                f"declare as domain types",
                f"Declared: {sorted(declared)}. A cell for an undeclared type "
                f"ranges over nothing and decides no pair.",
                fix="Correct the type names in the domain instance and recompile.")
        out: Dict[str, str] = {}
        for type_name, value in raw.items():
            word = str(value).strip().lower() if isinstance(value, str) else value
            if word not in values:
                raise self._b._refuse(
                    f"{where}.{type_name} is {value!r}",
                    f"The schema declares {list(values)} for each cell. Coercing "
                    f"it would cross or refuse a list the domain did not choose.",
                    fix="Correct the value in the domain instance and recompile.")
            out[str(type_name)] = word
        return out

    def _check_coreference_types(self, where: str, types: Any) -> None:
        """A ``subject_coreference`` TYPE LIST, judged whole.

        Three refusals, and each is a list a consumer would otherwise read as a
        rule the domain never stated:

        * EMPTY — "one or more types" is the rule; an empty set would parse,
          arm the self-reference rules, and seat no possessor anywhere.
        * A NAME THAT IS NOT A DECLARED DOMAIN TYPE — including a parent: the
          compiler expands a parent to its children, so core never sees one,
          and a parent arriving here means the artifact was not compiled by the
          schema that carries the list (or names a type that does not exist).
        * A TYPE OUTSIDE THE TYPES OF THE SEAT THE POSSESSOR TAKES — the set
          limits the POSSESSOR, so it is judged against that seat's types: the
          ``object_types`` where ``formation.possessor_seat`` is ``object``,
          else the ``subject_types``. A type the seat does not admit could only
          seat edges admission then refuses. Blueprint's compile refuses the
          same; this is the load-time backstop.
        """
        names = [t.strip() if isinstance(t, str) else t for t in types]
        if not names:
            raise self._b._refuse(
                f"{where} is an empty list",
                "The rule is ONE OR MORE domain types. "
                "An empty set would arm the self-reference rules and seat no "
                "third-party possessor anywhere, which no domain can have meant.",
                fix="Name the types, or use `protagonist` / `disabled`.")
        declared = {str(t) for t in self._b._types}
        undeclared = [t for t in names if not isinstance(t, str) or t not in declared]
        if undeclared:
            raise self._b._refuse(
                f"{where} names {undeclared!r}, which this artifact does not "
                f"declare as domain types",
                f"Declared: {sorted(declared)}. A parent name is expanded to its "
                f"children by the compiler (ontology.<SPACY_TYPE>), so core never "
                f"reads one; an unknown name here would range over nothing and "
                f"arm the fixed point for no possessor.",
                fix="Correct the type list in the domain instance and recompile.")
        seat = self._possessor_seat_declared()
        key = "object_types" if seat == "object" else "subject_types"
        admitted = [str(t) for t in (self.object_types if seat == "object" else self.subject_types)]
        outside = [t for t in names if t not in admitted]
        if outside:
            raise self._b._refuse(
                f"{where} names {outside!r}, outside "
                f"relationships.{self._name}.{key} {admitted!r} (the seat the possessor takes: "
                f"relationships.{self._name}.formation.possessor_seat is {seat or 'none'})",
                "The set limits the POSSESSOR, so it must be a subset of the types of the seat the "
                "possessor takes. A type that seat does not admit would seat edges admission refuses, and "
                "blueprint's compile refuses the same list.",
                fix=f"Trim the list to relationships.{self._name}.{key} and recompile.")

    def _possessor_seat_declared(self) -> Optional[str]:
        """``formation.possessor_seat`` as declared for this predicate, else None."""
        block = self._spec().get("formation")
        seat = block.get("possessor_seat") if isinstance(block, Mapping) else None
        return seat if isinstance(seat, str) else None

    @property
    @derived_view(source=("relationships.<REL_NAME>.anchors.bind",))
    def anchors_bind(self) -> Optional[Dict[str, Any]]:
        """Each anchor entry's ``bind``, keyed by the entry's DECLARED
        TOKEN (case-folded), compiled to a
        :class:`~kgspin_core.execution._anchor_bind.BindSpec`; ``None`` when no
        entry arms one.

        **KEYED ON THE TOKEN, NOT THE PREDICATE**, because that is where the
        schema puts it and the schema is right: "offers" and "products include:"
        are different constructions of one relation. An entry with no ``bind``
        contributes NO key, so the lookup misses and the trigger rule runs
        exactly as it did before the field existed.

        **EVERY KIND IS CHECKED AGAINST THE CLOSED VOCABULARY HERE.** An
        unrecognised kind read as "unarmed" would leave the anchor forming every
        edge unconstrained — which the RCA measured at 76% noise on a bare token.
        **A TOKEN DECLARED TWICE WITH DIFFERENT BINDS IS REFUSED**: picking one
        silently would make which constraint applied depend on authoring order.
        """
        from kgspin_core.execution._anchor_bind import compile_bind_block

        per_token: Dict[str, Any] = {}
        for position, entry in enumerate(self._spec().get("anchors") or ()):
            if not isinstance(entry, Mapping):
                continue
            where = f"relationships.{self._name}.anchors[{position}].bind"
            try:
                spec = compile_bind_block(entry.get("bind"), where=where)
            except ValueError as exc:
                raise self._b._refuse(
                    str(exc),
                    "The bind vocabulary is closed "
                    "(capabilities/vocabularies.ANCHOR_BIND_KINDS). An "
                    "unrecognised kind cannot be skipped: the anchor would "
                    "then form every edge it forms unconstrained, which is "
                    "the spray the constraint exists to remove.",
                    fix="Correct the bind block in the domain instance and "
                        "recompile.",
                ) from exc
            for token in _entry_tokens(entry):
                key = str(token).strip().lower()
                if not key:
                    continue
                prior = per_token.get(key, _UNSET)
                if prior is not _UNSET and prior != spec:
                    raise self._b._refuse(
                        f"{where} declares token {token!r}, which another "
                        f"anchor entry of {self._name!r} declares with a "
                        f"DIFFERENT bind",
                        "Two entries claiming one token cannot both be "
                        "honoured, and choosing one silently would make "
                        "which constraint applied depend on authoring "
                        "order.",
                        fix="Merge the entries, or give each its own "
                            "token, in the domain instance and recompile.",
                    )
                if spec is not None:
                    per_token[key] = spec
                else:
                    per_token.setdefault(key, None)
        armed = {k: v for k, v in per_token.items() if v is not None}
        return armed or None

    @property
    def confidence_floor(self) -> Optional[Dict[str, float]]:
        """D4 — the lowest carried confidence an edge may be emitted with, PER
        REL-EVIDENCE SOURCE: ``{source: floor}`` with one cell for every id in
        ``kgspin_core.capabilities.relationship_sources.source_ids()``, or
        ``None`` when the predicate is judged on one summed floor (:attr:`collapse`).
        A predicate that declares neither a floor nor weights takes the schema's
        ``relationship_floor_defaults.by_source`` values.

        TWO LEGAL FORMS, and the scalar is not deprecated:

          * ``confidence_floor: 0.3`` — a SCALAR, applying to every source; the
            mapping it produces is the pre-D4 behaviour exactly.
          * ``confidence_floor: {model_proposal: 0.5, cue_claim: 0.3,
            anchor: 0.3, construction: 0.3, agentic_proposal: 0.5}`` — a MAP.

        WHY THE MAP. The scalar
        compared three incommensurable quantities against one number: GLiREL's
        pair probability, the cue block's summed-weight ratio, and an anchor
        entry's declared ``signal_strength``. The 0.3 that is right for the
        signature-block ``holds_position_at`` proposals admitted 116 H-module
        edges on JPM ``discovery_deep`` at median 0.36, among them
        ``PricewaterhouseCoopers is_subsidiary_of JPMorgan Chase Bank``.

        A map OMITTING a declared source is refused naming the cell — an omitted
        floor is a cell nobody wrote, not a default — and a map naming a
        non-source is refused for the same reason in the other direction. A
        malformed value is refused: a floor that silently read as absent would
        be indistinguishable from a predicate that declared none.
        """
        from kgspin_core.capabilities.relationship_sources import source_ids

        raw = self._spec().get("confidence_floor")
        if self.collapse is not None:
            # schema 6.3.35: `{mass: x}` is the ONE floor of the evidence collapse, not a per-source
            # floor; the admission reads it through `collapse` (flow/_rel_producers.py).
            return None
        sources = source_ids()
        where = f"relationships.{self._name}.confidence_floor"
        if isinstance(raw, Mapping):
            unknown = sorted(k for k in raw if str(k) not in sources)
            if unknown:
                raise self._b._refuse(
                    f"{where} declares {unknown}, which "
                    f"{'are' if len(unknown) > 1 else 'is'} not a "
                    f"rel-evidence source; core declares {list(sources)}",
                    "A floor keyed by a name nothing produces is a floor "
                    "that never applies, and downstream that is "
                    "indistinguishable from a predicate with no floor at "
                    "all — the silent-absence class this whole key is a "
                    "remedy for.",
                    fix=f"Key the map by {list(sources)} in the domain "
                        f"instance and recompile "
                        f"(docs/contracts/core-evidence-families.json, "
                        f"relationship_sources).",
                )
            missing = [s for s in sources if s not in raw]
            if missing:
                raise self._b._refuse(
                    f"{where} is a map and omits {missing}",
                    "Core holds no floor of its own, so an omitted cell "
                    "is not a default — it is a cell nobody wrote. "
                    "Reading it as 'no floor for that source' would make "
                    "an authoring slip and a deliberate exemption look the "
                    "same, and the exemption would be the one nobody could "
                    "see. A predicate that wants no floor for a source "
                    "declares 0.0 there and says so.",
                    fix=f"Declare a cell for every one of {list(sources)} "
                        f"in the domain instance and recompile.",
                )
            return {source: self._floor_cell(raw[source], where=f"{where}.{source}")
                    for source in sources}
        # THE SCALAR FORM — legal, and byte-identical to the pre-D4 behaviour:
        # one number applying to every source is exactly what the single
        # comparison did.
        value = self._floor_cell(raw, where=where)
        return {source: value for source in sources}

    @property
    def seats(self) -> Dict[str, Dict[str, Any]]:
        """Schema v6.3.19 ``relationships.<REL>.seats.<ROLE>`` — the per-seat typing
        overrides typing element T reads at admission:
        ``{role: {"dominance_ratio": float | None, "confidence_floor": {TYPE: float} | None}}``.

        HIERARCHY RULE: no key has a default here. An absent seat, ratio or type
        cell is ABSENT, and the seat inherits the flow's dominance threshold and
        ``ontology.<T>.confidence_floor``. A present value is range-checked
        (ratio in [1, 2], floor in [0, 1]); a floor keyed by a type outside the
        seat's own declared types is refused at load. A floor for a type the seat
        cannot hold never applies, and it would read as a lever that does
        nothing.
        """
        raw = self._spec().get("seats")
        if raw is None:
            return {}
        where = f"relationships.{self._name}.seats"
        if not isinstance(raw, Mapping) or not set(raw) <= {"subject", "object"}:
            raise self._b._refuse(
                f"{where} is {raw!r}; its keys must be among ['subject', 'object']",
                "A seat is one of the predicate's two endpoints. Any other "
                "key names nothing core reads, and it would be a lever that "
                "moves nothing.",
                fix="Key `seats` by `subject` / `object` in the domain instance and recompile.")
        out: Dict[str, Dict[str, Any]] = {}
        for role, spec in raw.items():
            at = f"{where}.{role}"
            if spec is None:
                continue
            if not isinstance(spec, Mapping) or not set(spec) <= {"dominance_ratio",
                                                                  "confidence_floor"}:
                raise self._b._refuse(
                    f"{at} is {spec!r}; its keys must be among "
                    f"['dominance_ratio', 'confidence_floor']",
                    "The schema declares exactly these two per-seat levers.",
                    fix="Correct the seat block in the domain instance and recompile.")
            ratio = spec.get("dominance_ratio")
            if ratio is not None:
                try:
                    ratio = _number(ratio)
                except (TypeError, ValueError):
                    ratio = float("nan")
                if not 1.0 <= ratio <= 2.0:
                    raise self._b._refuse(
                        f"{at}.dominance_ratio is {spec.get('dominance_ratio')!r}, outside [1, 2]",
                        "A ratio below 1 settles a runner-up over the top type. "
                        "A ratio above 2 is outside the declared range.",
                        fix="Set a number in [1, 2] in the domain instance and recompile.")
            floors = spec.get("confidence_floor")
            if floors is not None:
                types = {str(t) for t in (self._spec().get(f"{role}_types") or ())}
                if not isinstance(floors, Mapping) or not {str(k) for k in floors} <= types:
                    raise self._b._refuse(
                        f"{at}.confidence_floor is {floors!r}; it must map this "
                        f"seat's own types {sorted(types)} to a floor",
                        "A floor keyed by a type the seat cannot hold never "
                        "applies, and it would read as a lever that moves nothing.",
                        fix="Key the map by the predicate's "
                            f"`{role}_types` in the domain instance and recompile.")
                floors = {str(t): self._floor_cell(v, where=f"{at}.confidence_floor.{t}", evidence_units=True)
                          for t, v in floors.items()}
            out[role] = {"dominance_ratio": ratio, "confidence_floor": floors}
        return out

    @property
    @derived_view(source=("relationship_defaults.seat_choice", "relationships.<REL>.seat_choice"))
    def seat_choice(self) -> Dict[str, Any]:
        """PROPOSED (scratch arm) — the weighted seat choice's block for this predicate:
        ``{"defaults": relationship_defaults.seat_choice, "override": relationships.<REL>.seat_choice}``, raw (the
        engine's `execution/_seat_choice.seat_spec` validates and merges them). Both absent = ``{}``: the choice is
        not armed. Not yet in the schema of record."""
        base = ((self._b._d.get("relationship_defaults") or {}).get("seat_choice") or {})
        over = (self._spec().get("seat_choice") or {}) or (
            ((self._b._d.get("relationships") or {}).get(self._name) or {}).get("seat_choice") or {})
        if not base and not over:
            return {}
        return {"defaults": dict(base), "override": dict(over)}

    @property
    @derived_view(source=("relationships.<REL>.fields",))
    def fields(self) -> Dict[str, bool]:
        """EXPERIMENTAL (schema 6.3.49) — the relationship fields this predicate may carry
        (``relationships.<REL>.fields``): field name -> its experimental marker, as the compiler copies it from the
        schema (``{experimental: <marker>}`` per field set true). ``{}`` when the predicate declares none. Read by
        :mod:`kgspin_core.relationship_fields`, which writes them; no edge decision reads them."""
        block = self._spec().get("fields") or {}
        if not isinstance(block, Mapping):
            raise self._b._refuse(f"relationships.{self._name}.fields is not a mapping of field entries")
        out: Dict[str, bool] = {}
        for name, entry in block.items():
            marker = (entry or {}).get("experimental") if isinstance(entry, Mapping) else None
            if not isinstance(marker, bool):
                raise self._b._refuse(f"relationships.{self._name}.fields.{name} has no boolean `experimental` "
                                      "marker; recompile at schema 6.3.49")
            out[str(name)] = marker
        return out

    @property
    @derived_view(source=("relationship_defaults.seat_choice", "relationships.<REL>.seat_choice"))
    def sentence_window(self) -> Dict[str, int]:
        """The predicate's sentence window per producer (``execution/_seat_choice.sentence_window``): the defaults
        merged with the predicate's override, key by key, every windowed producer present (0 where undeclared); ``{}``
        where neither block declares one. Read apart from :attr:`seat_choice` so that a seat-weight edit and a width
        edit reach the steps that read each: the view reads only the ``sentence_window`` cell of each source (its
        source narrowing, ``execution/_bundle_read_declarations.CELL_NARROWINGS``). Checked at load
        (:meth:`NativeBundle._validate_sentence_window`)."""
        from kgspin_core.execution._seat_choice import SENTENCE_WINDOW, sentence_window
        base = ((self._b._d.get("relationship_defaults") or {}).get("seat_choice") or {})
        over = (self._spec().get("seat_choice") or {}) or (
            ((self._b._d.get("relationships") or {}).get(self._name) or {}).get("seat_choice") or {})
        if SENTENCE_WINDOW not in base and SENTENCE_WINDOW not in over:
            return {}
        raw = {"relationship_defaults": {"seat_choice": {SENTENCE_WINDOW: base.get(SENTENCE_WINDOW) or {}}},
               "relationships": {self._name: {"seat_choice": {SENTENCE_WINDOW: over.get(SENTENCE_WINDOW) or {}}}}}
        if SENTENCE_WINDOW not in base:
            raw["relationship_defaults"]["seat_choice"].pop(SENTENCE_WINDOW)
        if SENTENCE_WINDOW not in over:
            raw["relationships"][self._name]["seat_choice"].pop(SENTENCE_WINDOW)
        return sentence_window(raw, self._name, priced=False)

    @property
    @derived_view(source=("relationships.<REL>.evidence_weights", "relationships.<REL>.confidence_floor"))
    def collapse(self) -> Optional[Tuple[Dict[str, float], float]]:
        """Schema 6.3.35 — ``(weights, mass_floor)`` of the relationship evidence collapse, or
        ``None`` when the predicate declares neither (the per-source floors apply).

        ``evidence_weights``: one ``{value in [0, 1], lineage}`` cell per producer in
        :data:`kgspin_core.flow._rel_producers.PRODUCERS`; ``confidence_floor: {mass: x}``: the one floor the
        summed mass is admitted against. The two are written together. REFUSED at load: one without the other, and a
        weight map that omits a producer."""
        from kgspin_core.flow._rel_producers import PRODUCERS

        spec = self._spec()
        raw_w = spec.get("evidence_weights")
        raw_f = spec.get("confidence_floor")
        is_mass = isinstance(raw_f, Mapping) and "mass" in raw_f
        where = f"relationships.{self._name}"
        if raw_w is None and not is_mass:
            return None
        if not is_mass:
            raise self._b._refuse(
                f"{where} declares evidence_weights beside a confidence_floor that is not {{mass: x}}",
                "The weights make a summed mass, and only the one summed floor judges it.",
                fix="Write `confidence_floor: {mass: x}` in the domain instance and recompile.")
        if set(raw_f) != {"mass"}:
            raise self._b._refuse(
                f"{where}.confidence_floor is {dict(raw_f)!r}; the mass form has the one key `mass`",
                "A per-source cell beside the mass floor would be a second floor the collapse never reads.",
                fix="Write `confidence_floor: {mass: x}` alone.")
        if not isinstance(raw_w, Mapping) or set(raw_w) != set(PRODUCERS):
            raise self._b._refuse(
                f"{where}.evidence_weights names {sorted(raw_w) if isinstance(raw_w, Mapping) else raw_w!r}; "
                f"the producers are {list(PRODUCERS)}",
                "Every producer that can form an edge has a weight cell; an omitted cell is a cell nobody "
                "wrote, and a name no producer carries is a weight that never applies.",
                fix=f"Declare one cell for each of {list(PRODUCERS)} and recompile.")
        weights: Dict[str, float] = {}
        for producer in PRODUCERS:
            cell = raw_w[producer]
            value = cell.get("value") if isinstance(cell, Mapping) else cell
            weights[producer] = self._floor_cell(value, where=f"{where}.evidence_weights.{producer}.value")
        return (weights, self._floor_cell(raw_f["mass"], where=f"{where}.confidence_floor.mass", evidence_units=True))

    def _floor_cell(self, raw: Any, *, where: str, evidence_units: bool = False) -> float:
        """One ``confidence_floor`` number, range-checked, or a load refusal. ``evidence_units``: a floor compared with SUMMED evidence (a seat's type evidence, an edge's producer mass) takes any
        finite value >= 0; a per-source floor or a weight stays in [0, 1]."""
        try:
            value = _number(raw)
        except (TypeError, ValueError):
            raise self._b._refuse(
                f"{where} is {raw!r}, which is not a number",
                "The floor is compared against every edge's carried "
                "confidence. A value that could not be read would leave "
                "the predicate looking gated and gating nothing.",
                fix="Set a number in [0, 1] in the domain instance and "
                    "recompile.",
            ) from None
        if evidence_units:
            if not (math.isfinite(value) and value >= 0.0):
                raise self._b._refuse(
                    f"{where} is {value}, not a finite number >= 0",
                    "This floor is compared with summed evidence, in evidence units. A negative floor refuses "
                    "nothing and a non-finite one refuses everything; both are silent.",
                    fix="Set a finite number >= 0 in the domain instance and recompile.")
            return value
        if not 0.0 <= value <= 1.0:
            raise self._b._refuse(
                f"{where} is {value}, outside [0, 1]",
                "Carried confidences live in [0, 1]. A floor above 1 "
                "refuses every edge of the predicate and a floor below 0 "
                "refuses none — both are almost certainly a typo, and "
                "both are silent.",
                fix="Set a number in [0, 1] in the domain instance and "
                    "recompile.",
            )
        return value

    @property
    def cues(self) -> Any:
        """The WEIGHTED CUE SET, compiled, or ``None``.

        The rule: *"weight multiple anchors as a means
        not exact phrase"*. A predicate that declares one is formed from the
        SUM of the cues a sentence carries rather than from an exact trigger
        phrase and a syntactic walk out of it; a predicate that declares none
        reads ``None`` and forms exactly as it did before the block existed.

        **THE WHOLE BLOCK IS COMPILED ON READ**, and a refusal names the entry.
        A cue block that parsed and scored nothing would leave the predicate
        looking armed and forming no edge at all — indistinguishable from a
        filing that says nothing about its products (R10). A
        ``{ref: linguistic/vocabulary/<block>}`` entry (R1) resolves against the
        INLINED pack: a lookup, never a file read.
        """
        from kgspin_core.execution._cue_claim import compile_cue_block

        lists = self._b.lists
        where = f"relationships.{self._name}.cues"
        try:
            return compile_cue_block(
                self._spec().get("cues"), where=where,
                resolve_ref=lists.named_words)
        except ValueError as exc:
            raise self._b._refuse(
                str(exc),
                "The cue block is the tuning lever surface "
                "(cues.threshold, cues.tokens[].weight) and it must be "
                "summable before the first document, not per sentence.",
                fix="Correct the cues block in the domain instance and "
                    "recompile.",
            ) from exc

    @property
    def definition(self) -> Optional[str]:
        """``relationships.<REL_NAME>.definition`` — the domain's prose for the
        predicate, or ``None`` when absent or blank."""
        raw = self._spec().get("definition")
        text = str(raw).strip() if raw is not None else ""
        return text or None

    @property
    def signal_strength(self) -> float:
        """``relationships.<REL_NAME>.signal_strength``: the confidence of a reading that states none of its own."""
        return float(self._spec()["signal_strength"])

    @property
    def status(self) -> Optional[str]:
        """``relationships.<REL_NAME>.status`` — the artifact's own lifecycle
        mark, verbatim, or ``None``. What to do with it is the caller's decision."""
        raw = self._spec().get("status")
        return None if raw is None else str(raw)

    @property
    def positive_examples(self) -> List[Dict[str, str]]:
        """``positive_examples`` (schema 6.3.22) — ``{subject, object, note?}``
        pairs in the predicate's direction, subject seat first."""
        return _example_pairs(self._spec().get("positive_examples"))

    @property
    def negative_examples(self) -> List[Dict[str, str]]:
        return _example_pairs(self._spec().get("negative_examples"))

    @property
    def relation_kind(self) -> Optional[str]:
        """F11 — declared since v6.3.1; ``bind_relationships`` stamps it on the edge."""
        raw = self._spec().get("relation_kind")
        return None if raw is None else str(raw)

    @property
    @derived_view(source=("relationships.<REL_NAME>.direction",
                          "relationships.<REL_NAME>.symmetric"))
    def direction(self) -> str:
        """Schema 6.3.27 — ``directed`` | ``undirected``.

        ``direction`` when declared; else the deprecated ``symmetric`` alias
        (6.3.27 only: true -> undirected); else ``directed``. The ONE reading is
        :func:`kgspin_core.relation_direction.declared_direction`; a malformed
        declaration was already refused at load (``_validate_relationship_direction``).
        """
        from kgspin_core.relation_direction import declared_direction

        return declared_direction(self._spec())[0]

    @property
    @derived_view(source=("relationships.<REL_NAME>.direction",
                          "relationships.<REL_NAME>.symmetric"))
    def direction_source(self) -> str:
        """Where :attr:`direction` was read from: the field, the alias, or neither."""
        from kgspin_core.relation_direction import declared_direction

        return declared_direction(self._spec())[1]

    @property
    @derived_view(source="relationships.<REL_NAME>.hierarchy")
    def parent_seat(self) -> Optional[str]:
        """The seat that holds the parent (``hierarchy.parent_seat``); None for a relationship that is no hierarchy."""
        from kgspin_core.master_binding.service import parent_seat_of

        return parent_seat_of(self._name, self._spec())

    @property
    def embedded_master(self) -> str:
        """``embedded_master`` (schema 6.3.31) — the
        predicate's MASTERED HEAD seat: ``subj`` | ``obj`` | ``off``; absent is ``off``.
        A malformed value was already refused at load (``_validate_embedded_master``)."""
        from kgspin_core.execution._embedded_master import parse_seat

        return parse_seat(self._spec().get("embedded_master"))

    @property
    def embedded_master_by_genre(self) -> Dict[str, str]:
        """``embedded_master_by_genre`` — ``{<genre id>: subj | obj | off}``; absent is ``{}``."""
        from kgspin_core.execution._embedded_master import SEAT_BY_GENRE_KEY, parse_seat_by_genre

        return parse_seat_by_genre(self._spec().get(SEAT_BY_GENRE_KEY))

    @derived_view(source=("relationships.<REL_NAME>.embedded_master",
                          "relationships.<REL_NAME>.embedded_master_by_genre"))
    def embedded_master_seat(self, genre: Optional[str] = None) -> str:
        """The seat in force for a document of ``genre``: its override, else the domain's."""
        return self.embedded_master_by_genre.get(genre or "", self.embedded_master)

    @property
    def excludes(self) -> List[str]:
        """Pairwise predicate exclusion — the predicates this one cannot co-hold with.

        The mechanism is :mod:`kgspin_core.execution._predicate_exclusion`;
        nothing about WHICH predicates exclude which lives in core. The ONE
        definition of "what the excludes list is" is shared with the load-time
        validator and the mechanism (``excludes_of``). Tie-break ORDER is the
        artifact's own ``relationships`` order ("first-listed wins"), so a
        caller building the whole map iterates :class:`RelationshipsView` in
        order and never sorts it.
        """
        from kgspin_core.execution._predicate_exclusion import excludes_of

        return excludes_of(self._spec())

    @property
    @derived_view(source=("relationships.<REL>.contradictors",))
    def contradictors(self) -> List[str]:
        """PROPOSED row (scratch arms only): the predicate's contradictor entries (``[{tokens}]``), as their
        tokens; a contradictor standing in a hit's sentence lowers
        every pair of the hit through the weighted `contradictor` seat signal. Absent = none."""
        return _tokens(self._spec().get("contradictors"))

    @property
    def cue_fold(self) -> Tuple[str, ...]:
        """``relationships.<REL_NAME>.cue_fold`` — the folds this predicate's anchors match:
        ``exact`` always, plus any of ``lower``, ``norm``, ``lemma``, in fold
        order. Absent or empty = ``exact``. An unknown fold is refused at load (``_validate_cue_folds``)."""
        from kgspin_core.surface.folds import FoldSet
        return FoldSet.parse(self._spec().get("cue_fold"), f"relationships.{self._name}.cue_fold").kinds

    @property
    @derived_view(source=("relationships.<REL_NAME>.anchors",
                          "relationships.<REL_NAME>.signal_strength",
                          "relationships.<REL_NAME>.subject_types",
                          "relationships.<REL_NAME>.object_types",
                          "relationships.<REL_NAME>.symmetric",
                          "relationships.<REL_NAME>.direction",
                          "relationships.<REL_NAME>.protagonist_role",
                          "relationships.<REL_NAME>.definition"))
    def anchor_scan(self) -> Dict[str, Any]:
        """The predicate as the anchor SCANNER reads it: the anchor tokens, the
        seat types and the direction rules, in one dict."""
        spec = self._spec()
        tokens = _tokens(spec.get("anchors"))
        direction = self.direction
        return {
            "keywords": tokens,
            "signal_strength": self.signal_strength,
            "enabled": bool(tokens),
            "source": list(spec.get("subject_types") or []),
            "target": list(spec.get("object_types") or []),
            # Direction is structural where the seat types
            # differ; where they do not, the text decides it, and
            # `protagonist_role` names the seat the registrant fills when the
            # text leaves that seat empty.
            # Schema 6.3.27: `direction` is the declaration and
            # `symmetric` its one-version alias; both keys read the same answer,
            # so a reader of the old key sees the predicate `direction` states.
            "direction": direction,
            "symmetric": direction == "undirected",
            "protagonist_role": spec.get("protagonist_role"),
            # the domain's own definition sentence, for the agentic
            # family's {domain_field_definitions} (agentic)
            "definition": str(spec.get("definition") or ""),
        }


class RelationshipsView(_View, Mapping):
    """``relationships`` — predicate -> :class:`RelationshipView`, in the
    artifact's own order (``excludes`` tie-breaks depend on it)."""

    __slots__ = ()

    def __getitem__(self, name: str) -> RelationshipView:
        if name not in self._b._y["relationships"]:
            raise KeyError(name)
        return RelationshipView(self._b, name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._b._y["relationships"])

    def __len__(self) -> int:
        return len(self._b._y["relationships"])


# ---------------------------------------------------------------------------
# protagonist.*
# ---------------------------------------------------------------------------

class ProtagonistView(_View):
    """``protagonist.*`` — the main-entity machinery the artifact declares."""

    __slots__ = ()

    def _block(self) -> Mapping[str, Any]:
        return self._b._y["protagonist"]

    @property
    def declaration_type(self) -> str:
        return str(self._block().get("declaration_type", "") or "").strip()

    @property
    def self_reference(self) -> List[str]:
        """The DECLARED self-reference phrases, as tokens, first-seen order.

        An absent block yields an EMPTY list and the resolve branch simply
        never fires — which is honest, and is exactly what FLAG-5 observed on
        the earlier artifacts.

        **Deliberately NOT harvested from stoplists.** The same phrases appear
        there as suppression entries, and reading a suppression entry as a
        resolve source would invent the very declaration whose absence is the
        finding. The per-type ``self_reference`` arm is gone: no schema declares
        it and no compile emits it.
        """
        seen: Dict[str, None] = {}
        for entry in self._block().get("self_reference") or ():
            for token in _entry_tokens(entry):
                seen.setdefault(token, None)
        return list(seen)

    @property
    @derived_view(source=("protagonist.self_reference",))
    def self_reference_sensitive(self) -> Tuple[str, ...]:
        """The declared tokens that are compared as written: all of them where ``entry_matching.self_reference.case`` is
        ``sensitive``, none where it is ``insensitive``."""
        if self._b.entry_matching["self_reference"]["case"] != "sensitive":
            return ()
        return tuple(dict.fromkeys(t.strip() for t in self.self_reference if t.strip()))

    @property
    def declared_name_min_chars(self) -> Tuple[int, str]:
        """``protagonist.declared_name_min_chars`` — ``(floor, basis)``.

        Schema 6.3.27, BOOTSTRAP_ONLY: the minimum length, in NORMALIZED
        characters, of a declared protagonist name the resolver searches the
        text for. ``basis`` names the field, for the ledger.
        REFUSED at load: not an integer, or below 1 (a boolean is not one).
        """

        value = self._block()["declared_name_min_chars"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise self._b._refuse(
                f"protagonist.declared_name_min_chars is {value!r}, not an integer >= 1",
                "It is the shortest declared protagonist name core searches the text "
                "for. A value that is not a positive integer would either search for "
                "every one-character initial or for nothing.",
                fix="Correct the value in the domain instance and recompile.")
        return (value, "instance (protagonist.declared_name_min_chars)")

    @property
    @derived_view(source=("protagonist.declaration_type", "ontology.<SPACY_TYPE>"))
    def declaration(self) -> Dict[str, str]:
        """The protagonist's DECLARED type, as ``{"family": …, "subtype": …}``.

        ``protagonist.declaration_type`` is what every v6.3 artifact
        carries (``COMPANY`` in the shipped financial one); its consumer — the
        alias layering — needs the pair. **The subtype is declared; the FAMILY
        is derived**, from the parent tier that places it, so the pair can
        never disagree with the ontology the same artifact ships. A
        declaration_type the ontology does not place returns ``{}``: the site
        no-ops, exactly as it does for an artifact with no protagonist block.
        """
        subtype = self.declaration_type
        if not subtype:
            return {}
        for parent, children in self._b._tiers.items():
            if subtype in (children or ()):
                return {"family": str(parent).upper(), "subtype": subtype.upper()}
        return {}


# ---------------------------------------------------------------------------
# compile_provenance.* — compiler metadata
# ---------------------------------------------------------------------------

class CompileProvenanceView(_View):
    """The compiler's own metadata, gathered under ONE block, plus the digest
    core computes over the compiled bytes.

    Not YAML fields: blueprint's compiled-shape declaration will declare them.
    Until then the loader maps
    today's top-level keys here (``_compiled_shape.COMPILED_TO_YAML``).
    """

    __slots__ = ()

    def _block(self) -> Mapping[str, Any]:
        return self._b._y["compile_provenance"]

    @property
    def artifact(self) -> str:
        return str(self._block().get("artifact") or "")

    @property
    def artifact_format(self) -> Any:
        return self._block().get("artifact_format")

    @property
    def bundle_schema_version(self) -> str:
        return str(self._block().get("bundle_schema_version") or "")

    @property
    def evidence_weights_basis(self) -> str:
        return str(self._block().get("evidence_weights_basis") or "")

    @property
    def digest(self) -> str:
        """sha256 over the whole COMPILED artifact's canonical JSON. F14 identity field.

        Computed by core at load from the bytes it was handed — the compiler's
        identity of the artifact, not a field the author writes. Over the WHOLE
        artifact, not over any sub-block: a change to one stoplist entry is a
        change to the domain of record, and a digest that covered only part of
        the file would report two different domains as one — which is the
        question the five-part key exists to answer.
        """
        from kgspin_core.provenance.ledger_contract import digest_of_mapping

        return digest_of_mapping(self._b._d)

    @property
    def source_digest(self) -> str:
        return str(self._block().get("source_digest") or "")

    @property
    def pack_digest(self) -> str:
        return str(self._block().get("pack_digest") or "")

    @property
    def tuned_with(self) -> Optional[Mapping[str, Any]]:
        """The models the bundle was tuned with, as the tuning tool wrote them and the compiler copied them, or None.
        It is compared with the models that run (``provenance.models_ran.differences``) and decides nothing."""
        return self._block().get("tuned_with")


class NativeBundle:
    """A v6.3 compiled artifact, read in the YAML schema's own words.

    The attributes ARE the schema's top-level sections: ``identity``,
    ``ontology``, ``relationships``, ``protagonist`` are views;
    ``sections`` and ``agentic`` are read at their
    own paths; ``compile_provenance`` gathers the compiler's metadata.
    """

    def __init__(self, data: Mapping[str, Any], source: Any = None) -> None:
        if not isinstance(data, Mapping):
            raise _not_a_bundle(source, f"its top level is a JSON {type(data).__name__}, not an object")
        # Ruling I52: kind-list origin records (``anchors__origins`` …) are checked and dropped here, before any reader.
        self._d = _shape_or_refuse(source, strip_kind_origins, data)
        #: Where the artifact was read from, for ERROR MESSAGES ONLY. Nothing
        #: resolves against it any more ("Nothing at run time
        #: opens a file the artifact points at"), which is why two loads of the
        #: same bytes from unrelated paths produce identical accessors (S2-3).
        self._source = Path(source) if source else None
        _undeclared = declared_keys.undeclared(self._d)
        if _undeclared:
            raise self._refuse(
                f"{len(_undeclared)} key(s) the schema does not declare: "
                + "; ".join(".".join(map(str, p)) for p in _undeclared),
                "No code reads a key nothing declares, so a misspelt setting would look like a choice.",
                fix="Remove or correct them in the bundle's source and recompile.")
        #: THE LOADER. The compiled artifact restructured under the YAML's own
        #: key paths, by ``COMPILED_TO_YAML`` — the ONE place a compiled name
        #: is read. Everything below reads ``self._y``.
        self._y = _token_lists(_shape_or_refuse(source, _yaml_shape, self._d))
        #: every relationship with the precision settings it reads (the bundle-wide ones, and its own in their place);
        #: the readers below meet a setting that says "off" as no setting. In that order: a relationship's own "refuse"
        #: takes the place of a bundle-wide number before it is read as no number.
        _written = _shape_or_refuse(source, _with_precision, self._y)
        self._y["relationships"] = {name: _without_off_words(spec) for name, spec in _written.items()}
        self._types: Dict[str, Mapping[str, Any]] = self._y["ontology"]["types"]
        self._tiers: Dict[str, Any] = self._y["ontology"]["tiers"]
        #: domain type -> its ONE spaCy parent (`ontology.<SPACY_TYPE>.<DOMAIN_TYPE>`).
        #: A type under two parents has no single YAML path; refused below.
        self._parent_of: Dict[str, str] = {}
        _placed: Dict[str, List[str]] = {}
        for _parent, _children in self._tiers.items():
            for _child in _children or ():
                _placed.setdefault(str(_child), []).append(str(_parent))
        _twice = {t: ps for t, ps in _placed.items() if len(ps) > 1}
        if _twice:
            raise self._refuse(
                f"ontology places {sorted(_twice)} under more than one spaCy parent: {_twice}",
                "A domain type's YAML path is ontology.<SPACY_TYPE>.<DOMAIN_TYPE>, ONE "
                "parent. Under two, every field of the type has two paths, and a "
                "ledger key naming one of them would be a guess.",
                fix="Place each domain type under exactly one parent in the domain "
                    "instance and recompile.")
        self._parent_of = {t: ps[0] for t, ps in _placed.items()}
        _missing = required_settings.missing(
            {**self._d, **self._y, "relationships": _written}, [(("ontology", self._parent_of.get(t, "<SPACY_TYPE>"), t), body) for t, body in self._types.items()])
        _missing += list_fields.unwritten(self._d)
        if _missing:
            raise self._refuse(
                f"{len(_missing)} setting(s) are not written: " + "; ".join(".".join(map(str, p)) for p in _missing),
                "Every setting the engine reads is written in the bundle. The engine supplies none, because a value "
                "nobody wrote cannot be read, tuned or questioned.",
                fix="Write them in the bundle's source (`python -m scripts.compiler.fill` in the schema's repository "
                    "writes the schema's starting values) and recompile.")
        #: ``entry_matching``: how each kind of token list is compared with the text (``match``, ``case``, ``position``)
        self.entry_matching: Dict[str, Dict[str, str]] = {k: dict(v) for k, v in self._y["entry_matching"].items()}
        self._entries: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        #: Validated AT CONSTRUCTION — before the first document. A refusal that
        #: fired on first use would fire mid-sweep, after cells had banked.
        #: every list field core reads, through the one table (``flow/list_fields``). The schema
        #: check refuses the retired pack shape here, naming its key.
        self._lists = ListFieldsView(self._read_lists())
        #: The artifact's sections, as views. Built BEFORE the validators
        #: below, which read the artifact through them.
        self.identity = IdentityView(self)
        self.ontology = OntologyView(self)
        self.relationships = RelationshipsView(self)
        self.protagonist = ProtagonistView(self)
        self.compile_provenance = CompileProvenanceView(self)
        #: how each kind of list is compared, and every entry of every list: the keys and values its readers
        #: know. First, because every view of a list joins the two
        self._validate_entries()
        #: Same reason, same place: an `excludes` entry naming a predicate the
        #: artifact does not declare can never fire, so it is refused here
        #: rather than silently dropped at extraction.
        self._validate_predicate_exclusions()
        #: Fold split: a malformed `cue_fold` is refused here, before the first
        #: document, never at the anchor scan.
        self._validate_cue_folds()
        #: The same rule one more time: a declared
        #: relationship anchor that NO scan can reach is a malformed bundle,
        #: not a silent no-op.
        self._validate_anchor_reachability()
        #: The SHAPE rule for `protagonist.self_reference`.
        #: Same place, same
        #: reason: a token of the wrong shape resolves whole mentions onto the
        #: registrant, and it does so silently.
        self._validate_self_reference_shape()
        #: Both are properties of
        #: the ARTIFACT — "two flagged predicates admit one type pair" and "a
        #: cue predicate also declares a syntactic bind" — and neither can be
        #: decided from one predicate at a time, so both are checked here where
        #: the artifact is seen whole. Neither could be found at extraction: the
        #: first would silently change WHICH predicate a sentence forms, and the
        #: second would run a retired syntactic walk beside the claim that
        #: replaced it and double-count every edge the two agreed on.
        self._validate_type_signature_unambiguous()
        self._validate_cue_predicates_declare_no_bind()
        #: A cue block
        #: on a predicate that arms neither scoring seat. Before this it loaded
        #: and every run said "compiled and inert" in the ledger — a declared
        #: lever no flow reads, which is the defect class the loader refuses.
        self._validate_cue_blocks_have_a_scoring_seat()
        #: Schema 6.3.27: what the compiler refuses about a predicate's direction, core
        #: refuses at load — and the `symmetric` alias is
        #: honoured for one version, with a deprecation line.
        self._validate_relationship_direction()
        #: Schema 6.3.31: the
        #: embedded-master flag, its genre overrides and its two factors — after
        #: direction, which the undirected refusal reads.
        self._validate_embedded_master()
        #: an armed `formation.possessive_is_rel_marker` needs a declared `formation.possessor_seat` (subject or
        #: object): the possessor's seat is the bundle's, never a default
        self._validate_possessor_seat_declared()
        #: the seat choice: its shape, keys, signals, weights and closed values, for every predicate
        self._validate_seat_choice()
        #: the seat choice's sentence window: known producer keys, integer widths >= 0, the relation model's width
        #: on the defaults only, and a declared `sentence_distance` weight wherever a width is above 0
        self._validate_sentence_window()
        #: the assertion settings of every relationship: weights and reaches their reader can use
        self._validate_assertion()
        #: every value a type's or a relationship's view reads is read once here: a value a view refuses is refused
        #: before the first document, never in the middle of a run
        self._validate_views()
        #: Schema 6.3.42:
        #: `list_vote.min_margin` is refused at load when it is not a number in [0, 1).
        self.list_vote_min_margin
        #: Schema 6.3.24:
        #: a compound formation naming an undeclared predicate, and a surface
        #: policy outside its closed values, refuse at load — before the first
        #: document — like every artifact-shape refusal above.
        self.compound_formation
        for _type_name in self._types:
            self.ontology[_type_name].surface_policy
            self.ontology[_type_name].document_name_matching()
        #: Schema 6.3.25: a label
        #: two types share, and a partial / colliding GLiREL label declaration all
        #: refuse here, before the first document.
        self.gliner_model_labels
        self.relation_model_labels
        #: The relation model's knobs (`relation_model`): a key that is not read, or a threshold outside [0, 1] refuses here, before the first document.
        self.relation_model
        #: Schema 6.3.27 (subtype priors + the protagonist floor): a
        #: malformed `subtype_prior`, a parent row summing above 1, and a
        #: `protagonist.declared_name_min_chars` that is not an integer >= 1
        #: refuse here, before the first document.
        self.ontology.label_projection
        self.protagonist.declared_name_min_chars
        #: D1. `evidence_weights.<T>.span_claim`
        #: is the id the seat-prior family carried until D1 renamed it. Same
        #: place and same reason as the two above: an artifact declaring the
        #: retired key is declaring a weight for a family with no producer, and
        #: the failure mode is SILENCE — core would read `seat_prior`, find
        #: nothing, refuse the prior, and the artifact author would be looking
        #: at a cell they had correctly filled in.
        #: R1. `anchors[].assert.definitive`
        #: is the key v6.3.10 added to privilege the brand mark. The route it
        #: armed is GONE, and a key that no longer does anything must say so
        #: rather than sit in the artifact looking load-bearing.
        self._validate_no_definitive_assert()
        #: A declared anchor
        #: token the scanner's stopword set drops is WARNED here, once per
        #: load — never refused (a hard failure would break bundles in the
        #: field; a tuning tool's lint refuses function-word anchors at proposal).
        self.stopword_anchor_tokens = self._warn_stopword_anchor_tokens()

    def _warn_stopword_anchor_tokens(self) -> List[Tuple[str, str]]:
        """``[(predicate, token)]`` a declared anchor the scanner will never fire on.

        The scanner filters every declared WHOLE keyword that is in the pack's
        ``function_words`` block (both paths; vocabulary review R1), so a declaration
        like ``is`` compiles, loads and does nothing. Said at load, naming the
        key, so a silent no-op is no longer silent. A bundle that
        declares no anchor keyword reaches no stopword read.
        """
        from kgspin_core.execution.anchor_scanner import anchor_stopwords, stopword_anchor_tokens

        scans = {name: rel.anchor_scan for name, rel in self.relationships.items()}
        if not any((cfg or {}).get("keywords") for cfg in scans.values()):
            return []
        if not self._lists.has("function_words"):
            # nothing is required at load. Without the list there is nothing to warn about here;
            # the anchor scanner refuses the absent field by name where it reads (and at run entry)
            return []
        dropped = stopword_anchor_tokens(scans, anchor_stopwords(self))
        for predicate, token in dropped:
            _log.warning(
                "anchor token %r declared at relationships.%s.anchors is in the "
                "anchor scanner's stopword set and will NEVER fire; "
                "declare a multi-word phrase containing it instead",
                token, predicate)
        return dropped

    #: How many words a closed-class deictic phrase may carry. Four: "the
    #: registrant named herein" is the longest form the observed dictionaries
    #: use, and a phrase longer than that is a description of the registrant
    #: rather than a word standing in for it.
    MAX_SELF_REFERENCE_WORDS = 4

    def _validate_self_reference_shape(self) -> None:
        """`protagonist.self_reference` holds DEICTICS, never names. REFUSED at load.

        THE RULE: a self-reference token is a closed-class
        deictic phrase — the words a document uses to point at ITSELF ("we",
        "the Company", "the registrant"). It is NOT a proper noun, NOT the
        registrant's own name, and NOT a roster name.

        WHY THE REFUSAL IS AT LOAD AND WHY IT IS A REFUSAL. A self-reference
        means every candidate whose surface matches the token STOPS BEING ITS
        OWN ENTITY and becomes a mention of the registrant. A proper noun in
        that list therefore deletes a real company from every graph the
        artifact produces, and deletes it silently: the ledger records a
        successful resolution, which is exactly what a correct deictic
        produces. There is no downstream signal that tells the two apart, so
        the only place the mistake can be caught is where the artifact is seen
        whole.

        THE SHAPE, decided without a word list. A closed-class phrase is short,
        carries no digit, and is written in lower case — matching is
        case-insensitive, so a capital in the DECLARATION carries no meaning
        and is the tell that a NAME was written where a deictic belongs. The
        remedy is in the message, because "lower-case it" and "delete it" are
        different fixes and only the author knows which applies.
        """
        offenders: List[str] = []
        for token in self.protagonist.self_reference:
            text = str(token).strip()
            if not text:
                offenders.append(f"{token!r}: empty")
                continue
            words = text.split()
            if len(words) > self.MAX_SELF_REFERENCE_WORDS:
                offenders.append(
                    f"{text!r}: {len(words)} words, at most "
                    f"{self.MAX_SELF_REFERENCE_WORDS} — a phrase this long "
                    f"describes the registrant rather than pointing at it")
                continue
            if any(ch.isdigit() for ch in text):
                offenders.append(f"{text!r}: carries a digit, so it is an "
                                 f"identifier and not a deictic")
                continue
            if any(ch.isupper() for ch in text):
                offenders.append(
                    f"{text!r}: carries an upper-case letter. Matching is "
                    f"case-insensitive, so a capital here says NAME, not "
                    f"deictic — write it lower-case if it is a deictic, and "
                    f"remove it if it is a proper noun, a registrant name or a "
                    f"roster name")
        if offenders:
            raise MalformedArtifact(
                "protagonist.self_reference must hold CLOSED-CLASS DEICTIC "
                "phrases — the words a document uses to point at itself — "
                "because a self-reference makes every matching candidate a "
                "mention of the registrant rather than an entity of its own. "
                "A name in this list deletes a real entity from every graph "
                "this artifact produces, and the ledger records that as a "
                "successful resolution. Refused: "
                + "; ".join(offenders))

    # -- section internals the views and validators share ----------------
    def precision_key(self, predicate: Optional[str], leaf: str = "") -> str:
        """Where the bundle writes the precision setting ``leaf`` that ``predicate`` reads, for the ledger: the row a
        reader of the event can change."""
        return where_written(self._d, predicate, leaf)

    def _rel_block(self, predicate: str) -> Mapping[str, Any]:
        spec = self._y["relationships"].get(predicate)
        return spec if isinstance(spec, Mapping) else {}

    # -- top-level paths read verbatim -----------------------------------
    @property
    @derived_view(source=("identity.linguistic_packs",))
    def lists(self) -> "ListFieldsView":
        """The list fields core reads (``flow/list_fields.ListFieldsView``), each through the one
        table ``LIST_FIELDS``, from the compiled ``list_fields`` (schema 6.3.47 ``vocabulary.<F>``). The declared
        source names the pack-list path of schema 6.3.45."""
        return self._lists

    @property
    def ner_models(self) -> Optional[Dict[str, Any]]:
        """``ner_models`` — what the labels of the models a flow names mean for this bundle's types (``label_map``,
        ``merge``, ``dependency_roles``), or ``None`` when the artifact says nothing. Parsed and refused by
        :class:`kgspin_core.execution.ner_models.LabelReading`."""
        from kgspin_core.flow.list_fields import ORIGINS_SUFFIX, REMOVED_SUFFIX
        raw = self._y.get("ner_models")
        if not isinstance(raw, Mapping):
            return raw
        # the compiler's record of where each dependency role came from describes the list; no reader needs it
        return {k: v for k, v in raw.items() if not str(k).endswith((ORIGINS_SUFFIX, REMOVED_SUFFIX))}

    @property
    def compound_formation(self) -> Optional[Dict[str, Any]]:
        """``compound_formation`` (schema 6.3.24):
        ``{predicate, from: lead, to: remainder, enabled}``, or ``None`` when absent.

        When a compound mention splits into a lead and a remainder, an EXISTING
        predicate may form ``predicate(lead -> remainder)`` from the compound
        itself. OFF by default and ABSENT below 6.3.24 (no compound formation —
        today's behaviour). REFUSED, as blueprint's gates refuse it: a
        ``predicate`` this artifact does not declare as a relationship (a
        formation pointing at nothing forms nothing and reads exactly like one
        that works), ``enabled: true`` with no predicate, and a ``from`` / ``to``
        outside the schema's one value each.
        """
        raw = self._y["compound_formation"]
        if raw is None:
            return None
        fix = "Correct `compound_formation` in the domain instance and recompile."
        if not isinstance(raw, Mapping):
            raise self._refuse(f"compound_formation is {type(raw).__name__}",
                               "The block is {predicate, from, to, enabled}.", fix=fix)
        block = dict(raw)
        block["enabled"] = _enabled(block.get("enabled", False), "compound_formation.enabled")
        predicate = block.get("predicate")
        if block["enabled"] and not predicate:
            raise self._refuse("compound_formation is enabled with no predicate",
                               "validator.compound_formation.enabled.no_predicate", fix=fix)
        if predicate is not None and str(predicate) not in (self._y["relationships"] or {}):
            raise self._refuse(
                f"compound_formation.predicate names {predicate!r}, which this artifact "
                f"does not declare as a relationship",
                "validator.compound_formation.predicate.undeclared: the formation never "
                "adds a predicate.", fix=fix)
        for key, allowed in (("from", "lead"), ("to", "remainder")):
            if block.get(key, allowed) != allowed:
                raise self._refuse(f"compound_formation.{key} is {block.get(key)!r}",
                                   f"The schema's one value is {allowed!r}.", fix=fix)
        block.setdefault("from", "lead")
        block.setdefault("to", "remainder")
        return block

    @property
    @derived_view(source=("ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.model_label",))
    def gliner_model_labels(self) -> Dict[str, str]:
        """``{TYPE_ID: model_label}`` for every type that declares one. The name detector is asked in these words; a
        type without one is not asked about.

        REFUSED: a label on a sub-type of the reserved parent OTHER, two types sharing one label, and a label that
        spells another type's id (a hit could not be mapped back to one type).
        """
        fix = "Correct `model_label` in the domain instance and recompile."
        labels = {t: label for t in sorted(self._types) if (label := self.ontology[t].model_label) is not None}
        labelled_other = sorted(set(labels) & {str(t) for t in self._tiers.get(OTHER_PARENT, ())})
        if labelled_other:
            raise self._refuse(
                f"OTHER sub-type(s) {labelled_other} declare a model_label",
                "A sub-type of the reserved parent OTHER is typed by anchors, a structured "
                "field, an ent/rel rule or the agentic path only — never by NER (schema "
                "6.3.29 §3; compile refuses the same).",
                fix="Remove the model_label from the OTHER sub-type(s) and recompile.")
        _refuse_shared_labels(self, labels, "ontology.<TYPE>.model_label", fix)
        ids = {t.casefold(): t for t in self._types}
        spelled = {t: lab for t, lab in labels.items()
                   if lab.casefold() in ids and ids[lab.casefold()] != t}
        if spelled:
            raise self._refuse(
                f"ontology.<TYPE>.model_label spells another type's id: {spelled}",
                "A hit on that label would read as the other type's id (schema 6.3.25 "
                "refuses the same at compile).", fix=fix)
        return labels

    @property
    @derived_view(source=("mentions_record",))
    def mentions_record(self) -> Dict[str, Any]:
        """EXPERIMENTAL (schema 6.3.49) — the mentions record switch, ``{enabled, labels}``, verbatim; ``{}`` when
        absent (off). Read by :mod:`kgspin_core.relationship_fields`; the record it switches on is never graph data."""
        block = self._d.get("mentions_record") or {}
        if not isinstance(block, Mapping):
            raise self._refuse("mentions_record is not a mapping")
        return dict(block)

    @property
    def experimental_fields(self) -> Tuple[str, ...]:
        """The compiled listing of the experimental slots the bundle writes (schema 6.3.49), ``()`` when it writes
        none. A record of the bundle, read by no extraction rule."""
        return tuple(str(f) for f in self._d.get("experimental_fields") or ())

    @property
    @derived_view(source=("relation_model",))
    def relation_model(self) -> Dict[str, Any]:
        """``relation_model`` — the knobs of the relation model a step names (``tools/relation_model.py``): the two
        thresholds and the label count. REFUSED at load: a key the engine does not read (the model itself is one), a
        threshold outside [0, 1], or a ``labels_per_pair`` that is not an integer >= 1.
        """
        from kgspin_core.tools.relation_model import RelationModelRefused, resolve

        try:
            return resolve(self._y.get("relation_model"))
        except RelationModelRefused as exc:
            raise self._refuse(
                str(exc),
                "The relation model's knobs are read from `relation_model`; a value the engine cannot honour would "
                "ignore the lever without saying so.",
                fix="Correct `relation_model` in the domain instance and recompile.")

    @property
    @derived_view(source=("relation_model", "relationships.<REL_NAME>.confidence_floor"))
    def relation_score_cutoff(self) -> Optional[Tuple[float, str]]:
        """``(cut-off, basis)``: the lowest relation-model score a step that weighs every relationship at once keeps, or
        ``None`` where the bundle leaves it to the step's own ``pair_threshold``. In order:

        1. ``relation_model.relation_threshold``, where it is a number.
        2. Where it is null, the lowest ``relationships.<REL>.confidence_floor.model_proposal``: no relationship admits
           a proposal scored below it. Only where every relationship has one: one judged on one summed floor has none.

        ``basis`` says which, for the ledger.
        """
        declared = self.relation_model["relation_threshold"]
        if declared is not None:
            return declared, "relation_model.relation_threshold"
        floors = {name: self.relationships[name].confidence_floor for name in sorted(self._y["relationships"])}
        if any(cells is None for cells in floors.values()):
            return None
        at = min(floors, key=lambda name: (floors[name]["model_proposal"], name))
        return floors[at]["model_proposal"], f"relationships.{at}.confidence_floor.model_proposal, the lowest declared"

    @property
    @derived_view(source=("relationships.<REL_NAME>.model_label",))
    def relation_model_labels(self) -> Optional[Dict[str, str]]:
        """``{predicate: model_label}`` when EVERY relationship declares
        ``relationships.<REL>.model_label``; ``None`` when none does (GLiREL is
        sent the predicate ids, today's behaviour). A PARTIAL declaration is
        REFUSED, naming the predicates without one, and so is one label shared by
        two predicates (a result could not be mapped back to one predicate id).
        """
        rels = sorted(self._y["relationships"] or {})
        declared = {r: self.relationships[r].model_label for r in rels}
        have = {r: v for r, v in declared.items() if v is not None}
        if not have:
            return None
        fix = "Declare `model_label` on every relationship, or on none, and recompile."
        if len(have) != len(rels):
            raise self._refuse(
                f"relationships.<REL>.model_label is declared on {sorted(have)} and "
                f"missing on {sorted(set(rels) - set(have))}",
                "GLiREL is sent either every predicate's model label or the predicate "
                "ids; a partial set would silently mix the two (contract §1).", fix=fix)
        _refuse_shared_labels(self, have, "relationships.<REL>.model_label", fix)
        return have

    @property
    def sections(self) -> Dict[str, Any]:
        """The domain's per-genre-section feature toggles (schema ``sections``).

        Absent in every compiled bundle to date: an EMPTY mapping, so no step
        is ever excluded anywhere — the byte-identical default.
        """
        raw = self._y["sections"]
        return dict(raw) if isinstance(raw, dict) else {}

    @property
    def scenarios(self) -> Dict[str, Any]:
        """The schema's ``scenarios`` block (6.3.22): ``questions[] {text,
        multi_hop?}`` a Q&A prompt asks. Absent = an empty mapping."""
        raw = self._y["scenarios"]
        return dict(raw) if isinstance(raw, dict) else {}

    @property
    @derived_view(source=("agentic", "identity.description"))
    def agentic(self) -> Dict[str, str]:
        """The schema's ``agentic`` block: pre_prompt / post_prompt guardrail
        slots and an optional persona. A persona the block does not declare
        defaults to the domain's own identity description — domain-authored
        text, so no prompt text originates in the engine. Absent block = the
        two guardrail slots render empty."""
        raw = self._y["agentic"]
        out = {k: str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        out.setdefault("persona", self.identity.description)
        return out

    # -- load-time validation (the artifact seen whole) ------------------
    def _flagged_type_signature(self) -> Dict[str, Any]:
        """Predicates whose ``formation.type_signature`` reads ARMED."""
        from kgspin_core.execution._native_formation import formation_enabled

        return {name: ((tuple(self._rel_block(name).get("subject_types") or ()),
                        tuple(self._rel_block(name).get("object_types") or ())))
                for name in self._y["relationships"]
                if formation_enabled(self, name, "type_signature")}

    def _validate_type_signature_unambiguous(self) -> None:
        """T2 — TWO flagged predicates may not admit ONE (subject, object) pair.

        vp-eng MAJOR on the design: "the exactly-one-predicate rule alone is a
        hidden global dependency — a later predicate declaring the same pair
        would silently change `offers`". So the rule is an OPT-IN flag per
        predicate AND a refusal when two flagged predicates collide. The engine
        never guesses which of two relations a pair of types means; a domain
        that wants both must say which construction distinguishes them.

        REFUSED AT LOAD because the collision is a property of the artifact and
        of nothing else. Found per sentence it would be a per-document crash,
        and found per edge it would be silence.
        """
        from kgspin_core.execution._cue_claim import AMBIGUOUS_TYPE_SIGNATURE

        flagged = self._flagged_type_signature()
        by_pair: Dict[tuple, list] = {}
        for name, (subjects, objects) in sorted(flagged.items()):
            for s in subjects or ("",):
                for o in objects or ("",):
                    by_pair.setdefault((s, o), []).append(name)
        for (s, o), names in sorted(by_pair.items()):
            if len(names) > 1:
                raise self._refuse(
                    f"{sorted(names)} all declare formation.type_signature and "
                    f"all admit the pair ({s}, {o}) — {AMBIGUOUS_TYPE_SIGNATURE}",
                    "The ent-first family forms an edge from the TYPES that "
                    "co-occur in a sentence. With two flagged predicates "
                    "admitting one pair there is no answer to WHICH edge a "
                    "sentence means, and picking one would make the answer "
                    "depend on authoring order.",
                    fix="Leave formation.type_signature armed on at most one "
                        "predicate per type pair in the domain instance, and "
                        "recompile.",
                )

    def _validate_no_definitive_assert(self) -> None:
        """R1 — ``ontology.<T>.anchors[].assert.definitive`` is REFUSED at load.

        v6.3.10 added the key, and the engine grew a route that seated a member
        outright when the mark adjoined it — ahead of the proper-noun shape
        test, ahead of the quorum, ahead of the observation settling the member
        at all. That route was reclassified: a
        privileged route for one token is not what "hints raise confidence"
        means. The route is retracted; the mark stays an ordinary type anchor
        at its declared `anchor` weight and an ordinary cue token.

        REFUSED rather than ignored, and this is the whole point of the check:
        a key silently ignored leaves an artifact author looking at a
        declaration they made deliberately, believing it is doing the thing it
        is named for. The refusal names the retraction so the reader knows why.

        NOT AFFECTED: ``role: delimiter``, which is a DIFFERENT and
        earlier mechanism with its own measurement — it settles the type of the
        surface the mark terminates during observation, where verdicts belong,
        rather than short-circuiting a relationship seat. This check is
        deliberately narrow.
        """
        offenders = []
        for type_name, spec in sorted(self._types.items()):
            for position, entry in enumerate(spec.get("anchors") or ()):
                if not isinstance(entry, Mapping):
                    continue
                block = entry.get("assert")
                if isinstance(block, Mapping) and block.get("definitive") is not None:
                    offenders.append(
                        f"ontology.{type_name}.anchors[{position}]")
        if offenders:
            raise self._refuse(
                f"{offenders} declare `assert.definitive` — RETRACTED (R1)",
                "The key armed a route that seated a marked member outright, "
                "ahead of the shape test, the quorum and the observation. A "
                "hint raises confidence; it does not settle a seat. Core no "
                "longer reads the key, and an artifact that still declares it "
                "would look to its author like it was doing something.",
                fix="Remove `assert.definitive` from the entry. The mark stays "
                    "an ordinary type anchor at its `anchor` family weight; "
                    "declare its RELATIONSHIP use as an ordinary entry in "
                    "`relationships.<p>.cues.tokens` instead of a `trigger` "
                    "privilege, and recompile.",
            )

    def _validate_cue_predicates_declare_no_bind(self) -> None:
        """T4 — a predicate that declares ``cues`` may declare no ``bind``.

        The syntactic walks (``enumeration`` / ``dobj`` / ``colon_list`` /
        ``prep_of`` / ``nsubj``) REMAIN declared kinds, and they remain right
        for the directional predicates where order carries meaning: an
        acquisition read backwards is a different fact. What they are not is a
        second way to form the SAME edge a cue claim forms, and an artifact
        that declared both would run a retired walk beside the claim that
        replaced it — two producers, one predicate, and double support on every
        edge the two happened to agree on.

        This is the one place the choice can be seen: a bind is keyed on an
        anchor ENTRY and the cues on the PREDICATE, so nothing at extraction
        ever holds both.
        """
        from kgspin_core.execution._cue_claim import BIND_NOT_ADMITTED

        for name in sorted(self._y["relationships"]):
            block = self._rel_block(name)
            if block.get("cues") is None:
                continue
            for position, entry in enumerate(block.get("anchors") or ()):
                if isinstance(entry, Mapping) and entry.get("bind") is not None:
                    raise self._refuse(
                        f"relationships.{name}.anchors[{position}] carries a "
                        f"`bind` and {name!r} declares `cues` — "
                        f"{BIND_NOT_ADMITTED}",
                        "The cue set REPLACES the trigger phrase and the "
                        "syntactic walk out of it for this predicate (design "
                        "§3.3). Declaring both would form the same edge twice, "
                        "from two producers, and count the agreement as "
                        "support.",
                        fix="Remove the bind from the cue predicate's anchor "
                            "entries, or remove the cues block, in the domain "
                            "instance and recompile.",
                    )

    def _validate_cue_blocks_have_a_scoring_seat(self) -> None:
        """Gap (b) — a ``cues`` block must be on a predicate a seam can score it on.

        A cue vector (weights against a ``threshold``) is scored on exactly three
        seams, each armed on the PREDICATE: ``formation.type_signature`` (the
        ent-first signature, ``extract_relationships_trigger``),
        ``formation.list_unit_claim`` (the list a cue heads) and
        ``formation.object_seat: typed_offerings_in_span`` (the claimed span,
        ``claim_spans``). A predicate arming none has a block no flow of any
        composition can score. It used to load, and the trigger step wrote
        ``cue_block_unread_on_flow ... compiled and inert`` into every run —
        seven of the nine cue blocks of the lorem conformance artifact
        (dead-arm research, 2026-10-08).

        WHAT STILL READS THE TOKENS. ``evidence_anchors`` takes every
        predicate's cue tokens as relation TRIGGERS when it binds a type-level
        negation cue (``_negation_blockers``), for a predicate that
        declares its own ``negation``. That read never consults ``threshold``
        or a weight, so it does not make the block scored; the refusal names
        it so an author removing the block knows what goes with it.
        """
        from kgspin_core.execution._cue_claim import (
            CUE_BLOCK_UNREAD, OBJECT_SEAT_TYPED_OFFERINGS, unread_cue_blocks,
        )

        unread = unread_cue_blocks(self)
        if not unread:
            return
        raise self._refuse(
            f"{len(unread)} predicate(s) declare a `cues` block that no flow can "
            f"score — {CUE_BLOCK_UNREAD}:",
            *[f"relationships.{name}.cues  tokens {list(tokens)}  — "
              f"formation.type_signature and formation.list_unit_claim not armed, formation.object_seat is not "
              f"{OBJECT_SEAT_TYPED_OFFERINGS!r}"
              for name, tokens in unread],
            "A cue vector is scored only by the ent-first type signature "
            "(formation.type_signature, extract_relationships_trigger), the list "
            "a cue heads (formation.list_unit_claim) or the "
            "claimed-span seat (formation.object_seat: "
            f"{OBJECT_SEAT_TYPED_OFFERINGS}, claim_spans). None is armed, so "
            "`threshold` and every `tokens[].weight` are compiled and inert on "
            "every flow: a declared lever that cannot act is a malformed bundle.",
            "Still read without them: the cue TOKENS stand as relation triggers "
            "when evidence_anchors binds a type-level negation cue, "
            "for a predicate declaring its own `negation`.",
            fix=("Fix: in the domain instance, either arm a scoring seat on the\n"
                 "       predicate (formation.type_signature, formation.list_unit_claim, or formation.object_seat:\n"
                 f"       {OBJECT_SEAT_TYPED_OFFERINGS}) or remove its `cues` block, and\n"
                 "       recompile through kgspin-blueprint's generator\n"
                 "       (scripts/compiler/compile.py). Core never edits a compiled\n"
                 "       artifact by hand."),
        )

    def _validate_relationship_direction(self) -> None:
        """``relationships.<REL>.direction`` and its alias, at load.

        Refused (each is a compile refusal in kgspin-blueprint
        ``scripts/compiler/direction.py`` from 6.3.27, so an artifact that reaches core
        with one was not produced by the generator of record):

        * a ``direction`` outside ``directed | undirected``, a non-boolean
          ``symmetric``, and the two disagreeing — an undirected predicate is
          written ONCE in canonical order, so a guessed value changes which
          edges exist;
        * ``protagonist_role`` on an undirected predicate: both orders are one
          edge, so there is no side for the
          registrant to take and the lever moves nothing.

        The ``protagonist_role`` refusal applies from schema 6.3.27, the version
        the compiler refuses it from; below it the role is logged as inert.

        NOT refused: a predicate declaring neither field. Every artifact compiled
        below 6.3.27 is one, and it reads ``directed`` exactly as it always did.
        A predicate whose direction rests on the ``symmetric`` alias alone loads
        and is logged ONCE per artifact as deprecated (6.3.27 only); the names
        are kept on ``direction_alias_predicates`` for the ledger.
        """
        from kgspin_core.relation_direction import (
            ALIAS_DEPRECATION, ALIAS_KEY, DIRECTION_KEY, SOURCE_ALIAS, UNDIRECTED,
            DirectionDefect, declared_direction,
        )

        bad: List[str] = []
        role_on_undirected: List[str] = []
        aliased: List[str] = []
        for name, spec in (self._y.get("relationships") or {}).items():
            if not isinstance(spec, Mapping):
                continue
            try:
                direction, source = declared_direction(spec)
            except DirectionDefect as exc:
                bad.append(f"relationships.{name}: {exc}")
                continue
            if source == SOURCE_ALIAS:
                aliased.append(str(name))
            role = spec.get("protagonist_role")
            if direction == UNDIRECTED and role is not None:
                role_on_undirected.append(
                    f"relationships.{name}.protagonist_role is {role!r} on an UNDIRECTED "
                    f"predicate (relationships.{name}."
                    f"{DIRECTION_KEY if source != SOURCE_ALIAS else ALIAS_KEY} = "
                    f"{spec.get(DIRECTION_KEY if source != SOURCE_ALIAS else ALIAS_KEY)!r})")
        if bad:
            raise self._refuse(
                f"{len(bad)} predicate(s) declare a direction core cannot read "
                f"(relation_direction_malformed):",
                *bad,
                "`direction` is `directed` or `undirected`; "
                "`symmetric` (deprecated, 6.3.27 only) is a boolean and, beside "
                "`direction`, must say the same thing.",
                fix=("Fix: in the domain instance, write `direction: directed|undirected`\n"
                     "       and recompile through kgspin-blueprint's generator\n"
                     "       (scripts/compiler/compile.py). Core never edits a compiled\n"
                     "       artifact by hand."))
        # The compiler refuses this FROM 6.3.27 (`direction.applies`); an
        # artifact compiled below it was legal when it was compiled, so core
        # mirrors the compiler's version gate exactly and only says, below it,
        # that the lever is inert (admit writes the edge in canonical order).
        _declared = (self.identity.bundle_schema_version
                     or str(self._y.get("bundle_schema_version") or ""))
        _version = tuple(int(p) for p in _declared.split(".") if p.isdigit()) or (0,)
        if role_on_undirected and _version < (6, 3, 27):
            _log.warning(
                "relationships.<REL>.protagonist_role on an undirected predicate is INERT "
                "(refused at load from schema 6.3.27) — artifact %s "
                "(schema %s): %s", self._y.get("identity", {}).get("name", "(unnamed)"),
                _declared or "(undeclared)",
                "; ".join(role_on_undirected))
            role_on_undirected = []
        if role_on_undirected:
            raise self._refuse(
                f"{len(role_on_undirected)} undirected predicate(s) declare a "
                f"protagonist_role (protagonist_role_on_undirected):",
                *role_on_undirected,
                "An undirected edge is one edge "
                "in either order, so there is no side for the registrant to take — "
                "the lever moves nothing, and a lever that cannot act is a malformed "
                "bundle. kgspin-blueprint refuses this at compile from 6.3.27.",
                fix=("Fix: in the domain instance, remove `protagonist_role` from the\n"
                     "       undirected predicate(s) and recompile through\n"
                     "       kgspin-blueprint's generator (scripts/compiler/compile.py)."))
        self.direction_alias_predicates: Tuple[str, ...] = tuple(aliased)
        if aliased:
            _log.warning("%s — artifact %s reads it for: %s", ALIAS_DEPRECATION,
                         self._y.get("identity", {}).get("name", "(unnamed)"),
                         ", ".join(aliased))

    @property
    @derived_view(source=("list_vote.min_margin",))
    def list_vote_min_margin(self) -> Tuple[float, str]:
        """``list_vote.min_margin`` — ``(margin, basis)`` (schema 6.3.42, TUNABLE,
        ``tuning_mode: calibrated``; knob contract T0).

        The list expected-type vote's margin guard: a unit whose dominant type's
        expected share beats the runner-up by LESS than this casts nothing
        (``sibling_vote/below_min_margin``). Read from the compiled artifact's
        top-level ``list_vote`` cell ``{value, lineage}``. ``basis`` names the
        cell's lineage, for every event that reads it.
        REFUSED at load: a cell without a numeric ``value`` in [0, 1).
        """

        cell = self._y["list_vote"]["min_margin"]
        value = cell.get("value") if isinstance(cell, Mapping) else cell
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not 0.0 <= float(value) < 1.0:
            raise self._refuse(
                f"list_vote.min_margin is {cell!r}, not a cell {{value, lineage}} whose value "
                f"is a number in [0, 1)",
                "It is the margin by which a list unit's dominant expected type must beat "
                "the runner-up before the unit votes. A margin of 1 or more can never be "
                "met, and a non-number cannot be compared.",
                fix="Correct list_vote.min_margin in the domain instance and recompile.")
        lineage = cell.get("lineage") if isinstance(cell, Mapping) else None
        return (float(value), f"instance (list_vote.min_margin, lineage {lineage or 'unstated'})")

    @property
    def embedded_master_factors(self) -> Optional[Any]:
        """``embedded_master_factors`` (schema 6.3.31, D14(c)) as a
        :class:`~kgspin_core.execution._embedded_master.FactorTable`, or ``None``
        when the artifact declares none. ``.effective(genre)`` is a document's pair."""
        from kgspin_core.execution._embedded_master import parse_factors

        raw = self._y.get("embedded_master_factors")
        return None if raw is None else parse_factors(raw)

    @derived_view(source=("identity_resolution.null_prior",
                          "identity_resolution.null_prior_by_genre"))
    def null_prior(self, genre: Optional[str] = None) -> Optional[Any]:
        """``identity_resolution.null_prior`` / ``null_prior_by_genre`` (schema 6.3.33; row D) as the
        document's armed :class:`~kgspin_core.execution._null_prior.NullPrior`, or ``None`` (absent and
        ``arm: off`` are one state). A genre override is a whole record."""
        from kgspin_core.execution._null_prior import NullPriorError, effective, parse_record

        block = self._y.get("identity_resolution")
        if not isinstance(block, Mapping):
            return None
        try:
            base = parse_record(block.get("null_prior"), "identity_resolution.null_prior")
            return effective(base, block.get("null_prior_by_genre") or {}, genre,
                             "identity_resolution.null_prior")
        except NullPriorError as exc:
            raise self._refuse(f"identity_resolution.null_prior is malformed: {exc}",
                               "The record is {arm, weight_source, weight} (schema 6.3.33).") from None

    @derived_view(source=("relationships.<REL_NAME>.subject_types",
                          "relationships.<REL_NAME>.object_types",
                          "ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.master_data"))
    def embedded_master_mastered_type(self, predicate: str, seat: str) -> Optional[str]:
        """The ONE type with a ``master_data`` declaration in ``predicate``'s ``seat``
        (``subj`` | ``obj``), or ``None`` when there is not exactly one (refused at
        load for any flagged seat). Seat types are domain types: the compiler
        expands a parent name to its children, so core never reads one."""
        mastered = self._mastered_types(predicate, seat)
        return mastered[0] if len(mastered) == 1 else None

    def _mastered_types(self, predicate: str, seat: str) -> List[str]:
        spec = self._rel_block(predicate)
        declared = spec.get("subject_types" if seat == "subj" else "object_types") or ()
        seen: List[str] = []
        for t in (str(n) for n in declared):
            if t in self._types and t not in seen and self.ontology[t].master_data:
                seen.append(t)
        return seen

    def _validate_sentence_window(self) -> None:
        """``seat_choice.sentence_window`` is refused at load when malformed (an unknown producer key, a width that is
        not an integer >= 0, ``model_proposal`` on a predicate) or unpriced (a width above 0 with no
        ``seat_choice.weights.sentence_distance`` in the merged block). Silent where no block declares a window."""
        from kgspin_core.execution._seat_choice import SENTENCE_WINDOW, sentence_window
        base = ((self._d.get("relationship_defaults") or {}).get("seat_choice") or {})
        names = sorted(self._y["relationships"])
        declared = SENTENCE_WINDOW in base or any(
            SENTENCE_WINDOW in ((self._rel_block(n).get("seat_choice") or {})) for n in names)
        if not declared:
            return
        for name in names:
            raw = {"relationship_defaults": {"seat_choice": base},
                   "relationships": {name: {"seat_choice": self._rel_block(name).get("seat_choice") or {}}}}
            try:
                sentence_window(raw, name)
            except ValueError as exc:
                raise self._refuse(
                    f"{exc}",
                    "A sentence window says how far a relationship's seats may stand from its anchor or cue; its "
                    "price is the `sentence_distance` weight, read at admission on every producer's edge.",
                    fix="Correct `seat_choice.sentence_window` / `seat_choice.weights.sentence_distance` in the "
                        "domain instance and recompile.") from None

    def _validate_seat_choice(self) -> None:
        """``seat_choice`` as the choice itself reads it (``_seat_choice.seat_spec``), for every predicate, at load: an
        unknown key or signal, a weight that is no finite number of the right sign, or a value outside its set is
        refused before the first document, never in the middle of a run."""
        from kgspin_core.execution._seat_choice import seat_spec
        base = ((self._d.get("relationship_defaults") or {}).get("seat_choice") or {})
        for name in sorted(self._y["relationships"]):
            over = self._rel_block(name).get("seat_choice") or {}
            try:
                seat_spec({"relationship_defaults": {"seat_choice": base},
                           "relationships": {name: {"seat_choice": over}}}, name)
            except ValueError as exc:
                raise self._refuse(
                    f"{exc} (read for relationships.{name})",
                    "The seat choice decides which name takes which seat; a value it cannot read has no safe reading.",
                    fix="Correct `seat_choice` in the domain instance and recompile.") from None

    def _validate_views(self) -> None:
        """Read every property of the ontology's and the relationships' views once."""
        views = [self.ontology, *(self.ontology[t] for t in self._types),
                 *(self.relationships[r] for r in sorted(self._y["relationships"]))]
        for view in views:
            for name in dir(type(view)):
                if name.startswith("_") or not isinstance(getattr(type(view), name), property):
                    continue
                try:
                    getattr(view, name)
                except MalformedArtifact:
                    raise
                except ValueError as exc:
                    raise self._refuse(str(exc), "A declared value its reader cannot use would stop the run.",
                                       fix="Correct it in the domain instance and recompile.") from None

    def _entries_of(self, type_name: str, kind: str) -> List[Dict[str, Any]]:
        """One list of a type, each entry with what ``entry_matching`` writes for that kind of list; built once."""
        key = (type_name, kind)
        if key not in self._entries:
            written = (self._types.get(type_name) or {}).get(kind)
            self._entries[key] = (joined_stoplist(written, self.entry_matching["stoplist"]) if kind == "stoplist"
                                  else joined(written or (), self.entry_matching[LIST_KIND[kind]]))
        return self._entries[key]

    def _validate_entries(self) -> None:
        """The ``entry_matching`` block and every entry of the token lists, at load: a key or a value no reader knows is
        refused by name (``capabilities/adornments``), and so is a negation cue its reader cannot use
        (``_type_negation.cue_tokens``): a cue dropped would assert what the text denies."""
        from kgspin_core.execution._type_negation import cue_tokens
        for t, spec in sorted(self._types.items()):
            if not isinstance(spec.get("stoplist"), Mapping):
                raise self._refuse(
                    f"ontology.{t}.stoplist is {type(spec.get('stoplist')).__name__}, not a mapping of its groups",
                    f"A stoplist is three lists: {', '.join(STOPLIST_GROUPS)}; the group says how much of a name the "
                    "word must be.", fix="Write the three groups in the domain instance and recompile.")
        rows = [(f"ontology.{t}.{kind}", LIST_KIND[kind], self._types[t].get(kind))
                for t in self._types for kind in ("anchors", "keywords", "negation")]
        rows += [(f"ontology.{t}.stoplist.{group}", "stoplist", self._types[t]["stoplist"][group])
                 for t in self._types for group in STOPLIST_GROUPS]
        rows += [("ontology.suppress", "suppress", self._y["ontology"]["suppress"])]
        rows += [("protagonist.self_reference", "self_reference", self._y["protagonist"].get("self_reference"))]
        rows += [(f"relationships.{r}.anchors", "relationship_anchors", self._rel_block(r).get("anchors"))
                 for r in sorted(self._y["relationships"])]
        try:
            where = "entry_matching"
            validate_entry_matching(self.entry_matching, last_word=any(
                self._types[t]["stoplist"]["last_word"] for t in self._types))
            for path, kind, entries in rows:
                where = path
                if not isinstance(entries, (list, tuple)):
                    raise AnchorEntryError(f"it is {type(entries).__name__}, not a list of entries")
                for i, entry in enumerate(entries):
                    where = f"{path}[{i}]"
                    validate_entry(kind, entry)
                    if kind == "negation":
                        cue_tokens(joined([entry], self.entry_matching["negation"]))
        except ValueError as exc:
            raise self._refuse(
                f"{where}: {exc}",
                "An entry matches text the way its keys, and the block for its kind of list, say; what cannot be read "
                "would match another way.",
                fix=f"Correct {where} in the domain instance and recompile.") from None

    def _validate_assertion(self) -> None:
        """``precision.assertion`` of every relationship is read once at load (``flow/_assertion``)."""
        from kgspin_core.flow._assertion import policy_from_bundle
        for name in sorted(self._y["relationships"]):
            try:
                policy_from_bundle(self, name)
            except ValueError as exc:
                raise self._refuse(str(exc), "What a sentence denies or only supposes is weighed by these settings.",
                                   fix="Correct the setting in the domain instance and recompile.") from None

    def _validate_possessor_seat_declared(self) -> None:
        """``formation.possessor_seat``, at load (blueprint's compile refuses the same):

        * an armed ``formation.possessive_is_rel_marker`` whose ``formation.possessor_seat`` is ``none``: the marker says a
          possessor takes a seat, and nothing says which;
        * an armed marker whose POSSESSOR SET is empty (``possessor_types``: the ``subject_coreference`` list, else
          the possessor seat's types): no type may possess."""
        from kgspin_core.execution._native_formation import formation_enabled, possessor_types
        for name in sorted(self._y["relationships"]):
            rel = self.relationships[name]
            rel.formation            # the closed vocabulary, the seat's value included
            if not formation_enabled(self, name, "possessive_is_rel_marker"):
                continue
            seat = rel._possessor_seat_declared()
            if seat is None:
                raise self._refuse(
                    f"relationships.{name}.formation.possessive_is_rel_marker is true and "
                    f"relationships.{name}.formation.possessor_seat names no seat",
                    "An armed possessive marker says a possessor takes a seat of this relationship; "
                    "formation.possessor_seat says which (subject or object).",
                    fix=f"Declare relationships.{name}.formation.possessor_seat: subject or object, or set "
                        f"relationships.{name}.formation.possessive_is_rel_marker: false, in the domain instance "
                        f"and recompile.")
            types, _ = possessor_types(self, name, seat, rel.subject_types, rel.object_types)
            if types:
                continue
            key = f"{seat}_types"
            raise self._refuse(
                f"relationships.{name}.formation.possessive_is_rel_marker is true and no type may possess: "
                f"relationships.{name}.formation.possessor_seat is {seat!r}, "
                f"relationships.{name}.{key} is {list(getattr(rel, key))!r} and "
                f"relationships.{name}.formation.subject_coreference is "
                f"{rel.formation.get('subject_coreference') if rel.formation else None!r}",
                "The possessor's types are the subject_coreference list (a subset of the possessor seat's "
                "types) or, with no list, the possessor seat's types. An empty set arms the possessive and lets "
                "no possessor stand, so the marker would mark nothing.",
                fix=f"Declare relationships.{name}.{key}, or name a subject_coreference list inside them, or "
                    f"set relationships.{name}.formation.possessive_is_rel_marker: false, in the domain "
                    f"instance and recompile.")

    def _validate_embedded_master(self) -> None:
        """The embedded-master flag and its factors, at load.

        Refused, each with its key path (blueprint refuses the same at validate
        and compile from 6.3.31, so an artifact that reaches core with one was not
        produced by the generator of record):

        * a flag or genre override outside ``subj | obj | off``;
        * a non-``off`` flag (base or any genre) on an UNDIRECTED predicate
          (the ``symmetric`` alias included) — a mastered head
          seat has no meaning without direction;
        * a flagged seat that does not resolve to EXACTLY ONE type with a
          ``master_data`` declaration (zero, or two or more; D14(b));
        * a malformed ``master_data`` declaration on any type;
        * factors that are malformed or outside [0, 1] (D14(c)), and a flagged
          artifact that declares no factors (no in-code default).

        NOT refused: an artifact that declares none of it — it reads ``off``
        everywhere, exactly as every artifact before 6.3.31.
        """
        from kgspin_core.execution._embedded_master import (
            FACTORS_KEY, SEAT_BY_GENRE_KEY, SEAT_OFF, DeclarationDefect,
            parse_factors, parse_seat, parse_seat_by_genre,
        )
        from kgspin_core.relation_direction import UNDIRECTED, declared_direction

        fix = ("Fix: correct the declaration in the domain instance and recompile through\n"
               "       kgspin-blueprint's generator (scripts/compiler/compile.py, schema\n"
               "       6.3.31). Core never edits a compiled artifact by hand.")
        for type_name in self._types:
            self.ontology[type_name].master_data
        bad: List[str] = []
        flagged: List[str] = []
        for name, spec in (self._y.get("relationships") or {}).items():
            if not isinstance(spec, Mapping):
                continue
            path = f"relationships.{name}.embedded_master"
            seats: Dict[str, str] = {}
            try:
                seats[path] = parse_seat(spec.get("embedded_master"))
            except DeclarationDefect as exc:
                bad.append(f"{path} {exc}")
            try:
                for genre, seat in parse_seat_by_genre(spec.get(SEAT_BY_GENRE_KEY)).items():
                    seats[f"relationships.{name}.{SEAT_BY_GENRE_KEY}.{genre}"] = seat
            except DeclarationDefect as exc:
                bad.append(f"relationships.{name}.{SEAT_BY_GENRE_KEY} {exc}")
            on = {where: seat for where, seat in seats.items() if seat != SEAT_OFF}
            if not on:
                continue
            flagged.append(str(name))
            # direction was validated just before this; a defect there already refused
            if declared_direction(spec)[0] == UNDIRECTED:
                bad.extend(f"{where} is {seat!r} on an UNDIRECTED predicate "
                           f"(embedded_master_on_undirected): a mastered "
                           f"head seat has no meaning without direction"
                           for where, seat in on.items())
                continue
            for where, seat in on.items():
                mastered = self._mastered_types(str(name), seat)
                if len(mastered) != 1:
                    bad.append(
                        f"{where} is {seat!r}, and that seat resolves to {len(mastered)} "
                        f"type(s) with a master_data declaration {mastered} "
                        f"(embedded_master_unmastered_seat; D14(b) requires exactly one)")
        raw_factors = self._y.get(FACTORS_KEY)
        if raw_factors is not None:
            try:
                parse_factors(raw_factors)
            except DeclarationDefect as exc:
                bad.append(f"{exc} (embedded_master_factor)")
        elif flagged:
            bad.append(f"{FACTORS_KEY} is absent, and {flagged} declare embedded_master "
                       f"(embedded_master_factors_missing): the factors are the artifact's, "
                       f"never an in-code default")
        if bad:
            raise self._refuse(
                f"{len(bad)} embedded-master declaration(s) core cannot run "
                f"(embedded master):", *bad, fix=fix)

    def _validate_cue_folds(self) -> None:
        """Refuse at load a ``relationships.<P>.cue_fold`` that is not a list of declared folds."""
        for name in self._y["relationships"]:
            raw = self._rel_block(name).get("cue_fold")
            if raw is not None and not isinstance(raw, (list, tuple)):
                raise self._refuse(
                    f"relationships.{name}.cue_fold is {raw!r}, not a list of folds.",
                    "A cue fold is a list over lower, norm, lemma (exact is implied; an empty list means exact).",
                    fix="Fix: correct the field in the domain instance and recompile through kgspin-blueprint.")
            members = [str(k).strip().lower() for k in raw or ()]
            if "exact" in members or len(set(members)) != len(members):
                raise self._refuse(
                    f"relationships.{name}.cue_fold is {raw!r}: exact is implied, not a member, "
                    f"and no fold may repeat (schema 6.3.30).",
                    "A cue fold is a list over lower, norm, lemma (exact is implied; an empty list means exact).",
                    fix="Fix: correct the field in the domain instance and recompile through kgspin-blueprint.")
            try:
                self.relationships[name].cue_fold
            except ValueError as exc:
                raise self._refuse(
                    str(exc), "A cue fold is a list over lower, norm, lemma (exact is implied).",
                    fix="Fix: correct the field in the domain instance and recompile through kgspin-blueprint.",
                ) from None

    def _validate_predicate_exclusions(self) -> None:
        """Refuse at load when ``excludes`` names an undeclared predicate."""
        from kgspin_core.execution._predicate_exclusion import (
            UnknownExcludedPredicate,
            validate_relationships_excludes,
        )

        try:
            validate_relationships_excludes(self._y["relationships"])
        except UnknownExcludedPredicate as exc:
            raise self._refuse(
                f"{exc.key_path} names {exc.unknown!r}, which is not one of this "
                f"artifact's declared relationships.",
                f"declared: {', '.join(exc.known) or '(none)'}",
                "An `excludes` entry that matches no predicate can never fire. Core",
                "refuses it at load rather than dropping it at extraction, because a",
                "declared lever with no effect is the defect this field was found in.",
                fix=("Fix: correct the `excludes` entry in the domain instance and\n"
                     "       recompile through kgspin-blueprint's generator\n"
                     "       (scripts/compiler/compile.py). Core never edits a compiled\n"
                     "       artifact by hand."),
            ) from exc

    # -- reachability of the declared anchors ----------

    def _validate_anchor_reachability(self) -> None:
        """Refuse at load when a declared relationship anchor can never match.

        On THIS loader a multi-word anchor is
        always phrase-scanned, so "multi-word" is no longer an unreachable
        shape and this artifact — which declares 33 of them — loads. What the
        guard still refuses is an anchor written in a form the scanner's own
        tokenisation can never produce, which is an authoring mistake with no
        other symptom: the predicate simply never fires.
        """
        from kgspin_core.execution._anchor_reachability import unreachable_anchors

        unreachable = unreachable_anchors(self._y["relationships"])
        if not unreachable:
            return
        predicates = sorted({u.predicate for u in unreachable})
        # A predicate whose EVERY declared anchor is unreachable cannot fire on
        # any document at all. That is a strictly worse condition than losing
        # some anchors, and the message says which predicates are in it rather
        # than leaving a reader to count the lines.
        relationships = self._y["relationships"]
        dead = sorted(
            name for name in predicates
            if len([u for u in unreachable if u.predicate == name])
            == len(_tokens((relationships.get(name) or {}).get("anchors")))
        )
        raise self._refuse(
            f"{len(unreachable)} declared relationship anchor(s) across "
            f"{len(predicates)} predicate(s) can NEVER match on this artifact.",
            *[u.line for u in unreachable],
            (f"{', '.join(dead)}: EVERY declared anchor is unreachable, so the "
             f"predicate cannot fire on any document."
             if dead else
             "No predicate is left entirely without a reachable anchor."),
            "A declared lever that cannot act is a MALFORMED bundle, not a silent",
            "no-op: the artifact reads as fully configured, and no ledger event says",
            "otherwise, because a lever that is never consulted can never refuse.",
            fix=("Fix: rewrite the anchor as the message above says and recompile\n"
                 "       through kgspin-blueprint's generator\n"
                 "       (scripts/compiler/compile.py). Core never edits a compiled\n"
                 "       artifact by hand."),
        )

    # -- the linguistic pack, INLINE ----------------------
    #: The default remedy line. Every pre-2026-09-06 refusal is an artifact-
    #: format problem, and its fix is one recompile.
    _FIX_RECOMPILE_FOR_ADR095 = (
        "Fix: recompile with kgspin-blueprint at or after the commit that landed\n"
        "       compiled-artifact format 2 (self-contained bundles)."
    )

    def _subtype_prior(self, parent: str, child: str) -> Optional[float]:
        """``ontology.<parent>.<child>.evidence_weights.spacy.subtype_prior.value``,
        or ``None`` when the child declares no prior. REFUSES a malformed one.

        Schema 6.3.27: ``{value: float 0-1, lineage:
        bootstrap | measured}``. A bare number, a value outside [0, 1] (a
        boolean is not a number) or an unknown lineage is refused rather than
        read — a prior that silently read as 0 would drop the child's spaCy share.
        Only the per-DOMAIN cell is read; the genre dimension is
        not, and this is the one read site it changes.
        """
        import math

        cell = ((self._types.get(child) or {}).get("evidence_weights") or {}).get("spacy")
        if not isinstance(cell, Mapping) or "subtype_prior" not in cell:
            return None
        prior = cell["subtype_prior"]
        where = f"ontology.{parent}.{child}.evidence_weights.spacy.subtype_prior"
        value = prior.get("value") if isinstance(prior, Mapping) else None
        if (not isinstance(prior, Mapping) or isinstance(value, bool)
                or not isinstance(value, (int, float)) or not math.isfinite(value)
                or not 0.0 <= float(value) <= 1.0
                or prior.get("lineage") not in SUBTYPE_PRIOR_LINEAGES):
            raise self._refuse(
                f"{where} is {prior!r}, not {{value: a number in [0, 1], lineage: "
                f"{' | '.join(SUBTYPE_PRIOR_LINEAGES)}}}",
                "The prior is the spaCy hit's share for this "
                "child. One that cannot be read as a probability would be read as "
                "no share, silently.",
                fix="Correct the prior in the domain instance and recompile.")
        return float(value)

    def _refuse(self, headline: str, *body: str,
                fix: Optional[str] = None) -> "MalformedArtifact":
        """One refusal shape, so every message names the artifact and the fix.

        ``fix`` overrides the remedy line for a refusal that is not an artifact-
        format problem — telling an operator to recompile for format 2 when the
        artifact IS format 2 and carries a bad `excludes` entry would send them
        to the wrong place.
        """
        # refused before the views are built, or no bundle at all
        ident = (self._y if hasattr(self, "_y") else self._d).get("identity") or {}
        where = f"  read from: {self._source}\n" if self._source else ""
        return MalformedArtifact(
            f"MALFORMED COMPILED ARTIFACT — refusing to load, before the first document.\n"
            f"  artifact: {ident.get('name', '(unnamed)')} "
            f"{ident.get('domain_version', '(unversioned)')} "
            f"(identity.name / identity.domain_version)\n"
            f"{where}"
            f"  {headline}\n"
            + "".join(f"  {line}\n" for line in body)
            + "  " + (fix or self._FIX_RECOMPILE_FOR_ADR095)
        )

    def _read_lists(self) -> Any:
        """The bundle's list fields, read by the ONE reader (``flow/list_fields.read_declared_lists``), after the
        bundle's schema check: a schema below 6.3.47 is refused here."""
        from kgspin_core.flow.list_fields import (
            MIN_SCHEMA, NEW_SHAPE_KEY, read_declared_lists, schema_below_minimum)
        minimum = ".".join(map(str, MIN_SCHEMA))
        fix = (f"Fix: recompile at bundle schema >= {minimum} (the list fields under "
               f"`{NEW_SHAPE_KEY}`); a historical replay runs on its own engine sha.")
        if schema_below_minimum(self._d):
            raise self._refuse(
                f"bundle_schema_version {self._d.get('bundle_schema_version')!r} is below {minimum}, the first "
                f"schema whose compiled bundle carries the declared list fields", fix=fix)
        return read_declared_lists(self._d)


# ---------------------------------------------------------------------------
# THE LOADER — the compiled artifact, restructured under the YAML's key paths
# ---------------------------------------------------------------------------

#: The compiled keys :func:`_yaml_shape` maps, row for row with
#: ``_compiled_shape.COMPILED_TO_YAML``. Checked at import: a row the loader
#: does not implement, or a mapping the table does not cite, is an ImportError
#: rather than a silently-unmapped key.
_LOADER_HANDLES = frozenset({
    "ontology.effective_lists.<TYPE>", "ontology.children_by_parent",
    "ontology.suppress", "evidence_weights.<TYPE>", "artifact", "artifact_format",
    "bundle_schema_version", "evidence_weights_basis", "compile_provenance",
})
if _LOADER_HANDLES != {row[0] for row in COMPILED_TO_YAML}:  # pragma: no cover
    raise ImportError(
        "NativeBundle's loader and flow/_compiled_shape.py disagree: loader "
        f"maps {sorted(_LOADER_HANDLES)}, table cites "
        f"{sorted(row[0] for row in COMPILED_TO_YAML)}. Add the row to the table "
        "(flow/_compiled_shape.py) or implement the row.")

#: Top-level keys whose compiled path IS their YAML path: carried verbatim.
_VERBATIM = ("entry_matching", "relationships", "protagonist", "sections", "agentic", "scenarios", "compound_formation")

#: schema 6.3.24 ``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.surface_policy`` (closed)
SURFACE_POLICIES = ("maker_retaining", "core", "whole")

#: The word that says "off" for a setting of a relationship whose readers take a seat or a number: written, so that a
#: reader of the bundle sees the choice; read here once, so that every reader meets the plain answer "none".
_OFF_WORDS = (
    (("protagonist_role",), "none"), (("reading_order_first_seat",), "none"), (("formation", "possessor_seat"), "none"),
    (("formation", "clause_licence_weight"), "refuse"), (("precision", "licensing_cue", "weight"), "refuse"),
    (("seat_prior_seeding_floor", "subject"), "any"), (("seat_prior_seeding_floor", "object"), "any"),
)


def _with_precision(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Every relationship's settings with the precision settings it reads, from both levels."""
    return {name: with_precision(data, name, spec) for name, spec in data["relationships"].items()}


def _without_off_words(spec: Any) -> Any:
    """One relationship's settings with each setting that says "off" removed; the artifact is not changed."""
    for path, word in _OFF_WORDS:
        spec = _drop(spec, path, word)
    return spec


def _drop(node: Any, path: Tuple[str, ...], word: str) -> Any:
    if not isinstance(node, Mapping) or path[0] not in node:
        return node
    if len(path) > 1:
        return {**node, path[0]: _drop(node[path[0]], path[1:], word)}
    return {k: v for k, v in node.items() if k != path[0]} if node[path[0]] == word else node


def _model_label(bundle: "NativeBundle", raw: Any, where: str) -> Optional[str]:
    """A declared ``model_label``: a non-empty string, or ``None`` when absent."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise bundle._refuse(
            f"{where} is {raw!r}",
            "A model label is a non-empty plain-language string (schema 6.3.25).",
            fix="Correct the `model_label` in the domain instance and recompile.")
    return raw.strip()


def _refuse_shared_labels(bundle: "NativeBundle", labels: Mapping[str, str],
                          where: str, fix: str) -> None:
    """One label text (casefolded) naming two ids cannot map back to either."""
    seen: Dict[str, str] = {}
    for key, label in sorted(labels.items()):
        other = seen.setdefault(label.casefold(), key)
        if other != key:
            raise bundle._refuse(
                f"{where} {label!r} is declared by both {other!r} and {key!r}",
                "A model hit on that label could not be mapped back to one id.", fix=fix)


def _yaml_shape(compiled: Mapping[str, Any]) -> Dict[str, Any]:
    """The compiled artifact under the YAML's key paths (``COMPILED_TO_YAML``).

    Reads every compiled name core consumes; returns a mapping whose keys are
    the schema's. The per-type lists (``ontology.effective_lists.<T>``, parents
    already flowed down by the compiler) and the per-type calibration cells
    (top-level ``evidence_weights.<T>``) meet under ONE domain type, as the YAML
    declares them (``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>``); the spaCy tier
    (``ontology.children_by_parent``) is kept as the tier map the derived views
    read. Nothing is copied deep: the values are the artifact's own.
    """
    ontology = compiled.get("ontology") or {}
    lists = ontology.get("effective_lists") or {}
    weights = compiled.get("evidence_weights") or {}
    types: Dict[str, Dict[str, Any]] = {}
    for type_name, spec in lists.items():
        types[type_name] = dict(spec) if isinstance(spec, Mapping) else {}
    for type_name, cells in weights.items():
        types.setdefault(type_name, {})["evidence_weights"] = cells
    identity = dict(compiled.get("identity") or {})
    provenance = dict(compiled.get("compile_provenance") or {})
    for key in ("artifact", "artifact_format", "bundle_schema_version",
                "evidence_weights_basis"):
        if key in compiled:
            provenance[key] = compiled[key]
    shaped: Dict[str, Any] = {
        "identity": identity,
        "ontology": {"types": types,
                     "tiers": dict(ontology.get("children_by_parent") or {}),
                     "suppress": ontology.get("suppress")},
        "compile_provenance": provenance,
    }
    for key in _VERBATIM:
        shaped[key] = compiled.get(key)
    # Schema 6.3.29: the declared, pinned NER
    # models. Carried only when the artifact declares the block, so an artifact
    # compiled before it has exactly the leaves (and replay cut keys) it always had.
    if "ner_models" in compiled:
        shaped["ner_models"] = compiled["ner_models"]
    # Schema 6.3.31: the embedded-master
    # factors. Same rule: carried only when declared, so an earlier artifact's
    # shape is the shape it always had.
    if "embedded_master_factors" in compiled:
        shaped["embedded_master_factors"] = compiled["embedded_master_factors"]
    # Schema 6.3.42 (knob contract T0): the list vote's
    # bundle-level lever cell. Same rule: carried only when the artifact has it.
    if "list_vote" in compiled:
        shaped["list_vote"] = compiled["list_vote"]
    # the relation model and its knobs (schema row pending). Same rule: carried only when
    # the artifact has it, so an earlier artifact's shape (and its replay cut keys) is the shape it always had.
    if "relation_model" in compiled:
        shaped["relation_model"] = compiled["relation_model"]
    # What every relationship reads unless its own block writes the key. Same rule: carried only when declared.
    if "relationship_defaults" in compiled:
        shaped["relationship_defaults"] = compiled["relationship_defaults"]
    # Schema 6.3.33: the null-hypothesis prior, carried
    # inside the compiler's verbatim `identity_resolution` block only when something is armed. ONLY
    # its two keys are lifted, so an artifact that carries other `identity_resolution` levers (6.3.19)
    # keeps exactly the leaves and replay cut keys it always had.
    _ir = compiled.get("identity_resolution")
    if isinstance(_ir, Mapping) and ("null_prior" in _ir or "null_prior_by_genre" in _ir):
        shaped["identity_resolution"] = {k: _ir[k] for k in ("null_prior", "null_prior_by_genre")
                                         if k in _ir}
    #: Absent sections read as empty, exactly as every older accessor did.
    shaped["relationships"] = shaped["relationships"] or {}
    shaped["protagonist"] = shaped["protagonist"] or {}
    return shaped


def _enabled(raw: Any, where: str) -> bool:
    """``enabled`` / ``disabled`` -> bool. Anything else is a REFUSAL.

    Not ``bool(raw)``: the schema's vocabulary is two words, and
    ``bool("disabled")`` is ``True``. A domain that wrote ``disabled`` and got
    the lever armed would have no way to find out — the lever's whole effect is
    to remove things, and removing more looks like the engine working.
    """
    value = str(raw).strip().lower()
    if value in ("enabled", "true", "on"):
        return True
    if value in ("disabled", "false", "off"):
        return False
    raise MalformedArtifact(
        f"malformed compiled artifact: {where} is {raw!r}; the schema declares "
        f"'enabled' or 'disabled'. Coercing it would arm or disarm a lever the "
        f"domain did not choose, and the effect of these levers is to REMOVE — "
        f"so the mistake would look like the engine working."
    )


#: "no entry has claimed this token yet", distinguishable from an entry that
#: claimed it and declared NO bind — which is a different, and refusable,
#: collision with an entry that does declare one.
_UNSET = object()


def _token_lists(node: Any) -> Any:
    """``node`` with every entry's ``tokens`` a list: an entry of one token may write it bare (``tokens: Inc.``), and
    every reader sees ``[Inc.]``."""
    if isinstance(node, dict):
        return {k: [v] if k == "tokens" and isinstance(v, str) else _token_lists(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_token_lists(v) for v in node]
    return node


def _number(value: Any) -> float:
    """``value`` as a float when it is written as a number; text and booleans are none (``TypeError``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{value!r} is not a number")
    return float(value)


def _entry_tokens(entry: Any) -> List[str]:
    if isinstance(entry, str):
        return [entry]
    if isinstance(entry, dict):
        tokens = entry.get("tokens")
        if isinstance(tokens, str):
            return [tokens]
        return [t for t in (tokens or ()) if isinstance(t, str)]
    return []


def _example_surfaces(raw: Any) -> List[str]:
    """A type's example list: the non-blank strings, in the artifact's order."""
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(v).strip() for v in raw if isinstance(v, str) and v.strip()]


def _example_pairs(raw: Any) -> List[Dict[str, str]]:
    """A predicate's example list: ``{subject, object, note?}`` entries that
    carry both seats, in the artifact's order."""
    out: List[Dict[str, str]] = []
    for v in raw if isinstance(raw, (list, tuple)) else ():
        if isinstance(v, Mapping) and v.get("subject") and v.get("object"):
            out.append({k: str(v[k]) for k in ("subject", "object", "note") if v.get(k)})
    return out


def _tokens(entries: Any) -> List[str]:
    out: List[str] = []
    for entry in entries or ():
        out.extend(_entry_tokens(entry))
    return out


def _not_a_bundle(source: Any, why: str) -> MalformedArtifact:
    """The refusal for a file that is not a compiled bundle at all (wrong file, cut short, not JSON)."""
    where = f"  read from: {source}\n" if source else ""
    return MalformedArtifact(
        f"MALFORMED COMPILED ARTIFACT — refusing to load, before the first document.\n"
        f"{where}"
        f"  this is not a compiled bundle: {why}\n"
        f"  Fix: pass a compiled bundle (a .compiled.json written by kgspin-blueprint's compiler), not the bundle "
        f"source YAML or another JSON file.")


def _shape_or_refuse(source: Any, read: Any, data: Any) -> Any:
    """``read(data)``; a JSON file that is not a compiled bundle (or one cut short) fails in the shape readers with a
    Python error, which is turned into the refusal that names the file."""
    try:
        return read(data)
    except (AttributeError, TypeError, ValueError, KeyError) as exc:
        if type(exc) not in (AttributeError, TypeError, ValueError, KeyError):
            raise   # a named refusal (a ValueError subclass) already says what is wrong
        raise _not_a_bundle(source, f"its shape is not a compiled bundle's ({type(exc).__name__}: {exc})") from exc


def load_native_bundle(path: Path) -> NativeBundle:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _not_a_bundle(path, f"it cannot be read as JSON ({exc})") from exc
    bundle = NativeBundle(data, source=path)
    _log.info("compiled -> YAML (flow/_compiled_shape.py): %s",
              "; ".join(f"{c} -> {y}" for c, y, _n, _cite in COMPILED_TO_YAML if c != y))
    return bundle
