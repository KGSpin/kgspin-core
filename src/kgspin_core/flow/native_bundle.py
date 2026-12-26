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
from kgspin_core.capabilities.vocabularies import OTHER_PARENT
from kgspin_core.flow._compiled_shape import COMPILED_TO_YAML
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
        """The DOMAIN's revision. ``6.3.1`` when absent — the older
        read's own fallback, kept byte-identical."""
        return str(self._block().get("domain_version", "6.3.1"))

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
    @derived_view(source=("ontology.<TYPE>.keywords",))
    def keywords_positional(self) -> frozenset:
        """The keyword tokens whose entry declares ``case: positional`` (a capture that counts only
        where the token is written capitalised mid-sentence). Empty: every keyword reads as before."""
        out = set()
        for entry in self._spec().get("keywords") or ():
            if isinstance(entry, dict) and entry.get("case") == "positional":
                out.update(str(t) for t in _entry_tokens(entry))
        return frozenset(out)

    @property
    @derived_view(source=("ontology.<TYPE>.keywords",))
    def keywords_sensitive(self) -> frozenset:
        """The keyword tokens whose entry declares ``case: sensitive`` (compared as written, on both sides).
        Every other keyword token folds case, unless it is positional."""
        out = set()
        for entry in self._spec().get("keywords") or ():
            if isinstance(entry, dict) and entry.get("case") == "sensitive":
                out.update(str(t) for t in _entry_tokens(entry))
        return frozenset(out)

    @property
    @derived_view(source=("ontology.<TYPE>.keywords",))
    def keywords_match(self) -> Dict[str, str]:
        """``{token: match}`` for the keyword entries that declare ``match`` (the schema's
        ``word_boundary`` default, ``exact``, ``compositional``). A token no entry adorns reads the default."""
        out: Dict[str, str] = {}
        for entry in self._spec().get("keywords") or ():
            if isinstance(entry, dict) and entry.get("match"):
                for t in _entry_tokens(entry):
                    out.setdefault(str(t), str(entry["match"]))
        return out

    @property
    def keywords(self) -> List[str]:
        """``keywords`` (use=capture), as their tokens.

        ``keywords`` and ``anchors`` stay SEPARATE — the whole point of the
        native shape (FLAG-3): nothing has to be read as capture-only to avoid
        manufacturing families.
        """
        return _tokens(self._spec().get("keywords"))

    @property
    def anchors(self) -> List[Any]:
        """``anchors`` (use=assert and friends), as authored: each entry keeps its
        adornments so the anchor-object semantics (match, position, surface,
        case, use, trigger) are available rather than flattened away."""
        return self._spec().get("anchors") or []

    @property
    def stoplist(self) -> List[Any]:
        return self._spec().get("stoplist") or []

    @property
    def negation(self) -> List[Any]:
        return self._spec().get("negation") or []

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
    def span_completion(self) -> Optional[Dict[str, Any]]:
        """``span_completion`` as a BLOCK, or ``None`` when the type declares none.

        Two authored shapes, and both are meaningful:

        * ``span_completion: enabled`` — the SHORTHAND. Arms the lever and
          leaves its safety parameters on their declared defaults.
        * ``span_completion: {enabled: true, safety: {...}, ...}`` — the FULL
          block, the same shape the three edge levers read out of
          ``relationships.<REL>.precision.<lever>``.

        Both normalise to the block, with ``enabled`` read through
        :func:`_enabled` (``bool("disabled")`` is ``True``). A type that
        declares nothing is ``None``, not ``{"enabled": False}`` — the caller
        cannot then read "the domain turned it off" where the domain said
        nothing at all.
        """
        raw = self._spec().get("span_completion")
        if raw is None:
            return None
        if isinstance(raw, Mapping):
            block = dict(raw)
            block["enabled"] = _enabled(
                block.get("enabled", False),
                f"ontology.{self._name}.span_completion.enabled")
            return block
        return {"enabled": _enabled(raw, f"ontology.{self._name}.span_completion")}

    @property
    def confidence_floor(self) -> Optional[float]:
        """F3 — the type's tunable floor, or ``None``.

        The per-type floor is the DOMAIN's lever (a customer decides how much
        evidence a COMPANY needs). The fan-out floor is an algorithmic constant
        and lives on the flow step instead (SPEC §D judgement 1) — see
        ``flow.step_policy``. One value, one home, and the two are different
        values.
        """
        raw = self._spec().get("confidence_floor")
        if raw is None:
            return None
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
    def surface_policy(self) -> Optional[str]:
        """``surface_policy`` (schema 6.3.24) — the CANONICAL
        SURFACE of a compound mention of this type, or ``None``.

        Closed values: ``maker_retaining`` (the canonical keeps the lead — "NVIDIA
        H100"; the lead is also its own entity; the remainder is an alias),
        ``core`` (the canonical is the name core; decorations become evidence),
        ``whole`` (no split). ABSENT = ``None`` = core's built-in fallback
        (``_vote_attribution.DEFAULT_COMPOUND_OWNER``): an instance below
        6.3.24, or one that declares nothing, behaves exactly as it did. A value
        outside the three is REFUSED: read as the fallback, it would sit in the
        artifact looking like a lever that does nothing.
        """
        raw = self._spec().get("surface_policy")
        if raw is None:
            return None
        value = str(raw).strip()
        if value not in SURFACE_POLICIES:
            raise self._b._refuse(
                f"ontology.{self._name}.surface_policy is {raw!r}",
                f"The schema's values are {list(SURFACE_POLICIES)} (6.3.24, closed).",
                fix="Correct the type's `surface_policy` in the domain instance and recompile.")
        return value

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

        Read only under ``gliner_label_mode: plain_set`` (the type ids stay the
        labels under ``legacy_union``). A declared value that is not a non-empty
        string is REFUSED at load: a blank label asks the model for nothing and
        reads, in the artifact, like a label.
        """
        return _model_label(self._b, self._spec().get("model_label"),
                            f"ontology.{self._name}.model_label")

    @property
    def evidence_weights(self) -> Optional[Dict[str, Any]]:
        """``evidence_weights.<family>`` — the type's calibration cells, or ``None``.

        Keyed by R4 family directly (FLAG-4): the legacy six-technique matrix
        is not consulted. The compiler fills a family the schema's
        ``evidence_family_defaults`` scopes to this type when the instance is
        silent. A fresh copy per read.
        """
        raw = self._spec().get("evidence_weights")
        return dict(raw) if raw is not None else None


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
        A suppress entry carries the anchor-object's own adornments (``match``,
        ``tokens``, ``source``) and its ``use`` is ``suppress`` by construction.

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
        out: List[Dict[str, Any]] = []
        for i, entry in enumerate(raw):
            if isinstance(entry, str):
                entry = {"tokens": [entry]}
            if not isinstance(entry, Mapping):
                raise self._b._refuse(
                    f"ontology.suppress[{i}] is {type(entry).__name__}, not a string or an anchor object",
                    "An entry that cannot be read would suppress nothing.")
            use = str(entry.get("use", "suppress")).lower()
            if use != "suppress":
                raise self._b._refuse(
                    f"ontology.suppress carries an entry with use: {use!r}",
                    "Every entry in the type-less suppress block is a veto. An "
                    "entry declaring another use would be silently inert here, "
                    "and the domain would believe it had asserted something.",
                )
            out.append(dict(entry))
        return out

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
        beyond the static vocabulary is legal only when a declared NER model derives it.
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
        model label. A declared model's label reaches a parent through its
        ``ner_models[].label_map`` (``execution.ner_models``) and the parent reaches
        its children here. For ``en_core_web_sm`` under an identity label_map the
        two are the same strings, so the projection is the one it always was. The
        reserved parent ``OTHER`` never has a row (§3).

        The artifact declares NO label map. MODEL s3 says parents are spaCy
        types and are structural only — never extracted — while extraction emits
        domain types. So a spaCy label reaches a type through its parent's
        children, and this projection is EXPLICIT rather than assumed.

        **Schema 6.3.27.** Each child may declare
        ``evidence_weights.spacy.subtype_prior`` = P(child | the parent's label).
        A parent ROW (the children of one parent) is read one of two ways:

          * the row declares NO prior — the LEGACY PROJECTION, exactly as before
            (the regression control), each as ``((child, 1.0),)``:
              - one child -> that child (ORG -> COMPANY);
              - many children, one sharing the parent's name -> that one
                (PERSON -> PERSON, not CORPORATE_LEADER);
              - many children, none matching -> DROPPED, and the caller can see it;
          * the row declares priors — every child with a prior ``> 0``, at that
            prior, in the ontology's child order. A child with no prior, or a
            prior of 0, receives NO spaCy share (§1); a row whose priors are all
            0 is DROPPED, as the legacy rule drops it. The schema's bootstrap
            (1.0 for the legacy child, 0.0 for the others) therefore projects
            exactly the legacy map.

        A spaCy hit casts one marker per child at ``raw_score = prior`` (§3), so
        a row summing to ``<= 1`` (refused at load otherwise) never asserts more
        mass than today's one vote. PER-GENRE priors are not read (they are
        never averaged). The genre dimension that landed in schema 6.3.29 is the
        MODEL SET (``ner_models.by_genre``, a genre's ``ner_models_override``
        replacing the domain's list wholesale), not the priors: this projection
        stays per-domain, and a per-genre prior would still change only the cell
        :meth:`NativeBundle._subtype_prior` reads.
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
            elif len(kids) == 1:
                mapping[parent] = ((kids[0], 1.0),)
            elif parent in kids:
                mapping[parent] = ((parent, 1.0),)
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
    def precision(self) -> Optional[Dict[str, Any]]:
        """F1 edge side — the per-predicate precision levers, or ``None``.

        The block the D1 levers read: ``generic_endpoint_sieve``,
        ``licensing_cue``, ``citation_shape_sieve``. Per predicate rather than
        per bundle, which is the substantive change from the legacy
        ``entity_constraints.precision_pass`` home: an inverted-cue guard that
        is right for ``licensed_from`` is wrong for ``competes_with``.

        TWO AUTHORED SHAPES PER LEVER, and the schema declares both — a bare
        ENUM STRING (``generic_endpoint_sieve: enabled``) and a BLOCK
        (``licensing_cue: {enabled: enabled, cue_window_tokens: 4}``). Both are
        normalised here to the block form the levers read, so the MECHANISM
        modules never learn that a schema field has two spellings.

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
            where = f"relationships.{self._name}.precision.{lever}"
            if isinstance(raw, Mapping):
                entry = dict(raw)
                if "enabled" in entry:
                    entry["enabled"] = _enabled(entry["enabled"], f"{where}.enabled")
                levers[str(lever)] = entry
            else:
                levers[str(lever)] = {"enabled": _enabled(raw, where)}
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
        takes. Absent = ``subject``, the binder's own fallback. Ignored on an
        undirected predicate (direction carries no meaning there).
        """
        raw = self._spec().get("reading_order_first_seat")
        if raw is None:
            return None
        value = str(raw).strip().lower()
        if value not in ("subject", "object"):
            raise self._b._refuse(
                f"relationships.{self._name}.reading_order_first_seat is {raw!r}",
                "The declared values are 'subject' and 'object'. Anything else "
                "would bind on the default seat while the domain believes it "
                "stated the other.",
            )
        return value

    @property
    def seat_prior_seeding_floor(self) -> Optional[Dict[str, float]]:
        """Schema 6.3.28: ``{subject: <mass>, object: <mass>}``, each key
        optional, or ``None``; each value a finite number >= 0, with no upper bound.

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
                        f"parameter (TUNABLE, no default: leave it unset for the "
                        f"design constant). Coercing it would move a bound the "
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
                f"relationships.{self._name}.formation.possessor_seat is {seat or 'absent'!s})",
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
        ``None`` when the predicate declares no floor (core holds no number).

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
        if raw is None:
            return None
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
    @derived_view(source=("relationships.<REL>.evidence_weights", "relationships.<REL>.confidence_floor",
                          "relationships.<REL>.signal_strength"))
    def collapse(self) -> Optional[Tuple[Dict[str, float], float, bool]]:
        """Schema 6.3.35 — ``(weights, mass_floor, strength_declared)`` of the relationship evidence collapse, or
        ``None`` when the predicate declares neither (today's per-source floors apply). ``strength_declared``:
        whether the predicate declares ``signal_strength`` (c36 (1): an anchor-type producer on a predicate that
        declares none counts confidence 1.0).

        ``evidence_weights``: one ``{value in [0, 1], lineage}`` cell per producer in
        :data:`kgspin_core.flow._rel_producers.PRODUCERS`; ``confidence_floor: {mass: x}``: the one floor the
        summed mass is admitted against. The two are declared together or not at all, and every producer has a
        cell (an omitted weight is a cell nobody wrote, not a default). Each is REFUSED at load otherwise."""
        from kgspin_core.flow._rel_producers import PRODUCERS

        spec = self._spec()
        raw_w = spec.get("evidence_weights")
        raw_f = spec.get("confidence_floor")
        is_mass = isinstance(raw_f, Mapping) and "mass" in raw_f
        where = f"relationships.{self._name}"
        if raw_w is None and not is_mass:
            return None
        if raw_w is None or not is_mass:
            raise self._b._refuse(
                f"{where} declares {'evidence_weights' if raw_w is not None else 'confidence_floor.mass'} "
                f"without {'confidence_floor: {mass: x}' if raw_w is not None else 'evidence_weights'}",
                "Schema 6.3.35: the producer weights and the one mass floor are declared together or not at "
                "all. Weights with no mass floor would be read by nothing; a mass floor with no weights would "
                "judge a sum nobody defined.",
                fix="Declare both blocks in the domain instance and recompile.")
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
        weights = {}
        for producer in PRODUCERS:
            cell = raw_w[producer]
            value = cell.get("value") if isinstance(cell, Mapping) else cell
            weights[producer] = self._floor_cell(value, where=f"{where}.evidence_weights.{producer}.value")
        return (weights, self._floor_cell(raw_f["mass"], where=f"{where}.confidence_floor.mass", evidence_units=True),
                spec.get("signal_strength") is not None)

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
    def signal_strength(self) -> Optional[float]:
        """``relationships.<REL_NAME>.signal_strength`` as declared, or ``None`` where it is not."""
        raw = self._spec().get("signal_strength")
        return None if raw is None else float(raw)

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
    def negation(self) -> List[str]:
        """The predicate's negation entries, as their tokens."""
        return _tokens(self._spec().get("negation"))

    @property
    @derived_view(source=("relationships.<REL>.negation",))
    def negation_entries(self) -> List[Dict[str, Any]]:
        """The predicate's negation entries WHOLE (``tokens`` with their ``window`` and ``position``), a
        fresh copy per read; a bare string entry reads as ``{tokens: [it]}``. The relationship negation bind reads
        them, so the declared window and side reach it (``negation`` above keeps the tokens only)."""
        out: List[Dict[str, Any]] = []
        for entry in self._spec().get("negation") or ():
            if isinstance(entry, str):
                out.append({"tokens": [entry]})
            elif isinstance(entry, Mapping):
                out.append(dict(entry))
        return out

    @property
    @derived_view(source=("relationships.<REL>.contradictors",))
    def contradictors(self) -> List[str]:
        """PROPOSED row (scratch arms only): the predicate's contradictor entries (``[{tokens}]``), as their
        tokens; a contradictor standing in a hit's sentence lowers
        every pair of the hit through the weighted `contradictor` seat signal. Absent = none."""
        return _tokens(self._spec().get("contradictors"))

    @property
    def cue_fold(self) -> Tuple[str, ...]:
        """``relationships.<REL_NAME>.cue_fold`` — the folds this predicate's anchors match under ``surface: v2``
        (fold split): ``exact`` always, plus any of ``lower``, ``norm``, ``lemma``, in fold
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
            # An anchored predicate without it is refused at load,
            # so the 0.0 is reached only by a predicate with no anchor edge
            "signal_strength": float(spec.get("signal_strength", 0.0)),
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
        """The declared tokens whose entry says ``case: sensitive``, as written, first-seen order.

        Every other token (no ``case``, or ``insensitive``) is read case-folded, which is today's reading. A token
        declared both ways is insensitive: an insensitive declaration already matches every spelling.
        ``case: positional`` is refused at load (:meth:`NativeBundle._validate_self_reference_case`), so it never
        reaches here.
        """
        loose = {t.strip().lower() for e in self._block().get("self_reference") or ()
                 if str((e.get("case") if isinstance(e, dict) else None) or "insensitive").lower() != "sensitive"
                 for t in _entry_tokens(e) if t.strip()}
        out: Dict[str, None] = {}
        for entry in self._block().get("self_reference") or ():
            if not isinstance(entry, dict) or str(entry.get("case") or "").lower() != "sensitive":
                continue
            for token in _entry_tokens(entry):
                if token.strip() and token.strip().lower() not in loose:
                    out.setdefault(token.strip(), None)
        return tuple(out)

    @property
    def declared_name_min_chars(self) -> Tuple[int, str]:
        """``protagonist.declared_name_min_chars`` — ``(floor, basis)``.

        Schema 6.3.27, BOOTSTRAP_ONLY: the minimum length, in NORMALIZED
        characters, of a declared protagonist name the resolver searches the
        text for. Read from the INSTANCE; absent, the schema's ``bootstrap:``
        value, generated into ``flow/_schema_defaults.py`` from the pinned schema
        (never a constant held here). ``basis`` names which, for the ledger.
        REFUSED at load: not an integer, or below 1 (a boolean is not one).
        """
        from kgspin_core.flow import _schema_defaults as SD

        block = self._block()
        if "declared_name_min_chars" not in block:
            return (SD.PROTAGONIST_DECLARED_NAME_MIN_CHARS,
                    f"schema bootstrap ({SD.PROTAGONIST_DECLARED_NAME_MIN_CHARS_PATH}, "
                    f"{SD.SCHEMA} @ {SD.SCHEMA_PIN}); the instance declares none")
        value = block["declared_name_min_chars"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise self._b._refuse(
                f"protagonist.declared_name_min_chars is {value!r}, not an integer >= 1",
                "It is the shortest declared protagonist name core searches the text "
                "for. A value that is not a positive integer would either search for "
                "every one-character initial or for nothing.",
                fix="Correct the value in the domain instance (or remove it to take "
                    "the schema's bootstrap) and recompile.")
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


class NativeBundle:
    """A v6.3 compiled artifact, read in the YAML schema's own words.

    The attributes ARE the schema's top-level sections: ``identity``,
    ``ontology``, ``relationships``, ``protagonist`` are views;
    ``gliner_label_aliases``, ``sections`` and ``agentic`` are read at their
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
        #: THE LOADER. The compiled artifact restructured under the YAML's own
        #: key paths, by ``COMPILED_TO_YAML`` — the ONE place a compiled name
        #: is read. Everything below reads ``self._y``.
        self._y = _token_lists(_shape_or_refuse(source, _yaml_shape, self._d))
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
        #: An ANCHORED
        #: predicate with no `signal_strength` loaded, and the anchor-scan view
        #: supplied 0.0 — every anchor edge on it scored zero, silently.
        self._validate_anchored_predicates_declare_signal_strength()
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
        #: every entry that matches text: the adornments its use admits, with the values they admit
        self._validate_entries()
        #: every negation entry, on a type and on a relationship: a cue, a position and a window the readers can use
        self._validate_negation()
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
        #: Schema 6.3.25: an unknown
        #: `gliner_label_mode`, a `plain_set` type with no `model_label`, a label
        #: two types share, and a partial / colliding GLiREL label declaration all
        #: refuse here, before the first document.
        self.gliner_model_labels
        self.relation_model_labels
        #: The relation model (`relation_model`, schema row pending): an unknown backend, a key the backend does
        #: not read, or a threshold outside [0, 1] refuses here, before the first document.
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
        self._validate_no_retired_evidence_family()
        #: R1. `anchors[].assert.definitive`
        #: is the key v6.3.10 added to privilege the brand mark. The route it
        #: armed is GONE, and a key that no longer does anything must say so
        #: rather than sit in the artifact looking load-bearing.
        self._validate_no_definitive_assert()
        #: `protagonist.self_reference.case: positional` is not a legal value:
        #: no reader of a self-reference can supply the occurrence's sentence position the rule needs.
        self._validate_self_reference_case()
        #: The served alias map, validated before the first document.
        self.gliner_label_aliases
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

        WHY THE REFUSAL IS AT LOAD AND WHY IT IS A REFUSAL. `use: resolve`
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
                "because `use: resolve` makes every matching candidate a "
                "mention of the registrant rather than an entity of its own. "
                "A name in this list deletes a real entity from every graph "
                "this artifact produces, and the ledger records that as a "
                "successful resolution. Refused: "
                + "; ".join(offenders))

    # -- section internals the views and validators share ----------------
    def _rel_block(self, predicate: str) -> Mapping[str, Any]:
        spec = self._y["relationships"].get(predicate)
        return spec if isinstance(spec, Mapping) else {}

    # -- top-level paths read verbatim -----------------------------------
    _FIX_ALIASES = ("fix: correct `gliner_label_aliases` in the domain instance "
                    "and recompile (blueprint schema >= 6.3.13).")

    @property
    @derived_view(source=("identity.linguistic_packs",))
    def lists(self) -> "ListFieldsView":
        """The list fields core reads (``flow/list_fields.ListFieldsView``), each through the one
        table ``LIST_FIELDS``, from the compiled ``list_fields`` (schema 6.3.47 ``vocabulary.<F>``). The declared
        source names the pack-list path of schema 6.3.45."""
        return self._lists

    @property
    def ner_models(self) -> Optional[Dict[str, Any]]:
        """``ner_models`` (schema 6.3.29, top level) — the declared, pinned NER models,
        with each genre override resolved at compile (``by_genre``), or ``None`` when
        the artifact declares none. Parsed and refused by
        :func:`kgspin_core.execution.ner_models.declaration_of`; an absent block is a
        ``missing_block`` refusal at the first model use (no in-code default model)."""
        raw = self._y.get("ner_models")
        return dict(raw) if isinstance(raw, Mapping) else raw

    @property
    def gliner_label_aliases(self) -> Dict[str, List[str]]:
        """``gliner_label_aliases`` — TYPE_ID -> zero-shot query label texts (v6.3.13).

        Declared at the artifact top level by blueprint schema
        v6.3.13 (TUNABLE): GLiNER is zero-shot, so the label TEXT is the whole
        contract with the typer, while the type id is the world-graph join key
        and never changes. An absent key is an empty map — the no-alias path,
        byte-identical to every artifact compiled before the field existed.

        Validated HERE, at load, for the same reason as every other read on this
        class: a key naming a type the ontology does not declare can never
        produce a marker, and would sit in the artifact looking like a lever.
        Collision and shadowing (one text claimed by two types; a text equal to a
        different type's id) are refused where the plan is built, in
        ``execution/gliner_label_aliases.build_gliner_label_plan``.
        """
        raw = self._y["gliner_label_aliases"]
        if raw is None:
            return {}
        if not isinstance(raw, Mapping):
            raise self._refuse(
                f"gliner_label_aliases is {type(raw).__name__}",
                "The field maps a declared TYPE_ID to a list of label texts.",
                fix=self._FIX_ALIASES,
            )
        out: Dict[str, List[str]] = {}
        for type_name, texts in raw.items():
            if str(type_name) not in self._types:
                raise self._refuse(
                    f"gliner_label_aliases names {type_name!r}, which the "
                    f"ontology does not declare",
                    "An alias is mapped back to its TYPE_ID before any marker "
                    "is cast; a type no ontology declares would never be read.",
                    fix=self._FIX_ALIASES,
                )
            if isinstance(texts, str):
                texts = [texts]
            if not isinstance(texts, (list, tuple)) or not texts or \
                    any(not str(t).strip() for t in texts):
                raise self._refuse(
                    f"gliner_label_aliases.{type_name} is {texts!r}",
                    "Each declared type carries a non-empty list of non-empty "
                    "label texts.",
                    fix=self._FIX_ALIASES,
                )
            out[str(type_name)] = [str(t).strip() for t in texts]
        return out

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
    def gliner_label_mode(self) -> str:
        """``gliner_label_mode`` (schema 6.3.25, top level): ``legacy_union`` (the
        default, and what an artifact that declares nothing reads) or
        ``plain_set``.

        ``legacy_union``: GLiNER is asked for the type ids, plus a second pass on
        ``gliner_label_aliases`` when declared — today's behaviour, byte-identical.
        ``plain_set``: GLiNER is asked ONCE for exactly the set of
        ``ontology.<TYPE>.model_label`` (one per type) and every hit maps back to
        its TYPE_ID — no bare ids, no second pass. Any other value is REFUSED.
        """
        raw = self._y["gliner_label_mode"]
        if raw is None:
            return GLINER_LABEL_MODE_DEFAULT
        value = str(raw).strip()
        if value not in GLINER_LABEL_MODES:
            raise self._refuse(
                f"gliner_label_mode is {raw!r}",
                f"The schema's values are {list(GLINER_LABEL_MODES)} (6.3.25, closed).",
                fix="Correct `gliner_label_mode` in the domain instance and recompile.")
        return value

    @property
    @derived_view(source=("gliner_label_mode", "ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.model_label",
                          "gliner_label_aliases"))
    def gliner_model_labels(self) -> Optional[Dict[str, str]]:
        """Under ``plain_set``: ``{TYPE_ID: model_label}`` for EVERY declared type;
        ``None`` under ``legacy_union``.

        REFUSED (contract §1: "never a silent fallback"): a type with no
        ``model_label`` (named), two types sharing one label (a hit could not be
        mapped back to one TYPE_ID), and ``gliner_label_aliases`` declared beside
        ``plain_set`` (the mode runs no second pass, so the aliases would sit in
        the artifact doing nothing).
        """
        if self.gliner_label_mode != "plain_set":
            return None
        fix = ("Declare `model_label` on every type (or set `gliner_label_mode: "
               "legacy_union`) and recompile.")
        # schema 6.3.29 §3: an OTHER sub-type is never a GLiNER label, so it declares
        # no model_label (compile refuses one on it) and is outside this map
        other = {str(t) for t in self._tiers.get(OTHER_PARENT, ())}
        typed = [t for t in sorted(self._types) if str(t) not in other]
        labelled_other = sorted(t for t in other if t in self._types
                                and self.ontology[t].model_label is not None)
        if labelled_other:
            raise self._refuse(
                f"OTHER sub-type(s) {labelled_other} declare a model_label",
                "A sub-type of the reserved parent OTHER is typed by anchors, a structured "
                "field, an ent/rel rule or the agentic path only — never by NER (schema "
                "6.3.29 §3; compile refuses the same).",
                fix="Remove the model_label from the OTHER sub-type(s) and recompile.")
        missing = [t for t in typed if self.ontology[t].model_label is None]
        if missing:
            raise self._refuse(
                f"gliner_label_mode is plain_set and type(s) {missing} declare no model_label",
                "plain_set asks GLiNER for exactly one model_label per type; a type "
                "without one would never be asked for (contract §1: runtime refusal, "
                "never a silent fallback).", fix=fix)
        labels = {t: self.ontology[t].model_label for t in typed}
        _refuse_shared_labels(self, labels, "ontology.<TYPE>.model_label", fix)
        ids = {t.casefold(): t for t in self._types}
        spelled = {t: lab for t, lab in labels.items()
                   if lab.casefold() in ids and ids[lab.casefold()] != t}
        if spelled:
            raise self._refuse(
                f"ontology.<TYPE>.model_label spells another type's id: {spelled}",
                "A hit on that label would read as the other type's id (schema 6.3.25 "
                "refuses the same at compile).", fix=fix)
        if self.gliner_label_aliases:
            raise self._refuse(
                "gliner_label_mode is plain_set and gliner_label_aliases is declared",
                "plain_set runs ONE pass on the model labels and no alias pass, so the "
                "aliases would be a lever that does nothing.",
                fix="Drop `gliner_label_aliases` (fold the wording into `model_label`) "
                    "or use `legacy_union`, and recompile.")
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
        """``relation_model`` — the relation model the proposer runs, and its knobs (``tools/relation_model.py``).

        Absent = the default backend (relex) with its default checkpoint and thresholds; each key's ``basis``
        says whether the instance wrote it. REFUSED at load: an unknown backend, a key the backend does not read,
        a threshold outside [0, 1], or a ``labels_per_pair`` that is not an integer >= 1.
        """
        from kgspin_core.tools.relation_model import RelationModelRefused, resolve

        try:
            return resolve(self._y.get("relation_model"))
        except RelationModelRefused as exc:
            raise self._refuse(
                str(exc),
                "The relation model and its knobs are read from `relation_model`; a value the engine cannot honour "
                "would run a different model, or ignore the lever, without saying so.",
                fix="Correct `relation_model` in the domain instance (or remove it for the default) and recompile.")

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

    def _validate_self_reference_case(self) -> None:
        """``protagonist.self_reference[].case: positional`` is REFUSED, by name.

        ``positional`` means "case-insensitive at a sentence start, as written elsewhere", and every reader of a
        self-reference searches running text (or a candidate surface) with no sentence position to apply it to. The
        legal values are ``insensitive`` (the default) and ``sensitive`` (one simple rule, not
        a runtime exception; the schema narrows to match).
        """
        offenders = [i for i, e in enumerate((self._y.get("protagonist") or {}).get("self_reference") or ())
                     if isinstance(e, Mapping) and str(e.get("case") or "").strip().lower() == "positional"]
        if offenders:
            raise self._refuse(
                f"protagonist.self_reference{offenders} declares case: positional — not a legal value for "
                f"protagonist.self_reference[].case",
                "A positional case rule needs the occurrence's sentence position, and no reader of a declared "
                "self-reference has one: the phrase is searched in running text and in candidate surfaces. The "
                "field's legal values are `insensitive` (the default) and `sensitive`.",
                fix="Declare case: sensitive (the phrase only as written) or drop `case` (insensitive), and "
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

    def _validate_no_retired_evidence_family(self) -> None:
        """D1 — ``evidence_weights.<T>.span_claim`` is REFUSED, naming its successor.

        No artifact ever declared this cell, which is exactly why it has to
        fail loud rather than be quietly ignored: the family it calibrated was
        dead for the whole of the 2026-09-12 offers confirmation, 261 claimed
        sentences typed nothing, and the ledger said so 261 times in a line
        nobody was reading. An artifact that now declares the OLD name would
        reproduce that silence one repo over — the author would have filled the
        cell in and core would still refuse the prior.

        REFUSED AT LOAD because it is a property of the artifact and of nothing
        else, and because a load-time refusal is the one report that cannot be
        mistaken for a document that happened to have nothing to say.
        """
        from kgspin_core.execution._seat_prior import (
            RETIRED_SEAT_PRIOR_FAMILY, SEAT_PRIOR_FAMILY,
        )

        offenders = sorted(
            str(type_name)
            for type_name, cells in ((t, s.get("evidence_weights")) for t, s in self._types.items())
            if isinstance(cells, Mapping)
            and cells.get(RETIRED_SEAT_PRIOR_FAMILY) is not None
        )
        if offenders:
            raise self._refuse(
                f"evidence_weights declares the RETIRED family "
                f"{RETIRED_SEAT_PRIOR_FAMILY!r} for {offenders} — renamed to "
                f"{SEAT_PRIOR_FAMILY!r} (D1)",
                "The seat prior was cue-path-only and no artifact ever "
                "declared its weight, so it failed closed at every read site. "
                "D1 made it general (a cue claim, an H-module proposal or a "
                "declared anchor all cast it, on every flow) and renamed the "
                "cell to say so. Core reads only the new name: an artifact "
                "carrying the old one declares a weight for a family with no "
                "producer, and would be silently priorless.",
                fix=f"Rename each evidence_weights.<T>.{RETIRED_SEAT_PRIOR_FAMILY} "
                    f"to evidence_weights.<T>.{SEAT_PRIOR_FAMILY} and recompile. "
                    f"The family list a bootstrap must emit is core's checked-in "
                    f"receipt docs/contracts/core-evidence-families.json.",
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

        A cue vector (weights against a ``threshold``) is scored on exactly two
        seams, each armed on the PREDICATE: ``formation.type_signature`` (the
        ent-first signature, ``extract_relationships_trigger``) and
        ``formation.object_seat: typed_offerings_in_span`` (the claimed span,
        ``claim_spans``). A predicate arming neither has a block no flow of any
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
              f"formation.type_signature not armed, formation.object_seat is not "
              f"{OBJECT_SEAT_TYPED_OFFERINGS!r}"
              for name, tokens in unread],
            "A cue vector is scored only by the ent-first type signature "
            "(formation.type_signature, extract_relationships_trigger) or the "
            "claimed-span seat (formation.object_seat: "
            f"{OBJECT_SEAT_TYPED_OFFERINGS}, claim_spans). Neither is armed, so "
            "`threshold` and every `tokens[].weight` are compiled and inert on "
            "every flow: a declared lever that cannot act is a malformed bundle.",
            "Still read without them: the cue TOKENS stand as relation triggers "
            "when evidence_anchors binds a type-level negation cue, "
            "for a predicate declaring its own `negation`.",
            fix=("Fix: in the domain instance, either arm a scoring seat on the\n"
                 "       predicate (formation.type_signature, or formation.object_seat:\n"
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
        top-level ``list_vote`` cell ``{value, lineage}``. An artifact compiled
        below 6.3.42 carries no ``list_vote``; then the value is the schema's
        ``bootstrap`` (0.4 at 6.3.42), generated into ``flow/_schema_defaults.py``
        from the pinned schema (``LIST_VOTE_MIN_MARGIN``) — that generated row is
        WHERE CORE HOLDS THE FALLBACK, never a constant here. ``basis`` names which
        (and the cell's lineage), for every event that reads it.
        REFUSED at load: a cell without a numeric ``value`` in [0, 1).
        """
        from kgspin_core.flow import _schema_defaults as SD

        block = self._y.get("list_vote")
        if block is None or (isinstance(block, Mapping) and "min_margin" not in block):
            return (float(SD.LIST_VOTE_MIN_MARGIN),
                    f"schema bootstrap ({SD.LIST_VOTE_MIN_MARGIN_PATH}, {SD.SCHEMA} @ "
                    f"{SD.SCHEMA_PIN}); the artifact carries none")
        cell = block.get("min_margin") if isinstance(block, Mapping) else None
        value = cell.get("value") if isinstance(cell, Mapping) else cell
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not 0.0 <= float(value) < 1.0:
            raise self._refuse(
                f"list_vote.min_margin is {cell!r}, not a cell {{value, lineage}} whose value "
                f"is a number in [0, 1)",
                "It is the margin by which a list unit's dominant expected type must beat "
                "the runner-up before the unit votes. A margin of 1 or more can never be "
                "met, and a non-number cannot be compared.",
                fix="Correct list_vote.min_margin in the domain instance (or remove it to "
                    "take the schema's bootstrap) and recompile.")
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

    def _validate_entries(self) -> None:
        """Every anchor, keyword, stoplist and suppress entry against the anchor-object union
        (``capabilities/adornments.validate_entry``), at load: a value its reader does not know would be read as the
        default, and an unknown key as nothing."""
        from kgspin_core.capabilities.adornments import AnchorEntryError, validate_entry
        rows = [(f"ontology.{t}.{kind}", kind, getattr(self.ontology[t], kind) if kind != "keywords" else
                 self.ontology[t]._spec().get(kind) or ())
                for t in self._types for kind in ("anchors", "keywords", "stoplist")]
        rows += [("ontology.suppress", "stoplist", self.ontology.suppress)]
        rows += [(f"relationships.{r}.anchors", "anchors", self._rel_block(r).get("anchors") or ())
                 for r in sorted(self._y["relationships"])]
        for where, kind, entries in rows:
            for i, entry in enumerate(entries):
                try:
                    if where == "ontology.suppress" and isinstance(entry, Mapping) and entry.get("match") == "last_word":
                        raise AnchorEntryError("match: last_word says a name is not of ONE type; it is legal only on a "
                                               "type's stoplist, and this list has no type")
                    # `source` is provenance; `bind` and `assert` have their own readers
                    validate_entry(kind, {k: v for k, v in entry.items() if k not in ("source", "bind", "assert")}
                                   if isinstance(entry, Mapping) else entry)
                except AnchorEntryError as exc:
                    raise self._refuse(
                        f"{where}[{i}]: {exc}",
                        "An entry matches text the way its keys say; one that cannot be read would match another way.",
                        fix=f"Correct {where}[{i}] in the domain instance and recompile.") from None

    def _validate_negation(self) -> None:
        """Every negation entry is one its reader can use (``_type_negation.cue_tokens``), at load: a cue dropped
        because it, its window or its position cannot be read would assert what the text denies."""
        from kgspin_core.capabilities.adornments import USES, AnchorEntryError, effective_adornments
        from kgspin_core.execution._type_negation import cue_tokens
        rows = [(f"ontology.{t}.negation", self.ontology[t].negation) for t in self._types]
        rows += [(f"relationships.{r}.negation", self._rel_block(r).get("negation") or ())
                 for r in sorted(self._y["relationships"])]
        for where, entries in rows:
            for i, entry in enumerate(entries):
                try:
                    effective = effective_adornments("negation", entry)
                    unknown = sorted(set(effective) - {"tokens", "source", "use", *USES["negate"].admits})
                    if unknown:
                        raise ValueError(f"unknown key(s) {', '.join(unknown)}")
                    cue_tokens([effective])
                except (AnchorEntryError, ValueError) as exc:
                    raise self._refuse(
                        f"{where}[{i}]: {exc}",
                        "A negation cue binds the anchor it stands beside; an entry that cannot be read would leave "
                        "the negated statement asserted.",
                        fix=f"Correct {where}[{i}] in the domain instance and recompile.") from None

    def _validate_possessor_seat_declared(self) -> None:
        """``formation.possessor_seat``, at load (blueprint's compile refuses the same):

        * ``seat_choice.possessive_seat``, on ``relationship_defaults.seat_choice`` or any relationship's block, is
          retired: the seat sits beside the marker, ``formation.possessor_seat`` (a value there outside
          ``subject | object`` is refused by ``RelationshipView.formation``);
        * an armed ``formation.possessive_is_rel_marker`` with no ``formation.possessor_seat``: the marker says a
          possessor takes a seat, and nothing says which;
        * an armed marker whose POSSESSOR SET is empty (``possessor_types``: the ``subject_coreference`` list, else
          the possessor seat's types): no type may possess."""
        from kgspin_core.execution._native_formation import formation_enabled, possessor_types
        base = ((self._d.get("relationship_defaults") or {}).get("seat_choice") or {})
        blocks = [("relationship_defaults.seat_choice", base)] + [
            (f"relationships.{name}.seat_choice", self._rel_block(name).get("seat_choice") or {})
            for name in sorted(self._y["relationships"])]
        for where, blk in blocks:
            if isinstance(blk, Mapping) and "possessive_seat" in blk:
                raise self._refuse(
                    f"{where}.possessive_seat is retired",
                    "The seat a possessor takes is declared beside the possessive marker, "
                    "relationships.<REL>.formation.possessor_seat (subject or object), and declaring it does not "
                    "arm the weighted seat choice.",
                    fix=f"Remove {where}.possessive_seat; declare relationships.<REL>.formation.possessor_seat "
                        f"where the relationship reads a possessive, in the domain instance, and recompile.")
        for name in sorted(self._y["relationships"]):
            rel = self.relationships[name]
            rel.formation            # the closed vocabulary, the seat's value included
            if not formation_enabled(self, name, "possessive_is_rel_marker"):
                continue
            seat = rel._possessor_seat_declared()
            if seat is None:
                raise self._refuse(
                    f"relationships.{name}.formation.possessive_is_rel_marker is true and "
                    f"relationships.{name}.formation.possessor_seat is absent",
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

    def _validate_anchored_predicates_declare_signal_strength(self) -> None:
        """An anchored predicate must declare ``signal_strength``. REFUSED at load.

        An anchor edge's confidence IS the predicate's declared
        ``signal_strength`` (bundle-declared confidence, no
        fallback). The view read it with a 0.0 default, so an artifact that
        omitted it loaded and every anchor edge on the predicate scored zero —
        then any confidence floor refused them, naming the floor and never the
        missing key. The scanner's own subscript read could not fire, because
        the view always supplied the default. A predicate with no anchors has
        no anchor edge to score, so it may omit the field.
        """
        for name in sorted(self._y["relationships"]):
            block = self._rel_block(name)
            if _tokens(block.get("anchors")) and block.get("signal_strength") is None:
                raise self._refuse(
                    f"relationships.{name}.signal_strength is not declared, and "
                    f"{name!r} declares anchors",
                    "An anchor edge carries the predicate's declared "
                    "signal_strength as its confidence. With no value core would "
                    "have scored every anchor edge 0.0 with nothing saying why "
                    "(no fallback).",
                    fix="Declare `signal_strength` on the predicate in the domain "
                        "instance and recompile through kgspin-blueprint's "
                        "generator. Core never edits a compiled artifact by hand.")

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
        ident = self._y["identity"]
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
        bundle's schema check: the retired pack shape (``linguistic_packs`` / ``linguistic_pack``) or a schema below
        6.3.47 is refused here, naming the key. Nothing is required at load."""
        from kgspin_core.flow.list_fields import (
            MIN_SCHEMA, NEW_SHAPE_KEY, old_shape_key, read_declared_lists, schema_below_minimum)
        minimum = ".".join(map(str, MIN_SCHEMA))
        fix = (f"Fix: recompile at bundle schema >= {minimum} (the list fields under "
               f"`{NEW_SHAPE_KEY}`); a historical replay runs on its own engine sha.")
        old = old_shape_key(self._d)
        if old is not None:
            raise self._refuse(
                f"compiled key `{old}` is the retired pack shape; this engine reads the list fields "
                f"`{NEW_SHAPE_KEY}` only (schema >= {minimum})", fix=fix)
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
_VERBATIM = ("relationships", "protagonist", "sections", "gliner_label_aliases",
             "agentic", "scenarios", "compound_formation", "gliner_label_mode")

#: schema 6.3.24 ``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.surface_policy`` (closed)
SURFACE_POLICIES = ("maker_retaining", "core", "whole")

#: schema 6.3.25 top-level ``gliner_label_mode`` (closed); absent = the default
GLINER_LABEL_MODES = ("legacy_union", "plain_set")
GLINER_LABEL_MODE_DEFAULT = "legacy_union"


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
