"""
Type Registry - Manages hierarchical entity type system.

The TypeRegistry provides:
1. Base types (NLP-level): PERSON, ORGANIZATION, LOCATION, etc.
2. Domain types that inherit from base types
3. Type compatibility checking for relationships
4. Multi-domain knowledge graph support

Example hierarchy:
    PERSON (base NLP type)
    ├── EXECUTIVE (financial domain) - "Has executive authority"
    ├── EMPLOYEE (financial domain) - "Works for a company"
    ├── RESEARCHER (academic domain) - "Conducts research"
    └── AUTHOR (academic domain) - "Authored a publication"

Usage:
    registry = TypeRegistry()
    registry.register(EntityType(
        name="EXECUTIVE",
        parent_type="PERSON",
        domain="<your-domain>",  # injected from the bundle; core assumes none
        semantic_definition="A person with executive authority"
    ))

    # Type compatibility
    assert registry.is_compatible("EXECUTIVE", "PERSON")  # True
    assert registry.is_compatible("PERSON", "EXECUTIVE")  # False
"""

import re
from typing import Dict, List, Optional, Any

from .lineage import EntityType


class TypeRegistry:
    """
    Registry of entity types with inheritance support.

    Manages a hierarchy of entity types where domain-specific types
    inherit from base NLP types. This enables:
    - Multi-domain knowledge graphs
    - Type-safe relationship constraints
    - Inheritance of fingerprints as fallback
    """

    # Built-in NLP base types
    BASE_TYPES = [
        EntityType(
            name="PERSON",
            semantic_definition="A human individual",
            parent_type=None,
            domain=None,
            color="#5B9FE6",
        ),
        EntityType(
            name="ORGANIZATION",
            semantic_definition="A company, institution, agency, or group",
            parent_type=None,
            domain=None,
            color="#E6855B",
        ),
        EntityType(
            name="LOCATION",
            semantic_definition="A geographic location or place",
            parent_type=None,
            domain=None,
            color="#7BE65B",
        ),
        EntityType(
            name="DATE",
            semantic_definition="A date, time period, or temporal expression",
            parent_type=None,
            domain=None,
            color="#E088E5",
        ),
        EntityType(
            name="MONEY",
            semantic_definition="A monetary value or amount",
            parent_type=None,
            domain=None,
            color="#FFE066",
        ),
        EntityType(
            name="EVENT",
            semantic_definition="A notable occurrence or happening",
            parent_type=None,
            domain=None,
            color="#FF7F6B",
        ),
        EntityType(
            name="PRODUCT",
            semantic_definition="A commercial product or service",
            parent_type=None,
            domain=None,
            color="#C45BE6",
        ),
        EntityType(
            name="CONCEPT",
            semantic_definition="An abstract idea, topic, or field of study",
            parent_type=None,
            domain=None,
            color="#4DD4C0",
        ),
        EntityType(
            name="QUANTITY",
            semantic_definition="A numeric measurement or count",
            parent_type=None,
            domain=None,
            color="#FFB347",
        ),
    ]

    # Lexical primitives:
    # the former COMMON_NOUNS / _TITLE_WORDS hardcoded frozensets held
    # language-universal lexical primitives. They are relocated to
    # en-linguistic-v1.yaml (`generic_nouns` / `function_words`) and
    # supplied to __init__ as the `generic_nouns` / `function_words`
    # arguments, resolved by the caller from `bundle.generic_nouns` /
    # `bundle.function_words`.

    # The closed set of per-type stoplist scope semantics.
    STOPLIST_SCOPE_TYPE = "type_scoped"
    STOPLIST_SCOPE_UNION = "union"
    STOPLIST_SCOPES = frozenset({STOPLIST_SCOPE_TYPE, STOPLIST_SCOPE_UNION})

    def __init__(
        self,
        include_base_types: bool = True,
        common_noun_overrides: Optional[List[str]] = None,
        generic_nouns: Optional[frozenset] = None,
        function_words: Optional[frozenset] = None,
        type_keywords: Optional[Dict[str, Dict[str, List[str]]]] = None,
        descriptor_blocklist: Optional[List[str]] = None,
        entity_stoplist: Optional[List[str]] = None,
        entity_type_rejects: Optional[Dict[str, Dict[str, List[str]]]] = None,
        entity_stoplist_by_type: Optional[Dict[str, List[str]]] = None,
        stoplist_scope: str = "type_scoped",
    ):
        """
        Initialize the TypeRegistry.

        Args:
            include_base_types: If True, register built-in NLP base types
            common_noun_overrides: Additional common nouns to add to the default set
            type_keywords: Type-scoped specificity keywords (Gen 2).
                          Structure: {"PERSON": {"anchors": [...]},
                                     "ORGANIZATION": {"anchors": [...]}}
                           'anchors' replaces 'prefixes'/'suffixes'.
            descriptor_blocklist: Bundle-provided strings that should never be graph
                                  nodes (e.g., "Board", "Committee", "February").
                                  Used by is_descriptor().
            entity_stoplist: Bundle-provided domain-specific terms that must never be
                             graph nodes. Supports compositional matching: if "company"
                             is stoplisted, "Our Company" and "The Company" are also
                             caught. Used by is_stoplisted().
            entity_type_rejects: Scoped Lexical Registries. Per-entity-type
                                 reject tokens for token-boundary disqualification.
                                 Structure: {"PERSON": {"universal_rejects": ["mr", ...]},
                                            "ORGANIZATION": {"domain_rejects": ["board", ...]}}
                                 Used by get_rejects().
            stoplist_scope: Scope semantics for per-type stoplists.
                            ``"type_scoped"`` (default, and the shipped
                            behaviour) — a per-type stoplist entry suppresses a
                            span ONLY when the typer assigned that span to that
                            type or one of its descendants; the lookup merges
                            the type's list with its ANCESTORS' lists and stops
                            there. ``"union"`` — a miss against the scoped list
                            falls back to the flat union of every stoplist in
                            the bundle, so a stoplisted surface is suppressed
                            whichever type it was assigned.
                            Bundle surface:
                            ``entity_constraints.entity_stoplist_scope``.
                            An unrecognized value raises rather than silently
                            selecting a scope the author did not ask for.
        """
        self.types: Dict[str, EntityType] = {}
        self._domains: Dict[str, List[str]] = {}  # domain -> list of type names
        # Generic nouns + function words are bundle-sourced
        # (linguistic_common) — see the class-level note above.
        self._common_nouns: frozenset = frozenset(generic_nouns or ())
        if common_noun_overrides:
            self._common_nouns = self._common_nouns | frozenset(
                n.lower() for n in common_noun_overrides
            )
        self._title_words: frozenset = frozenset(function_words or ())

        # Type-scoped keywords (Gen 2 Specificity).
        # Build _type_keywords: Dict[str, Dict[str, frozenset]]
        #  Each entry type maps to {"anchors": frozenset}.
        # Multi-word entries are split into individual words.
        self._type_keywords: Dict[str, Dict[str, frozenset]] = {}
        if type_keywords:
            for etype, categories in type_keywords.items():
                etype_upper = etype.upper()
                built: Dict[str, frozenset] = {}
                for category, keywords in categories.items():
                    if not isinstance(keywords, (list, tuple, set, frozenset)):
                        continue  # Skip non-iterable entries (e.g. master_only: True)
                    words: set = set()
                    for kw in keywords:
                        for word in kw.lower().split():
                            words.add(word)
                    built[category] = frozenset(words)
                self._type_keywords[etype_upper] = built

        # Convenience: flat union of all keywords for structural checks
        self._all_type_keyword_words: frozenset = frozenset(
            word
            for type_cats in self._type_keywords.values()
            for cat_words in type_cats.values()
            for word in cat_words
        )

        #  Descriptor blocklist — strings that must not be graph nodes
        self._descriptor_blocklist: frozenset = frozenset(
            d.lower() for d in (descriptor_blocklist or [])
        )
        # .6: Entity stoplist — domain-specific terms from bundle config.
        # Compositional matching: "Our Company" is stoplisted if "company" is in list.
        self._entity_stoplist: frozenset = frozenset(
            e.lower() for e in (entity_stoplist or [])
        )

        # Pre-compute multi-word stoplist phrases for sliding-window matching.
        self._multi_word_stoplist: list[list[str]] = []
        for entry in self._entity_stoplist:
            words = entry.split()
            if len(words) > 1:
                self._multi_word_stoplist.append(words)

        #  Per-type stoplists for type-scoped filtering.
        # When entity_type is known, is_stoplisted() checks only that type's
        # (and its ancestors') stoplist entries instead of the flat union.
        self._entity_stoplist_by_type: Dict[str, frozenset] = {}
        self._multi_word_stoplist_by_type: Dict[str, list] = {}
        if entity_stoplist_by_type:
            for etype, entries in entity_stoplist_by_type.items():
                fs = frozenset(e.lower() for e in entries)
                self._entity_stoplist_by_type[etype.upper()] = fs
                multi = []
                for entry in fs:
                    w = entry.split()
                    if len(w) > 1:
                        multi.append(w)
                if multi:
                    self._multi_word_stoplist_by_type[etype.upper()] = multi

        # Scope semantics. Validated here, not at the read site, so a
        # typo in the bundle fails at construction with the legal values named
        # rather than silently selecting the default scope — the failure mode
        # this check exists to remove.
        scope = str(stoplist_scope or self.STOPLIST_SCOPE_TYPE).strip().lower()
        if scope not in self.STOPLIST_SCOPES:
            raise ValueError(
                f"entity_stoplist_scope={stoplist_scope!r} is not a recognized "
                f"scope. Legal values: {sorted(self.STOPLIST_SCOPES)}. See "
                f"the TypeRegistry docstring for the semantics of each."
            )
        self._stoplist_scope: str = scope

        # Scoped Lexical Registries — per-type reject tokens.
        # Merges universal_rejects + domain_rejects into a single frozenset per type.
        self._entity_type_rejects: Dict[str, frozenset] = {}
        if entity_type_rejects:
            for etype, reject_config in entity_type_rejects.items():
                tokens: set = set()
                for token in reject_config.get("universal_rejects", []):
                    tokens.add(token.lower().strip())
                for token in reject_config.get("domain_rejects", []):
                    tokens.add(token.lower().strip())
                self._entity_type_rejects[etype.upper()] = frozenset(tokens)

        if include_base_types:
            self._register_base_types()

    def _register_base_types(self) -> None:
        """Register built-in NLP base types."""
        for entity_type in self.BASE_TYPES:
            self.register(entity_type)

    def register(self, entity_type: EntityType) -> None:
        """
        Register an entity type.

        Args:
            entity_type: The EntityType to register

        Raises:
            ValueError: If parent_type is specified but not registered
        """
        # Validate parent type exists (unless it's a base type)
        if entity_type.parent_type and entity_type.parent_type not in self.types:
            raise ValueError(
                f"Parent type '{entity_type.parent_type}' not found in registry. "
                f"Register base types before domain types."
            )

        self.types[entity_type.name] = entity_type

        # Track domain membership
        if entity_type.domain:
            if entity_type.domain not in self._domains:
                self._domains[entity_type.domain] = []
            self._domains[entity_type.domain].append(entity_type.name)

    def get(self, name: str) -> Optional[EntityType]:
        """Get an entity type by name."""
        return self.types.get(name)

    def is_master_only(self, type_name: str) -> bool:
        """Check if a type requires seed-alias matching (master_only).

         Walks up the type hierarchy. Returns True if the type
        itself or any ancestor has master_only=True, unless overridden
        at a lower level with master_only=False.
        """
        entity_type = self.types.get(type_name)
        if entity_type is None:
            return False
        # Check this type first
        if entity_type.master_only:
            return True
        # Walk up to parent
        if entity_type.parent_type:
            parent = self.types.get(entity_type.parent_type)
            if parent and parent.master_only:
                return True
        return False

    def get_master_only_types(self) -> set:
        """Return set of all type names that are master_only (including inherited)."""
        result = set()
        for name in self.types:
            if self.is_master_only(name):
                result.add(name)
        return result

    def get_admission_gate(self, type_name: str):
        """Get admission gate config for a type (including inherited from parent).

         Returns the admission_gate dict if the type or its parent
        has one configured. Subtype-level overrides take precedence.
        Returns None if no admission gate is configured.
        """
        entity_type = self.types.get(type_name)
        if entity_type is None:
            return None
        # Check this type first
        if entity_type.admission_gate is not None:
            return entity_type.admission_gate
        # Walk up to parent
        if entity_type.parent_type:
            parent = self.types.get(entity_type.parent_type)
            if parent and parent.admission_gate is not None:
                return parent.admission_gate
        return None

    def get_admission_gate_types(self) -> dict:
        """Return dict of type_name → admission_gate for all types with an active gate.

        Only includes types where mode != 'none'.
        """
        result = {}
        for name in self.types:
            gate = self.get_admission_gate(name)
            if gate and gate.get("mode") != "none":
                result[name] = gate
        return result

    def get_base_types(self) -> List[EntityType]:
        """Get all base (root) types."""
        return [t for t in self.types.values() if t.is_base_type]

    def get_subtypes(self, base_type: str) -> List[EntityType]:
        """
        Get all types that inherit from base_type.

        Args:
            base_type: Name of the base type

        Returns:
            List of EntityTypes that have this as their parent
        """
        return [t for t in self.types.values() if t.parent_type == base_type]

    def get_domain_types(self, domain: str) -> List[EntityType]:
        """
        Get all types belonging to a domain.

        Args:
            domain: Domain name (e.g., "financial", "academic")

        Returns:
            List of EntityTypes in that domain
        """
        type_names = self._domains.get(domain, [])
        return [self.types[name] for name in type_names if name in self.types]

    def get_all_domains(self) -> List[str]:
        """Get list of all registered domains."""
        return list(self._domains.keys())

    def is_common_noun(self, text: str) -> bool:
        """
        Check if text is a common/generic noun rather than a named entity.

        Used by the Evidence Hook Rule: generic nouns may trigger relationship
        detection but must yield to proper nouns from the ContextBuffer.

        Returns True for: "competitors", "the company", "management"
        Returns False for: "Merck", "Albin Corveau", "SEC", "New York"
        """
        text_stripped = text.strip()
        if not text_stripped:
            return True
        if text_stripped.lower() in self._common_nouns:
            return True
        # No capitalized content word → common noun
        words = text_stripped.split()
        has_proper = any(
            len(w) >= 2 and w[0].isupper() and w.lower() not in self._title_words
            for w in words
        )
        return not has_proper

    def is_type_descriptor(self, text: str, entity_type: str) -> bool:
        """Check if text is a type-specific descriptor rather than a named entity.

        For PERSON: Returns True for "Executive Vice President", "CEO", "Dr."
        For ORGANIZATION: Returns True for "Division", "Corp", "Inc"

        Uses type-scoped anchors from bundle's entity_constraints.types.
        Returns False if the given entity_type has no keywords configured.
        """
        type_cats = self._type_keywords.get(entity_type.upper())
        if not type_cats:
            return False
        # Gather all anchor tokens for this type
        all_kw = frozenset()
        for cat_words in type_cats.values():
            all_kw = all_kw | cat_words
        if not all_kw:
            return False

        words = text.lower().strip().split()
        if not words:
            return False
        # Must have at least one type keyword
        has_type_word = any(w in all_kw for w in words)
        if not has_type_word:
            return False
        # Must NOT contain a word that looks like a proper name (not in keywords)
        # "President Halvard" has "Halvard" which is not a keyword → False
        non_kw_proper = any(
            w[0:1].isupper() and w.lower() not in all_kw
            and w.lower() not in self._title_words
            for w in text.strip().split()  # Use original case
        )
        return not non_kw_proper

    # .6: Filler words for compositional stoplist matching.
    # These are pronouns, articles, and prepositions that can appear alongside
    # stoplisted domain terms without contributing entity identity.
    _STOPLIST_FILLER = frozenset({
        "the", "a", "an", "of", "for", "in", "at", "by", "to", "and", "or",
        "our", "their", "its", "his", "her", "my", "your", "we", "us",
        "he", "she", "him", "them", "they", "it", "i", "me", "you",
    })

    def _get_scoped_stoplist(self, entity_type: str) -> tuple:
        """Get merged stoplist + multi-word phrases for entity_type and its ancestors."""
        merged_stops: set = set()
        merged_multi: list = []
        # Walk up the type hierarchy: entity_type → parent → grandparent → ...
        current = entity_type.upper()
        visited: set = set()
        while current and current not in visited:
            visited.add(current)
            if current in self._entity_stoplist_by_type:
                merged_stops |= self._entity_stoplist_by_type[current]
            if current in self._multi_word_stoplist_by_type:
                merged_multi.extend(self._multi_word_stoplist_by_type[current])
            etype_obj = self.types.get(current)
            current = etype_obj.parent_type.upper() if (etype_obj and etype_obj.parent_type) else None
        return frozenset(merged_stops), merged_multi

    def is_stoplisted(self, text: str, entity_type: Optional[str] = None) -> bool:
        """Check if text matches the bundle's entity_stoplist.

        Args:
            text: The entity text to check.
            entity_type: Optional entity type for scoped checking. When provided
                         and per-type stoplists are available, only checks stoplists
                         for this type and its ancestors ().

        Supports two levels of compositional matching:

        1. Single-word: a phrase is stoplisted if ALL its words are either
           (a) in the entity_stoplist, (b) personal pronouns, or (c) function
           words — AND at least one word is a stoplist term.

        2. Multi-word sliding window: a phrase is stoplisted if a multi-word
           stoplist entry appears as a contiguous sub-sequence AND all
           remaining words are filler.

        Examples (if "company" is in stoplist):
          "Company" → True (direct match)
          "Our Company" → True ("our" is filler, "company" is stoplist)
          "The Company" → True ("the" is filler, "company" is stoplist)
          "Johnson & Johnson" → False ("johnson" is not filler or stoplist)

        Examples (if "executive offices" is in stoplist):
          "executive offices" → True (direct match)
          "our executive offices" → True (sliding window + filler remainder)
          "principal executive offices" → False ("principal" not filler)
        """
        #  Strip possessives before matching (Company's → Company)
        text_clean = re.sub(r"[\u2019']s\b", "", text)
        text_lower = text_clean.lower().strip()
        if not text_lower:
            return False

        # Select scoped or flat stoplist
        if entity_type and self._entity_stoplist_by_type:
            stoplist, multi_word = self._get_scoped_stoplist(entity_type)
        else:
            stoplist = self._entity_stoplist
            multi_word = self._multi_word_stoplist

        if self._matches_stoplist(text_lower, stoplist, multi_word):
            return True

        # The SCOPE rule, opt-in.
        #
        # The scoped lookup above only ever consults the stoplists of the type
        # the typer ALREADY assigned, plus its ancestors. A junk surface whose
        # token is on the COMPANY stoplist but which the typer put in
        # ORGANIZATION (the parent) or in a sibling subtype is not suppressed —
        # suppression is conditional on the typer having already made the right
        # call about a span the stoplist exists to say is not an entity at all.
        #
        # That narrowing is DELIBERATE and stays the default (see the
        # ``stoplist_scope`` argument docs), because widening it silently would
        # change suppression on every fleet bundle at once. Where an author
        # wants the stronger claim — "this surface is not an entity, under any
        # type" — ``entity_constraints.entity_stoplist_scope: union`` opts in,
        # and the union is the flat ``entity_stoplist``, which the schema
        # normalizers already build by extending it with every type- and
        # subtype-level list (cli/pattern_loaders.py). Default off ⇒
        # byte-identical.
        if (
            self._stoplist_scope == self.STOPLIST_SCOPE_UNION
            and entity_type
            and self._entity_stoplist_by_type
        ):
            return self._matches_stoplist(
                text_lower, self._entity_stoplist, self._multi_word_stoplist
            )

        return False

    def _matches_stoplist(
        self, text_lower: str, stoplist: frozenset, multi_word: list
    ) -> bool:
        """Run the three matching modes against one (stoplist, phrases) pair."""
        # Direct match (single term or exact phrase)
        if text_lower in stoplist:
            return True

        # Compositional match: every word is stoplist/filler, at least one is stoplist
        words = text_lower.split()
        has_stoplist_word = False
        all_known = True
        for word in words:
            if word in stoplist:
                has_stoplist_word = True
            elif word in self._STOPLIST_FILLER:
                pass  # Filler word, OK
            else:
                all_known = False
                break
        if all_known and has_stoplist_word:
            return True

        # Multi-word phrase sliding-window check: for each multi-word stoplist
        # phrase, check if its words appear as a contiguous sub-sequence in the
        # input. If all non-covered words are filler, the text is stoplisted.
        for phrase_words in multi_word:
            phrase_len = len(phrase_words)
            for i in range(len(words) - phrase_len + 1):
                if words[i:i + phrase_len] == phrase_words:
                    remaining = words[:i] + words[i + phrase_len:]
                    if all(w in self._STOPLIST_FILLER for w in remaining):
                        return True

        return False

    def get_rejects(self, entity_type: str) -> frozenset:
        """Return merged reject tokens for entity_type.

        Checks both the exact type and its parent type (inheritance).
        E.g., EXECUTIVE inherits PERSON rejects.
        """
        rejects = self._entity_type_rejects.get(entity_type.upper(), frozenset())
        # Check parent type (e.g., EXECUTIVE -> PERSON)
        etype_obj = self.types.get(entity_type.upper())
        if etype_obj and etype_obj.parent_type:
            parent_rejects = self._entity_type_rejects.get(
                etype_obj.parent_type.upper(), frozenset()
            )
            rejects = rejects | parent_rejects
        return rejects

    def specificity_rank(self, text: str, main_entity: str = "", entity_type: Optional[str] = None) -> int:
        """3-tier specificity ranking. Lower rank = more specific.

        Rank 1 (Proper Noun): Distinct named entity ("Merck", "Albin Corveau")
        Rank 2 (Segment): Main entity subdivision ("Globex Oncology Division")
        Rank 3 (Generic): Common noun phrase ("competitors", "the company")
                          Also includes type descriptors ("CEO", "Division")

        Ranking driven by bundle-provided type_keywords (Gen 2) —
        no domain constants in the engine. Without config, non-common-nouns
        are all rank 1 (backward compatible).
        """
        if self.is_common_noun(text):
            return 3
        # Check type-scoped descriptors
        if entity_type:
            if self.is_type_descriptor(text, entity_type):
                return 3
        else:
            for etype in self._type_keywords:
                if self.is_type_descriptor(text, etype):
                    return 3
        # Check ORGANIZATION anchors for segment detection (Rank 2)
        text_lower = text.lower()
        org_cats = self._type_keywords.get("ORGANIZATION", {})
        org_anchors = org_cats.get("anchors", frozenset())
        if org_anchors:
            words = text_lower.split()
            if any(w in org_anchors for w in words):
                return 2
        # Check main entity prefix: "Globex Ignite" when main_entity="Globex Pharma Inc."
        if main_entity:
            main_words = main_entity.split()
            main_first = main_words[0].lower() if main_words else ""
            if main_first and len(main_first) > 2 and text_lower.startswith(main_first):
                import re
                main_norm = re.sub(r"\s+", " ", main_entity.lower().strip())
                text_norm = re.sub(r"\s+", " ", text_lower.strip())
                if text_norm != main_norm:
                    return 2
        return 1

    def is_compatible(self, actual: str, expected: str) -> bool:
        """
        Check if actual type is compatible with expected (via inheritance).

        Type A is compatible with type B if:
        - A == B (exact match)
        - A is a descendant of B (A inherits from B at any depth)

        This enables relationships like:
        - "leads" expects PERSON -> ORGANIZATION
        - EXECUTIVE (parent=PERSON) satisfies the PERSON constraint

         Walks full parent chain instead of single parent level.

        Args:
            actual: The actual entity type name
            expected: The expected/required type name

        Returns:
            True if actual is compatible with expected
        """
        if actual == expected:
            return True

        # Walk the full parent chain from actual up to root
        current = actual
        seen = set()
        while current in self.types:
            et = self.types[current]
            if not et.parent_type or et.parent_type in seen:
                break
            seen.add(current)
            if et.parent_type == expected:
                return True
            current = et.parent_type

        return False

    def is_assignable_from(self, expected: str, actual: str, soft_constraint: bool = False) -> bool:
        """Check if actual type can satisfy an expected type constraint.

         Supports both covariance and contravariance for type constraints.

        Covariance (always enabled):
            actual is a subtype of expected → allowed.
            e.g., EXECUTIVE satisfies PERSON constraint.

        Contravariance (only when soft_constraint=True):
            expected is a subtype of actual → allowed.
            e.g., LOCATION (actual) satisfies MARKET (expected) constraint because
            MARKET is a valid specialization of LOCATION.

        soft_constraint is NOT True by default. It should be
        enabled per-relationship or per-bundle, not globally.

        Args:
            expected: The type required by the constraint
            actual: The actual entity type
            soft_constraint: If True, allow parent types to satisfy child constraints

        Returns:
            True if actual can satisfy the expected constraint
        """
        # Covariance: actual is-a expected (child satisfies parent)
        if self.is_compatible(actual, expected):
            return True

        # Contravariance: expected is-a actual (parent satisfies child when soft)
        if soft_constraint and self.is_compatible(expected, actual):
            return True

        return False

    def matches_any(
        self,
        actual_type: str,
        allowed_types: list,
        unknown_wildcard: bool = True,
    ) -> bool:
        """True iff ``actual_type`` satisfies ANY of ``allowed_types``.

        R8 consolidation: canonical
        home for the list-of-constraints type gate that
        ``heuristic_scorer._type_matches`` previously implemented inline. The
        inheritance check delegates to :meth:`is_compatible` (which already
        covers the exact-match case), so the verdict is byte-identical to the
        prior ``actual == allowed or is_compatible(actual, allowed)`` loop.

        The two non-inheritance semantics are preserved as flags / shape:

        * ``unknown_wildcard`` — ``UNKNOWN`` is a wildcard that always matches
          (conservative behaviour for untyped harvester entities).
        * an empty ``allowed_types`` matches everything (no constraint).
        """
        if unknown_wildcard and actual_type == "UNKNOWN":
            return True
        if not allowed_types:
            return True
        return any(self.is_compatible(actual_type, allowed) for allowed in allowed_types)

    @staticmethod
    def is_subtype_via(
        actual_type: str,
        target_type: str,
        parent_map: dict,
        max_hops: int = 8,
    ) -> bool:
        """True iff ``actual_type`` IS ``target_type`` or inherits from it,
        walking an EXTERNAL flat ``{subtype: parent}`` map.

        R8 consolidation: canonical
        home for the subtype check that
        ``relationship_rule._entity_matches_type`` previously implemented
        inline against ``bundle.entity_parent_types``.

        This is DELIBERATELY distinct from :meth:`is_compatible`, which walks
        the registry's own (alias-chained) parent hierarchy. The bundle's
        ``entity_parent_types`` is a flat leaf→parent map (e.g.
        ``COMPANY→ORG``) that does NOT chain through the registry's base-type
        aliases (``ORG→ORGANIZATION``). The two therefore give different
        verdicts for a (subtype, aliased-base) pair — e.g.
        ``is_compatible("COMPANY", "ORGANIZATION")`` is True but
        ``is_subtype_via("COMPANY", "ORGANIZATION", {"COMPANY": "ORG"})`` is
        False. Unifying the verdict would change relationship-rule gating, so
        the flat-map walk is preserved here as a named static method rather
        than silently folded into ``is_compatible``. ``max_hops`` caps the
        walk to defend against accidentally-cyclic bundle config.
        """
        if not actual_type:
            return False
        if actual_type == target_type:
            return True
        seen: set = set()
        cur = actual_type
        for _ in range(max_hops):
            if cur is None or cur in seen:
                return False
            seen.add(cur)
            parent = parent_map.get(cur) if parent_map else None
            if parent == target_type:
                return True
            cur = parent
        return False

    def get_root_type(self, type_name: str) -> str:
        """Walk the parent chain to find the root (base) type.

        Returns the top-level ancestor (PERSON, ORGANIZATION, LOCATION, etc.)
        or the type itself if it has no parent or is unregistered.

        O(depth) where depth is typically 1-2 for our hierarchy.
        """
        current = type_name
        seen = set()
        while current in self.types:
            et = self.types[current]
            if not et.parent_type or et.parent_type in seen:
                return current
            seen.add(current)
            current = et.parent_type
        return current

    def get_compatible_types(self, base_type: str) -> List[str]:
        """
        Get all type names compatible with a base type.

        Returns the base type itself plus all its subtypes.

        Args:
            base_type: Name of the base type

        Returns:
            List of compatible type names
        """
        compatible = [base_type]
        for entity_type in self.types.values():
            if entity_type.parent_type == base_type:
                compatible.append(entity_type.name)
        return compatible

    def validate_relationship_types(
        self,
        source_type: str,
        target_type: str,
        allowed_source_types: List[str],
        allowed_target_types: List[str],
        soft_constraint: bool = False,
    ) -> bool:
        """
        Validate that source and target types satisfy relationship constraints.

         Added soft_constraint parameter to allow parent types to
        satisfy subtype constraints (contravariance).

        Args:
            source_type: Actual source entity type
            target_type: Actual target entity type
            allowed_source_types: List of allowed source types
            allowed_target_types: List of allowed target types
            soft_constraint: If True, allow parent types to satisfy child constraints

        Returns:
            True if both source and target are compatible
        """
        source_ok = any(
            self.is_assignable_from(allowed, source_type, soft_constraint=soft_constraint)
            for allowed in allowed_source_types
        )
        target_ok = any(
            self.is_assignable_from(allowed, target_type, soft_constraint=soft_constraint)
            for allowed in allowed_target_types
        )
        return source_ok and target_ok

    def to_dict(self) -> Dict[str, Any]:
        """Serialize registry to dictionary."""
        return {
            "types": {name: t.to_dict() for name, t in self.types.items()},
            "domains": self._domains,
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        generic_nouns: Optional[frozenset] = None,
        function_words: Optional[frozenset] = None,
    ) -> "TypeRegistry":
        """Deserialize registry from dictionary.

        ``generic_nouns`` / ``function_words`` carry the bundle-sourced
        lexical primitives. ``type_registry.json`` does
        not serialize them, so the caller supplies them from the bundle
        (``bundle.generic_nouns`` / ``bundle.function_words``).
        """
        registry = cls(
            include_base_types=False,
            generic_nouns=generic_nouns,
            function_words=function_words,
        )

        # Register types in order (base types first)
        type_data = data.get("types", {})

        # First pass: base types
        for name, t_dict in type_data.items():
            if t_dict.get("parent_type") is None:
                registry.register(EntityType(
                    name=t_dict["name"],
                    semantic_definition=t_dict["semantic_definition"],
                    parent_type=None,
                    domain=t_dict.get("domain"),
                    threshold=t_dict.get("threshold", 0.80),
                    version=t_dict.get("version", "v1.0.0"),
                    color=t_dict.get("color"),
                ))

        # Second pass: domain types
        for name, t_dict in type_data.items():
            if t_dict.get("parent_type") is not None:
                registry.register(EntityType(
                    name=t_dict["name"],
                    semantic_definition=t_dict["semantic_definition"],
                    parent_type=t_dict["parent_type"],
                    domain=t_dict.get("domain"),
                    threshold=t_dict.get("threshold", 0.80),
                    version=t_dict.get("version", "v1.0.0"),
                    color=t_dict.get("color"),
                ))

        return registry

    def __repr__(self) -> str:
        base_count = len(self.get_base_types())
        domain_count = len(self._domains)
        total = len(self.types)
        return f"TypeRegistry({total} types, {base_count} base, {domain_count} domains)"


# --- Module-level utilities for YAML-based type resolution ---


class TypeCollisionError(ValueError):
    """Raised when a flat type name resolves to multiple paths in the hierarchy.

     Ambiguous flat names must raise an error
    rather than silently picking one path.
    """
    pass


def resolve_flat_type_to_path(yaml_data: dict, flat_name: str) -> str | None:
    """Resolve a flat type name to its hierarchical 'BASE -> SUBTYPE' path.

     Moved from mutations.py to type_registry.

    HITL feedback stores flat type names (e.g., 'COMPANY', 'BRANDED_PRODUCT')
    but the bundle YAML uses a hierarchy (ORGANIZATION.subtypes.COMPANY).
    This function bridges the gap.

    Supports arbitrarily deep hierarchies (3+ levels) via recursive scan.

    Raises:
        TypeCollisionError: If flat_name exists in multiple branches of the
            hierarchy. Ambiguous names must not be
            resolved silently.

    Returns:
        'BASE -> SUBTYPE' string if flat_name is a subtype,
        flat_name itself if it's a base type,
        None if not found anywhere in the hierarchy.
    """
    types = yaml_data.get("types", {})

    # Check if it's a base type directly
    if flat_name in types:
        return flat_name

    # Scan all subtypes recursively, collecting all matches
    matches: list[str] = []

    def _scan_subtypes(node: dict, path_parts: list[str]) -> None:
        """Recursively scan subtypes building path."""
        if not isinstance(node, dict):
            return
        subtypes = node.get("subtypes", {})
        for subtype_name, subtype_data in subtypes.items():
            current_path = path_parts + [subtype_name]
            if subtype_name == flat_name:
                matches.append(" -> ".join(current_path))
            # Recurse into deeper levels
            if isinstance(subtype_data, dict):
                _scan_subtypes(subtype_data, current_path)

    for base_type_name, base_type_data in types.items():
        if isinstance(base_type_data, dict):
            _scan_subtypes(base_type_data, [base_type_name])

    if len(matches) == 0:
        return None
    if len(matches) == 1:
        return matches[0]

    # Multiple matches — collision
    raise TypeCollisionError(
        f"Flat type name '{flat_name}' resolves to multiple paths: {matches}. "
        f"Provide the full hierarchical path to disambiguate."
    )
