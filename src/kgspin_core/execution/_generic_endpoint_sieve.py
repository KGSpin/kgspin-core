"""Lever 2 — the generic-endpoint RELATIONSHIP-ADMISSION sieve
(precision lever 2).

Governing: the precision-diagnosis report
§2.2 (``R4_GENERIC``: 245/640 fact instances,
**71 sole-failure**) and §4.1 lever 2.

WHAT THIS IS NOT
----------------
It is **not an entity stoplist.** The diagnosis is explicit that a bundle
stoplist cannot express this lever: the very same surface must keep surviving
as an ENTITY while being refused as a RELATIONSHIP ENDPOINT. ``GPU`` is a
legitimate node; ``GPU —builds_on→ Latency`` is not a fact. So this module
exposes exactly one decision function, it takes a relationship's two
endpoints, and it is called only from relationship-emission seams (pinned by
``tests/architecture/test_precision_lever_call_sites_20260808.py``).

THE GATE SHAPE
--------------
A bare reject-list overkills — the diagnosis says so in the lever's risk
column: ``GPU``/``LLM`` are legitimately the endpoints of SOME true facts.
The gate is therefore **type-pair-and-confidence gated**. Arming is narrowed
by ``policy.refuse_type_pairs`` (empty ⇒ every pair armed); inside an armed
cell a generic endpoint is admitted when a spare fires:

1. **elevated confidence** — the relationship's confidence clears
   ``policy.survive_if_confidence_at_least``; or
2. **a non-generic partner** — the other endpoint is not generic, and
   ``policy.partner_non_generic_rescues`` is on. It defaults **off**, on the
   a consumer's population evidence (see the CONFIG note below).

``policy.refuse_when_both_endpoints_generic`` (default on) is the
both-generic arm on its own, so a bundle can keep the diagnosis' densest cell
(``COMMERCIAL_OFFERING → COMMERCIAL_OFFERING``, 338/640 of arXiv facts) closed
while re-opening the partner rescue.

GENERICNESS (deliberately conservative, mirroring the diagnosis instrument)
--------------------------------------------------------------------------
``R4_GENERIC`` "fires only when EVERY content token is generic — ``A100 GPUs``
keeps its model designator and is spared" (§1.4). Reproduced here:

* function words are dropped before the test (they are not content tokens);
* a token carrying a digit is NEVER generic — that is what spares ``A100``,
  ``H100``, ``GPT-4``;
* every remaining content token must be in the bundle's generic lexicon,
  matched case-insensitively with a light plural fold (``GPUs`` → ``gpu``);
* a surface with no content tokens is not generic (that shape is R2's lever,
  not this one).

CONFIG — ``entity_constraints.precision_pass.generic_endpoint_sieve``
---------------------------------------------------------------------
Shape adopted from a consumer's schema proposal, §3.

``enabled``                              bool, default False (⇒ byte-identical parity)
``scope``                                str, must be ``relationship_endpoints_only``;
                                         any other value FAILS LOUD (see below)
``generic_noun_lexicon``                 list[str] — bundle CONTENT
``policy.fire_when_all_content_tokens_generic``  bool, default True — the §1.4 conservative
                                         reading; ``false`` fires when ANY content token is generic
``policy.refuse_type_pairs``             list[[str, str]] — cells the sieve is armed on;
                                         ``"SUBJ->OBJ"`` strings also accepted, ``*`` wildcards
                                         either side; empty ⇒ all pairs armed
``policy.refuse_when_both_endpoints_generic``  bool, default True
``policy.survive_if_confidence_at_least``      float, default 1.01 (⇒ unreachable ⇒ no spare)
``policy.partner_non_generic_rescues``   bool, **default False** — see below
``policy.entity_admission_unaffected``   bool, must be ``true``; ``false`` FAILS LOUD

``partner_non_generic_rescues`` defaults **False**, adopted from the
proposal's ask 2 over core's own first cut. A consumer evaluated the partner
clause against the diagnosis population and found it spares exactly the wrong
facts — ``Company X —offers→ LLM``, ``Product Y —builds_on→ GPU`` and
``Company X —offers→ Latency`` all have a named partner and all are
adjudicated FALSE. Evidence beats core's prior, and the dial remains for a
bundle that wants the softer policy.

Two keys are DECLARATIONS, not dials: ``scope`` and
``entity_admission_unaffected`` assert the property the sprint plan calls
non-negotiable. Core does not implement the opposite of either, so rather than
accept them silently and ignore them, :func:`policy_from_bundle` raises on a
value that claims core behaves in a way it does not
(:class:`GenericEndpointScopeError`).

``policy.gazetteer_override`` is REMOVED with the gazetteer (record
``docs/refactor/unserved-keys/gazetteer.md``).

Core ships the mechanism and the schema; the consumer's bundle
ships the lexicon and the policy values. No domain content lives here.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# CONFIG HOME — MOVED (row F1).
#
# The legacy home was ``entity_constraints.precision_pass.<block>``, a LEGACY
# legacy-bundle key path. On the v6.3 flow engine ``NativeBundle.__getattr__``
# RAISES, so that read took its ``{}`` default on every native run: this lever —
# built, measured and reviewed on 2026-08-08 — was inert on the engine we ship,
# silently, for a month. The read is now PER PREDICATE, off
# ``relationships.<REL>.precision``, and the legacy read is DELETED rather than
# kept as a fallback. Two homes answering on different paths is exactly what
# made a working lever look like one nobody had turned on.
#
# `predicate=None` reads an unarmed block, which is what a caller with no
# predicate in hand must get: this is an EDGE lever, and an edge always has one.
# ---------------------------------------------------------------------------
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence, Tuple

from ._native_precision import edge_precision_block as _precision_block

#: C0b candidate-trace reason code for a sieve refusal.
GENERIC_ENDPOINT_REASON = "generic_endpoint"

#: Confidence floor default. >1.0 on purpose: an absent/unset floor must never
#: silently spare, and no confidence ever clears it, so the ONLY spare in the
#: default policy is the non-generic partner.
DEFAULT_CONFIDENCE_FLOOR = 1.01

#: Wildcard accepted on either side of a ``refuse_type_pairs`` entry.
TYPE_PAIR_WILDCARD = "*"

#: The only ``scope`` this sieve implements.
REQUIRED_SCOPE = "relationship_endpoints_only"

#: The block name inside ``entity_constraints.precision_pass``.
BLOCK = "generic_endpoint_sieve"


class GenericEndpointScopeError(ValueError):
    """The bundle declared a scope/guarantee this sieve does not implement."""


_PAIR_SEPARATORS = ("->", "→", "|")
_TOKEN_SPLIT_RE = re.compile(r"[^0-9A-Za-z\-']+")


@dataclass(frozen=True)
class GenericEndpointPolicy:
    """The compiled, immutable form of the bundle's lever-2 config."""

    enabled: bool = False
    lexicon: frozenset = frozenset()
    function_words: frozenset = frozenset()
    #: Empty ⇒ every type pair is armed, unless ``type_pairs_declared``.
    type_pairs: tuple = ()
    #: The bundle declared ``refuse_type_pairs`` entries; when none of them parsed, no cell is armed (a malformed
    #: list never widens to every pair).
    type_pairs_declared: bool = False
    confidence_floor: float = DEFAULT_CONFIDENCE_FLOOR
    #: Adopted default OFF — schema-proposal ask 2, on population
    #: evidence that the partner clause spares adjudicated-FALSE facts.
    partner_non_generic_rescues: bool = False
    refuse_when_both_endpoints_generic: bool = True
    fire_when_all_content_tokens_generic: bool = True

    def arms(self, subject_type: Optional[str], object_type: Optional[str]) -> bool:
        """Is the sieve armed on this ``(subject_type, object_type)`` cell?"""
        if not self.type_pairs:
            return not self.type_pairs_declared
        subj = (subject_type or "").strip().upper()
        obj = (object_type or "").strip().upper()
        for pair_subj, pair_obj in self.type_pairs:
            subj_ok = pair_subj == TYPE_PAIR_WILDCARD or pair_subj == subj
            obj_ok = pair_obj == TYPE_PAIR_WILDCARD or pair_obj == obj
            if subj_ok and obj_ok:
                return True
        return False


@dataclass(frozen=True)
class SieveVerdict:
    """The sieve's answer. ``admitted`` is the only field a seam must honor."""

    admitted: bool
    #: Machine-readable why: ``admitted`` / ``spared_*`` / ``generic_endpoint``.
    reason: str = "admitted"
    subject_generic: bool = False
    object_generic: bool = False
    #: The LEXICON TOKENS that made an endpoint generic, sorted. Contract 1.3's
    #: ``value_used`` must name what the lever actually read, and "the generic
    #: sieve refused it" is not that — with a domain-supplied lexicon the useful
    #: question is always WHICH entry fired, because that is the one tuning can
    #: act on. Empty on every admitting verdict.
    matched_tokens: Tuple[str, ...] = ()

    def __bool__(self) -> bool:  # pragma: no cover - ergonomic sugar
        return self.admitted


ADMITTED = SieveVerdict(True)


# ---------------------------------------------------------------------------
# Config plumbing
# ---------------------------------------------------------------------------


# NOTE — the ``entity_constraints`` → ``precision_pass`` chain is written out
# inline in every function that reads a flag, rather than factored into a
# ``_precision_pass(bundle)`` helper. That is not style: the bundle-flag
# registry generator's taint tracker is INTRA-function, so a factored accessor
# makes every one of these keys invisible to
# ``docs/architecture/contracts/bundle-flag-read-sites.json`` — the precise
# "carried but not visible in the contract" failure the wave-3 contract exists
# to kill. ``_symmetric_self_loop`` sets the same precedent.
#
# NOTE on nesting: the adopted schema is a BLOCK
# (``precision_pass.generic_endpoint_sieve``), and the taint does not survive a
# second ``.get`` hop, so the registry records the BLOCK key and not each
# sub-key. The sub-keys are declared in
# ``_bundle_read_declarations.CONSUMPTION_ANNOTATIONS`` so the contract states
# the limit rather than hiding it.


def generic_endpoint_sieve_enabled(bundle: Any, predicate: Optional[str] = None) -> bool:
    """The lever-2 master gate — absent ⇒ OFF ⇒ byte-identical parity."""
    return bool(_precision_block(bundle, predicate, "generic_endpoint_sieve").get("enabled", False))


def _parse_type_pairs(raw: Any) -> tuple:
    """``["COMMERCIAL_OFFERING->COMMERCIAL_OFFERING"]`` → ``(("…","…"),)``.

    Accepts ``"A->B"`` (or ``A→B`` / ``A|B``) strings and 2-element
    sequences. Entries that parse to neither are dropped rather than raising:
    a malformed policy line must not take the pipeline down, and the
    drop is visible because the cell simply stays unarmed.
    """
    if not raw or isinstance(raw, (str, bytes)):
        # A bare string is ambiguous (one pair or one type?) — refuse it.
        raw = [raw] if isinstance(raw, str) and raw else []
    pairs: list = []
    for entry in raw:
        if isinstance(entry, str):
            for sep in _PAIR_SEPARATORS:
                if sep in entry:
                    left, _, right = entry.partition(sep)
                    pairs.append((left.strip().upper(), right.strip().upper()))
                    break
            continue
        if isinstance(entry, Sequence) and len(entry) == 2:
            left, right = entry
            pairs.append((str(left).strip().upper(), str(right).strip().upper()))
    return tuple(pairs)


def _as_frozenset(raw: Any) -> frozenset:
    if not raw:
        return frozenset()
    if isinstance(raw, (str, bytes)):
        return frozenset()
    return frozenset(str(item).strip().lower() for item in raw if str(item).strip())


def _as_float(raw: Any, default: float) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _bool(block: dict, key: str, default: bool) -> bool:
    value = block.get(key, default)
    return default if value is None else bool(value)


def policy_from_bundle(bundle: Any, predicate: Optional[str] = None) -> GenericEndpointPolicy:
    """Build the lever-2 policy from ``precision_pass.generic_endpoint_sieve``.

    ``function_words`` comes from the language-universal
    ``linguistic_common`` primitive already on the bundle, not from a new
    key: "which words are not content" is a property of English, not of the
    domain. A bundle whose ``linguistic_common`` is absent degrades to an
    empty function-word set (every token is then a content token), which is
    the conservative direction — more tokens must be generic to condemn.

    Raises :class:`GenericEndpointScopeError` when the bundle declares a
    ``scope`` or an ``entity_admission_unaffected`` value core does not
    implement. Accepting such a declaration silently would let a bundle
    believe core does something it does not.
    """
    block = dict(_precision_block(bundle, predicate, "generic_endpoint_sieve"))
    if not isinstance(block, dict):
        block = {}
    policy_block = block.get("policy") or {}
    if not isinstance(policy_block, dict):
        policy_block = {}

    scope = block.get("scope", REQUIRED_SCOPE)
    if scope is not None and str(scope).strip() != REQUIRED_SCOPE:
        raise GenericEndpointScopeError(
            f"precision_pass.generic_endpoint_sieve.scope is {scope!r}; core "
            f"implements only {REQUIRED_SCOPE!r}. This sieve refuses a "
            "RELATIONSHIP ENDPOINT and never touches entity admission — a "
            "bundle asking for anything else would be silently disappointed."
        )
    if "entity_admission_unaffected" in policy_block and not _bool(
        policy_block, "entity_admission_unaffected", True
    ):
        raise GenericEndpointScopeError(
            "precision_pass.generic_endpoint_sieve.policy."
            "entity_admission_unaffected is false, but core's sieve cannot "
            "affect entity admission — it is wired only into the two "
            "relationship-emission seams."
        )

    # MAP (vocabulary row; intent record
    # docs/refactor/unserved-keys/function_words.md). The legacy
    # `function_words` key is gone: the served home is the pack block
    # `identity.linguistic_pack.vocabulary.function_words`, which the artifact
    # of record INLINES — so the sieve now recognises a generic endpoint by its
    # determiner/preposition shape on v6.3, where the legacy read left it blind.
    # A bundle without a pack (a consumer double) yields the empty
    # set: absent = the old behaviour.
    # FLEET-ADR-114: through the list-field view; an absent field on a declared-shape bundle is refused by name
    function_words = frozenset(bundle.lists.require("function_words", reader="generic_endpoint_sieve") or ())
    return GenericEndpointPolicy(
        enabled=bool(block.get("enabled", False)),
        lexicon=_as_frozenset(block.get("generic_noun_lexicon")),
        function_words=frozenset(str(w).lower() for w in function_words),
        type_pairs=_parse_type_pairs(policy_block.get("refuse_type_pairs")),
        type_pairs_declared=bool(policy_block.get("refuse_type_pairs")),
        confidence_floor=_as_float(
            policy_block.get("survive_if_confidence_at_least"),
            DEFAULT_CONFIDENCE_FLOOR,
        ),
        partner_non_generic_rescues=_bool(
            policy_block, "partner_non_generic_rescues", False
        ),
        refuse_when_both_endpoints_generic=_bool(
            policy_block, "refuse_when_both_endpoints_generic", True
        ),
        fire_when_all_content_tokens_generic=_bool(
            policy_block, "fire_when_all_content_tokens_generic", True
        ),
    )


# ---------------------------------------------------------------------------
# Genericness
# ---------------------------------------------------------------------------


def _content_tokens(surface: str, function_words: Iterable[str]) -> list:
    stop = set(function_words)
    tokens = [t for t in _TOKEN_SPLIT_RE.split(surface or "") if t]
    return [t for t in tokens if t.lower() not in stop]


def _token_is_generic(token: str, lexicon: frozenset) -> bool:
    """One token's genericness, with the digit guard and the plural fold."""
    if any(ch.isdigit() for ch in token):
        # A model designator (``A100``, ``GPT-4``, ``H200``) is never generic.
        return False
    low = token.lower()
    if low in lexicon:
        return True
    # Light plural fold so the bundle lexicon need not carry both forms.
    if low.endswith("es") and low[:-2] in lexicon:
        return True
    if low.endswith("s") and low[:-1] in lexicon:
        return True
    return False


def generic_tokens(
    surface: str,
    lexicon: frozenset,
    function_words: Iterable[str] = (),
) -> Tuple[str, ...]:
    """The content tokens of ``surface`` that are in the lexicon, as written.

    The ledger's ``value_used``. Returns the DOCUMENT's spelling (``GPUs``),
    not the lexicon's fold (``gpu``), because an operator reading the ledger is
    looking at the document — and the fold is the mechanism's business.
    """
    if not lexicon:
        return ()
    return tuple(t for t in _content_tokens(surface, function_words)
                 if _token_is_generic(t, lexicon))


def is_generic_surface(
    surface: str,
    lexicon: frozenset,
    function_words: Iterable[str] = (),
    *,
    require_all_content_tokens: bool = True,
) -> bool:
    """True iff the content tokens of ``surface`` are generic nouns.

    Conservative by construction (diagnosis §1.4) under the default: one
    non-generic content token spares the whole surface, and a digit-bearing
    token is always non-generic. A surface with no content tokens returns
    False — that shape belongs to lever 4's stopword stoplist, not here.

    ``require_all_content_tokens=False`` is the bundle's
    ``policy.fire_when_all_content_tokens_generic: false`` — ANY generic
    content token then makes the surface generic. Strictly more aggressive,
    and off by default.
    """
    if not lexicon:
        return False
    tokens = _content_tokens(surface, function_words)
    if not tokens:
        return False
    predicate = all if require_all_content_tokens else any
    return predicate(_token_is_generic(t, lexicon) for t in tokens)


# ---------------------------------------------------------------------------
# The admission decision
# ---------------------------------------------------------------------------


def admit_relationship(
    *,
    subject_text: str,
    object_text: str,
    subject_type: Optional[str],
    object_type: Optional[str],
    confidence: float,
    policy: GenericEndpointPolicy,
) -> SieveVerdict:
    """Admit or refuse a relationship on generic-endpoint grounds.

    Returns :data:`ADMITTED` unchanged whenever the sieve is off, unarmed on
    this type pair, or finds no generic endpoint — so a caller that always
    consults it is byte-identical to one that never did while the flag is
    off.
    """
    if not policy.enabled or not policy.lexicon:
        return ADMITTED

    require_all = policy.fire_when_all_content_tokens_generic
    subj_generic = is_generic_surface(
        subject_text, policy.lexicon, policy.function_words,
        require_all_content_tokens=require_all,
    )
    obj_generic = is_generic_surface(
        object_text, policy.lexicon, policy.function_words,
        require_all_content_tokens=require_all,
    )
    if not (subj_generic or obj_generic):
        return ADMITTED

    if not policy.arms(subject_type, object_type):
        return SieveVerdict(True, "spared_type_pair", subj_generic, obj_generic)

    both_generic = subj_generic and obj_generic

    # Spare 1 — elevated confidence.
    if _as_float(confidence, 0.0) >= policy.confidence_floor:
        return SieveVerdict(True, "spared_confidence", subj_generic, obj_generic)

    # Spare 2 — a non-generic partner carries the fact. OFF by default
    # (schema-proposal ask 2: the partner clause spares
    # adjudicated-FALSE facts on the diagnosis population).
    if policy.partner_non_generic_rescues and not both_generic:
        return SieveVerdict(
            True, "spared_nongeneric_partner", subj_generic, obj_generic
        )

    # A bundle can re-open the partner rescue while keeping the densest
    # both-generic cell closed — and, symmetrically, disarm the both-generic
    # arm on its own.
    if both_generic and not policy.refuse_when_both_endpoints_generic:
        return SieveVerdict(
            True, "spared_both_generic_disarmed", subj_generic, obj_generic
        )

    matched = tuple(sorted(set(
        generic_tokens(subject_text, policy.lexicon, policy.function_words)
        + generic_tokens(object_text, policy.lexicon, policy.function_words)
    )))
    return SieveVerdict(
        False, GENERIC_ENDPOINT_REASON, subj_generic, obj_generic, matched
    )


__all__ = [
    "ADMITTED",
    "BLOCK",
    "DEFAULT_CONFIDENCE_FLOOR",
    "GENERIC_ENDPOINT_REASON",
    "REQUIRED_SCOPE",
    "GenericEndpointPolicy",
    "GenericEndpointScopeError",
    "SieveVerdict",
    "TYPE_PAIR_WILDCARD",
    "admit_relationship",
    "generic_endpoint_sieve_enabled",
    "generic_tokens",
    "is_generic_surface",
    "policy_from_bundle",
]
