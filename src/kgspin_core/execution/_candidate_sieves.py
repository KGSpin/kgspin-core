"""F4 — the candidate-cleaning sieve MECHANISMS. Pure, and vocabulary-free.

row **F4**. The roster and its provenance
live in :mod:`kgspin_core.capabilities.sieves`; this module is the five rules
themselves, and the discipline it keeps is the one
:mod:`kgspin_core.execution._precision_levers` wrote down: *the mechanism
modules stay pure and independently testable; one module owns the ORDER and the
gating, and every seam calls it.* Here the order is the flow's own
``policy.sieves`` list, which is the point of re-homing them to a pipeline
capability at all.

WHAT "PURE" MEANS HERE, PRECISELY
----------------------------------
Every function below takes the surface (and, for one rule, the sentence start
it sits at) plus the VOCABULARY IT NEEDS, and returns a verdict. Nothing reads a
bundle, a flow or a global. Two consequences, both deliberate:

* the engine carries **no vocabulary**. Not one determiner, not one function
  word. Which words those are is a fact about a LANGUAGE, and SPEC §D judgement
  2 routes that class to pack governance — so a rule whose list the artifact
  does not carry cannot run, and :class:`SieveVerdict` has a state that says
  exactly that (``unavailable``) rather than a ``False`` that reads as "clean";
* the rules are testable without constructing a run. The planted-literal test
  (``tests/architecture/test_feature_parity_no_domain_literals.py``) can scan
  this module for tokens and find none, which is the domain-literal bar for
  every rule here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from kgspin_core.capabilities.sieves import SIEVES, assert_sieve

__all__ = ["SieveVerdict", "run_sieve", "REFUSED", "PASSED", "UNAVAILABLE"]

#: A candidate the rule condemns.
REFUSED = "refused"
#: A candidate the rule examined and let through.
PASSED = "passed"
#: The rule could not be evaluated because the vocabulary it needs is not in
#: the artifact's linguistic pack. NOT ``PASSED``: a rule that could not run is
#: not evidence of a clean candidate, and the two must never read the same.
UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class SieveVerdict:
    """What one sieve decided about one candidate surface."""

    sieve: str
    state: str
    reason: str
    #: The pack block a rule needed and did not get. Set only on
    #: ``UNAVAILABLE``, and carried so the ledger can name it — a pack gap that
    #: is not named is a pack gap nobody requests.
    missing_pack_block: Optional[str] = None
    #: The vocabulary member that matched, when one did. This is the ARTIFACT's
    #: token (a determiner from the pack), never the document's text — see the
    #: data classification in `provenance.ledger_contract`.
    matched_token: Optional[str] = None

    @property
    def refused(self) -> bool:
        return self.state == REFUSED


#: Word characters for the leading-token read. Not a vocabulary: a token
#: boundary is orthography, and the rule that "the" in "the Company" is a
#: separate token holds in every domain a consumer might bring.
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

#: The span band ``span_shape`` enforces, as ONE pair of numbers with the
#: legacy site they come from. Two characters is below any real name; eighty is
#: above any name and inside every clause. They are SHAPE constants, not
#: domain values — a name is not longer in finance than in medicine — which is
#: why they are here and not in a bundle.
#: Legacy: execution/entity_filters.looks_like_proper_noun (`len < 2 or > 80`).
_SPAN_MIN_CHARS = 2
_SPAN_MAX_CHARS = 80

#: XBRL element names are ``CamelCase`` runs of three or more capitalised
#: segments with no spaces. Orthography again, and the pattern is the legacy
#: recogniser's. THE SHAPE ALONE IS NOT THE EVIDENCE: a brand name in prose has
#: it too ("AcmeScanFx"), and a product name was refused for it. The rule refuses a surface of this
#: shape only when the document itself writes it as an XBRL concept — see
#: :data:`XBRL_PREFIXED`.
_IXBRL = re.compile(r"^(?:[A-Z][a-z0-9]+){3,}$")

#: The iXBRL evidence the document carries, in the two forms an inline-XBRL
#: layer leaves in text: a concept written with its taxonomy prefix,
#: ``<prefix>:<Concept>`` (``xyz:AccruedLiabilitiesCurrent``, a filer's own
#: ``abc:SegmentMember``), and a concept named as the fragment of a taxonomy URI,
#: ``<scheme>://<path>#<Concept>`` (a hidden fact whose value is a concept, as an
#: extensible-list fact's is). The prefix and the URI are matched by orthography,
#: never by a list of taxonomies. The caller reads the set of concept names off
#: the document's text once (:func:`xbrl_concepts_in`).
XBRL_PREFIXED = re.compile(r"(?<![A-Za-z0-9_-])[a-z][a-z0-9-]*:([A-Z][A-Za-z0-9]+)")
XBRL_URI_FRAGMENT = re.compile(r"[a-z][a-z0-9+.-]*://[^\s#]+#([A-Z][A-Za-z0-9]+)")


def xbrl_concepts_in(text: str) -> frozenset:
    """Every concept name the document writes as an XBRL concept — with a taxonomy
    prefix, or as a taxonomy URI's fragment — the iXBRL evidence
    ``ixbrl_camelcase_residue`` needs. Empty for a document with none, which is
    every document whose ingest stripped its inline-XBRL layer."""
    text = text or ""
    return frozenset(m.group(1) for rx in (XBRL_PREFIXED, XBRL_URI_FRAGMENT) for m in rx.finditer(text))


def _tokens(surface: str) -> list:
    return _TOKEN.findall(surface or "")


def _lowered(vocabulary: Sequence[str]) -> frozenset:
    return frozenset(str(v).strip().lower() for v in (vocabulary or ()) if str(v).strip())


def run_sieve(
    name: str,
    *,
    surface: str,
    vocabulary: Sequence[str] = (),
    sentence_start: Optional[bool] = None,
    xbrl_concepts: Optional[frozenset] = None,
) -> SieveVerdict:
    """Evaluate ONE named sieve against one candidate surface.

    ``vocabulary`` is whatever the sieve's ``requires_pack_block`` names, read
    off the artifact by the caller. An empty list for a sieve that needs one is
    :data:`UNAVAILABLE`, never a pass.

    ``sentence_start`` is ``True``/``False`` when the caller knows whether the
    candidate opens a sentence, and ``None`` when it has no layout to ask —
    which makes ``sentence_initial_function_word`` unavailable for that reason
    instead of the vocabulary one, and the verdict says which.

    ``xbrl_concepts`` is the document's iXBRL evidence
    (:func:`xbrl_concepts_in`), read only by ``ixbrl_camelcase_residue``; ``None``
    or empty means the document carries none, and the rule then refuses nothing.
    """
    assert_sieve(name)
    spec = SIEVES[name]
    text = (surface or "").strip()
    block = spec.requires_pack_block
    if block and not vocabulary:
        return SieveVerdict(
            name, UNAVAILABLE,
            f"{name} needs the linguistic pack's {block!r} block and the "
            f"artifact carries none, so the rule could not be evaluated. This "
            f"is NOT a clean candidate: it is an unasked question. The block is "
            f"a language-universal list and belongs to pack governance (SPEC "
            f"§D judgement 2), never to an instance list in the engine.",
            missing_pack_block=block,
        )
    if name == "ixbrl_camelcase_residue":
        return _ixbrl_camelcase_residue(text, _lowered(vocabulary), sentence_start,
                                        xbrl_concepts or frozenset())
    return _RULES[name](text, _lowered(vocabulary), sentence_start)


# ---------------------------------------------------------------------------
# The five rules. Each returns REFUSED with the reason, or PASSED with why not.
# ---------------------------------------------------------------------------


def _zero_determiner(text: str, vocab: frozenset, _at_start) -> SieveVerdict:
    tokens = _tokens(text)
    if not tokens:
        return SieveVerdict("zero_determiner", PASSED, "no word tokens to judge")
    lead = tokens[0].lower()
    if lead in vocab:
        return SieveVerdict(
            "zero_determiner", REFUSED,
            f"the surface opens with the declared determiner {lead!r}: the "
            f"determiner belongs to the SENTENCE, not to the name, so this is "
            f"a noun phrase the document used rather than an entity it named",
            matched_token=lead,
        )
    return SieveVerdict("zero_determiner", PASSED,
                        f"leading token {lead!r} is not a declared determiner")


def _lowercase_multiword(text: str, _vocab: frozenset, _at_start) -> SieveVerdict:
    tokens = _tokens(text)
    if len(tokens) < 2:
        # Deliberate exemption, and it is a recall decision rather than an
        # oversight: a lowercase single token may be a ticker, a product code
        # or a stylised brand, and condemning those buys no precision.
        return SieveVerdict("lowercase_multiword", PASSED,
                            "single-token surface: exempt by construction")
    if text == text.lower():
        return SieveVerdict(
            "lowercase_multiword", REFUSED,
            f"every token of a {len(tokens)}-token surface is lower case; a "
            f"named entity is consistently capitalised, so this is a common "
            f"noun phrase the extractor happened to span",
        )
    return SieveVerdict("lowercase_multiword", PASSED, "the surface carries capitalisation")


def _span_shape(text: str, _vocab: frozenset, _at_start) -> SieveVerdict:
    n = len(text)
    if n < _SPAN_MIN_CHARS:
        return SieveVerdict(
            "span_shape", REFUSED,
            f"the surface is {n} character(s); below {_SPAN_MIN_CHARS} it is a "
            f"tokenizer artifact rather than a span of the document",
        )
    if n > _SPAN_MAX_CHARS:
        return SieveVerdict(
            "span_shape", REFUSED,
            f"the surface is {n} characters; above {_SPAN_MAX_CHARS} it is a "
            f"clause, and a clause bound into a relationship seat is the "
            f"generic-endpoint failure one step earlier",
        )
    return SieveVerdict("span_shape", PASSED,
                        f"{n} characters is inside the declared band")


def _sentence_initial_function_word(text: str, vocab: frozenset,
                                    at_start: Optional[bool]) -> SieveVerdict:
    if at_start is None:
        return SieveVerdict(
            "sentence_initial_function_word", UNAVAILABLE,
            "this rule needs to know whether the candidate opens a sentence "
            "and no layout_document was on the wire, so it could not be "
            "evaluated. Reporting it as a pass would claim the rule cleared a "
            "candidate it never looked at.",
        )
    tokens = _tokens(text)
    if len(tokens) != 1 or not at_start:
        return SieveVerdict(
            "sentence_initial_function_word", PASSED,
            f"{len(tokens)}-token surface, sentence_initial={at_start}: the "
            f"rule condemns a single function word capitalised BY POSITION",
        )
    lead = tokens[0].lower()
    if lead in vocab:
        return SieveVerdict(
            "sentence_initial_function_word", REFUSED,
            f"{lead!r} is a declared function word and opens its sentence, so "
            f"its capital is positional and carries no naming evidence",
            matched_token=lead,
        )
    return SieveVerdict("sentence_initial_function_word", PASSED,
                        f"{lead!r} is not a declared function word")


def _ixbrl_camelcase_residue(text: str, _vocab: frozenset, _at_start,
                             xbrl_concepts: frozenset = frozenset()) -> SieveVerdict:
    if not _IXBRL.match(text):
        return SieveVerdict("ixbrl_camelcase_residue", PASSED,
                            "not an XBRL element-name shape")
    if text in xbrl_concepts:
        return SieveVerdict(
            "ixbrl_camelcase_residue", REFUSED,
            f"{text!r} has the shape of an XBRL element name (three or more "
            f"capitalised segments, no spaces) and the document writes it as one "
            f"(with a taxonomy prefix, or as a taxonomy URI's fragment) — document "
            f"plumbing, not an entity the filing names",
        )
    return SieveVerdict(
        "ixbrl_camelcase_residue", PASSED,
        f"{text!r} has the CamelCase shape of an XBRL element name, but the document "
        f"never writes it as an XBRL concept (no taxonomy prefix, no taxonomy URI): the shape alone is "
        f"a brand name's too, so it is not refused")


_RULES: Mapping[str, Any] = {
    "zero_determiner": _zero_determiner,
    "lowercase_multiword": _lowercase_multiword,
    "span_shape": _span_shape,
    "sentence_initial_function_word": _sentence_initial_function_word,
    "ixbrl_camelcase_residue": _ixbrl_camelcase_residue,
}

assert set(_RULES) == set(SIEVES), (
    "every declared sieve needs an implementation and vice versa; a name in "
    "the roster with no rule would compile in a flow and then cut nothing"
)
