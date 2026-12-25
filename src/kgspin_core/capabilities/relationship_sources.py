"""R4's sibling for EDGES -- the rel-evidence source id list.  ONE authority.

Where ``evidence_families`` names the families that vote on WHAT A CANDIDATE
IS, this names the ways an EDGE comes to exist, and therefore what the number
in ``rel["confidence"]`` MEANS.  Three producers put edges on the wire and each
carries a different quantity in that field:

  * a GLiREL pair probability,
  * a cue-sum ratio (the sentence's declared cue weights over their threshold),
  * an anchor entry's declared ``signal_strength``.

WHY THIS EXISTS.  Until this change
``relationships.<p>.confidence_floor`` was ONE scalar per predicate, compared
against all three.  Measured on the artifact of record (financial-v6.3.11
``59ed234b``): the 0.3 floor that is right for the signature-block officer
edges -- real ``holds_position_at`` proposals land at 0.31-0.35 -- is the same
0.3 that admitted 116 H-module edges on JPM ``discovery_deep`` at median 0.36,
including ``PricewaterhouseCoopers is_subsidiary_of JPMorgan Chase Bank`` and
``ROTCE competes_with TCE``.  GLiREL's confidence does not separate real from
junk in that band, and it never shared a scale with the cue sum in the first
place, so one number could not be right for both.  The floor is now keyed by
SOURCE, and this module is the enum both halves read.

CORE HOLDS NO NUMBER, here as everywhere.  These are NAMES.  Every floor behind
them is the artifact's (``relationships.<p>.confidence_floor.<source>``), and a
map that omits one of these names is REFUSED at load naming the missing cell --
an omitted floor is not a default, it is a cell nobody wrote.

Adding a source here is a design act, not a code act: an artifact's floor map
must carry a cell for every id in this list, so a fourth id invalidates every
compiled artifact until the bootstrap emits it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

__all__ = [
    "REL_EVIDENCE_SOURCES",
    "RelSourceSpec",
    "SOURCE_MODEL_PROPOSAL",
    "SOURCE_CUE_CLAIM",
    "SOURCE_ANCHOR",
    "SOURCE_CONSTRUCTION",
    "SOURCE_AGENTIC_PROPOSAL",
    "KIND_OF_SOURCE",
    "kind_of",
    "source_ids",
    "is_source",
    "assert_source",
    "source_of",
]

SOURCE_MODEL_PROPOSAL = "model_proposal"
SOURCE_CUE_CLAIM = "cue_claim"
SOURCE_ANCHOR = "anchor"
SOURCE_CONSTRUCTION = "construction"
SOURCE_AGENTIC_PROPOSAL = "agentic_proposal"


@dataclass(frozen=True)
class RelSourceSpec:
    """One rel-evidence source, as the cross-repo receipt states it.

    ``confidence_meaning`` is the field the contract exists for: it is what a
    consumer needs in order to choose a floor for the cell, and it is the fact
    that made one scalar wrong.  ``produced_by`` lists the binder seams that
    stamp the id, so a renamed producer is visible as a stale receipt rather
    than as edges quietly changing which floor judges them.
    """

    description: str
    confidence_meaning: str
    produced_by: tuple


#: source id -> its spec.  Ordered as the floor map reads best: the model
#: proposal first, because it is the one the sprint's measurement is about.
REL_EVIDENCE_SOURCES: Mapping[str, RelSourceSpec] = {
    SOURCE_MODEL_PROPOSAL: RelSourceSpec(
        description=(
            "An edge the RELATION MODEL proposed over a pair it was shown, on "
            "the fan-out and the discovery bindings.  Nothing in the artifact "
            "said the relation was there; the model did, and the engine took it."
        ),
        confidence_meaning=(
            "The model's own probability for the pair.  It is NOT "
            "commensurable with a cue sum, and on the artifact of record it "
            "does not separate real edges from junk inside 0.30-0.40."
        ),
        produced_by=(
            "kgspin_core/flow/spine_bindings.py::_relation_model_propose",
        ),
    ),
    SOURCE_AGENTIC_PROPOSAL: RelSourceSpec(
        description=(
            "An edge an LLM asserted in its answer to an extraction prompt (the "
            "agentic family).  The vocabulary filter has kept only relationships "
            "the artifact declares."
        ),
        confidence_meaning=(
            "None: the LLM states no confidence for a relationship, so the edge "
            "carries null (`confidence_basis: undeclared`).  A summed floor "
            "weighs it at 1.0 and it stands on any floor in [0, 1]."
        ),
        produced_by=(
            "kgspin_core/flow/agentic_bindings.py::agentic_extract",
        ),
    ),
    SOURCE_CUE_CLAIM: RelSourceSpec(
        description=(
            "An edge formed by the CUE families over a sentence the artifact's "
            "`relationships.<p>.cues` block scored: the claimed-span seat "
            "(`typed_offerings_in_span`) and the ent-first type signature "
            "(`type_signature`), which triangulates a cue with the types that "
            "co-occur and never binds on co-occurrence alone.\n\n"
            "THE CUE CONTRACT (B9).  A cue token is matched as a LITERAL, word-bounded "
            "phrase over the lower-cased sentence, with detected entity spans "
            "and proper-noun runs masked first: no tokenisation, no lemmas, no "
            "stopword stripping, no phrase-length limit, and internal spacing "
            "must match (`head to head` does not match `head-to-head`); "
            "`stem: true` makes it a word-initial prefix.  Cues are read on "
            "exactly two seams — the claimed-span seat (`claim_spans` + "
            "`formation.object_seat`) and the type-signature formation "
            "(`formation.type_signature`, discovery trigger step) — and nowhere "
            "else.  The `keyword_capture` 'trigger keyword(s) matched' event "
            "counts ANCHOR hits, not cues.  Where a predicate's seats share a "
            "type, the type-signature seam orients the edge by the first cue "
            "(subject before it, object after it) and refuses a sentence it "
            "cannot orient."
        ),
        confidence_meaning=(
            "A CUE-SUM RATIO -- the sentence's summed cue weights over the "
            "block's declared threshold, capped at 1.0 -- or, on the "
            "type-signature seam, the declared "
            "`evidence_weights.<T>.type_signature` plus that sum.  Both are "
            "quantities the ARTIFACT calibrated; neither is a probability.  "
            "THE FLOOR'S SCOPE (B10): a claimed-span edge exists only when the "
            "sum reaches the threshold, so its confidence is exactly 1.0 and no "
            "`confidence_floor.cue_claim` in [0, 1] (compared with a strict `<`) "
            "can refuse it; the floor acts on TYPE-SIGNATURE edges, whose "
            "confidence is the weight plus the sum."
        ),
        produced_by=(
            "kgspin_core/flow/spine_bindings.py::_seat_claimed_spans",
            "kgspin_core/flow/spine_bindings.py::_form_by_type_signature",
        ),
    ),
    SOURCE_ANCHOR: RelSourceSpec(
        description=(
            "An edge bound from a DECLARED anchor: the trigger rule, the "
            "anchor binder's `bind` block (including its colon-list and "
            "enumeration continuations), and the officer-table row whose title "
            "cell carries the predicate's declared token.  The artifact named "
            "the token, the predicate and the direction; the engine seated it."
        ),
        confidence_meaning=(
            "The anchor entry's declared `signal_strength`, carried through as "
            "the hit's confidence (0.0 where the entry declares none).  An "
            "officer-table row states none: its edge carries null and stands on "
            "a floor of 0.0 only."
        ),
        produced_by=(
            "kgspin_core/flow/spine_bindings.py::bind_relationships",
            "kgspin_core/flow/spine_bindings.py::extract_relationships_trigger",
            "kgspin_core/flow/spine_bindings.py::_emit_bound_edge",
            "kgspin_core/flow/spine_bindings.py::_seat_officer_table_rows",
        ),
    ),
    SOURCE_CONSTRUCTION: RelSourceSpec(
        description=(
            "An edge read off how two names are written together, with no "
            "declared word between them: a possessive or a name written as "
            "another's modifier (the artifact's possessive marker) and a maker "
            "written inside its product's name (`compound_formation`).  The "
            "artifact names the relationship and the seats; the grammar of the "
            "phrase links the two."
        ),
        confidence_meaning=(
            "The seat choice's mass for the pair where the predicate declares "
            "one, else the predicate's declared `signal_strength` (0.0 where it "
            "declares none), as an anchor's."
        ),
        produced_by=(
            "kgspin_core/flow/spine_bindings.py::_seat_possessive_claims",
            "kgspin_core/flow/spine_bindings.py::_form_compound_edges",
        ),
    ),
}

#: A source that is a finer name of another. It has its own floor cell and its own weight; a rule that asks what KIND of
#: evidence formed an edge (which edge takes over a proposal, which is judged on the licensing cue, what its number
#: means) asks for the kind, so an edge meets the same rules under either name.
KIND_OF_SOURCE: Mapping[str, str] = {
    SOURCE_CONSTRUCTION: SOURCE_ANCHOR,
    SOURCE_AGENTIC_PROPOSAL: SOURCE_MODEL_PROPOSAL,
}


def kind_of(rel: Mapping) -> Optional[str]:
    """The kind of evidence that formed one edge (:data:`KIND_OF_SOURCE`); None where no source is stamped."""
    source = source_of(rel)
    return KIND_OF_SOURCE.get(source, source)


def source_ids() -> tuple:
    """Every rel-evidence source id an artifact's floor map must carry, sorted."""
    return tuple(sorted(REL_EVIDENCE_SOURCES))


def is_source(source_id: str) -> bool:
    return source_id in REL_EVIDENCE_SOURCES


def assert_source(source_id: str) -> str:
    if source_id not in REL_EVIDENCE_SOURCES:
        raise ValueError(
            f"unknown rel-evidence source {source_id!r}; the registry declares "
            f"{list(source_ids())} (the ids "
            f"`relationships.<p>.confidence_floor` is keyed by)"
        )
    return source_id


def source_of(rel: Mapping) -> Optional[str]:
    """The stamped source of one edge, or ``None`` if its producer stamped none.

    A BARE READ of the key the binders write, kept here rather than inlined at
    the floor gate so that "which sources exist" and "how an edge says which it
    is" cannot drift apart.  ``None`` is a real answer and the gate handles it
    loudly: an edge core cannot attribute is judged by the artifact's STRICTEST
    declared floor for its predicate and says so in the ledger.  Failing closed
    is the conservative half; saying so is the half that keeps it from becoming
    the silent default this whole enum replaces.
    """
    stamped = rel.get("evidence_source")
    if stamped is None:
        return None
    return assert_source(str(stamped))
