"""Anchor dependency walks — what survives of the Stitcher.

The ``Stitcher`` class (cross-chunk relationship stitching, the common-noun role
resolver, nominalized anchor extraction) and ``cap_window_for_glirel`` are
REMOVED.
Nothing on a v6.3 flow constructed a ``Stitcher`` after e7a4f060 (flow-AST
reachability: family ``none``); cross-chunk stitching is removed as a
capability and kept as a named miss (intent records
``docs/refactor/unserved-keys/pairwise_threshold.md`` / ``pairwise_top_k.md``).

What stays is the pair of dependency walks the v6.3 ``bind`` step reads
(``_anchor_bind.bind_endpoint``).
"""

from typing import Optional


# Hard ceiling on the ``nsubj_via_head_verb`` governing-verb climb. The walk is
# already bounded by tree height (it stops at the root via ``head != head.head``),
# but a pathological 100+ token 10-K sentence can produce a deep parse, so we cap
# the number of hops to keep the per-anchor cost O(1) rather than O(sentence
# depth). 12 hops is far beyond any legitimate subject→governing-verb distance in
# financial prose (the deepest real climbs observed are 3-4), so this never
# changes a real extraction — it only refuses pathological climbs.
MAX_HEAD_WALK_HOPS = 12


def walk_anchor_subject(anchor_token, config, noun_phrase_fn) -> Optional[str]:
    """Walk the dependency tree from an anchor noun to find the subject entity.

    Tries patterns from the config in order:
    - poss: "our acquisition" -> "our" (token text only, for coreference)
    - compound (left): "Globex acquisition" -> "Globex"
    - nmod: genitive constructions
    - nsubj_via_head_verb: walk up to governing verb, take its nsubj
    """
    for pattern in config.get("subject_patterns", []):
        dep = pattern.get("dep", "")

        # Special: walk up to governing verb and take its nsubj
        if dep == "nsubj_via_head_verb":
            head = anchor_token.head
            # Walk up past prepositions to find the verb. Bounded by
            # MAX_HEAD_WALK_HOPS (VP-Eng BLOCKER): a deep/pathological parse can
            # no longer drive an unbounded climb on a 100+ token sentence.
            hops = 0
            while (
                head and head.pos_ not in ("VERB", "AUX")
                and head != head.head
                and hops < MAX_HEAD_WALK_HOPS
            ):
                head = head.head
                hops += 1
            if head and head.pos_ in ("VERB", "AUX"):
                for child in head.children:
                    if child.dep_ in ("nsubj", "nsubjpass"):
                        span = noun_phrase_fn(child)
                        if span:
                            return span.text
            continue

        # Check direct children of the anchor token
        position = pattern.get("position")
        for child in anchor_token.children:
            if child.dep_ == dep:
                if position == "left" and child.i >= anchor_token.i:
                    continue
                # For possessives (our, their, its), return just the token
                # text — these resolve via coreference, not noun phrases
                if dep == "poss":
                    return child.text
                span = noun_phrase_fn(child)
                if span:
                    return span.text

    return None


def walk_anchor_object(anchor_token, config, noun_phrase_fn) -> Optional[str]:
    """Walk the dependency tree from an anchor noun to find the object entity.

    Tries patterns from the config in order:
    - prep + pobj: "acquisition of Medirion" -> prep("of") -> pobj("Medirion")
    - compound (right): right-side compound modifiers
    - conj: coordinated objects
    """
    for pattern in config.get("object_patterns", []):
        dep = pattern.get("dep", "")
        prep_token = pattern.get("prep_token")
        child_dep = pattern.get("child_dep")

        for child in anchor_token.children:
            if dep == "prep" and child.dep_ == "prep":
                if prep_token and child.text.lower() != prep_token:
                    continue
                # Walk to pobj (or specified child_dep)
                target_dep = child_dep or "pobj"
                for grandchild in child.children:
                    if grandchild.dep_ == target_dep:
                        span = noun_phrase_fn(grandchild)
                        if span:
                            return span.text
            elif child.dep_ == dep and dep != "prep":
                position = pattern.get("position")
                if position == "right" and child.i <= anchor_token.i:
                    continue
                span = noun_phrase_fn(child)
                if span:
                    return span.text

    return None
