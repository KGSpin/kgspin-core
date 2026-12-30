"""TEST DOUBLE (c62): the English parser facts in the language pack's shape - the six blocks of
blueprint b1 + b3 + b5 (linguistic/en@7.0.0, en sha256 f2d0b9b60af2; values equal core's literals at 99ba3e4f7)
VERBATIM, as compiled into the b5 lorem arm. Bound for the whole test session by ``tests/conftest.py`` (as the declared NER set and
the pattern blocks are), so a test that calls a reader directly, outside ``Executor.run``, reads these. Production binds
nothing ambient: a run reads its own artifact's pack. Not a fallback: nothing in ``src/`` imports this file."""
from __future__ import annotations

import copy
from typing import Any, Dict

#: blueprint b1 + b3 + b5, verbatim (the compiled vocabulary blocks)
PACK_BLOCKS_EN: Dict[str, Any] = {
    "dependency_roles": {
        "subject": [
            "nsubj",
            "nsubjpass",
            "nsubj:pass"
        ],
        "passive_subject": [
            "nsubjpass",
            "nsubj:pass"
        ],
        "object": [
            "dobj",
            "obj"
        ],
        "passive_agent": [
            "agent",
            "obl:agent"
        ],
        "prepositional_object": [
            "pobj"
        ],
        "preposition": [
            "prep"
        ],
        "aside_seat_choice": [
            "appos",
            "acl",
            "relcl"
        ],
        "aside_dependency_seating": [
            "appos",
            "acl",
            "relcl",
            "acl:relcl"
        ],
        "aside": [
            "appos",
            "acl",
            "relcl",
            "acl:relcl"
        ],
        "conjunct": [
            "conj"
        ],
        "coordinator": [
            "cc"
        ],
        "punctuation": [
            "punct"
        ],
        "possessor": [
            "poss",
            "nmod:poss"
        ],
        "copula_complement": [
            "attr"
        ],
        "subject_seat": [
            "nsubj",
            "agent",
            "obl:agent"
        ],
        "object_seat": [
            "nsubjpass",
            "nsubj:pass",
            "dobj",
            "obj",
            "pobj",
            "attr",
            "acl"
        ],
        "auxiliary_passive": [
            "auxpass",
            "aux:pass"
        ],
        "relative_clause": [
            "relcl",
            "acl:relcl"
        ],
        "clausal_modifier": [
            "acl"
        ],
        "negation": [
            "neg"
        ],
        "auxiliary": [
            "aux",
            "auxpass",
            "aux:pass"
        ],
        "clause_opener": [
            "mark"
        ],
        "statement_complement": [
            "xcomp",
            "ccomp",
            "csubj"
        ],
        "inherits_subject": [
            "xcomp",
            "conj"
        ],
        "apposition": [
            "appos"
        ],
        "governor_climb": [
            "pobj",
            "prep",
            "dobj"
        ],
        "name_part": [
            "compound",
            "flat",
            "flat:name",
            "amod",
            "nummod",
            "nmod"
        ],
        "determiner": [
            "det"
        ],
        "verb_tags": [
            "VERB"
        ],
        "auxiliary_tags": [
            "AUX"
        ],
        "pronoun_tags": [
            "PRON"
        ],
        "adposition_tags": [
            "ADP"
        ],
        "noun_tags": [
            "NOUN",
            "PROPN"
        ]
    },
    "clause_punctuation": {
        "candidate_gap": [
            ",",
            ";",
            ":",
            "(",
            ")",
            "\n"
        ],
        "clause_licence": [
            ";",
            ":",
            "(",
            ")"
        ],
        "clause_cut": [
            ";",
            ":"
        ],
        "appositive_delimiter": [
            ","
        ],
        "clause_insertion": [
            ","
        ]
    },
    "possessive_clitics": [
        "'s",
        "’s",
        "’S",
        "'S"
    ],
    "word_order": [
        "SVO"
    ],
    "past_participle": {
        "Tense": [
            "Past"
        ],
        "VerbForm": [
            "Part"
        ]
    },
    "relative_pronoun": {
        "PronType": [
            "Rel"
        ]
    }
}


def english_blocks() -> Dict[str, Any]:
    return copy.deepcopy(PACK_BLOCKS_EN)


def english_facts():
    from kgspin_core.surface.parser_facts import facts_from_blocks
    return facts_from_blocks(english_blocks())
