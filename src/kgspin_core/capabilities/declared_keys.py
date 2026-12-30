"""The keys a bundle may hold, and the one walk that says which key of a compiled bundle nothing declares.

A key the schema does not declare is read by nobody, and a misspelt one is a setting its author believes is on. The
schema's compiler refuses it in a bundle's source; the loader refuses it in a compiled bundle, naming its path.

``KEYS`` is the schema's rows as one tree, printed by the schema's repository, which holds this table to its rows: a
mapping's declared keys (``*``: a name the bundle chooses), of one record where the value is a list of them; None for a
value whose inside the schema does not list. ``compiled_keys`` is the same tree in the shape of a compiled bundle, with what
the compiler adds.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Iterator, List, Mapping, Tuple

Path = Tuple[Any, ...]

#: What the compiler writes beside a list it built: where each entry came from, and what a bundle took out.
_BESIDE_A_LIST = ("__origins", "__removed")
#: What the compiler writes in a compiled bundle and no source holds.
_COMPILER_WRITTEN = ("artifact", "artifact_format", "bundle_schema_version", "compile_provenance", "entry_effects",
                     "evidence_weights_basis", "experimental_fields")
_COMPILER_WRITTEN_ON_A_RELATIONSHIP = ("symmetric",)
#: What the compiler writes in an entry of a token list: the reference its words came from.
_COMPILER_WRITTEN_IN_AN_ENTRY = ("source",)
#: What a source writes once for every entry of a type's list; the compiler puts it on the entries.
_PUT_ON_THE_ENTRIES = ("every_anchor", "every_negation")


@lru_cache(maxsize=1)
def compiled_keys() -> Mapping[str, Any]:
    """The declared keys in the shape of a compiled bundle, with what the compiler adds."""
    def entries(node: Any) -> Any:
        if not isinstance(node, Mapping):
            return node
        out = {key: entries(child) for key, child in node.items()}
        return {**out, **dict.fromkeys(_COMPILER_WRITTEN_IN_AN_ENTRY)} if out.get("tokens", out) is None else out

    top: Dict[str, Any] = dict(entries(KEYS))
    ontology = top["ontology"]
    of_type = dict(ontology["*"]["*"])
    weights = of_type.pop("evidence_weights")
    for block in _PUT_ON_THE_ENTRIES:
        of_type.pop(block)
    top["ontology"] = {"children_by_parent": None, "effective_lists": {"*": of_type}, "suppress": ontology["suppress"]}
    top["evidence_weights"] = {"*": weights}
    top["list_fields"] = top.pop("vocabulary")
    top["relationships"] = {"*": {**top["relationships"]["*"], **dict.fromkeys(_COMPILER_WRITTEN_ON_A_RELATIONSHIP)}}
    return {**top, **dict.fromkeys(_COMPILER_WRITTEN)}


def undeclared(compiled: Mapping[str, Any]) -> List[Path]:
    """The path of every key of a compiled bundle that neither the schema declares nor the compiler writes."""
    return list(_walk(compiled, compiled_keys(), ()))


def _walk(value: Any, node: Any, at: Path) -> Iterator[Path]:
    if not isinstance(node, Mapping):
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            yield from _walk(item, node, at + (i,))
    elif isinstance(value, Mapping):
        for key, child in value.items():
            if key in node:
                yield from _walk(child, node[key], at + (key,))
            elif any(key.endswith(end) and key[:-len(end)] in value for end in _BESIDE_A_LIST):
                continue
            elif "*" in node:
                yield from _walk(child, node["*"], at + (key,))
            else:
                yield at + (key,)


KEYS: Mapping[str, Any] = {
    'identity': {
        'bundle_schema_version': None,
        'name': None,
        'domain': None,
        'domain_version': None,
        'description': None,
        'kind': None,
        'analyst_persona': None,
        'provenance': {
            'authored_by': None,
            'bootstrap_edit': None,
            'calibration': {'matrix_sha256': None, 'n': None, 'split_id': None, 'lineage': None},
            'sensitivity': {'bed_id': None, 'arm_id': None},
            'session': {'*': None},
            'ported_leaves': None,
            'compiled_at': None,
            'derivation_ref': None,
        },
    },
    'entry_matching': {
        'type_anchors': {'match': None, 'case': None},
        'keywords': {'match': None, 'case': None},
        'stoplist': {'case': None},
        'suppress': {'match': None, 'case': None},
        'self_reference': {'case': None},
        'negation': {'position': None},
    },
    'ontology': {
        '*': {
            'stoplist': {
                'whole_surface': {'tokens': None},
                'compositional': {'tokens': None},
                'last_word': {'tokens': None},
            },
            'keywords': {'tokens': None},
            'anchors': {
                'assert': None,
                'birth': None,
                'birth_max_tokens': None,
                'position': None,
                'role': None,
                'surface': None,
                'tokens': None,
                'use': None,
            },
            'every_anchor': {'position': None, 'birth': None, 'birth_max_tokens': None},
            'negation': {'tokens': None, 'window': None},
            'every_negation': {'window': None},
            '*': {
                'definition': None,
                'positive_examples': None,
                'negative_examples': None,
                'evidence_weights': {
                    'agentic': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'anchor': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'capitalization': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'embedded_master': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'gliner': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'keyword': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'master_data': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'model_label_drop': {'*': {'lineage': None, 'value': None}},
                    'role': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'seat_prior': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'sentence_opening': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'sibling': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'spacy': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                    'type_signature': {
                        'lineage': None,
                        'normalization': None,
                        'subtype_prior': None,
                        'table': None,
                        'value': None,
                    },
                },
                'anchors': {
                    'assert': None,
                    'birth': None,
                    'birth_max_tokens': None,
                    'position': None,
                    'role': None,
                    'surface': None,
                    'tokens': None,
                    'use': None,
                },
                'every_anchor': {'position': None, 'birth': None, 'birth_max_tokens': None},
                'keywords': {'tokens': None},
                'stoplist': {
                    'whole_surface': {'tokens': None},
                    'compositional': {'tokens': None},
                    'last_word': {'tokens': None},
                },
                'negation': {'tokens': None, 'window': None},
                'every_negation': {'window': None},
                'master_data': None,
                'span_completion': None,
                'span_completion_max_extension_tokens': None,
                'surface_policy': None,
                'model_label': None,
                'confidence_floor': None,
                'agentic_only': None,
                'structured_fields': None,
                'master_growth': {
                    'mode': None,
                    'match': {'threshold': None, 'ranking': None, 'blend_weight': None, 'maker_must_agree': None},
                    'admission': {'min_documents': None, 'min_genres': None, 'min_same_maker_documents': None},
                },
                'master_growth_by_genre': {
                    '*': {
                        'mode': None,
                        'match': {'threshold': None, 'ranking': None, 'blend_weight': None, 'maker_must_agree': None},
                        'admission': {'min_documents': None, 'min_genres': None, 'min_same_maker_documents': None},
                    },
                },
                'document_name_matching': {
                    'key_steps': None,
                    'min_matched_tokens': None,
                    'min_full_words': None,
                    'naming': None,
                },
                'document_name_matching_by_genre': {
                    '*': {'key_steps': None, 'min_matched_tokens': None, 'min_full_words': None, 'naming': None},
                },
            },
        },
        'suppress': {'tokens': None},
    },
    'relationships': {
        '*': {
            'definition': None,
            'model_label': None,
            'positive_examples': {'note': None, 'object': None, 'subject': None},
            'negative_examples': {'note': None, 'object': None, 'subject': None},
            'subject_types': None,
            'object_types': None,
            'direction': None,
            'protagonist_role': None,
            'hierarchy': {'parent_seat': None},
            'timeline': {'family': None, 'marks': None},
            'fields': {'when': None, 'tense': None, 'version': None, 'amount': None, 'title': None},
            'reading_order_first_seat': None,
            'excludes': None,
            'relation_kind': None,
            'signal_strength': None,
            'anchors': {'bind': {'subject': None, 'object': None, 'role_types': None}, 'tokens': None},
            'cue_fold': None,
            'embedded_master': None,
            'embedded_master_by_genre': {'*': None},
            'cues': {'threshold': None, 'tokens': {'token': None, 'ref': None, 'stem': None, 'weight': None}},
            'status': None,
            'evidence_weights': {'*': {'lineage': None, 'value': None}},
            'confidence_floor': {'*': None},
            'seats': {
                'subject': {'dominance_ratio': None, 'confidence_floor': {'*': None}},
                'object': {'dominance_ratio': None, 'confidence_floor': {'*': None}},
            },
            'seat_prior_seeding_floor': {'subject': None, 'object': None},
            'seat_choice': {
                'weights': {
                    'type': {'value': None},
                    'role': {'value': None},
                    'coordination': {'value': None},
                    'aside': {'value': None},
                    'possessive': {'value': None},
                    'position': {'value': None},
                    'list_member': {'value': None},
                    'master_data': {'value': None},
                    'filer_unwritten': {'value': None},
                    'possessive_clitic': {'value': None},
                    'attributive': {'value': None},
                    'clause_licence': {'value': None},
                    'subject_gate': {'value': None},
                    'type_signature': {'value': None},
                    'cue': {'value': None},
                    'co_member': {'value': None},
                    'contradictor': {'value': None},
                    'anchor_complement': {'value': None},
                    'anchor_attachment': {'value': None},
                    'anchor_possessor': {'value': None},
                    'birth_anchor': {'value': None},
                    'sentence_distance': {'value': None},
                },
                'anchor_complement_seat': None,
                'anchor_attachment_seat': None,
                'anchor_possessor_seat': None,
                'list_member_seat': None,
                'lone_candidate_keeps_type': None,
                'passive_voice': None,
                'sentence_window': {'anchor': None, 'cue_claim': None},
            },
            'contradictors': {'tokens': None},
            'extraction_hints': {'*': None},
            'precision': {
                'generic_endpoint_sieve': {'enabled': None, 'generic_noun_lexicon': None},
                'licensing_cue': {
                    'enabled': None,
                    'cue_window_tokens': None,
                    'inversion_cues': None,
                    'contrast_weight': None,
                    'weight': None,
                    'refuse_cross_clause': None,
                    'require_cue_in_clause': None,
                    'clause_separators': None,
                    'bare_and_is_a_boundary': None,
                },
                'assertion': {
                    'enabled': None,
                    'denial_words': None,
                    'denial_weight': None,
                    'speculation_words': None,
                    'speculation_weight': None,
                    'marker_links': None,
                    'statement_links': None,
                },
                'citation_shape_sieve': {
                    'enabled': None,
                    'reject_pattern': {'enabled': None, 'key': None, 'meaning': None, 'pattern': None},
                },
            },
            'self_loop': None,
            'formation': {
                'enumeration': None,
                'subject_gate': None,
                'subject_coreference': None,
                'object_typing_by_role': None,
                'subject_typing_by_role': None,
                'possessive_is_rel_marker': None,
                'possessor_seat': None,
                'object_seat': None,
                'type_signature': None,
                'list_unit_claim': None,
                'acquirer_clause_licence': None,
                'subject_clause_gap_tokens': None,
                'clause_licence_weight': None,
                'possessor_parent': None,
                'structural_token_endpoint': None,
                'structural_token_min_lower_occurrences': None,
                'co_member_pairs': {'*': None},
            },
        },
    },
    'include': None,
    'vocabulary': {
        'corporate_legal_forms': None,
        'corporate_legal_forms_position': None,
        'office_titles': None,
        'office_titles_adjacency_requires': None,
        'function_words': None,
        'definite_determiners': None,
        'indefinite_determiners': None,
        'determiners': None,
        'abbreviations': None,
        'honorifics': None,
        'list_delimiters': None,
        'list_introducers': None,
        'name_connectives': None,
        'agent_markers': None,
        'copulas': None,
        'brand_symbols': None,
        'proper_noun_patterns': {'enabled': None, 'key': None, 'meaning': None, 'pattern': None},
        'non_terminal_period_patterns': {'enabled': None, 'key': None, 'meaning': None, 'pattern': None},
        'name_token_patterns': {'enabled': None, 'key': None, 'meaning': None, 'pattern': None},
        'all_capitals_patterns': {'enabled': None, 'key': None, 'meaning': None, 'pattern': None},
        'clause_punctuation': {'*': None},
        'possessive_clitics': None,
        'word_order': None,
        'past_participle': {'*': None},
        'relative_pronoun': {'*': None},
        'name_titles': None,
        'person_name_patterns': {'enabled': None, 'key': None, 'meaning': None, 'pattern': None},
        'initial_patterns': {'enabled': None, 'key': None, 'meaning': None, 'pattern': None},
        'joined_initials_patterns': {'enabled': None, 'key': None, 'meaning': None, 'pattern': None},
        'generation_suffixes': None,
        'family_name_position': None,
    },
    'ner_models': {'label_map': {'*': None}, 'merge': None, 'dependency_roles': {'*': None}},
    'protagonist': {'declaration_type': None, 'self_reference': {'tokens': None}, 'declared_name_min_chars': None},
    'sections': {'*': {'features': {'*': None}, 'key_value_templates': {'*': None}}},
    'identity_resolution': {
        'null_prior': {
            'arm': None,
            'weight_source': None,
            'weight': {'lineage': None, 'value': None},
            'signal_weights': {
                'type_evidence': None,
                'name_case': None,
                'document_corroboration': None,
                'embedded_master': None,
            },
            'midpoint': None,
        },
        'null_prior_by_genre': {
            '*': {
                'arm': None,
                'weight_source': None,
                'weight': {'lineage': None, 'value': None},
                'signal_weights': {
                    'type_evidence': None,
                    'name_case': None,
                    'document_corroboration': None,
                    'embedded_master': None,
                },
                'midpoint': None,
            },
        },
    },
    'compound_formation': {'predicate': None, 'from': None, 'to': None, 'enabled': None},
    'embedded_master_factors': {
        'naked_bound': {'lineage': None, 'value': None},
        'common_alias_penalty': {'lineage': None, 'value': None},
        'tail_common_penalty': {'lineage': None, 'value': None},
        'by_genre': {'*': {'common_alias_penalty': None, 'naked_bound': None, 'tail_common_penalty': None}},
    },
    'relationship_defaults': {
        'precision': {
            'generic_endpoint_sieve': {'enabled': None, 'generic_noun_lexicon': None},
            'licensing_cue': {
                'enabled': None,
                'cue_window_tokens': None,
                'inversion_cues': None,
                'contrast_weight': None,
                'weight': None,
                'refuse_cross_clause': None,
                'require_cue_in_clause': None,
                'clause_separators': None,
                'bare_and_is_a_boundary': None,
            },
            'assertion': {
                'enabled': None,
                'denial_words': None,
                'denial_weight': None,
                'speculation_words': None,
                'speculation_weight': None,
                'marker_links': None,
                'statement_links': None,
            },
            'citation_shape_sieve': {
                'enabled': None,
                'reject_pattern': {'enabled': None, 'key': None, 'meaning': None, 'pattern': None},
            },
        },
        'seat_choice': {
            'weights': {
                'type': {'value': None},
                'role': {'value': None},
                'coordination': {'value': None},
                'aside': {'value': None},
                'possessive': {'value': None},
                'position': {'value': None},
                'list_member': {'value': None},
                'master_data': {'value': None},
                'filer_unwritten': {'value': None},
                'possessive_clitic': {'value': None},
                'attributive': {'value': None},
                'clause_licence': {'value': None},
                'subject_gate': {'value': None},
                'type_signature': {'value': None},
                'cue': {'value': None},
                'co_member': {'value': None},
                'contradictor': {'value': None},
                'anchor_complement': {'value': None},
                'anchor_attachment': {'value': None},
                'anchor_possessor': {'value': None},
                'birth_anchor': {'value': None},
                'sentence_distance': {'value': None},
            },
            'anchor_complement_seat': None,
            'anchor_attachment_seat': None,
            'anchor_possessor_seat': None,
            'list_member_seat': None,
            'lone_candidate_keeps_type': None,
            'sentence_window': {'anchor': None, 'cue_claim': None, 'model_proposal': None},
        },
    },
    'list_vote': {'min_margin': {'lineage': None, 'value': None}},
    'relation_model': {
        'entity_threshold': None,
        'relation_threshold': {'lineage': None, 'value': None},
        'labels_per_pair': {'anchor': None, 'typed_pair': None},
    },
    'tuned_with': {'digest': None, 'engine': None, 'models': None, 'written_by': None},
    'mentions_record': {'enabled': None, 'labels': None},
    'scenarios': {'questions': {'multi_hop': None, 'text': None}},
    'agentic': {'pre_prompt': None, 'post_prompt': None},
}
