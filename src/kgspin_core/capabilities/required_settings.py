"""The settings a bundle must write, and the one walk that says which of them a bundle leaves out.

The engine supplies no value for a setting: a compiled bundle without one is refused at load, naming its path. The table
holds names and conditions only. It is the `required:` rows of the bundle schema, in the schema's order; the schema's
repository holds this table to its rows, and its compiler refuses the same omissions with the same walk.

A row is ``(path, condition)``. The path is the schema's, with ``<REL_NAME>`` and ``<SPACY_TYPE>/<DOMAIN_TYPE>`` for the
names a bundle chooses. The condition is empty (always, wherever the block that holds the row can stand), or:

* ``when`` ``{sibling: [values]}``: only where the sibling has one of the values;
* ``lists`` ``{sibling: value}``: only where the sibling is a list that holds the value;
* ``where`` / ``unless`` ``"a.b"``: only where the bundle writes / does not write that block;
* ``keys``: every one of these keys of the row's map (``a.b``: the key ``b`` of its ``a``);
* ``null``: ``None`` is a value of this row (everywhere else it is no value);
* ``list``: the row is a list, written empty (``[]``) where there is nothing in it.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

from kgspin_core.capabilities.relationship_precision import with_precision

Row = Tuple[str, Mapping[str, Any]]
Path = Tuple[Any, ...]

_TYPES = ("ontology", "<SPACY_TYPE>", "<DOMAIN_TYPE>")
_RELATIONSHIPS = ("relationships", "<REL_NAME>")
_ABSENT = object()


def _written(doc: Any, path: str) -> bool:
    for key in path.split("."):
        doc = doc.get(key) if isinstance(doc, Mapping) else None
    return doc is not None


def _tree(rows: Iterable[Row]) -> Dict[str, Any]:
    """The rows as a tree: each node is ``{"": condition or None, <key>: node}``."""
    root: Dict[str, Any] = {"": None}
    for path, condition in rows:
        node = root
        for key in path.split("/"):
            node = node.setdefault(key, {"": None})
        node[""] = condition
    return root


def _applies(condition: Mapping[str, Any], holder: Mapping[str, Any], doc: Mapping[str, Any]) -> bool:
    return (all(holder.get(key) in values for key, values in condition.get("when", {}).items())
            and all(value in (holder.get(key) or ()) for key, value in condition.get("lists", {}).items())
            and ("where" not in condition or _written(doc, condition["where"]))
            and ("unless" not in condition or not _written(doc, condition["unless"])))


def _walk(node: Mapping[str, Any], holder: Mapping[str, Any], at: Path, doc: Mapping[str, Any]) -> Iterator[Path]:
    for key, child in node.items():
        if not key:
            continue
        condition, value = child[""], holder.get(key, _ABSENT)
        needed = condition is not None and _applies(condition, holder, doc)
        if value is None and not (condition or {}).get("null"):
            value = _ABSENT
        here = at + (key,)
        if value is _ABSENT:
            if not needed:
                continue
            if condition.get("list") or (len(child) == 1 and "keys" not in condition):
                yield here
                continue
            value = {}
        if needed and isinstance(value, Mapping):
            for name in condition.get("keys", ()):
                if not _written(value, name):
                    yield here + tuple(name.split("."))
        if isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                if isinstance(item, Mapping):
                    yield from _walk(child, item, here + (i,), doc)
                elif isinstance(item, str) and (condition or {}).get("list"):     # an entry that is only its word
                    yield from _walk(child, {}, here + (i,), doc)
        elif isinstance(value, Mapping):
            yield from _walk(child, value, here, doc)


def missing(doc: Mapping[str, Any], types: Sequence[Tuple[Path, Mapping[str, Any]]],
            rows: Iterable[Row] = (), tiers: Sequence[Tuple[Path, Mapping[str, Any]]] = ()) -> List[Path]:
    """The path of every required setting ``doc`` leaves out, with the document's own names. ``types``: each entity type
    as ``(its path, its body)``, so that a bundle's source and its compiled form are read by one walk. ``tiers``: each spaCy type the same way, in a
    source only (a compiled bundle holds its lists in those of its domain types). A relationship's
    precision settings are the ones it reads (``relationship_precision``): a key is missing where neither the bundle-wide
    block nor the relationship writes it."""
    tree = _tree(rows or ROWS)
    top = {key: node for key, node in tree.items() if key not in (_TYPES[0], _RELATIONSHIPS[0])}
    out = list(_walk(top, doc, (), doc))
    ontology = {key: node for key, node in tree.get(_TYPES[0], {}).items() if key != _TYPES[1]}
    out.extend(_walk(ontology, doc.get(_TYPES[0]) or {}, _TYPES[:1], doc))
    of_tier = {key: node for key, node in tree.get(_TYPES[0], {}).get(_TYPES[1], {}).items() if key != _TYPES[2]}
    for at, body in tiers:
        out.extend(_walk(of_tier, body, tuple(at), doc))
    of_type, of_relationship = tree, tree
    for key in _TYPES:
        of_type = of_type.get(key, {})
    for key in _RELATIONSHIPS:
        of_relationship = of_relationship.get(key, {})
    for at, body in types:
        out.extend(_walk(of_type, body, tuple(at), doc))
    for name, body in (doc.get(_RELATIONSHIPS[0]) or {}).items():
        body = with_precision(doc, name, body)
        out.extend(_walk(of_relationship, body if isinstance(body, Mapping) else {}, (_RELATIONSHIPS[0], str(name)), doc))
    return out


#: The rows. No value stands here: a starting value is the schema's `bootstrap:`, which the bootstrap step writes.
ROWS: Tuple[Row, ...] = (
    ('entry_matching', {}),
    ('entry_matching/type_anchors', {}),
    ('entry_matching/type_anchors/match', {}),
    ('entry_matching/type_anchors/case', {}),
    ('entry_matching/keywords', {}),
    ('entry_matching/keywords/match', {}),
    ('entry_matching/keywords/case', {}),
    ('entry_matching/stoplist', {}),
    ('entry_matching/stoplist/case', {}),
    ('entry_matching/suppress', {}),
    ('entry_matching/suppress/match', {}),
    ('entry_matching/suppress/case', {}),
    ('entry_matching/self_reference', {}),
    ('entry_matching/self_reference/case', {}),
    ('entry_matching/negation', {}),
    ('entry_matching/negation/position', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/evidence_weights', {'keys': ['agentic', 'anchor', 'capitalization',
     'embedded_master', 'gliner', 'keyword', 'master_data', 'role', 'seat_prior', 'sentence_opening', 'sibling',
     'spacy', 'spacy.subtype_prior', 'type_signature']}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/anchors', {'list': True}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/anchors/birth_max_tokens', {'when': {'birth': [True]}}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/keywords', {'list': True}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/stoplist', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/stoplist/whole_surface', {'list': True}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/stoplist/compositional', {'list': True}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/stoplist/last_word', {'list': True}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/negation', {'list': True}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/negation/window', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/span_completion', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/span_completion_max_extension_tokens', {'when': {'span_completion':
     ['enabled']}}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/surface_policy', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/confidence_floor', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/master_growth/mode', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/master_growth/match/threshold', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/master_growth/match/ranking', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/master_growth/match/blend_weight', {'when': {'ranking': ['blend']}}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/master_growth/admission/min_documents', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/master_growth/admission/min_genres', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/master_growth/admission/min_same_maker_documents', {}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/document_name_matching/key_steps', {'list': True}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/document_name_matching/min_matched_tokens', {'lists': {'key_steps':
     'ordered_tokens'}}),
    ('ontology/<SPACY_TYPE>/<DOMAIN_TYPE>/document_name_matching/min_full_words', {'lists': {'key_steps':
     'ordered_tokens'}}),
    ('ontology/suppress', {'list': True}),
    ('relationships/<REL_NAME>/subject_types', {'list': True}),
    ('relationships/<REL_NAME>/object_types', {'list': True}),
    ('relationships/<REL_NAME>/direction', {}),
    ('relationships/<REL_NAME>/protagonist_role', {}),
    ('relationships/<REL_NAME>/reading_order_first_seat', {}),
    ('relationships/<REL_NAME>/excludes', {'list': True}),
    ('relationships/<REL_NAME>/relation_kind', {}),
    ('relationships/<REL_NAME>/signal_strength', {}),
    ('relationships/<REL_NAME>/anchors', {'list': True}),
    ('relationships/<REL_NAME>/anchors/bind/subject', {'list': True}),
    ('relationships/<REL_NAME>/anchors/bind/object', {'list': True}),
    ('relationships/<REL_NAME>/cue_fold', {'list': True}),
    ('relationships/<REL_NAME>/embedded_master', {}),
    ('relationships/<REL_NAME>/cues/threshold', {}),
    ('relationships/<REL_NAME>/cues/tokens', {'list': True}),
    ('relationships/<REL_NAME>/cues/tokens/weight', {}),
    ('relationships/<REL_NAME>/confidence_floor', {}),
    ('relationships/<REL_NAME>/seat_prior_seeding_floor', {}),
    ('relationships/<REL_NAME>/seat_prior_seeding_floor/subject', {}),
    ('relationships/<REL_NAME>/seat_prior_seeding_floor/object', {}),
    ('relationships/<REL_NAME>/seat_choice', {'where': 'relationship_defaults.seat_choice'}),
    ('relationships/<REL_NAME>/seat_choice/weights', {'unless': 'relationship_defaults.seat_choice', 'keys': ['type',
     'role', 'coordination', 'aside', 'possessive', 'position', 'list_member', 'master_data', 'filer_unwritten',
     'possessive_clitic', 'attributive', 'clause_licence', 'subject_gate', 'type_signature', 'cue', 'co_member',
     'contradictor', 'anchor_complement', 'anchor_attachment', 'anchor_possessor', 'birth_anchor',
     'sentence_distance']}),
    ('relationships/<REL_NAME>/seat_choice/anchor_complement_seat', {'unless': 'relationship_defaults.seat_choice'}),
    ('relationships/<REL_NAME>/seat_choice/anchor_attachment_seat', {'unless': 'relationship_defaults.seat_choice'}),
    ('relationships/<REL_NAME>/seat_choice/anchor_possessor_seat', {'unless': 'relationship_defaults.seat_choice'}),
    ('relationships/<REL_NAME>/seat_choice/list_member_seat', {'unless': 'relationship_defaults.seat_choice'}),
    ('relationships/<REL_NAME>/seat_choice/lone_candidate_keeps_type', {'unless':
     'relationship_defaults.seat_choice'}),
    ('relationships/<REL_NAME>/seat_choice/passive_voice', {}),
    ('relationships/<REL_NAME>/seat_choice/sentence_window', {'unless': 'relationship_defaults.seat_choice', 'keys':
     ['anchor', 'cue_claim']}),
    ('relationships/<REL_NAME>/contradictors', {'list': True}),
    ('relationships/<REL_NAME>/precision', {}),
    ('relationships/<REL_NAME>/precision/generic_endpoint_sieve', {}),
    ('relationships/<REL_NAME>/precision/generic_endpoint_sieve/enabled', {}),
    ('relationships/<REL_NAME>/precision/generic_endpoint_sieve/generic_noun_lexicon', {'when': {'enabled':
     ['enabled']}, 'list': True}),
    ('relationships/<REL_NAME>/precision/licensing_cue', {}),
    ('relationships/<REL_NAME>/precision/licensing_cue/enabled', {}),
    ('relationships/<REL_NAME>/precision/licensing_cue/cue_window_tokens', {'when': {'enabled': ['enabled']}}),
    ('relationships/<REL_NAME>/precision/licensing_cue/inversion_cues', {'when': {'enabled': ['enabled']}, 'list':
     True}),
    ('relationships/<REL_NAME>/precision/licensing_cue/contrast_weight', {'when': {'enabled': ['enabled']}}),
    ('relationships/<REL_NAME>/precision/licensing_cue/weight', {'when': {'enabled': ['enabled']}}),
    ('relationships/<REL_NAME>/precision/licensing_cue/refuse_cross_clause', {'when': {'enabled': ['enabled']}}),
    ('relationships/<REL_NAME>/precision/licensing_cue/require_cue_in_clause', {'when': {'enabled': ['enabled']}}),
    ('relationships/<REL_NAME>/precision/licensing_cue/clause_separators', {'when': {'enabled': ['enabled']}, 'list':
     True}),
    ('relationships/<REL_NAME>/precision/licensing_cue/bare_and_is_a_boundary', {'when': {'enabled': ['enabled']}}),
    ('relationships/<REL_NAME>/precision/assertion', {}),
    ('relationships/<REL_NAME>/precision/assertion/enabled', {}),
    ('relationships/<REL_NAME>/precision/assertion/denial_words', {'when': {'enabled': ['enabled']}, 'list': True}),
    ('relationships/<REL_NAME>/precision/assertion/denial_weight', {'when': {'enabled': ['enabled']}}),
    ('relationships/<REL_NAME>/precision/assertion/speculation_words', {'when': {'enabled': ['enabled']}, 'list':
     True}),
    ('relationships/<REL_NAME>/precision/assertion/speculation_weight', {'when': {'enabled': ['enabled']}}),
    ('relationships/<REL_NAME>/precision/assertion/marker_links', {'when': {'enabled': ['enabled']}}),
    ('relationships/<REL_NAME>/precision/assertion/statement_links', {'when': {'enabled': ['enabled']}}),
    ('relationships/<REL_NAME>/precision/citation_shape_sieve', {}),
    ('relationships/<REL_NAME>/precision/citation_shape_sieve/enabled', {}),
    ('relationships/<REL_NAME>/precision/citation_shape_sieve/reject_pattern', {'when': {'enabled': ['enabled']},
     'list': True}),
    ('relationships/<REL_NAME>/self_loop', {}),
    ('relationships/<REL_NAME>/formation', {}),
    ('relationships/<REL_NAME>/formation/enumeration', {}),
    ('relationships/<REL_NAME>/formation/subject_gate', {}),
    ('relationships/<REL_NAME>/formation/subject_coreference', {}),
    ('relationships/<REL_NAME>/formation/object_typing_by_role', {}),
    ('relationships/<REL_NAME>/formation/subject_typing_by_role', {}),
    ('relationships/<REL_NAME>/formation/possessive_is_rel_marker', {}),
    ('relationships/<REL_NAME>/formation/possessor_seat', {}),
    ('relationships/<REL_NAME>/formation/object_seat', {}),
    ('relationships/<REL_NAME>/formation/type_signature', {}),
    ('relationships/<REL_NAME>/formation/list_unit_claim', {}),
    ('relationships/<REL_NAME>/formation/acquirer_clause_licence', {}),
    ('relationships/<REL_NAME>/formation/subject_clause_gap_tokens', {'when': {'acquirer_clause_licence': [True]}}),
    ('relationships/<REL_NAME>/formation/clause_licence_weight', {'when': {'acquirer_clause_licence': [True]}}),
    ('relationships/<REL_NAME>/formation/possessor_parent', {}),
    ('relationships/<REL_NAME>/formation/structural_token_endpoint', {}),
    ('relationships/<REL_NAME>/formation/structural_token_min_lower_occurrences', {'when':
     {'structural_token_endpoint': [True]}}),
    ('protagonist', {}),
    ('protagonist/self_reference', {'list': True}),
    ('protagonist/declared_name_min_chars', {}),
    ('identity_resolution', {}),
    ('identity_resolution/null_prior', {}),
    ('identity_resolution/null_prior/arm', {}),
    ('identity_resolution/null_prior/weight', {'when': {'arm': ['on'], 'weight_source': ['declared']}}),
    ('identity_resolution/null_prior/signal_weights', {}),
    ('identity_resolution/null_prior/signal_weights/type_evidence', {}),
    ('identity_resolution/null_prior/signal_weights/name_case', {}),
    ('identity_resolution/null_prior/signal_weights/document_corroboration', {}),
    ('identity_resolution/null_prior/signal_weights/embedded_master', {}),
    ('identity_resolution/null_prior/midpoint', {}),
    ('embedded_master_factors/naked_bound', {}),
    ('embedded_master_factors/common_alias_penalty', {}),
    ('embedded_master_factors/tail_common_penalty', {}),
    ('relationship_defaults/seat_choice/weights', {'keys': ['type', 'role', 'coordination', 'aside', 'possessive',
     'position', 'list_member', 'master_data', 'filer_unwritten', 'possessive_clitic', 'attributive',
     'clause_licence', 'subject_gate', 'type_signature', 'cue', 'co_member', 'contradictor', 'anchor_complement',
     'anchor_attachment', 'anchor_possessor', 'birth_anchor', 'sentence_distance']}),
    ('relationship_defaults/seat_choice/anchor_complement_seat', {}),
    ('relationship_defaults/seat_choice/anchor_attachment_seat', {}),
    ('relationship_defaults/seat_choice/anchor_possessor_seat', {}),
    ('relationship_defaults/seat_choice/list_member_seat', {}),
    ('relationship_defaults/seat_choice/lone_candidate_keeps_type', {}),
    ('relationship_defaults/seat_choice/sentence_window', {'keys': ['anchor', 'cue_claim', 'model_proposal']}),
    ('list_vote', {}),
    ('list_vote/min_margin', {}),
    ('relation_model', {}),
    ('relation_model/entity_threshold', {}),
    ('relation_model/relation_threshold', {'null': True}),
    ('relation_model/labels_per_pair', {}),
    ('mentions_record', {}),
    ('mentions_record/enabled', {}),
    ('mentions_record/labels', {'when': {'enabled': [True]}, 'list': True}),
)
