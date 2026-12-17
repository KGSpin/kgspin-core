"""Maintained in this repository; a change is made here by pull request, with the schema row it reads.

The STRUCTURAL schema defaults core applies, read from the domain-bundle schema at
the pinned kgspin-blueprint commit (vp-eng MAJOR, batch 3: a declared value is READ
from the schema, never held as a constant). Each value is the row's `schema_default`,
or, on a BOOTSTRAP_ONLY row, its `bootstrap` (the value core applies when the instance
writes none; `<CONST>_BASIS` says which key was read). The comment above each cites the
path, the version that declared it, its read site and the ledger events the schema names.
"""

SCHEMA = "kgspin-blueprint references/schemas/v6.3.42.yaml"
SCHEMA_PIN = "141966a9"

#: evidence_family_defaults.sibling.applies_when.type_source (declared_since 6.3.42; read_site schema_default:sibling_vote; read_events ['sibling_vote/list_type_disagrees_with_seat', 'sibling_vote/list_member_typed_against_list', 'sibling_vote/below_min_margin', 'sibling_vote/no_observation_step'])
SIBLING_TYPE_SOURCE = 'list_expected_value'
SIBLING_TYPE_SOURCE_PATH = "evidence_family_defaults.sibling.applies_when.type_source"

#: evidence_family_defaults.sibling.applies_when.minimum_members (declared_since 6.3.42; read_site schema_default:sibling_vote; read_events ['sibling_vote/below_minimum_members'])
SIBLING_MINIMUM_MEMBERS = 3
SIBLING_MINIMUM_MEMBERS_PATH = "evidence_family_defaults.sibling.applies_when.minimum_members"

#: evidence_family_defaults.seat_prior.applies_when.self_cycle (declared_since 6.3.17; read_site schema_default:seat_prior; read_events ['seat_prior/excluded_self_cycle'])
SEAT_PRIOR_SELF_CYCLE = 'excluded_from_own_endpoints'
SEAT_PRIOR_SELF_CYCLE_PATH = "evidence_family_defaults.seat_prior.applies_when.self_cycle"

#: protagonist.declared_name_min_chars (declared_since 6.3.27; read_site core:pending — the protagonist resolver's declared-name search (kgspin-core flow/protagonist.py DECLARED_NAME_MIN_CHARS, read at flow/spine_bindings.py `protagonist_declaration`; becomes ProtagonistView.declared_name_min_chars under ADR-075's declared-vs-wired gate); read_events ['protagonist_declaration/name_below_minimum_length'])
PROTAGONIST_DECLARED_NAME_MIN_CHARS = 2
PROTAGONIST_DECLARED_NAME_MIN_CHARS_PATH = "protagonist.declared_name_min_chars"
PROTAGONIST_DECLARED_NAME_MIN_CHARS_BASIS = "bootstrap"

#: list_vote.min_margin (declared_since 6.3.42; read_site core:pending — list_vote.min_margin (the expected-value list vote, kgspin-core); read_events)
LIST_VOTE_MIN_MARGIN = 0.4
LIST_VOTE_MIN_MARGIN_PATH = "list_vote.min_margin"
LIST_VOTE_MIN_MARGIN_BASIS = "bootstrap"
