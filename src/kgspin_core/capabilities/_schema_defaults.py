"""Three rules of the bundle schema that are not settings.

A setting of a bundle is never here: a bundle writes it, or the load refuses the bundle
(``capabilities/required_settings.py``). Maintained in this repository; a change is made here by pull request, with the
schema row it reads.
"""

SCHEMA = "kgspin-blueprint references/schemas/v6.3.57.yaml"
SCHEMA_PIN = "566b684b"

#: evidence_family_defaults.sibling.applies_when.type_source (declared_since 6.3.42; read_site schema_default:sibling_vote; read_events ['sibling_vote/list_type_disagrees_with_seat', 'sibling_vote/list_member_typed_against_list', 'sibling_vote/below_min_margin', 'sibling_vote/no_observation_step'])
SIBLING_TYPE_SOURCE = 'list_expected_value'
SIBLING_TYPE_SOURCE_PATH = "evidence_family_defaults.sibling.applies_when.type_source"

#: evidence_family_defaults.sibling.applies_when.minimum_members (declared_since 6.3.42; read_site schema_default:sibling_vote; read_events ['sibling_vote/below_minimum_members'])
SIBLING_MINIMUM_MEMBERS = 3
SIBLING_MINIMUM_MEMBERS_PATH = "evidence_family_defaults.sibling.applies_when.minimum_members"

#: evidence_family_defaults.seat_prior.applies_when.self_cycle (declared_since 6.3.17; read_site schema_default:seat_prior; read_events ['seat_prior/excluded_self_cycle'])
SEAT_PRIOR_SELF_CYCLE = 'excluded_from_own_endpoints'
SEAT_PRIOR_SELF_CYCLE_PATH = "evidence_family_defaults.seat_prior.applies_when.self_cycle"
