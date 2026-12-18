"""Relationship fields and the mentions record: the engine side (EXPERIMENTAL, schema 6.3.49).

A bundle declares, per relationship type, which of five fields an edge may carry (``when``, ``tense``, ``version``,
``amount``, ``title``) and whether a mentions record is written. The shapes are kgspin-interface's
(``kgspin_interface.relationship_fields``, ``kgspin.rel_fields.v0-experimental`` and
``kgspin.mentions.v0-experimental``); this package fills them.

- :mod:`.fillers`: the deterministic readers, one rule per field, reading one stating sentence and its parse.
- :mod:`.stamp`: the one call site at the end of ``admit``; writes ``fields`` on each admitted edge and builds the
  mentions record.
- :mod:`.agentic`: the hook an agentic producer fills the same entries through (request, answer parsing, checks).
- :mod:`.data`: the field data (lists and patterns) the run is handed; core ships none.

No field and no mention decides, keeps, drops or scores an edge. A bundle that declares no field and leaves the
mentions record off produces exactly the output it produced before.
"""

from kgspin_core.relationship_fields.data import SERVICE_KEY, FieldsData, FieldsDataRefused
from kgspin_core.relationship_fields.declared import declared_fields, mentions_settings

__all__ = ["SERVICE_KEY", "FieldsData", "FieldsDataRefused", "declared_fields", "mentions_settings"]
