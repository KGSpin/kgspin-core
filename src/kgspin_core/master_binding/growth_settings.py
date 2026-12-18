"""What the growth step reads besides the extract: settings, type families and makers.

Pure: every function here takes data and returns data.

- **Settings.** One resolution rule, the interface's
  :func:`~kgspin_interface.master_growth.resolve_master_growth`: per entity type a base record
  and a per-genre record that replaces it whole; a type with neither is ``off``. Until the
  bundle schema carries the two fields, the records come from an interim settings file (format
  :data:`~kgspin_interface.master_growth.GROWTH_SETTINGS_FORMAT`). Every genre key, and the
  document's own genre, must be a genre id of record; the caller names those ids.
- **Type family.** :func:`~kgspin_interface.master_growth.type_family_of` over the compiled
  artifact: the type's one parent in ``ontology.children_by_parent``.
- **Makers.** The makers of an entity are the entities at the parent seat of every hierarchy
  edge where it is the child (the compiled artifact's ``relationships.<REL>.hierarchy``),
  named by their ladder-time ids, sorted and unique.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Collection, Dict, Mapping, Optional, Tuple

from kgspin_interface.master_growth import (
    GrowthInput,
    GrowthRefused,
    MasterGrowthSettings,
    growth_settings_types,
    resolve_master_growth,
    type_family_of,
)

__all__ = ["GrowthPlan", "growth_plan", "resolve_settings"]


def resolve_settings(settings_file: Mapping[str, Any], genre: Optional[str],
                     genres_of_record: Collection[str]) -> Dict[str, MasterGrowthSettings]:
    """``{type: MasterGrowthSettings}`` for one document's genre, read from an interim settings
    file's parsed JSON. Refuses ``genre_missing`` for no genre, ``settings_refused`` for a bad
    file or a genre key not of record, and ``growth_refused`` for a document genre not of
    record."""
    if genre is None or not str(genre).strip():
        raise GrowthRefused("genre_missing", "a document under growth needs its genre")
    known = frozenset(str(g) for g in genres_of_record)
    if not known:
        raise GrowthRefused("settings_refused", "no genre ids of record were given; growth "
                            "checks every genre against them")
    if genre not in known:
        raise GrowthRefused("growth_refused", f"the document's genre {genre!r} is not a genre "
                            f"id of record {sorted(known)}")
    return resolve_master_growth(growth_settings_types(settings_file), genre,
                                 genres_of_record=known)


@dataclass(frozen=True)
class GrowthPlan:
    """Everything the growth step of one ``bind_master`` call reads besides the extract and
    the service: the growth input (one candidate set per offered entity), the resolved
    settings per type, each growing type's family, where the settings came from, and the name
    of the candidate source the call ran through (``None`` for the file wire)."""

    growth_input: GrowthInput
    settings: Mapping[str, MasterGrowthSettings]
    families: Mapping[str, str]
    settings_source: str
    source: Optional[str] = None
    #: type -> settings hash; filled by :func:`growth_plan`
    settings_hashes: Mapping[str, str] = field(default_factory=dict)

    def mode_of(self, entity_type: str) -> str:
        settings = self.settings.get(entity_type)
        return "off" if settings is None else settings.mode

    def offered_types(self) -> Tuple[str, ...]:
        return tuple(sorted(t for t, s in self.settings.items() if s.mode != "off"))


def growth_plan(growth_input: GrowthInput, settings: Mapping[str, MasterGrowthSettings],
                compiled: Mapping[str, Any], *, settings_source: str,
                source: Optional[str] = None) -> GrowthPlan:
    """A :class:`GrowthPlan`: the family of every type whose mode is not ``off`` is read from
    the compiled artifact (a type with no parent is refused ``growth_refused``)."""
    from kgspin_interface.master_growth import master_growth_settings_hash

    families = {t: type_family_of(compiled, t) for t, s in sorted(settings.items())
                if s.mode != "off"}
    hashes = {t: master_growth_settings_hash(s) for t, s in sorted(settings.items())}
    return GrowthPlan(growth_input=growth_input, settings=dict(settings), families=families,
                      settings_source=settings_source, source=source, settings_hashes=hashes)
