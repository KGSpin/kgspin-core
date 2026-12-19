"""Growth through a candidate source: :func:`bind_with_source`.

A candidate source is anything that implements :mod:`kgspin_interface.candidate_source`: level 1
(``CandidateLookup``: ``describe`` and ``lookup``) or level 2 (``CandidateStore``: also ``state``,
``held`` and ``apply``). This function asks the source for the candidates of every offered
entity, builds the growth input of one binder call, runs the same decision step the binder
program runs (:func:`~kgspin_core.master_binding.bind_master` with a growth plan), and, for a
level 2 source, hands the output block to ``apply``.

It imports no database client and opens no file or connection: whatever the source does, it
does behind the protocol. Refusals, before any decision:

- ``source_lookup_only``: a type whose mode is ``grow`` on a level 1 source (a lookup-only
  source has no document or maker counts, so it can bind to masters that exist but never
  admit new ones);
- ``makers_not_supplied``: a type with ``match.maker_must_agree`` and a candidate whose makers
  the source did not supply;
- every refusal of the step itself (``growth_refused``, ``settings_refused``,
  ``genre_missing``), and ``candidate_overflow`` from the source.

A level 1 call decides against the staged snapshot at growth-log position 0; its held rows and
maker observations are returned in the output block and not stored anywhere. A level 2 call
reads the source's state before the lookups and, before ``apply``, refuses (``growth_refused``)
if the state has moved since: the output was decided against the state it read. The protocol's
``apply`` carries no state; when a source's ``apply`` takes ``expected_state`` (the in-memory
reference does), it is passed the state read, so the store's own compare and set guards the
write as well.

Settings hash: the binder program and the folder program record ``file:`` + the SHA-256 of the
settings file's bytes. This function is handed the parsed mapping, not the file: pass the file's
hash as ``settings_source`` (``"file:<sha256 of the bytes>"``) to record the same value; without
it, it records ``file:`` + the SHA-256 of the mapping's canonical JSON
(:func:`kgspin_interface.hashing.sha256_hex`), which equals the file's hash only when the file
was written in that form.
"""

from __future__ import annotations

import inspect
from collections import Counter
from dataclasses import dataclass
from typing import Any, Collection, Dict, Iterable, Mapping, Optional, Tuple

from kgspin_interface.candidate_source import CandidateSourceInfo, CandidateStore
from kgspin_interface.hashing import sha256_hex
from kgspin_interface.master_growth import (
    GROWN_AUTHORITY,
    GrowthCandidateSet,
    GrowthInput,
    GrowthRefused,
    MasterStateRef,
    grown_master_id,
)

from kgspin_core.master_binding.bind import BindResult, bind_master
from kgspin_core.master_binding.growth_settings import GrowthPlan, growth_plan, resolve_settings
from kgspin_core.master_binding.service import MasterBindingService

__all__ = ["BoundWithSource", "bind_with_source", "plan_from_source"]


@dataclass(frozen=True)
class BoundWithSource:
    """What :func:`bind_with_source` returns: the bind result (its ``growth`` carries the
    decisions and the output block), the growth input it built, what the source said it is,
    and whether the output block was stored (level 2 only)."""

    result: BindResult
    growth_input: GrowthInput
    source: CandidateSourceInfo
    applied: bool


def _accepts_expected_state(source: Any) -> bool:
    """Whether the source's ``apply`` takes ``expected_state`` (its own compare and set)."""
    try:
        params = inspect.signature(source.apply).parameters
    except (TypeError, ValueError):
        return False
    return "expected_state" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _refuse_invalid(what: str, exc: Exception) -> GrowthRefused:
    return GrowthRefused("growth_refused", f"{what}: {str(exc).splitlines()[0]}")


def plan_from_source(document: Mapping[str, Any], service: MasterBindingService,
                     compiled: Mapping[str, Any], settings_file: Mapping[str, Any],
                     genre: Optional[str], source: Any, *, genres_of_record: Collection[str],
                     settings_source: Optional[str] = None
                     ) -> Tuple[GrowthPlan, GrowthInput, CandidateSourceInfo, Optional[MasterStateRef], bool]:
    """The growth plan of one document, its candidates asked of ``source``; stores nothing.

    Returns the plan, the growth input it carries, what the source said it is, the state read
    before the lookups for a level 2 source (``None`` for a level 1 source; a level 2 source's
    ``state()`` may itself return ``None``), and whether the source is a level 2 store. The
    arguments are :func:`bind_with_source`'s."""
    info = source.describe()
    if not isinstance(info, CandidateSourceInfo):
        raise GrowthRefused("growth_refused", "describe() must return a CandidateSourceInfo")
    is_store = isinstance(source, CandidateStore)
    if is_store != (info.capability == "lookup_and_store"):
        raise GrowthRefused("growth_refused", f"source {info.name!r} declares capability "
                            f"{info.capability!r} but {'has' if is_store else 'lacks'} "
                            "state/held/apply")
    settings = resolve_settings(settings_file, genre, genres_of_record)
    assert genre is not None
    growing = sorted(t for t, s in settings.items() if s.mode == "grow")
    if growing and not is_store:
        raise GrowthRefused("source_lookup_only", f"types {growing} are set to grow, but "
                            f"source {info.name!r} can only look up: it keeps no document or "
                            "maker counts, so it can bind to existing masters, never admit")
    plan_source = settings_source or f"file:{sha256_hex(dict(settings_file))}"
    doc_id = str(document.get("doc_id") or document.get("source_document") or "")
    if is_store:
        before = source.state()
    else:
        if service.master_version is None:
            raise GrowthRefused("growth_refused", "the service names no master_version, so a "
                                "lookup-only source has no snapshot to decide against")
        before = MasterStateRef(snapshot_id=service.master_version, growth_log_position=0)
    families = growth_plan(GrowthInput(doc_id=doc_id, genre=genre), settings, compiled,
                           settings_source=plan_source).families
    entities = [e for e in document.get("entities") or () if isinstance(e, Mapping)]
    id_counts = Counter(str(e.get("id") or "") for e in entities)
    sets: Dict[str, GrowthCandidateSet] = {}
    for e in entities:
        eid, etype, name = str(e.get("id") or ""), str(e.get("entity_type") or ""), \
            str(e.get("text") or "")
        if etype not in families or not eid or id_counts[eid] != 1:
            continue  # not offered, or an id the step refuses by name
        family = families[etype]
        candidates = tuple(source.lookup(name, etype, family, doc_id=doc_id))
        held = (source.held(grown_master_id(GROWN_AUTHORITY, family, name), doc_id=doc_id)
                if is_store else None)
        try:
            sets[eid] = GrowthCandidateSet(doc_id=doc_id, entity_id=eid, name=name,
                                           entity_type=etype, type_family=family,
                                           master_before=before, candidates=candidates,
                                           held=held, score_scale=info.score_scale)
        except ValueError as exc:
            raise _refuse_invalid(f"source {info.name!r} answered {name!r} with an invalid set",
                                  exc) from None
    try:
        growth_input = GrowthInput(doc_id=doc_id, genre=genre, entities=sets)
    except ValueError as exc:
        raise _refuse_invalid("growth input", exc) from None
    plan = growth_plan(growth_input, settings, compiled, settings_source=plan_source,
                       source=info.name)
    return plan, growth_input, info, (before if is_store else None), is_store


def bind_with_source(document: Mapping[str, Any], service: MasterBindingService,
                     compiled: Mapping[str, Any], settings_file: Mapping[str, Any],
                     genre: Optional[str], source: Any, *, genres_of_record: Collection[str],
                     undirected: Iterable[str] = (),
                     settings_source: Optional[str] = None) -> BoundWithSource:
    """Bind one document (``bind_master``'s kg-dict) with growth fed by ``source``.

    ``compiled`` is the compiled artifact (type families, hierarchy); ``settings_file`` the
    parsed interim settings file; ``genre`` the document's genre id of record;
    ``genres_of_record`` every genre id of record. ``settings_source``: ``file:`` + the SHA-256
    of the settings file's bytes when the caller read a file (default ``file:`` + the SHA-256
    of the mapping's canonical JSON; see the module docstring)."""
    plan, growth_input, info, before, is_store = plan_from_source(
        document, service, compiled, settings_file, genre, source,
        genres_of_record=genres_of_record, settings_source=settings_source)
    result = bind_master(document, service, undirected=undirected, growth=plan)
    if is_store:
        if source.state() != before:
            raise GrowthRefused("growth_refused", f"source {info.name!r} moved from {before!r} "
                                "while the document was decided; nothing was applied")
        if _accepts_expected_state(source):
            source.apply(result.growth.output, expected_state=before)
        else:
            source.apply(result.growth.output)
    return BoundWithSource(result=result, growth_input=growth_input, source=info,
                           applied=is_store)
