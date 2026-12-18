"""Candidate sources that ship with core: references for the candidate source protocol
(:mod:`kgspin_interface.candidate_source`).

- :class:`InMemoryCandidateStore`: a level 2 source held in dictionaries. A reference, not a
  production store: no persistence, no concurrency, no size claim.

This package sits outside :mod:`kgspin_core.master_binding` on purpose: the binder decides and
holds no store; a source searches and stores. It imports only the standard library and
kgspin-interface.
"""

from kgspin_core.master_sources.in_memory import (
    DEFAULT_SEARCH_LIMIT,
    InMemoryCandidateStore,
    ReferenceMaster,
)

__all__ = ["DEFAULT_SEARCH_LIMIT", "InMemoryCandidateStore", "ReferenceMaster"]
