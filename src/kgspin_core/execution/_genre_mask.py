"""Genre-scoped relation-head mask: vocabulary, normalization,
and the untagged-document counter (worker stats).

Why this module exists
----------------------
The mask's mechanism is precision *isolation*: a relation head may declare
an applicability list (``genres: [web_news]``) and then fires only on documents
tagged with one of those genres. A head that declares no ``genres`` is
genre-blind and behaves byte-identically to today — the legacy path is
untouched.

The whole surface is three small decisions, kept here so exactly one module
owns them:

1. **The closed vocabulary.** ``web_news`` / ``academic_prose`` are a FIXED
   interface — not a domain concept, not bundle-extensible. A typo
   like ``webnews`` would silently disable a head on every tagged document, so
   an unknown genre string is a compile-time validation ERROR, never a warning.
   (This does not violate the domain-agnostic core principle: a genre is a
   document-shape label shared by every domain, the same way ``PERSON`` is a
   spaCy label. No domain literal lives here.)

2. **Fail-closed semantics.** A head WITH a
   ``genres`` list, on a document with NO genre tag, does NOT fire. The mask
   exists to stop cross-genre contamination; a scoped head leaking onto
   untagged documents would re-create exactly that. Unscoped heads are
   unaffected.

3. **The counter that makes fail-closed safe.** Fail-closed silently
   drops heads, so the engine must *count and log*
   untagged-document extractions per run, surfaced in worker stats, "so silent
   recall loss is impossible to miss". :func:`record_registry_build` is that
   counter; it is process-scoped (a dockerized per-document worker handles many
   documents in one process, so process scope == worker scope) and is read via
   :func:`get_genre_mask_stats`.

The counter is ALWAYS on. It is not behind ``KGSPIN_DIAG_*`` like ``_diag``
logging, because a diagnostic that is off by default cannot make a silent loss
impossible to miss.

Design decisions on this module
---------------------------------------
* **Where the vocabulary lives.** :data:`CANONICAL_GENRES` stays here rather
  than in ``kgspin_core/constants.py``. It moves to ``constants.py`` under
  the constants amendment discipline only when a THIRD genre lands — at two members
  a cluster-wide constant is ceremony without benefit.
* **Severity of an untagged document.** A ``WARNING`` is sufficient for now. A
  hard-error operating mode (fail the extraction rather than log it when a
  scoped head is suppressed on an untagged document) is DEFERRED until documents
  are tagged in practice — only then can a tagging bug be told apart
  from an untagged corpus.

Known limitation — intra-process document concurrency
-----------------------------------------------------
The counters below are process-scoped and mutex-guarded, so the WORKER totals
are always correct. The per-document view (``ExtractionResult.genre_mask``,
computed by ``run_pipeline`` as a before/after delta of these counters) assumes
one document is in flight per process at a time. If a worker ever extracts
several documents concurrently in ONE process, the per-document deltas would
interleave and become unreliable while the totals stayed sound.

Accepted: intra-process document concurrency is
not on the roadmap — the deployment target is dockerized per-document workers,
one document per process. Recorded here so that if that ever changes, this is
the surface that needs a per-extraction context rather than a global counter.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)


#: Closed genre vocabulary. Do not extend without a design
#: amendment — bundle authors write these strings into bundle content and the
#: validator rejects anything outside the set.
CANONICAL_GENRES: frozenset = frozenset({"web_news", "academic_prose"})

#: The ``document_metadata`` key carrying the per-document genre tag. A plain
#: string key on the existing dict channel — deliberately NOT a new typed
#: ``DocumentMetadata`` field, so the additive surface stays minimal.
GENRE_METADATA_KEY = "genre"


def normalize_genres(raw: Any) -> List[str]:
    """Normalize an authored ``genres`` value to a canonical list.

    Strip, lowercase, de-duplicate, **preserve author order**. Non-string
    members and blanks are dropped. A non-sequence (or ``None``) yields ``[]``,
    which the caller treats as "absent" — shape enforcement is the validator's
    job (:func:`validate_relationship_genres`), not this helper's.

    Order preservation matters only for diagnostics and round-trip identity;
    the mask itself is a membership test.
    """
    if raw is None or isinstance(raw, (str, bytes)) or isinstance(raw, Mapping):
        return []
    try:
        items = list(raw)
    except TypeError:
        return []
    out: List[str] = []
    seen: set = set()
    for item in items:
        if not isinstance(item, str):
            continue
        g = item.strip().lower()
        if g and g not in seen:
            seen.add(g)
            out.append(g)
    return out


def genre_from_document_metadata(
    document_metadata: Optional[Mapping[str, Any]],
) -> Optional[str]:
    """The document's genre tag, or ``None`` when the document is untagged.

    ``None`` covers all three untagged shapes the fail-closed rule must treat
    identically: no ``document_metadata`` at all, a dict lacking ``genre``, and
    a ``genre`` whose value is blank or not a string.
    """
    if not isinstance(document_metadata, Mapping):
        return None
    raw = document_metadata.get(GENRE_METADATA_KEY)
    if not isinstance(raw, str):
        return None
    g = raw.strip().lower()
    return g or None


def head_applies_to_genre(
    genres: Sequence[str], document_genre: Optional[str]
) -> bool:
    """Does a head with applicability list ``genres`` fire on this document?

    * Empty/absent ``genres`` → ``True`` (unscoped legacy head; genre-blind).
    * Non-empty ``genres`` + untagged document → ``False`` (**fail-closed**).
    * Non-empty ``genres`` + tagged document → membership test.
    """
    scoped = normalize_genres(genres)
    if not scoped:
        return True
    if document_genre is None:
        return False
    return document_genre.strip().lower() in scoped


# ---------------------------------------------------------------------------
# Worker stats — the counter fail-closed depends on.
# ---------------------------------------------------------------------------

_STATS_KEYS = (
    # Registry builds observed this run (one per discovery pass per document).
    "registry_builds",
    # Builds whose document carried a usable genre tag / carried none.
    "tagged_document_extractions",
    "untagged_document_extractions",
    # Builds where the document was untagged AND the bundle declared at least
    # one genre-scoped head — i.e. where fail-closed actually cost emissions.
    # THIS is the number that makes silent recall loss impossible to miss.
    "untagged_document_builds_with_scoped_heads",
    # Head-level totals across the run.
    "genre_scoped_heads_built",
    "genre_scoped_heads_skipped",
    "genre_scoped_heads_skipped_untagged",
)

_lock = threading.Lock()
_stats: Dict[str, int] = {k: 0 for k in _STATS_KEYS}


def reset_genre_mask_stats() -> None:
    """Zero the per-run counters. Called by long-lived hosts at run start."""
    with _lock:
        for k in _STATS_KEYS:
            _stats[k] = 0


def get_genre_mask_stats() -> Dict[str, int]:
    """Snapshot of the per-run genre-mask counters (worker stats surface).

    Returned as a plain ``dict`` copy so a caller cannot mutate the live
    counters, and so the snapshot is JSON-safe for worker stat reporting.
    """
    with _lock:
        return dict(_stats)


def record_registry_build(
    *,
    document_genre: Optional[str],
    scoped_heads_built: int,
    scoped_heads_skipped: int,
    skipped_predicates: Sequence[str] = (),
    log_callback: Optional[Any] = None,
) -> None:
    """Record one relationship-registry build against the run counters.

    Emits a WARNING (always on, not diagnostic-gated) whenever fail-closed
    actually suppressed heads on an untagged document — the loud half of the
    counter. Tagged-document skips are expected behavior and log at INFO.
    """
    with _lock:
        _stats["registry_builds"] += 1
        if document_genre is None:
            _stats["untagged_document_extractions"] += 1
        else:
            _stats["tagged_document_extractions"] += 1
        _stats["genre_scoped_heads_built"] += int(scoped_heads_built)
        _stats["genre_scoped_heads_skipped"] += int(scoped_heads_skipped)
        if document_genre is None and scoped_heads_skipped:
            _stats["untagged_document_builds_with_scoped_heads"] += 1
            _stats["genre_scoped_heads_skipped_untagged"] += int(scoped_heads_skipped)

    if document_genre is None and scoped_heads_skipped:
        msg = (
            f"[GENRE_MASK] untagged document — {scoped_heads_skipped} "
            f"genre-scoped relation head(s) did NOT fire (fail-closed, "
            f"genre mask): {sorted(skipped_predicates)}. Tag the document "
            f"via document_metadata={{'genre': ...}} to enable them."
        )
        logger.warning(msg)
        if callable(log_callback):
            log_callback(msg)
    elif scoped_heads_skipped:
        logger.info(
            "[GENRE_MASK] document genre=%s — %d genre-scoped relation head(s) "
            "out of scope: %s",
            document_genre, scoped_heads_skipped, sorted(skipped_predicates),
        )


__all__ = [
    "CANONICAL_GENRES",
    "GENRE_METADATA_KEY",
    "normalize_genres",
    "genre_from_document_metadata",
    "head_applies_to_genre",
    "get_genre_mask_stats",
    "reset_genre_mask_stats",
    "record_registry_build",
]
