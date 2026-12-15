"""The GENRE as a versioned runtime input — structure, version, digest.

row **F13**.

A genre is the corpus TEMPLATE: which regions a document form has and what
SHAPE each region is. Under the placement rule (SPEC §A) it carries *structure
only* — never a value, never a threshold, never a token. The domain carries
semantics and every tunable; the pipeline carries algorithmic constants. So this
loader deliberately exposes NO values: it reads section names, their shapes,
their heading patterns and the extraction start signal, and it refuses to grow
an accessor for anything a domain would tune.

WHAT CHANGED, AND WHY IT NEEDED A LOADER AT ALL
------------------------------------------------
The genre already reached the engine — ``spine_bindings`` takes it as the
``genre`` service and ``_genre_sections`` reads ``layout_signals`` off whatever
mapping it is handed. That is exactly the problem F13 names: the genre was a
raw ``yaml.safe_load`` result passed through a service slot, so

* nothing recorded WHICH genre a run used. Two runs of one document under two
  genres produced ledgers that were indistinguishable, and the five-part
  identity (F14) had no ``genre_digest`` to carry;
* nothing checked the shape, so a mistyped ``layout_signals`` key degraded to
  "this document has no sections" — the silent-empty-set failure family, one
  more time;
* the version was nobody's: the genre files carried ``genre_schema_version``
  (which schema the FILE conforms to) and no ``identity.version`` (which
  REVISION of this genre it is). Those are different facts and only the second
  one changes when someone edits a section.

This module is the loader that ends all three. It is deliberately thin — a
reader, a digest and a refusal — because the genre is structure and a loader
that started interpreting structure would be the place values crept back in.

ON A GENRE WITH NO ``identity.version``
----------------------------------------
A genre file may lack ``identity.version`` (``*.GENRE-v6.3.yaml`` files that
predate the field). Core reads what is there:
:attr:`NativeGenre.version` is ``""`` and :attr:`version_declared` is ``False``,
and both travel into the ledger. Refusing an unversioned genre would make core
unable to run against any genre of record on the day this shipped, which is a
gate on a sibling repo's calendar rather than on a defect. The DIGEST, which is
computed from the file's own bytes, identifies the genre either way — so the
five-part key is complete before the version field exists, and gains precision
when it arrives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from kgspin_core.provenance.ledger_contract import digest_of_mapping

__all__ = ["MalformedGenre", "NativeGenre", "load_native_genre"]


class MalformedGenre(ValueError):
    """A genre artifact this engine refuses to load.

    Raised from the constructor — BEFORE the first document, the same
    discipline :class:`~kgspin_core.flow.native_bundle.MalformedArtifact`
    keeps. A genre that is wrong in a way the engine can see must not produce a
    run that reads like a measurement of a document with no sections.
    """


class NativeGenre:
    """A genre artifact, presented as structure + identity + digest."""

    def __init__(self, data: Mapping[str, Any], source: Any = None) -> None:
        if not isinstance(data, Mapping):
            raise MalformedGenre(
                f"a genre artifact is a mapping of top-level blocks; got "
                f"{type(data).__name__}. Nothing downstream can tell a "
                f"mis-parsed file from a genre that declares no sections, so "
                f"this is refused at load rather than degraded."
            )
        self._d = dict(data)
        #: ERROR MESSAGES ONLY. Nothing resolves against it (the same
        #: rule the bundle keeps): two loads of the same bytes
        #: from unrelated paths are the same genre.
        self._source = Path(source) if source else None
        self._identity = self._d.get("identity") or {}
        if not isinstance(self._identity, Mapping):
            raise MalformedGenre(self._refuse(
                "identity: is not a mapping",
                "A genre's identity block names it. Without one, the digest "
                "still identifies the bytes but nothing can say WHAT was run.",
            ))
        signals = self._d.get("layout_signals")
        if signals is not None and not isinstance(signals, Mapping):
            raise MalformedGenre(self._refuse(
                f"layout_signals: is {type(signals).__name__}, not a mapping",
                "Sections are name -> {shape, ...}. A list or a string here "
                "reads downstream as 'this document form has no regions', "
                "which is the silent-empty-set failure this refusal exists "
                "to prevent.",
            ))
        for name, spec in (signals or {}).items():
            shape = spec.get("shape") if isinstance(spec, Mapping) else spec
            if not isinstance(shape, str) or not shape.strip():
                raise MalformedGenre(self._refuse(
                    f"section {name!r} declares no shape",
                    "A section IS its shape as far as the engine is "
                    "concerned: the shape is what preprocess_layout "
                    "recognises structurally. A section with none can never "
                    "be stamped, and would be silently inert.",
                ))

    # -- identity ---------------------------------------------------------
    @property
    def name(self) -> str:
        return str(self._identity.get("name", "") or "")

    @property
    def version(self) -> str:
        """``identity.version`` — the genre's OWN revision.

        Not ``genre_schema_version``, which says which SCHEMA the file
        conforms to. Only the first changes when someone edits a section, so
        only the first answers "did the genre move under this measurement?".
        """
        return str(self._identity.get("version", "") or "")

    @property
    def version_declared(self) -> bool:
        return bool(self.version)

    @property
    def schema_version(self) -> str:
        return str(self._identity.get("genre_schema_version", "") or "")

    @property
    def digest(self) -> str:
        """sha256 over the artifact's canonical JSON — the F14 identity field.

        Computed over the WHOLE artifact, not over ``layout_signals``: a
        change to ``processed_by`` or to a section's note is a change to the
        genre of record, and a digest that ignored it would report two
        different genres as one.
        """
        return digest_of_mapping(self._d)

    # -- structure --------------------------------------------------------
    @property
    def layout_signals(self) -> Dict[str, Any]:
        return dict(self._d.get("layout_signals") or {})

    @property
    def sections(self) -> Dict[str, str]:
        """name -> shape. The engine's whole reading of a genre."""
        out: Dict[str, str] = {}
        for name, spec in self.layout_signals.items():
            shape = spec.get("shape") if isinstance(spec, Mapping) else spec
            out[str(name)] = str(shape)
        return out

    def names_for_shape(self, shape: str) -> List[str]:
        """Every section declaring ``shape``, in the file's own order.

        Several sections may share a shape — a genre of record has both
        ``signature_page`` and ``certification_block`` shaped
        ``signature_block`` — so this returns a LIST. Callers that need one
        name treat "more than one" as ambiguity to ledger, never to resolve by
        picking the first.
        """
        return [n for n, s in self.sections.items() if s == shape]

    @property
    def processed_by(self) -> List[str]:
        return [str(x) for x in (self._d.get("processed_by") or ())]

    @property
    def identifier_shapes(self) -> List[Dict[str, Any]]:
        """The genre's declared identifier shapes (``identifier_shapes:``).
        ``{id, key_kind, pattern}`` records
        the post-run binding export scans the input with. Read as declared, never
        defaulted; a genre that declares none returns ``[]``. A non-list is refused."""
        raw = self._d.get("identifier_shapes")
        if raw is None:
            return []
        if not isinstance(raw, list) or not all(isinstance(s, Mapping) for s in raw):
            raise MalformedGenre(self._refuse(
                "identifier_shapes is not a list of mappings",
                "Each shape is {id, key_kind, pattern}; a misread block would bind nothing "
                "and look like a document with no identifiers."))
        return [dict(s) for s in raw]

    #: The mapping the spine's genre helpers already read. Handing them the
    #: RAW block keeps this loader from becoming a second interpretation of a
    #: structure those helpers already interpret — one reading, not two.
    def as_service(self) -> Dict[str, Any]:
        return dict(self._d)

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "version_declared": self.version_declared,
            "genre_schema_version": self.schema_version,
            "digest": self.digest,
            "sections": self.sections,
        }

    def _refuse(self, headline: str, body: str) -> str:
        where = f" ({self._source})" if self._source else ""
        return f"malformed genre artifact{where}: {headline}. {body}"

    def __repr__(self) -> str:  # pragma: no cover - diagnostic only
        return (f"NativeGenre(name={self.name!r}, version={self.version!r}, "
                f"sections={len(self.sections)})")


def load_native_genre(path: Any) -> NativeGenre:
    """Read a ``*.GENRE-v6.3.yaml`` from disk. Refuses at load, never later."""
    import yaml

    p = Path(path)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise MalformedGenre(f"no genre artifact at {p}") from None
    except yaml.YAMLError as exc:
        raise MalformedGenre(f"genre artifact at {p} is not parseable YAML: {exc}") from None
    if data is None:
        # an empty file would load as a genre that declares no sections, which nothing downstream can tell from a
        # genre with no regions
        raise MalformedGenre(f"genre artifact at {p} is empty")
    return NativeGenre(data, source=p)


def genre_digest(genre: Optional[Any]) -> str:
    """The F14 header's ``genre_digest``, for any of the shapes a run holds.

    A run may hold a :class:`NativeGenre`, the raw mapping (the pre-F13 service
    slot, still legal), or nothing. All three answer here, and ``None`` answers
    ``""`` — "no genre was declared", which is a statement and not an omission.
    """
    if genre is None:
        return ""
    if isinstance(genre, NativeGenre):
        return genre.digest
    if isinstance(genre, Mapping):
        return digest_of_mapping(genre)
    raise MalformedGenre(
        f"cannot digest a genre of type {type(genre).__name__}; the run holds "
        f"a NativeGenre, a mapping, or nothing"
    )
