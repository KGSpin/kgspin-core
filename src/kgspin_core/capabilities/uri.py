"""The A3 URI grammar -- one grammar shared by rubric, includes and the migration map.

Lives with the registry because the registry needs it: R9 states its mechanism
compositions as URIs, so the grammar cannot sit downstream of the registry.

MODEL s6:

    URI GRAMMAR (A3): <artifact>/<path...>/<list>, lower_snake segments,
    arbitrary depth following the target artifact's tree, artifact in
    {linguistic, master, calib, genre}.

This module validates the GRAMMAR only.  RESOLUTION -- does
``linguistic/word_classes/function_words`` actually name a list in the bound
pack? -- happens AT COMPILE, "where the compiler holds the full set (A13)", and
lives in the compiler, not here.

VERSION PINS.  Several artifact references carry one -- ``linguistic/en@6``,
``master/companies@current``, ``calib/leader_md@2026_09``.  The pin is part of the
reference and not part of the path, so it is parsed off before the segments are
checked: without that, ``@`` inside the last segment fails the lower_snake rule
and every pinned reference in the ratified set is rejected.

Note on depth: the ratified set now spells concrete refs at full section depth
(``linguistic/vocabulary/brand_symbols``).
The dictionaries' generic doc-comments still show the short form
``{ref: linguistic/<list>}`` as a shape sketch.  The grammar accepts both depths
-- "arbitrary depth following the target artifact's tree" -- and RESOLUTION,
which happens at compile where the artifact set is in hand (A13), is what decides
whether a given ref resolves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Tuple

__all__ = ["ARTIFACTS", "ArtifactUri", "parse_uri", "is_uri", "UriError"]


class UriError(ValueError):
    """A string that does not satisfy the A3 URI grammar."""


#: MODEL s6, verbatim.
ARTIFACTS: Tuple[str, ...] = ("linguistic", "master", "calib", "genre")

_SEGMENT = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")


@dataclass(frozen=True)
class ArtifactUri:
    artifact: str
    path: Tuple[str, ...]
    #: The ``@`` pin, if the reference carried one.  Empty means unpinned.
    version: str = ""

    @property
    def list_name(self) -> str:
        return self.path[-1]

    @property
    def pinned(self) -> bool:
        return bool(self.version)

    def __str__(self) -> str:
        base = "/".join((self.artifact,) + self.path)
        return f"{base}@{self.version}" if self.version else base


#: A version pin: lower_snake plus digits and dots, e.g. ``6``, ``current``,
#: ``2026_09``, ``6.3.1``.  F8 ruled the pin lower_snake alongside the path
#: (``calib/leader-md@2026-09`` was rejected and respelled).
_VERSION = re.compile(r"^[a-z0-9]+([._][a-z0-9]+)*$")


def parse_uri(value: str) -> ArtifactUri:
    if not isinstance(value, str) or not value:
        raise UriError(f"not a URI: {value!r}")
    version = ""
    if "@" in value:
        value, _, version = value.partition("@")
        if not _VERSION.match(version):
            raise UriError(
                f"version pin {version!r} is not lower_snake (A3, as ruled by F8 "
                f"2026-08-29)"
            )
    if value.startswith("/") or value.endswith("/") or "//" in value:
        raise UriError(f"malformed URI {value!r}: empty segment")
    segments = value.split("/")
    if len(segments) < 2:
        raise UriError(
            f"malformed URI {value!r}: the grammar is "
            f"<artifact>/<path...>/<list> -- at least an artifact and a list"
        )
    artifact, *path = segments
    if artifact not in ARTIFACTS:
        raise UriError(
            f"unknown artifact {artifact!r} in URI {value!r}; the grammar "
            f"declares {list(ARTIFACTS)} (A3)"
        )
    for segment in path:
        if not _SEGMENT.match(segment):
            raise UriError(
                f"segment {segment!r} in URI {value!r} is not lower_snake (A3)"
            )
    return ArtifactUri(artifact=artifact, path=tuple(path), version=version)


def is_uri(value: str) -> bool:
    try:
        parse_uri(value)
    except UriError:
        return False
    return True
