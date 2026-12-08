"""FLEET-ADR-099 probe artifacts — BUILT IN TEST CODE, never vendored from a generator.

Hand-authored test input (VP Eng m2):
this module lives under ``tests/fixtures/`` and writes nothing under ``bundles/**``.
It derives every artifact from the unread-levers probe artifact
(:func:`tests.fixtures.unread_levers.synthetic.build_artifact`, itself built in test
code) and changes ONLY the direction declarations:

* ``alias``         — the probe as built: ``competes_with`` carries ``symmetric: true``
                      (the 6.3.27 alias), every other predicate ``symmetric: false``;
* ``direction``     — schema 6.3.27 words: every predicate declares ``direction`` and
                      no ``symmetric`` (``competes_with: undirected``);
* ``directed_only`` — the CONTROL: no undirected predicate at all (``competes_with``
                      declared ``directed``);
* ``new_predicate`` — ``direction`` words plus a predicate core has never heard of,
                      ``co_develops`` (``undirected``), to show the undirected set is
                      read from the artifact and never listed in core (AC3).

Every surface name in a probe text is fabricated.
"""

from __future__ import annotations

import copy
from typing import Any, Dict

from tests.fixtures.unread_levers.synthetic import _formation, _predicate, build_artifact

#: Both orders of one rivalry, on separate sentences, plus a rivalry stated once and a
#: directed sentence the control must not move. Fabricated names only.
TEXT = (
    "Pellwater Corporation reported results for the year.\n\n"
    "Pellwater Corporation acquired Orlith Corporation in March.\n\n"
    "Brassvane Corporation competes with Pellwater Corporation in every region.\n\n"
    "Pellwater Corporation competes with Brassvane Corporation for talent.\n\n"
    "Orlith Corporation competes with Harvell Corporation in one market.\n\n"
    "Harvell Corporation co-develops with Brassvane Corporation a shared platform.\n\n"
    "Brassvane Corporation co-develops with Harvell Corporation a second platform.\n\n"
)
MAIN_ENTITY = "Pellwater Corporation"

MODES = ("alias", "direction", "directed_only", "new_predicate")


def _to_direction_words(art: Dict[str, Any]) -> None:
    for spec in art["relationships"].values():
        spec["direction"] = "undirected" if spec.pop("symmetric", False) else "directed"
    # the probe base's schema (6.3.48 after P3: the declared list fields); `direction` words are its own (6.3.27
    # introduced them)
    art["bundle_schema_version"] = art["identity"]["bundle_schema_version"] = "6.3.48"


def build(mode: str = "alias") -> Dict[str, Any]:
    """A fresh probe artifact in ``mode`` (see the module docstring)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; one of {MODES}")
    art = build_artifact()
    art["identity"]["name"] = f"adr099-probe-{mode}"
    if mode == "alias":
        return art
    if mode == "directed_only":
        art["relationships"]["competes_with"]["symmetric"] = False
        return art
    _to_direction_words(art)
    if mode == "new_predicate":
        rel = _predicate("Two companies build one thing together.", "COMPANY", "co develops",
                         kind="cross_hub", anchors=("co-develops with",), role=None,
                         formation=_formation())
        rel.pop("symmetric", None)
        rel["direction"] = "undirected"
        art["relationships"]["co_develops"] = rel
    return art


def with_spec(art: Dict[str, Any], predicate: str, **fields: Any) -> Dict[str, Any]:
    """A copy of ``art`` with ``relationships.<predicate>`` fields set (``None`` removes)."""
    out = copy.deepcopy(art)
    spec = out["relationships"][predicate]
    for key, value in fields.items():
        if value is None:
            spec.pop(key, None)
        else:
            spec[key] = value
    return out
