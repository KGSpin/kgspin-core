"""How a flow names a model: ``name@revision``, one written form for every kind of local model.

``name`` is a hub id, a local path or an installed package; ``revision`` is a hub commit, a hub ref or a package
version. A flow may name a moving revision (a branch): the run records the commit that was loaded. The engine names no
model of its own, so a step that uses one and names none is refused when the flow is compiled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

__all__ = ["ModelArchive", "ModelRef", "ModelRefRefused", "parse_archives", "parse_model_ref",
           "step_models"]


class ModelRefRefused(ValueError):
    """A model that is not named as ``name@revision``."""


@dataclass(frozen=True)
class ModelRef:
    """One named model."""

    name: str
    revision: str

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.revision}"

    def __str__(self) -> str:
        return self.ref


def parse_model_ref(value: Any) -> ModelRef:
    """``name@revision`` as a :class:`ModelRef`, else :class:`ModelRefRefused` saying what is missing."""
    if not isinstance(value, str) or not value.strip():
        raise ModelRefRefused(f"no model: got {value!r}, a model is written name@revision")
    name, at, revision = value.strip().rpartition("@")
    if not at:
        raise ModelRefRefused(f"no revision: got {value!r}, a model is written name@revision")
    if not name or not revision:
        raise ModelRefRefused(f"{'no name' if not name else 'no revision'}: got {value!r}, a model is written "
                              f"name@revision")
    return ModelRef(name, revision)


@dataclass(frozen=True)
class ModelArchive:
    """The published archive of a model that is installed as a package: where it comes from and its sha256, which the
    loader checks the installed package against. ``load_overrides``: settings its own configuration needs corrected."""

    url: str
    sha256: str
    load_overrides: Mapping[str, Any]


_ARCHIVE_KEYS = ("url", "sha256", "load_overrides")


def parse_archives(value: Any) -> Dict[str, ModelArchive]:
    """``{name@revision: {url, sha256, load_overrides?}}``, else :class:`ModelRefRefused`."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ModelRefRefused(f"expected a map name@revision -> {{url, sha256}}, got {type(value).__name__}")
    out: Dict[str, ModelArchive] = {}
    for key, body in value.items():
        ref = parse_model_ref(key).ref
        if not isinstance(body, Mapping):
            raise ModelRefRefused(f"{ref}: expected {{url, sha256}}, got {body!r}")
        unknown = sorted(set(body) - set(_ARCHIVE_KEYS))
        if unknown:
            raise ModelRefRefused(f"{ref}: unknown keys {unknown}; an archive states {list(_ARCHIVE_KEYS)}")
        url, sha = body.get("url"), body.get("sha256")
        if not isinstance(url, str) or not url:
            raise ModelRefRefused(f"{ref}: no url")
        if not isinstance(sha, str) or len(sha) != 64 or set(sha) - set("0123456789abcdef"):
            raise ModelRefRefused(f"{ref}: sha256 must be 64 lowercase hex digits, got {sha!r}")
        over = body.get("load_overrides") or {}
        if not isinstance(over, Mapping):
            raise ModelRefRefused(f"{ref}: load_overrides must be a map, got {over!r}")
        out[ref] = ModelArchive(url=url, sha256=sha, load_overrides=dict(over))
    return out


def step_models(step: Any) -> Dict[str, Tuple[ModelRef, ...]]:
    """The detectors a compiled step names, by family: ``{family: (model, ...)}``. Empty for a step that names none."""
    return {str(f): tuple(parse_model_ref(m) for m in named)
            for f, named in dict((getattr(step, "knobs", None) or {}).get("models") or {}).items()}
