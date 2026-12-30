"""The models the tests name, in the forms a flow and a run hold them.

``src/`` carries no model name and no default model: the flow names each one. ``tests/conftest.py`` binds the AMBIENT
set below for every test, as the executor binds a step's set, so a test that calls a parse or a step function directly
has a parser. A flow run through the executor names its own, and a test marked ``no_ambient_ner_models`` sees what
production sees outside a run: nothing bound, so the first use refuses ``missing_block``.

The archive pins are kgspin-blueprint's ``references/ner_models.yaml`` entries and core's ``uv.lock``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from kgspin_core.execution.ner_models import NerModelEntry, NerModelSet

#: The models of the shipped flows, as a flow writes them
SPACY = "en_core_web_sm@3.8.0"
GLINER = "urchade/gliner_medium-v2.1@40ec419335d09393f298636f471328b722c6da9e"
RELEX = "knowledgator/gliner-relex-large-v1.0@4aedc9226a5ac9e2f6b5ea3e91c1ee577c88a290"

#: en_core_web_sm 3.8.0 — its own `ner.labels`, read from the installed model
EN_CORE_WEB_SM_LABELS = (
    "CARDINAL", "DATE", "EVENT", "FAC", "GPE", "LANGUAGE", "LAW", "LOC", "MONEY",
    "NORP", "ORDINAL", "ORG", "PERCENT", "PERSON", "PRODUCT", "QUANTITY", "TIME",
    "WORK_OF_ART",
)
#: the archive (wheel) and its hash — what uv.lock and blueprint's registry pin
EN_CORE_WEB_SM_URL = ("https://github.com/explosion/spacy-models/releases/download/"
                      "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl")
EN_CORE_WEB_SM_SHA256 = "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"

#: en_ner_bc5cdr_md 0.5.4 (scispaCy, plain spaCy components) — its `ner.labels`
EN_NER_BC5CDR_MD_LABELS = ("CHEMICAL", "DISEASE")
EN_NER_BC5CDR_MD_URL = ("https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/"
                        "en_ner_bc5cdr_md-0.5.4.tar.gz")
EN_NER_BC5CDR_MD_SHA256 = "ffc73130a710edf851206199720cb2c744a043e032f5da6ba4bb36863deca778"
#: spaCy 3.8 rejects the config's string "True"
EN_NER_BC5CDR_MD_OVERRIDES = {
    "components.ner.model.tok2vec.embed.include_static_vectors": True,
    "components.tok2vec.model.embed.include_static_vectors": True,
}

#: core's lock carries en_core_web_sm only; scispaCy (bc5cdr) returns
#: with clinical. A test that LOADS bc5cdr skips with this reason until the lock pins it
#: again; the entry above stays, as declaration data for the loader's refusals.
BC5CDR_LOCKED = 'name = "en-ner-bc5cdr-md"' in (
    Path(__file__).resolve().parents[1] / "uv.lock").read_text(encoding="utf-8")
BC5CDR_UNLOCKED_REASON = ("en_ner_bc5cdr_md is not pinned in core's uv.lock (the only spaCy pipeline it pins "
                          "is en_core_web_sm), so a test that loads it is skipped")

#: A bundle's label map that keeps every label of the parser's own detector as the parent of its name
IDENTITY_MAP = {label: label for label in EN_CORE_WEB_SM_LABELS}

#: What a flow's `dependencies` must hold for a step that parses or runs the spaCy detector
SYNTAX = {"syntax_model": SPACY,
          "model_archives": {SPACY: {"url": EN_CORE_WEB_SM_URL, "sha256": EN_CORE_WEB_SM_SHA256}}}


def models(*families: str) -> Dict[str, List[str]]:
    """A detection step's ``models`` for the named families, at the shipped flows' pins."""
    return {family: [{"spacy": SPACY, "gliner": GLINER}[family]] for family in families}


def unnamed_models(capability: Any, written: Mapping[str, Any], families: Sequence[str] = ("spacy",)) -> Dict[str, Any]:
    """The model knobs ``written`` leaves out of a step that must name one, at the shipped flows' pins."""
    seat = capability.name not in ("detect_entities", "evidence_model_ner")
    named = {"models": models(*(("gliner",) if seat else families)), "model": RELEX}
    return {k: v for k, v in named.items() if k in capability.knobs and k not in written}


def with_models(flow: Mapping[str, Any], families: Sequence[str] = ("spacy",)) -> Dict[str, Any]:
    """A copy of a flow document with the shipped flows' models written wherever a flow must name one and this one
    does not: ``families`` on a detection step."""
    from kgspin_core.capabilities.registry import CAPABILITIES

    steps = [{**unnamed_models(CAPABILITIES[s["step"]], s, families), **s} for s in flow["flow"]]
    return {**flow, "flow": steps, "dependencies": {**SYNTAX, **dict(flow.get("dependencies") or {})}}


def en_core_web_sm(roles: Sequence[str] = ("syntax", "ner"), label_map: Optional[Mapping[str, str]] = None,
                   **over: Any) -> NerModelEntry:
    return NerModelEntry(**{
        "name": "en_core_web_sm", "version": "3.8.0", "artifact_sha256": EN_CORE_WEB_SM_SHA256,
        "artifact_url": EN_CORE_WEB_SM_URL, "roles": tuple(roles),
        "label_map": dict(IDENTITY_MAP if label_map is None else label_map), **over})


def en_ner_bc5cdr_md(label_map: Optional[Mapping[str, str]] = None, **over: Any) -> NerModelEntry:
    return NerModelEntry(**{
        "name": "en_ner_bc5cdr_md", "version": "0.5.4", "artifact_sha256": EN_NER_BC5CDR_MD_SHA256,
        "artifact_url": EN_NER_BC5CDR_MD_URL, "roles": ("ner",), "load_overrides": dict(EN_NER_BC5CDR_MD_OVERRIDES),
        "label_map": dict({"CHEMICAL": "CHEMICAL", "DISEASE": "DISEASE"} if label_map is None else label_map), **over})


def model_set(*entries: NerModelEntry, merge: str = "vote") -> NerModelSet:
    return NerModelSet(models=tuple(entries), merge=merge, source="the test")


def ambient_set() -> NerModelSet:
    return model_set(en_core_web_sm())


__all__: List[str] = [
    "BC5CDR_LOCKED", "BC5CDR_UNLOCKED_REASON", "EN_CORE_WEB_SM_LABELS", "EN_NER_BC5CDR_MD_LABELS",
    "EN_NER_BC5CDR_MD_OVERRIDES", "GLINER", "IDENTITY_MAP", "RELEX", "SPACY", "SYNTAX", "ambient_set",
    "en_core_web_sm", "en_ner_bc5cdr_md", "model_set", "models", "unnamed_models", "with_models",
]
