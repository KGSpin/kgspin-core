"""Declared NER model entries for tests .

``src/`` carries no model name and no default model: the artifact declares them.
Most of the suite predates schema 6.3.29 and runs fixture artifacts that declare
no ``ner_models`` block, so ``tests/conftest.py`` binds the AMBIENT set below for
every test — the test declaring its model, exactly as a 6.3.29 bundle would. An
artifact that DOES declare a block wins (the executor binds its effective set),
and a test marked ``no_ambient_ner_models`` sees what production sees: nothing
bound, so the first model use refuses ``missing_block``.

The archive pins (``artifact_url`` / ``artifact_sha256``) are kgspin-blueprint's
``references/ner_models.yaml`` entries (T2) and core's ``uv.lock``; the optional
``model_tree_sha256`` was measured with
:func:`kgspin_core.execution.ner_models.model_tree_sha256` on 2026-10-21.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from kgspin_core.execution.ner_models import NerModelSet, canonical_overrides_sha256

#: en_core_web_sm 3.8.0 — its own `ner.labels`, read from the installed model
EN_CORE_WEB_SM_LABELS = (
    "CARDINAL", "DATE", "EVENT", "FAC", "GPE", "LANGUAGE", "LAW", "LOC", "MONEY",
    "NORP", "ORDINAL", "ORG", "PERCENT", "PERSON", "PRODUCT", "QUANTITY", "TIME",
    "WORK_OF_ART",
)
EN_CORE_WEB_SM_TREE_SHA256 = "81160f80dfefb684976731b365eab4c47da91305c36b8165f68d30a1d7c48067"
#: the archive (wheel) and its hash — what uv.lock and blueprint's registry pin
EN_CORE_WEB_SM_URL = ("https://github.com/explosion/spacy-models/releases/download/"
                      "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl")
EN_CORE_WEB_SM_SHA256 = "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"

#: en_ner_bc5cdr_md 0.5.4 (scispaCy, plain spaCy components) — its `ner.labels`
EN_NER_BC5CDR_MD_LABELS = ("CHEMICAL", "DISEASE")
EN_NER_BC5CDR_MD_TREE_SHA256 = "38f9173e26309edc9c7545086713cbc742f3c9118cd9478d314bba25aec33f65"
EN_NER_BC5CDR_MD_URL = ("https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/"
                        "en_ner_bc5cdr_md-0.5.4.tar.gz")
EN_NER_BC5CDR_MD_SHA256 = "ffc73130a710edf851206199720cb2c744a043e032f5da6ba4bb36863deca778"
#: the 2026-10-21 measurement: spaCy 3.8 rejects the config's string "True"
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

MIT_NOTICE = ("Copyright (C) 2016-2024 ExplosionAI GmbH, Matthew Honnibal, Ines Montani. "
              "Permission is hereby granted, free of charge, to any person obtaining a copy "
              "of this software ... (MIT License)")
BC5CDR_NOTICE = ("en_ner_bc5cdr_md 0.5.4, Allen Institute for AI (scispaCy), CC BY-SA 3.0; "
                 "trained on the BioCreative V CDR corpus (BC5CDR), terms recorded separately")


def en_core_web_sm(roles=("syntax", "ner"), label_map: Dict[str, str] = None,
                   **over: Any) -> Dict[str, Any]:
    """The back-compat entry: identity label_map over the model's 18 labels."""
    entry = {
        "name": "en_core_web_sm", "version": "3.8.0",
        "artifact_sha256": EN_CORE_WEB_SM_SHA256, "artifact_url": EN_CORE_WEB_SM_URL,
        "model_tree_sha256": EN_CORE_WEB_SM_TREE_SHA256, "language": "en",
        "roles": list(roles), "load_overrides": {},
        "overrides_sha256": canonical_overrides_sha256({}),
        "license": "MIT", "attribution_notice": MIT_NOTICE,
        "labels": list(EN_CORE_WEB_SM_LABELS),
        "label_map": (dict(label_map) if label_map is not None else
                      ({lab: lab for lab in EN_CORE_WEB_SM_LABELS} if "ner" in roles else {})),
    }
    entry.update(over)
    return entry


def en_ner_bc5cdr_md(label_map: Dict[str, str] = None, **over: Any) -> Dict[str, Any]:
    entry = {
        "name": "en_ner_bc5cdr_md", "version": "0.5.4",
        "artifact_sha256": EN_NER_BC5CDR_MD_SHA256, "artifact_url": EN_NER_BC5CDR_MD_URL,
        "model_tree_sha256": EN_NER_BC5CDR_MD_TREE_SHA256, "language": "en",
        "roles": ["ner"], "load_overrides": dict(EN_NER_BC5CDR_MD_OVERRIDES),
        "overrides_sha256": canonical_overrides_sha256(EN_NER_BC5CDR_MD_OVERRIDES),
        "license": "CC-BY-SA-3.0", "attribution_notice": BC5CDR_NOTICE,
        "labels": list(EN_NER_BC5CDR_MD_LABELS),
        "label_map": dict(label_map) if label_map is not None else
        {"CHEMICAL": "CHEMICAL", "DISEASE": "DISEASE"},
    }
    entry.update(over)
    return entry


def block(*models: Dict[str, Any], merge: str = "vote", **extra: Any) -> Dict[str, Any]:
    """A compiled ``ner_models`` block."""
    out: Dict[str, Any] = {"merge": merge, "models": list(models)}
    out.update(extra)
    return out


def declared_copy(artifact: "Path | str", out_dir: "Path | str") -> "Path":
    """A copy of a compiled artifact that predates schema 6.3.29, carrying the tests'
    declared en_core_web_sm block — for a SUBPROCESS run (``run_extract``), where the
    ambient binding cannot reach. The checked-in artifact is never touched."""
    import json

    src = Path(artifact)
    data = json.loads(src.read_text(encoding="utf-8"))
    data.setdefault("ner_models", block(en_core_web_sm()))
    out = Path(out_dir) / f"{src.parent.name}-{src.stem}-declared.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    return out


def ambient_set() -> NerModelSet:
    return NerModelSet.from_mapping(block(en_core_web_sm()), source="tests:ambient")


__all__: List[str] = [
    "BC5CDR_LOCKED", "BC5CDR_UNLOCKED_REASON",
    "EN_CORE_WEB_SM_LABELS", "EN_NER_BC5CDR_MD_LABELS", "EN_NER_BC5CDR_MD_OVERRIDES",
    "ambient_set", "block", "en_core_web_sm", "en_ner_bc5cdr_md",
]
