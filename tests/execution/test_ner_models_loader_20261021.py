"""T5/T7 — the ONE declared-model loader.

Refusals (undeclared, version / artifact-hash / overrides-hash mismatch, missing
block, load failure), the structured ``ner_model_load`` events, the shared pinned
load behind the full and tokenizer views, the bc5cdr load-override pin (a
2026-10-21 measurement), and the lint that keeps ``spacy.load(`` and model names
inside the loader.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _ner_models_double import (  # noqa: E402
    BC5CDR_LOCKED, BC5CDR_UNLOCKED_REASON, EN_NER_BC5CDR_MD_OVERRIDES, block, en_core_web_sm,
    en_ner_bc5cdr_md,
)
from kgspin_core.execution import ner_models as NM  # noqa: E402

SRC = Path(__file__).resolve().parents[2] / "src" / "kgspin_core"
LOADER = SRC / "execution" / "ner_models.py"
requires_bc5cdr = pytest.mark.skipif(not BC5CDR_LOCKED, reason=BC5CDR_UNLOCKED_REASON)


@pytest.fixture(autouse=True)
def _fresh_registry():
    NM.reset_for_tests()
    yield
    NM.reset_for_tests()


def _set(*models, merge="vote"):
    return NM.NerModelSet.from_mapping(block(*models, merge=merge))


def _codes():
    return [(e["outcome"], e.get("reason_code")) for e in NM.load_events()]


# --------------------------------------------------------------------- parse

@pytest.mark.parametrize("mutate, code, needle", [
    (lambda e: e.update(version=""), NM.MALFORMED_BLOCK, "declares no `version`"),
    (lambda e: e.update(artifact_url=""), NM.MALFORMED_BLOCK, "declares no `artifact_url`"),
    (lambda e: e.update(license=""), NM.MALFORMED_BLOCK, "declares no `license`"),
    (lambda e: e.update(attribution_notice=""), NM.MALFORMED_BLOCK, "attribution_notice"),
    (lambda e: e["label_map"].pop("PERSON"), NM.MALFORMED_BLOCK, "missing ['PERSON']"),
    (lambda e: e["label_map"].update(BOGUS="ORG"), NM.MALFORMED_BLOCK, "unknown ['BOGUS']"),
    (lambda e: e["label_map"].update(ORG="OTHER"), NM.MALFORMED_BLOCK, "reserved parent"),
    (lambda e: e["label_map"].update(ORG="HUMAN"), NM.MALFORMED_BLOCK, "closed parent vocabulary"),
    (lambda e: e.update(load_overrides={"x": 1}), NM.OVERRIDES_HASH_MISMATCH, "hash to"),
    (lambda e: e.update(roles=["tokenize"]), NM.MALFORMED_BLOCK, "roles"),
])
def test_entry_refusals(mutate, code, needle):
    entry = en_core_web_sm()
    mutate(entry)
    with pytest.raises(NM.NerModelRefusal) as exc:
        _set(entry)
    assert exc.value.reason_code == code and needle in str(exc.value)


def test_set_refusals():
    with pytest.raises(NM.NerModelRefusal, match="exactly one `syntax`"):
        _set(en_ner_bc5cdr_md())                                    # zero syntax
    with pytest.raises(NM.NerModelRefusal, match="exactly one `syntax`"):
        _set(en_core_web_sm(), en_ner_bc5cdr_md(roles=["syntax", "ner"]))
    with pytest.raises(NM.NerModelRefusal, match="need a declared `merge`"):
        _set(en_core_web_sm(), en_ner_bc5cdr_md(), merge="")
    with pytest.raises(NM.NerModelRefusal, match="no `ner` role but declares a label_map"):
        _set(en_core_web_sm(roles=["syntax"], label_map={"PERSON": "PERSON"}))
    with pytest.raises(NM.NerModelRefusal) as exc:
        NM.NerModelsDeclaration.from_block(None)
    assert exc.value.reason_code == NM.MISSING_BLOCK


def test_genre_override_replaces_the_domain_set_wholesale():
    decl = NM.NerModelsDeclaration.from_block(block(
        en_core_web_sm(),
        by_genre={"clinical_trial": block(en_core_web_sm(), en_ner_bc5cdr_md())}))
    assert [m.name for m in decl.effective(None).models] == ["en_core_web_sm"]
    assert [m.name for m in decl.effective("press_release").models] == ["en_core_web_sm"]
    clin = decl.effective("clinical_trial")
    assert [m.name for m in clin.models] == ["en_core_web_sm", "en_ner_bc5cdr_md"]
    assert clin.source == "genre:clinical_trial" and clin.digest != decl.domain.digest


def test_digest_covers_the_label_map_and_the_overrides():
    a = _set(en_core_web_sm()).digest
    lm = {lab: lab for lab in en_core_web_sm()["label_map"]}
    lm["WORK_OF_ART"] = "drop"
    assert _set(en_core_web_sm(label_map=lm)).digest != a
    assert _set(en_core_web_sm()).digest == a


# --------------------------------------------------------------------- loads

def test_declared_model_loads_once_and_both_views_share_it():
    with NM.bind_model_set(_set(en_core_web_sm())):
        from kgspin_core.utils.nlp import get_nlp_full, get_nlp_tokenizer
        full = get_nlp_full()
        tok = get_nlp_tokenizer()
        assert tok._nlp is full._nlp and get_nlp_full()._nlp is full._nlp
        assert "parser" in full.pipe_names and "parser" not in tok.pipe_names
    loaded = [e for e in NM.load_events() if e["outcome"] == "loaded"]
    assert len(loaded) == 1
    ev = loaded[0]
    for key in ("event", "name", "version", "artifact_sha256", "overrides_sha256", "role",
                "outcome", "spacy_version", "rss_delta_bytes", "duration_ms"):
        assert key in ev, key
    assert ev["event"] == "ner_model_load" and ev["role"] == "syntax,ner"


def test_tokenizer_view_tokens_equal_a_separate_disabled_load():
    """R1: folding the Sprint-31 tokenizer-only load into a VIEW of the one pinned
    load must not move a token (text or offset)."""
    import spacy
    import en_core_web_sm as pkg

    separate = spacy.load(Path(pkg.__file__).parent / "en_core_web_sm-3.8.0",
                          disable=["tagger", "parser", "lemmatizer", "ner"])
    texts = ["Halcyon Dynamics, Inc. (\"Halcyon\") reported $4.2bn in FY2025 revenue.",
             "Dr. Mara Quill, its CEO, joined from Quorvex Corp-based U.S. labs on 3/14/24.",
             "The 10-K's Item 7A — market risk — lists e.g. FX, rates & commodities."]
    with NM.bind_model_set(_set(en_core_web_sm())):
        from kgspin_core.utils.nlp import get_nlp_tokenizer
        view = get_nlp_tokenizer()
        for t in texts:
            assert [(x.text, x.idx) for x in view(t)] == [(x.text, x.idx) for x in separate(t)]
        assert ([[(x.text, x.idx) for x in d] for d in view.pipe(texts, batch_size=2)]
                == [[(x.text, x.idx) for x in separate(t)] for t in texts])


@pytest.mark.no_ambient_ner_models
def test_missing_block_refuses_and_is_not_an_oserror():
    from kgspin_core.utils.nlp import get_nlp_full
    with pytest.raises(NM.NerModelRefusal) as exc:
        get_nlp_full()
    assert exc.value.reason_code == NM.MISSING_BLOCK
    assert not isinstance(exc.value, OSError), "the missing-model guards would absorb it"
    assert ("refused", NM.MISSING_BLOCK) in _codes()


def test_version_artifact_and_install_refusals():
    cases = [
        (en_core_web_sm(version="3.7.1"), NM.VERSION_MISMATCH, "refused"),
        (en_core_web_sm(artifact_sha256="0" * 64), NM.ARTIFACT_HASH_MISMATCH, "refused"),
        (en_core_web_sm(artifact_url="https://example.invalid/sm.whl"),
         NM.ARTIFACT_HASH_MISMATCH, "refused"),
        (en_core_web_sm(model_tree_sha256="1" * 64), NM.ARTIFACT_HASH_MISMATCH, "refused"),
        (en_core_web_sm(name="en_core_web_xx_not_installed"), NM.LOAD_ERROR, "failed"),
    ]
    for entry, code, outcome in cases:
        with NM.bind_model_set(_set(entry)):
            from kgspin_core.utils.nlp import get_nlp_full
            with pytest.raises(NM.NerModelRefusal) as exc:
                get_nlp_full()
            assert exc.value.reason_code == code
            with pytest.raises(NM.NerModelRefusal):       # remembered, not retried
                get_nlp_full()
        assert (outcome, code) in _codes()


def test_overrides_hash_mismatch_refuses_at_load():
    entry = NM.NerModelEntry.from_mapping(en_core_web_sm())
    tampered = NM.NerModelEntry(**{**entry.__dict__, "load_overrides": {"nlp.batch_size": 7}})
    s = NM.NerModelSet(models=(tampered,), merge="vote")
    with NM.bind_model_set(s):
        with pytest.raises(NM.NerModelRefusal) as exc:
            NM.syntax_pipeline()
    assert exc.value.reason_code == NM.OVERRIDES_HASH_MISMATCH
    assert ("refused", NM.OVERRIDES_HASH_MISMATCH) in _codes()


def test_a_model_outside_the_effective_set_is_refused():
    other = NM.NerModelEntry.from_mapping(en_ner_bc5cdr_md())
    with NM.bind_model_set(_set(en_core_web_sm())):
        with pytest.raises(NM.NerModelRefusal) as exc:
            NM.ner_pipeline(other)
    assert exc.value.reason_code == NM.UNDECLARED
    assert ("refused", NM.UNDECLARED) in _codes()


def test_failed_load_raises_through_the_ner_stage():
    """Regression for the deleted ``ner/spacy.py:24-25`` (warn + return None, so the
    stage read zero hits): a declared model that cannot load RAISES. The model here is
    declared but installed nowhere."""
    from kgspin_core.execution.ner.spacy import _spacy_extract_entities
    absent = en_ner_bc5cdr_md(name="kgspin_test_absent_ner_model")
    with NM.bind_model_set(_set(en_core_web_sm(roles=["syntax"], label_map={}), absent)):
        with pytest.raises(NM.NerModelRefusal) as exc:
            _spacy_extract_entities("Patients with diabetes received apixaban.",
                                    {"DISEASE": "CONDITION"})
    assert exc.value.reason_code == NM.LOAD_ERROR
    assert "kgspin_test_absent_ner_model" in str(exc.value)


@requires_bc5cdr
def test_a_load_without_the_declared_overrides_raises_through_the_ner_stage():
    from kgspin_core.execution.ner.spacy import _spacy_extract_entities
    bad = en_ner_bc5cdr_md(load_overrides={}, overrides_sha256=NM.canonical_overrides_sha256({}))
    with NM.bind_model_set(_set(en_core_web_sm(roles=["syntax"], label_map={}), bad)):
        with pytest.raises(NM.NerModelRefusal) as exc:
            _spacy_extract_entities("Patients with diabetes received apixaban.",
                                    {"DISEASE": "CONDITION"})
    assert exc.value.reason_code == NM.LOAD_ERROR
    assert "include_static_vectors" in str(exc.value)


# ------------------------------------------------- bc5cdr load overrides (T7)

FIXTURE = ("Semaglutide reduced weight in patients with diabetes; apixaban prevented "
           "stroke in patients with leukemia.")
# source: a constructed sentence naming the four terms of a 2026-10-21
# in-process measurement (no ClinicalTrials.gov text is committed — plan R11).


@requires_bc5cdr
def test_bc5cdr_loads_in_process_with_its_declared_overrides():
    entry = NM.NerModelEntry.from_mapping(en_ner_bc5cdr_md())
    with NM.bind_model_set(_set(en_core_web_sm(), en_ner_bc5cdr_md())):
        nlp = NM.ner_pipeline(entry)
        ents = {(e.text, e.label_) for e in nlp(FIXTURE).ents}
    assert ents == {("Semaglutide", "CHEMICAL"), ("diabetes", "DISEASE"),
                    ("apixaban", "CHEMICAL"), ("stroke", "DISEASE"), ("leukemia", "DISEASE")}
    ev = [e for e in NM.load_events() if e["name"] == "en_ner_bc5cdr_md"][0]
    assert ev["outcome"] == "loaded"
    assert "W095" in ev.get("warnings", []), "the model-version warning is recorded, not hidden"


@requires_bc5cdr
def test_bc5cdr_without_the_override_still_fails_upstream():
    """R4b: the override works around an upstream config defect. When a release
    fixes it, this assertion fails and the registry entry is revisited."""
    import spacy
    import en_ner_bc5cdr_md as pkg
    with pytest.raises(Exception, match="include_static_vectors"):
        spacy.load(Path(pkg.__file__).parent / "en_ner_bc5cdr_md-0.5.4")
    # ...and with it, the same load succeeds outside the loader too
    spacy.load(Path(pkg.__file__).parent / "en_ner_bc5cdr_md-0.5.4",
               config=dict(EN_NER_BC5CDR_MD_OVERRIDES))


def test_an_override_the_pin_does_not_list_is_refused():
    extra = dict(EN_NER_BC5CDR_MD_OVERRIDES, **{"nlp.batch_size": 64})
    with pytest.raises(NM.NerModelRefusal) as exc:
        _set(en_core_web_sm(), en_ner_bc5cdr_md(load_overrides=extra))
    assert exc.value.reason_code == NM.OVERRIDES_HASH_MISMATCH


# --------------------------------------------------------------------- lint

_MODEL_NAME = re.compile(r"""["'](?:[a-z]{2,3}_(?:core|ner|dep|trf)_[A-Za-z0-9_]+)["']""")


def _docstring_nodes(tree: ast.AST) -> set:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                out.add(id(body[0].value))
    return out


def test_no_spacy_load_outside_the_loader():
    """VP Eng condition: one loader. No ``spacy.load(`` call and no model-name
    string literal anywhere in ``src/`` but ``execution/ner_models.py``."""
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        if path == LOADER:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docs = _docstring_nodes(tree)  # prose may name a model; code may not
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "load" and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "spacy"):
                offenders.append(f"{path.relative_to(SRC)}:{node.lineno} spacy.load(")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and id(node) not in docs:
                for m in _MODEL_NAME.finditer(repr(node.value)):
                    offenders.append(f"{path.relative_to(SRC)}:{node.lineno} {m.group(0)}")
    assert not offenders, "declared models are loaded by execution/ner_models.py only:\n" + \
        "\n".join(offenders)


def test_the_loader_itself_names_no_model():
    """The loader holds no model name in CODE either — only its docstring's
    illustrative shape does. Which models run is the artifact's to say."""
    tree = ast.parse(LOADER.read_text(encoding="utf-8"))
    docs = _docstring_nodes(tree)
    literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                and isinstance(n.value, str) and id(n) not in docs
                and _MODEL_NAME.search(repr(n.value))]
    assert not literals, literals
