"""T5/T7 — the ONE spaCy loader.

Refusals (not named, version / artifact-hash mismatch, missing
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
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _ner_models_double import (  # noqa: E402
    BC5CDR_LOCKED, BC5CDR_UNLOCKED_REASON, EN_NER_BC5CDR_MD_OVERRIDES, GLINER, SPACY, SYNTAX,
    en_core_web_sm, en_ner_bc5cdr_md, model_set as _set, models,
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


def _codes():
    return [(e["outcome"], e.get("reason_code")) for e in NM.load_events()]


# --------------------------------------------------------------------- the flow names, the bundle reads

@pytest.mark.parametrize("block, needle", [
    ([], "must be a mapping"),
    ({"models": []}, "the flow names the models"),
    ({"label_map": {"ORG": "OTHER"}}, "reserved parent"),
    ({"label_map": {"ORG": "HUMAN"}}, "closed parent vocabulary"),
    ({"label_map": {"ORG": "ORG"}, "merge": "nearest"}, "not one of"),
])
def test_what_a_bundle_may_not_say_of_labels(block, needle):
    with pytest.raises(NM.NerModelRefusal) as exc:
        NM.LabelReading.from_block(block)
    assert exc.value.reason_code == NM.MALFORMED_BLOCK and needle in str(exc.value)


def _flow(spacy=(SPACY,), **dependencies):
    step = SimpleNamespace(label="detect_entities", knobs={"models": {"spacy": list(spacy), **models("gliner")}})
    return SimpleNamespace(dependencies={**SYNTAX, **dependencies}, steps=[step])


READING = NM.LabelReading.from_block({"label_map": {"ORG": "ORG", "DATE": "drop"}})


def test_the_step_runs_the_models_the_flow_names_and_the_parser_is_the_runs():
    flow = _flow(spacy=("second_model@1.2.3",), model_archives={
        **SYNTAX["model_archives"], "second_model@1.2.3": {"url": "https://example.invalid/b.whl", "sha256": "a" * 64}})
    chosen = NM.model_set_for(flow, flow.steps[0], READING)
    assert [(m.name, m.version, m.roles) for m in chosen.models] == [
        ("en_core_web_sm", "3.8.0", ("syntax",)), ("second_model", "1.2.3", ("ner",))]
    assert chosen.syntax().name == "en_core_web_sm" and [m.name for m in chosen.ner_models] == ["second_model"]
    assert chosen.ner_models[0].parent_of("ORG") == "ORG" and chosen.ner_models[0].parent_of("DATE") is None
    alone = NM.model_set_for(flow, None, READING)
    assert [m.ref.ref for m in alone.models] == [SPACY] and not alone.ner_models
    assert GLINER not in str(chosen), "a GLiNER detector is not a spaCy package"


def test_set_refusals():
    two = _flow(spacy=(SPACY, "second_model@1.2.3"), model_archives={
        **SYNTAX["model_archives"], "second_model@1.2.3": {"url": "https://example.invalid/b.whl", "sha256": "a" * 64}})
    with pytest.raises(NM.NerModelRefusal, match="`ner_models.merge` is not written"):
        NM.model_sets(two, SimpleNamespace(ner_models={"label_map": {"ORG": "ORG"}}))
    with pytest.raises(NM.NerModelRefusal, match="label_map` is not written") as exc:
        NM.model_sets(_flow(), SimpleNamespace(ner_models=None))
    assert exc.value.reason_code == NM.MISSING_BLOCK and "detect_entities" in str(exc.value)
    with pytest.raises(NM.NerModelRefusal, match="no entry for it"):
        NM.model_sets(_flow(model_archives={}), SimpleNamespace(ner_models={"label_map": {"ORG": "ORG"}}))
    with pytest.raises(NM.NerModelRefusal, match="no parser is named"):
        _set(en_ner_bc5cdr_md()).syntax()


def test_the_recorded_answer_key_covers_the_models_the_label_map_and_merge():
    a = _set(en_core_web_sm()).detector_identity
    assert _set(en_core_web_sm()).detector_identity == a
    assert _set(en_core_web_sm(label_map={"ORG": "ORG", "WORK_OF_ART": "drop"})).detector_identity != a
    assert _set(en_core_web_sm(version="3.7.1")).detector_identity != a
    assert _set(en_core_web_sm(), merge="priority").detector_identity != a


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


def test_a_model_outside_the_effective_set_is_refused():
    other = en_ner_bc5cdr_md()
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
    with NM.bind_model_set(_set(en_core_web_sm(roles=("syntax",), label_map={}), absent)):
        with pytest.raises(NM.NerModelRefusal) as exc:
            _spacy_extract_entities("Patients with diabetes received apixaban.",
                                    {"DISEASE": "CONDITION"})
    assert exc.value.reason_code == NM.LOAD_ERROR
    assert "kgspin_test_absent_ner_model" in str(exc.value)


@requires_bc5cdr
def test_a_load_without_the_declared_overrides_raises_through_the_ner_stage():
    from kgspin_core.execution.ner.spacy import _spacy_extract_entities
    bad = en_ner_bc5cdr_md(load_overrides={})
    with NM.bind_model_set(_set(en_core_web_sm(roles=("syntax",), label_map={}), bad)):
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
    entry = en_ner_bc5cdr_md()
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
    illustrative shape does. Which models run is the flow's to say."""
    tree = ast.parse(LOADER.read_text(encoding="utf-8"))
    docs = _docstring_nodes(tree)
    literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                and isinstance(n.value, str) and id(n) not in docs
                and _MODEL_NAME.search(repr(n.value))]
    assert not literals, literals
