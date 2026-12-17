"""Each limitation `KNOWN_LIMITATIONS.md` states here is still how the code behaves, and the file still states it.

When one of these tests fails because the behaviour changed, the limitation is gone: remove its entry from
`KNOWN_LIMITATIONS.md` and the test with it.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
LIMITATIONS = (REPO / "KNOWN_LIMITATIONS.md").read_text(encoding="utf-8")


def _stated(heading: str) -> None:
    assert f"- **{heading}**" in LIMITATIONS, f"KNOWN_LIMITATIONS.md no longer states: {heading}"


def test_a_clause_ends_at_every_colon_semicolon_em_dash_and_en_dash_between_digits_too():
    from kgspin_core.execution._licensing_clause_window import LicensingWindowPolicy, split_clauses
    from kgspin_core.execution._native_precision import HARD_BOUNDARY_CHARS

    _stated("A clause ends at every colon, semicolon, em dash and en dash, between digits too.")
    assert set(HARD_BOUNDARY_CHARS) == set(";:—–")
    for sentence, left in (("From 2019–2021 Lorem licensed Ipsum.", "From 2019"),
                           ("At 10:30 Lorem licensed Ipsum.", "At 10")):
        spans = split_clauses(sentence, LicensingWindowPolicy())
        assert len(spans) == 2 and sentence[slice(*spans[0])] == left
    # the ASCII hyphen is not a boundary
    assert len(split_clauses("From 2019-2021 Lorem licensed Ipsum.", LicensingWindowPolicy())) == 1


def test_span_completion_stops_at_a_clause_boundary_only_under_its_setting():
    from kgspin_core.execution._span_completion import SpanCompletionPolicy, extend_surface

    assert "`safety.never_cross_sentence_boundary`" in LIMITATIONS
    on = SpanCompletionPolicy(enabled=True)
    off = SpanCompletionPolicy(enabled=True, never_cross_sentence_boundary=False)
    assert on.never_cross_sentence_boundary is True     # the default
    for joined in ("Ipsum–Dolor", "Ipsum:Dolor"):         # en dash, colon
        sentence = f"Lorem {joined} sells widgets."
        assert extend_surface("Lorem", sentence, on) == "Lorem"
        assert extend_surface("Lorem", sentence, off) == f"Lorem {joined}"
    # the ASCII hyphen is not a boundary: the name extends across it with the setting on
    assert extend_surface("Lorem", "Lorem Ipsum-Dolor sells widgets.", on) == "Lorem Ipsum-Dolor"


def test_self_reference_keys_keep_letters_and_digits_only():
    from kgspin_core.execution import _self_reference_case as case
    from kgspin_core.flow.spine_bindings import _self_ref_key

    _stated("Self-reference keys keep letters and digits only.")
    assert _self_ref_key("U.S.") == _self_ref_key("US") == _self_ref_key("us") == "us"
    text = "The Company sells lorem. Later the Company sold ipsum."
    pattern = case.build(["the Company"], ["the Company"])
    assert [h.span() for h in case.finditer(pattern, text.lower(), text)] == [(31, 42)]
    assert not case.written_agrees("The Company", "the Company")


def test_role_words_match_whole_words_only():
    from kgspin_core.execution.anchor_match import match_adjacent_row, match_anchor

    _stated("Role words match whole words only.")
    assert not match_anchor("Board of Directors", "director").matched
    assert match_anchor("Board Director", "director").matched
    row = "Jane Roe\nDirectors since 2019\n"
    assert not match_adjacent_row(row, "Jane Roe", "director", rows=[(0, len(row))]).matched


def test_the_spacy_pipeline_check_trusts_the_install_record(monkeypatch):
    from kgspin_core.execution import ner_models as nm

    _stated("The spaCy pipeline check trusts the install record.")
    entry = nm.NerModelEntry(name="lorem_pipeline", version="1.0.0", artifact_sha256="a" * 64, language="en",
                             roles=("syntax",), load_overrides={}, overrides_sha256="", license="MIT",
                             attribution_notice="", label_set=(), label_map={},
                             artifact_url="https://example.invalid/lorem_pipeline-1.0.0.whl")
    record = {"url": entry.artifact_url, "archive_info": {"hashes": {"sha256": entry.artifact_sha256}}}
    monkeypatch.setattr(nm.importlib.metadata, "distribution",
                        lambda name: SimpleNamespace(read_text=lambda f: json.dumps(record)))

    def hashed(*_a, **_k):
        raise AssertionError("an installed file was hashed")
    monkeypatch.setattr(nm, "_installed_differs_from_archive", hashed)
    monkeypatch.setattr(nm, "_file_sha256", hashed)
    nm._verify_archive(entry)    # accepted on the record alone


def test_a_consensus_window_reports_the_first_shots_call(monkeypatch):
    # agentic_consensus run with fakes in place of the prompt, the backend and the shots' calls: no LLM is called
    from kgspin_core.flow import agentic_bindings as ab

    _stated("A consensus run's merged window reports the first shot's call.")
    text = "Lorem sells Ipsum."

    class _Prompt:
        stamp: dict = {}

        def __init__(self, *_a, **_k):
            pass

        def windows(self, _state, _text):
            return ["w0"]

    def run_pass(*, shot, **_k):
        i = shot["shot"]
        return [{"chunk": 0, "chunk_start": 0, "chunk_text": text, "provider": "lorem-provider", "model": f"model-{i}",
                 "tokens_used": 10 + i, "prompt_sha256": f"prompt-{i}", "response_sha256": f"response-{i}",
                 "error": None, "shot": i, "group": 0, "entities": [], "relationships": []}]

    monkeypatch.setattr(ab, "_Prompt", _Prompt)
    monkeypatch.setattr(ab, "resolve_slot", lambda _ctx, _slot: (object(), "lorem-provider", "model-0", "bound"))
    monkeypatch.setattr(ab, "upstream_pin", lambda _backend: None)
    monkeypatch.setattr(ab, "_run_pass", run_pass)
    events = []
    monkeypatch.setattr(ab, "_sb", lambda: SimpleNamespace(
        _mark=lambda *a, **_k: events.append(a[2]), _bundle=lambda _ctx: None, _normalize=str.lower,
        _emit=lambda **ports: ports))
    state = SimpleNamespace(one=lambda _name: {"text": text}, put=lambda _name, value: value,
                            emit=lambda _event: None, signals=SimpleNamespace(suppress=lambda *_a, **_k: None))
    step = SimpleNamespace(capability=SimpleNamespace(name="agentic_consensus"), knobs={
        "template": "lorem", "consensus": {"shot_groups": [{"n": 3, "model_slot": "primary"}],
                                           "keep_if_agreement_at_least": 1}})
    [window] = ab.agentic_consensus(state, step, SimpleNamespace(services={}))["agentic_extraction"]
    assert window["shots"] == [0, 1, 2]
    assert (window["model"], window["tokens_used"], window["prompt_sha256"], window["response_sha256"]) == \
        ("model-0", 10, "prompt-0", "response-0")
    assert "consensus_merge" in events
