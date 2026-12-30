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


def test_span_completion_stops_at_a_clause_boundary():

    from kgspin_core.execution._span_completion import SpanCompletionPolicy, extend_surface
    from kgspin_core.surface import dispatch

    assert "Span completion does not extend a name across one." in LIMITATIONS
    policy = SpanCompletionPolicy(enabled=True, max_extension_tokens=4, corporate_designators=frozenset({"ltd"}))
    with dispatch.bind({}):
        for joint in ("–", ":", " – ", ": "):             # en dash, colon
            assert extend_surface("Lorem", f"Lorem{joint}Ltd sells widgets.", policy) == "Lorem"
        assert extend_surface("Lorem", "Lorem Ltd sells widgets.", policy) == "Lorem Ltd"


def test_what_a_sentence_says_is_read_from_its_parse_and_a_short_word_list():
    from kgspin_core.execution.ner_models import bind_model_set
    from kgspin_core.flow import _assertion
    from kgspin_core.utils.nlp import get_nlp_full
    from tests._ner_models_double import ambient_set

    _stated("What a sentence denies or only supposes is read from its parse and a short word list.")
    policy = _assertion.Policy(True, ("failed to",), 1.0, ("may",), 1.0, 1, 1)
    orvik, harvell = "Orvik Corporation", "Harvell Corporation"
    with bind_model_set(ambient_set()):
        nlp = get_nlp_full()
        for text, word, refused in (
                (f"Did {orvik} acquire {harvell}?", "acquire", False),
                (f"{orvik} agreed to acquire {harvell}, subject to approval.", "acquire", False),
                (f"{orvik} refused to acquire {harvell}.", "acquire", False),
                (f"It is not untrue that {orvik} acquired {harvell}.", "acquired", True),
                (f"{orvik} had not acquired {harvell} until May.", "acquired", True)):
            at = [(text.index(w), text.index(w) + len(w)) for w in (orvik, harvell, word)]
            assert (_assertion.against(nlp(text), text, at[:2], at[2:], policy) is not None) is refused, text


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
    assert not match_anchor("Board of Directors", "director", requested_match="word_boundary").matched
    assert match_anchor("Board Director", "director", requested_match="word_boundary").matched
    row = "Jane Roe\nDirectors since 2019\n"
    assert not match_adjacent_row(row, "Jane Roe", "director", rows=[(0, len(row))]).matched


def test_the_spacy_pipeline_check_trusts_the_install_record(monkeypatch):
    from kgspin_core.execution import ner_models as nm

    _stated("The spaCy pipeline check trusts the install record.")
    entry = nm.NerModelEntry(name="lorem_pipeline", version="1.0.0", artifact_sha256="a" * 64, roles=("syntax",),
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
        "template": "lorem", "task": "extract", "consensus": {"shot_groups": [{"n": 3, "model_slot": "primary"}],
                                           "keep_if_agreement_at_least": 1, "max_parallel": 1,
                                           "judge": {"enabled": False}}})
    [window] = ab.agentic_consensus(state, step, SimpleNamespace(services={}))["agentic_extraction"]
    assert window["shots"] == [0, 1, 2]
    assert (window["model"], window["tokens_used"], window["prompt_sha256"], window["response_sha256"]) == \
        ("model-0", 10, "prompt-0", "response-0")
    assert "consensus_merge" in events
