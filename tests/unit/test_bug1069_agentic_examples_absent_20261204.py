"""BUG-1069 (release unit 13): ``agentic_flash`` runs on a bundle that declares no examples. Scripted replies; no
network, no model; invented names only.

The flow shows the bundle's declared examples (``include_examples: true``). On an artifact that declares none, the
pass used to REFUSE ("include_examples is on but the artifact declares no positive_examples or negative_examples"),
so the graph was empty on every bundle without examples, both shipped twowiki examples among them. Now the examples
section is omitted for that render and the pass's ledger event says so (``examples_withheld``); a bundle that declares
examples still shows them.
"""
from __future__ import annotations

import json
import re

from kgspin_core.flow.native_bundle import NativeBundle

from tests._round import round_bundle
from tests.unit.test_bug1068_agentic_type_floor_20261204 import (
    _FlashBackend, _Result, _events, _floored_bundle, _run, REGISTRANT, TEXT)

PERSON, PLACE = "Ada Example", "Testville"
BIO = f"{PERSON} was a writer.\n{PERSON} was born in {PLACE}.\n"


class _BioBackend:
    """A scripted agentic@3 extract reply for BIO, its quote positions read off the numbered sentences shown."""
    model = "scripted"

    def __init__(self):
        self.prompts = []

    def complete(self, prompt, **kw):
        self.prompts.append(prompt)
        body = prompt.rsplit("<<<UNTRUSTED_CONTENT", 1)[-1]
        sentences = {int(n): s for n, s in re.findall(r"^\[(\d+)\] (.*)$", body, flags=re.M)}
        quote = f"{PERSON} was born in {PLACE}."
        n = next(i for i, s in sentences.items() if quote in s)

        def ev(q):
            i = sentences[n].index(q)
            return {"quote": q, "sentence_index": n, "char_start": i, "char_end": i + len(q)}
        reply = {"entities": [{"text": PERSON, "entity_type": "INDIVIDUAL_PERSON", "confidence": 0.9, "evidence": ev(PERSON)},
                              {"text": PLACE, "entity_type": "GPE", "confidence": 0.9, "evidence": ev(PLACE)}],
                 "relationships": [{"subject": {"text": PERSON, "entity_type": "INDIVIDUAL_PERSON"}, "predicate": "born_in",
                                    "object": {"text": PLACE, "entity_type": "GPE"}, "confidence": 0.8,
                                    "evidence": ev(quote)}],
                 "updated_entity_map": [[PERSON, "INDIVIDUAL_PERSON"], [PLACE, "GPE"]]}
        return _Result(json.dumps(reply))


def _twowiki():
    raw = round_bundle("twowiki")
    lists = raw["ontology"]["effective_lists"]
    assert not any(v.get("positive_examples") or v.get("negative_examples") for v in lists.values())
    assert not any(v.get("positive_examples") or v.get("negative_examples") for v in raw["relationships"].values()), \
        "the shipped example bundle declares no examples"
    assert lists["INDIVIDUAL_PERSON"]["confidence_floor"] == 0.5 and lists["GPE"]["confidence_floor"] == 0.5
    return NativeBundle(raw), tuple(lists)


def test_agentic_flash_renders_without_examples_and_admits_on_the_shipped_twowiki_bundle():
    bundle, types = _twowiki()
    backend = _BioBackend()
    state = _run("agentic_flash", bundle, backend, BIO, PERSON, types)
    assert backend.prompts, "a prompt was rendered and sent"
    assert "## Declared examples" not in backend.prompts[0], "no empty examples section"
    calls = [e for e in _events(state, "agentic_call", "applied") if "examples_withheld" in e["inputs"]]
    assert calls and calls[0]["inputs"]["examples_withheld"] is True
    assert calls[0]["inputs"]["toggles"]["include_examples"] is False
    assert "declared examples withheld" in calls[0]["reason"]
    assert not _events(state, "agentic_call", "refused")
    admitted = {o.attributes["surface"] for o in state.get("admitted_entity")}
    assert {PERSON, PLACE} <= admitted
    assert any(r["predicate"] == "born_in" for r in state.get("admitted_relationship"))


def test_a_bundle_that_declares_examples_still_shows_them():
    backend = _FlashBackend()
    state = _run("agentic_flash", _floored_bundle(), backend, TEXT, REGISTRANT, ("COMPANY", "COMMERCIAL_OFFERING"))
    assert "## Declared examples" in backend.prompts[0] and "Example Widgets Ltd." in backend.prompts[0]
    calls = [e for e in _events(state, "agentic_call", "applied") if "examples_withheld" in e["inputs"]]
    assert calls and calls[0]["inputs"]["examples_withheld"] is False
    assert calls[0]["inputs"]["toggles"]["include_examples"] is True
