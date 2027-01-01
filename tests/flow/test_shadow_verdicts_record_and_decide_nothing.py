"""Whether each endpoint stands on its own evidence is recorded, and decides nothing.

Every test reads the record of a real run, or of hand-written formations on a real run's sentences; the graph is what it
was without it. Every name is invented; no model is loaded but the parser.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List

import pytest

from kgspin_core.flow import _formations as FM
from kgspin_core.flow import _rel_producers as RP
from kgspin_core.flow import _shadow_verdicts as SV
from kgspin_core.flow import spine_bindings as sb
from tests._starting_values import write_precision
from tests.fixtures.unread_levers.synthetic import build_artifact
from tests.flow.test_prd139_embedded_master_flow import run

LEAD = "Pellwater Corporation reported results.\n\n"
CUES = {"weight": "refuse", "inversion_cues": ["rather than", "instead of", "without"], "contrast_weight": 1.0}


def artifact(**fields: Any) -> Dict[str, Any]:
    art = build_artifact()
    acquired = art["relationships"]["acquired"]
    acquired["formation"]["acquirer_clause_licence"] = False
    precision = fields.pop("precision", {"licensing_cue": CUES})
    acquired.update(copy.deepcopy(fields))
    return write_precision(art, "acquired", precision)


class Stage:
    """One run, and the admission step's own view of it."""

    def __init__(self, text: str, art: Dict[str, Any], monkeypatch) -> None:
        self.text, seen = LEAD + text + "\n\n", {}
        real = SV.shadow

        def spy(state, step, ctx, rels):
            seen.update(state=state, step=step, ctx=ctx)
            return real(state, step, ctx, rels)
        monkeypatch.setattr(SV, "shadow", spy)
        self.state = run("d", art, text=self.text)
        self.__dict__.update(seen)
        monkeypatch.setattr(SV, "shadow", real)

    def span(self, words: str, nth: int = 0) -> List[int]:
        at = -1
        for _ in range(nth + 1):
            at = self.text.index(words, at + 1)
        return [at, at + len(words)]

    def edge(self, subject: str, obj: str, *formations: Dict[str, Any], predicate: str = "acquired",
             source: str = "model_proposal", confidence: float = 0.9) -> Dict[str, Any]:
        return {"subject": f"default:{subject.lower()}", "predicate": predicate, "object": f"default:{obj.lower()}",
                "confidence": confidence, "evidence_source": source, "evidence": self.text[len(LEAD):].strip()[:300],
                FM.FORMATIONS_KEY: list(formations)}

    def formed(self, subject: str, obj: str, *, word: str = "", producer: str = RP.PRODUCER_MODEL_PROPOSAL,
               confidence: float = 0.9, sentences: Any = 1, nth: int = 0) -> Dict[str, Any]:
        return FM.record(producer=producer, element=FM.ANCHOR_TOKEN if word else FM.NO_ELEMENT, reason="hand_written",
                         confidence=confidence, basis=FM.MEASURED, support_span=(0, len(self.text)),
                         sentence_index=sentences, subject=self.span(subject), object=self.span(obj),
                         spans=[self.span(word, nth)] if word else (), tokens=[word] if word else ())

    def judge(self, *rels: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
        self.state.signals.suppressions.clear()
        before = copy.deepcopy(rels), len(self.state.signals.events)
        SV.shadow(self.state, self.step, self.ctx, list(rels))
        assert (rels, len(self.state.signals.events)) == before
        return records(self.state)


def records(state) -> Dict[str, List[Dict[str, Any]]]:
    return {r.mechanism: r.items for r in state.signals.suppressions if r.mechanism.startswith("shadow_")}


def admitted(state):
    return {(r["subject"], r["predicate"], r["object"]) for r in state.get("admitted_relationship")}


@pytest.fixture
def stage(monkeypatch):
    return lambda text, art=None: Stage(text, art or artifact(), monkeypatch)


# ------------------------------------------------------------------ independence


def test_both_seats_are_judged_on_their_own_evidence(stage, monkeypatch):
    st = stage("Orvik Corporation acquired Harvell Corporation.")
    pair = ("Orvik Corporation", "Harvell Corporation")
    names = {f"default:{n.lower()}": ("COMPANY", 1.0) for n in pair}
    monkeypatch.setattr(sb, "_possessive_independent_types", lambda state, ctx, step: dict(names))
    (item,) = st.judge(st.edge(*pair, st.formed(*pair)))["shadow_independence"]
    assert item["would"] == "kept" and all(s["settled"] for s in item["seats"].values())
    assert item["seats"]["subject"]["independent"] == ["COMPANY", 1.0]
    for who, seat in ((pair[0], "subject"), (pair[1], "object")):
        for own in (None, ("COMMERCIAL_OFFERING", 1.0)):
            one = {k: v for k, v in names.items() if k != f"default:{who.lower()}"}
            if own:
                one[f"default:{who.lower()}"] = own
            monkeypatch.setattr(sb, "_possessive_independent_types", lambda state, ctx, step, one=one: one)
            got = st.judge(st.edge(*pair, st.formed(*pair)))
            (item,) = got["shadow_independence"]
            assert item["would"] == "refused" and not item["seats"][seat]["settled"]


# ------------------------------------------------------------------ where they are written


@pytest.mark.parametrize("flow_name", ["d", "f"])
def test_the_records_are_written_and_move_nothing(flow_name, monkeypatch):
    text = LEAD + "Corvane Corporation acquired Harvell Corporation instead of Pellam Corporation.\n\n"
    told = run(flow_name, artifact(), text=text)
    monkeypatch.setattr(SV, "shadow", lambda *a, **k: None)
    silent = run(flow_name, artifact(), text=text)
    assert "shadow_independence" in set(records(told)) and not records(silent)
    assert admitted(told) == admitted(silent) != set()
    assert [e.to_ledger() for e in told.signals.events] == [e.to_ledger() for e in silent.signals.events]