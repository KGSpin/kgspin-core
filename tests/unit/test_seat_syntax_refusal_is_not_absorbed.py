"""A syntax-model refusal raised while the seat signals parse a sentence refuses the run; any other parse failure
is still one missing signal."""
import pytest

from kgspin_core.execution.ner_models import NerModelRefusal
from kgspin_core.flow import spine_bindings as sb


def _call(parse):
    return sb._seat_syntax([], text="Lorem supplies Ipsum.", sent_start=0, cue_start=6, cue_end=14, decl={},
                           spec=None, bundle=None, parse=parse)


def test_a_model_refusal_propagates():
    def _refuse(text):
        raise NerModelRefusal("syntax_model_missing", "no syntax model is declared")
    with pytest.raises(NerModelRefusal):
        _call(_refuse)


def test_another_parse_failure_is_absorbed(monkeypatch):
    def _boom(text):
        raise ValueError("bad text")
    monkeypatch.setattr(sb, "_detected_lists", lambda *a, **k: [])
    marks = []
    monkeypatch.setattr(sb, "_mark", lambda state, step, mechanism, outcome, reason, **inputs:
                        marks.append((mechanism, outcome, inputs.get("reason_code"))))
    # no parse: the hit says so (False), and the step records the missing signal
    assert _call(_boom) is False
    assert sb._seat_syntax([], text="Lorem supplies Ipsum.", sent_start=0, cue_start=6, cue_end=14, decl={},
                           spec=None, bundle=None, parse=_boom, state=object(), step=object(),
                           predicate="supplies") is False
    assert marks == [("seat_choice", "no_op", "seat_parse_unavailable")]
