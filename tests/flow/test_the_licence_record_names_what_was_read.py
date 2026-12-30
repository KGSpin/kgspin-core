"""The record of a licensed reading names the token window only where the window was looked through.

A contrast ("rather than <Name>") is read from the parse. ``cue_window_tokens`` is read only where no parse is there to
read it, so the ledger says it was read only then. Every name is invented; no model is loaded but the parser.
"""

from __future__ import annotations

import pytest

from kgspin_core.flow import spine_bindings as sb
from tests.flow.test_prd139_embedded_master_flow import run
from tests.flow.test_shadow_verdicts_record_and_decide_nothing import LEAD, artifact

TEXT = LEAD + "Corvane Corporation acquired Harvell Corporation instead of Pellam Corporation.\n\n"
WINDOW = "relationships.acquired.precision.licensing_cue.cue_window_tokens"


@pytest.mark.parametrize("parsed", [True, False])
def test_the_window_is_named_only_where_it_was_looked_through(parsed, monkeypatch):
    if not parsed:
        monkeypatch.setattr(sb, "_parses", lambda _ctx: False)
    state = run("d", artifact(), text=TEXT)
    licensed = [str(e.to_ledger()) for e in state.signals.events
                if e.mechanism == "precision_lever" and "licensed by it" in str(e.reason)]
    assert licensed and all((WINDOW in line) is not parsed for line in licensed)
